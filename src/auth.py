"""Authentication and authorisation.

Two ways to present a credential, both on the Bearer header:

  * JWT from `POST /auth/login` (the web UI), carrying the username and role.
  * A static API key (`HEAVEN_API_KEY`), for scripts, and ONLY when
    `ALLOW_STATIC_API_KEY=1`. It is off by default so a deployment cannot
    accidentally accept a known key like `dev-key`.

Accounts live in a JSON file (`USERS_FILE`, default /run/secrets/users.json):

    {"users": [{"username": "san", "password_hash": "$2b$...",
                "role": "admin", "active": true, "note": "..."}]}

or a bare list of the same objects. The file is read per request (it is tiny),
so deactivating a user takes effect immediately rather than at token expiry.

Fallback for a single-user development setup with no users file:
HEAVEN_ADMIN_USER plus HEAVEN_ADMIN_PASSWORD_HASH (or ..._FILE).

Roles: `admin` (everything, including /analyze and creating shares) and
`member` (search and read; /analyze within the rate limit).

Startup guard: `validate_auth_config()` refuses to start a server with a
placeholder JWT secret or with no active account at all.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel

# ── Configuration ───────────────────────────────────────────────────

SECRET_KEY = os.environ.get("HEAVEN_JWT_SECRET", "")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = int(os.environ.get("HEAVEN_TOKEN_HOURS", "24"))
MIN_SECRET_LEN = 24
PLACEHOLDER_SECRETS = {"", "change-me-in-production", "generate-a-long-random-string-here"}

# Static API key: only honoured when explicitly allowed.
API_KEY = os.environ.get("HEAVEN_API_KEY", "")
ALLOW_STATIC_KEY = os.environ.get("ALLOW_STATIC_API_KEY", "0").lower() in ("1", "true", "yes")

# Accounts
USERS_FILE = os.environ.get("USERS_FILE", "/run/secrets/users.json")
ADMIN_USERNAME = os.environ.get("HEAVEN_ADMIN_USER", "admin")
ADMIN_PASSWORD_HASH = os.environ.get("HEAVEN_ADMIN_PASSWORD_HASH", "")
ADMIN_PASSWORD_FILE = os.environ.get("HEAVEN_ADMIN_PASSWORD_FILE", "")

if ADMIN_PASSWORD_FILE and os.path.isfile(ADMIN_PASSWORD_FILE):
    with open(ADMIN_PASSWORD_FILE) as _f:
        ADMIN_PASSWORD_HASH = _f.read().strip()

security_scheme = HTTPBearer(auto_error=False)


# ── Models ──────────────────────────────────────────────────────────

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_hours: int = ACCESS_TOKEN_EXPIRE_HOURS


class LoginRequest(BaseModel):
    username: str
    password: str


@dataclass
class User:
    username: str
    role: str = "member"


# ── Accounts ────────────────────────────────────────────────────────

_users_cache: tuple[float, list[dict]] | None = None
_users_lock = threading.Lock()


def _load_users() -> list[dict]:
    """Read the users file (cached on mtime). Returns [] when absent."""
    global _users_cache
    path = Path(USERS_FILE) if USERS_FILE else None
    if path and path.is_file():
        mtime = path.stat().st_mtime
        with _users_lock:
            if _users_cache and _users_cache[0] == mtime:
                return _users_cache[1]
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"users file unreadable: {e}")
            users = data.get("users", []) if isinstance(data, dict) else data
            if not isinstance(users, list):
                users = []
            _users_cache = (mtime, users)
            return users

    # single-user fallback
    if ADMIN_USERNAME and ADMIN_PASSWORD_HASH:
        return [{"username": ADMIN_USERNAME, "password_hash": ADMIN_PASSWORD_HASH,
                 "role": "admin", "active": True}]
    return []


def get_user(username: str) -> dict | None:
    for u in _load_users():
        if u.get("username") == username:
            return u
    return None


def active_users() -> list[dict]:
    return [u for u in _load_users() if u.get("active", True)]


def validate_auth_config() -> list[str]:
    """Raise RuntimeError on a configuration that must not serve traffic.

    Returns a list of warnings to log.
    """
    warnings: list[str] = []
    if SECRET_KEY in PLACEHOLDER_SECRETS or len(SECRET_KEY) < MIN_SECRET_LEN:
        raise RuntimeError(
            "HEAVEN_JWT_SECRET is missing, too short, or still the placeholder from "
            f".env.example. Set a random value of at least {MIN_SECRET_LEN} characters."
        )
    users = active_users()
    if not users:
        raise RuntimeError(
            f"No active account: {USERS_FILE} is missing or holds no active user, and "
            "the single-user HEAVEN_ADMIN_* fallback is not configured."
        )
    if ALLOW_STATIC_KEY:
        warnings.append(
            "ALLOW_STATIC_API_KEY=1: the static HEAVEN_API_KEY is accepted on every route"
        )
    if "*" in os.environ.get("CORS_ORIGINS", "*").split(","):
        warnings.append("CORS_ORIGINS=* : the API answers any origin")
    return warnings


# ── Token utilities ─────────────────────────────────────────────────

def create_access_token(username: str, role: str = "member", expires_delta: timedelta | None = None) -> str:
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS))
    to_encode = {"sub": username, "role": role, "exp": expire}
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> dict | None:
    """Verify the JWT and that its user still exists and is active."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None
    username = payload.get("sub")
    if not username:
        return None
    user = get_user(username)
    if user is None or not user.get("active", True):
        return None
    return user


# ── FastAPI dependencies ────────────────────────────────────────────

async def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security_scheme),
) -> User:
    """Authenticate a request. 401 unless a valid JWT or (when allowed) the API key."""
    token = credentials.credentials if credentials else None

    if token and ALLOW_STATIC_KEY and API_KEY and token == API_KEY:
        return User(username="api_key", role="admin")

    if token:
        user = verify_token(token)
        if user:
            return User(username=user["username"], role=user.get("role", "member"))

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )


require_auth = current_user


async def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="This action needs an admin account")
    return user


def login(request: LoginRequest) -> TokenResponse:
    """Check a username and password, return a signed token."""
    user = get_user(request.username)
    if user is None or not user.get("active", True):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    password_hash = user.get("password_hash", "")
    if not password_hash:
        raise HTTPException(status_code=500, detail="Account has no password hash")

    try:
        valid = bcrypt.checkpw(request.password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        raise HTTPException(status_code=500, detail="Invalid password hash")

    if not valid:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(user["username"], user.get("role", "member"))
    return TokenResponse(access_token=token)


def hash_password(password: str) -> str:
    """Generate bcrypt hash for a password (for setup only)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


# ── Rate limits (in-process, per user) ─────────────────────────────

class RateLimiter:
    """Sliding-window limit. One process, one dict: resets on restart."""

    def __init__(self, limit: int, window_seconds: int, name: str):
        self.limit = limit
        self.window = window_seconds
        self.name = name
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window]
            if len(hits) >= self.limit:
                retry = int(self.window - (now - hits[0])) + 1
                self._hits[key] = hits
                return False, retry
            hits.append(now)
            self._hits[key] = hits
            return True, 0


SEARCH_LIMIT_PER_MIN = int(os.environ.get("RATE_SEARCH_PER_MIN", "120"))
ANALYZE_LIMIT_PER_HOUR = int(os.environ.get("RATE_ANALYZE_PER_HOUR", "10"))
search_limiter = RateLimiter(SEARCH_LIMIT_PER_MIN, 60, "search")
analyze_limiter = RateLimiter(ANALYZE_LIMIT_PER_HOUR, 3600, "analyze")


def enforce(limiter: RateLimiter, user: User) -> None:
    ok, retry = limiter.check(user.username)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached for {limiter.name} ({limiter.limit} per "
                   f"{limiter.window // 60 if limiter.window >= 60 else limiter.window}"
                   f"{'min' if limiter.window == 60 else 's'}). Try again in {retry}s.",
            headers={"Retry-After": str(retry)},
        )
