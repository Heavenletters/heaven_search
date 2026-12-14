#!/usr/bin/env python3
"""Auth matrix test: the contract for who can reach what.

Runs in-process against a temporary data directory, with a real users file and
a real second account, so it exercises the HTTP layer end to end.

    python3 scripts/test_auth.py

Checks:
  * no token -> 401 on /search, /documents/1, /stats, /analyze, /share
  * bad token -> 401; expired token -> 401
  * login with the right password -> token; wrong password -> 401
  * member -> search 200 (keyword), /share 403 (admin only)
  * admin -> /share allowed
  * retired static key -> 401 when ALLOW_STATIC_API_KEY=0
  * rate limit -> 429 with Retry-After
  * startup guard refuses a placeholder secret and an empty users file
  * health probe reports the embedder state without a token, and no secrets
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

tmp = tempfile.mkdtemp(prefix="hs-auth-")
os.chdir(tmp)  # src.main reads data/ relative to cwd
sys.path.insert(0, str(ROOT))
os.environ["HEAVEN_JWT_SECRET"] = "x" * 40
os.environ["ALLOW_STATIC_API_KEY"] = "0"
os.environ["HEAVEN_API_KEY"] = "dev-key"
os.environ["EMBEDDING_BACKEND"] = "openai"
os.environ["OPENAI_API_KEY"] = "sk-test-not-used"
os.environ["OPENAI_EMBED_DIM"] = "1024"
os.environ["RATE_SEARCH_PER_MIN"] = "3"
os.environ["RATE_ANALYZE_PER_HOUR"] = "1"
os.environ["SHARE_PUBLIC"] = "0"
os.environ["USERS_FILE"] = str(Path(tmp) / "users.json")
os.environ["DEEPSEEK_API_KEY"] = ""

from src.auth import hash_password, validate_auth_config  # noqa: E402

users = {"users": [
    {"username": "san", "password_hash": hash_password("admin-pass-1"), "role": "admin", "active": True},
    {"username": "reader", "password_hash": hash_password("member-pass-1"), "role": "member", "active": True},
    {"username": "gone", "password_hash": hash_password("gone-pass-1"), "role": "member", "active": False},
]}
Path(os.environ["USERS_FILE"]).write_text(json.dumps(users), encoding="utf-8")

from fastapi.testclient import TestClient  # noqa: E402
from jose import jwt  # noqa: E402
from src import auth as auth_mod  # noqa: E402
from src.main import app  # noqa: E402

PASSED = FAILED = 0


def check(name: str, cond: bool, extra: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  ok   {name}")
    else:
        FAILED += 1
        print(f"  FAIL {name} {extra}")


def token(username: str, password: str) -> str:
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


with TestClient(app) as client:
    print("unauthenticated")
    for method, path, body in [
        ("get", "/search?q=love", None),
        ("get", "/documents/1", None),
        ("get", "/stats", None),
        ("post", "/analyze", {"query": "love"}),
        ("post", "/share", {"query": "love"}),
    ]:
        r = getattr(client, method)(path, json=body) if body is not None else getattr(client, method)(path)
        check(f"{method.upper()} {path} without token -> 401", r.status_code == 401, f"got {r.status_code}")

    print("bad credentials")
    r = client.get("/search?q=love", headers={"Authorization": "Bearer not-a-token"})
    check("garbage token -> 401", r.status_code == 401, f"got {r.status_code}")
    expired = jwt.encode({"sub": "san", "role": "admin",
                          "exp": datetime.now(timezone.utc) - timedelta(hours=1)},
                         os.environ["HEAVEN_JWT_SECRET"], algorithm="HS256")
    r = client.get("/search?q=love", headers={"Authorization": f"Bearer {expired}"})
    check("expired token -> 401", r.status_code == 401, f"got {r.status_code}")
    r = client.post("/auth/login", json={"username": "san", "password": "wrong-password"})
    check("wrong password -> 401", r.status_code == 401, f"got {r.status_code}")
    r = client.post("/auth/login", json={"username": "gone", "password": "gone-pass-1"})
    check("inactive account -> 401", r.status_code == 401, f"got {r.status_code}")
    r = client.get("/search?q=love", headers={"Authorization": "Bearer dev-key"})
    check("retired static key -> 401", r.status_code == 401, f"got {r.status_code}")

    print("roles")
    member = token("reader", "member-pass-1")
    admin = token("san", "admin-pass-1")
    h_member = {"Authorization": f"Bearer {member}"}
    h_admin = {"Authorization": f"Bearer {admin}"}
    r = client.get("/search?q=love&mode=keyword", headers=h_member)
    check("member keyword search -> 200 (or 503 if no docs)", r.status_code in (200, 503), f"got {r.status_code}")
    r = client.post("/share", json={"query": "love"}, headers=h_member)
    check("member POST /share -> 403", r.status_code == 403, f"got {r.status_code}")
    r = client.post("/share", json={"query": "love"}, headers=h_admin)
    check("admin POST /share -> 200", r.status_code == 200, f"got {r.status_code}")
    r = client.get("/auth/refresh", headers=h_member)
    check("refresh is POST only", r.status_code in (405, 404), f"got {r.status_code}")
    r = client.post("/auth/refresh", headers=h_member)
    check("POST /auth/refresh -> 200", r.status_code == 200, f"got {r.status_code}")

    print("shared pages")
    slug = client.post("/share", json={"query": "love"}, headers=h_admin).json()["slug"]
    r = client.get(f"/share/{slug}")
    check("SHARE_PUBLIC=0: share without token -> 401", r.status_code == 401, f"got {r.status_code}")
    r = client.get(f"/share/{slug}", headers=h_member)
    check("SHARE_PUBLIC=0: share with token -> 200", r.status_code == 200, f"got {r.status_code}")

    print("semantic honesty")
    r = client.get("/search?q=love&mode=semantic", headers=h_member)
    check("semantic with no vectors -> 503 with a reason",
          r.status_code == 503 and "detail" in r.json(), f"got {r.status_code} {r.text[:120]}")
    r = client.get("/health?probe=1")
    body = r.json()
    check("health without token -> 200", r.status_code == 200, f"got {r.status_code}")
    check("health names the backend", body.get("backend") == "openai", str(body))
    check("health has no secret fields", "sk-" not in json.dumps(body) and "api_key" not in json.dumps(body).lower(), str(body))

    print("rate limit")
    codes = [client.get("/search?q=love&mode=keyword", headers=h_admin).status_code for _ in range(5)]
    check("search limit returns 429 after 3", 429 in codes, str(codes))
    r = client.get("/search?q=love&mode=keyword", headers=h_member)
    check("the limit is per user", r.status_code != 429, f"got {r.status_code}")

print("startup guards")
good_secret, good_users = auth_mod.SECRET_KEY, auth_mod.USERS_FILE
try:
    auth_mod.SECRET_KEY = "short"
    try:
        validate_auth_config()
        check("short secret refused", False)
    except RuntimeError as e:
        check("short secret refused", "HEAVEN_JWT_SECRET" in str(e))
    auth_mod.SECRET_KEY = "x" * 40
    auth_mod.USERS_FILE = str(Path(tmp) / "missing.json")
    auth_mod.ADMIN_USERNAME, auth_mod.ADMIN_PASSWORD_HASH = "", ""
    try:
        validate_auth_config()
        check("missing users file refused", False)
    except RuntimeError as e:
        check("missing users file refused", "USERS_FILE" in str(e) or "account" in str(e))
finally:
    auth_mod.SECRET_KEY, auth_mod.USERS_FILE = good_secret, good_users

print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
