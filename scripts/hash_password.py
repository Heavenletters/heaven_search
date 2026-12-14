#!/usr/bin/env python3
"""Password hashing and account management.

    python3 scripts/hash_password.py <password>
        print a bcrypt hash (legacy form)

    python3 scripts/hash_password.py --user san --role admin --file users.json
        add or update an account in the users file (password read from stdin
        if --password is omitted)

    python3 scripts/hash_password.py --list --file users.json
        show the accounts, without hashes
"""
import argparse
import getpass
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def hash_password(password: str) -> str:
    # imported lazily so --list works with stdlib only (no bcrypt, no jose)
    from src.auth import hash_password as _hash
    return _hash(password)

ROLES = ("admin", "member")


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    users = data.get("users", []) if isinstance(data, dict) else data
    return list(users) if isinstance(users, list) else []


def save(path: Path, users: list[dict]) -> None:
    path.write_text(json.dumps({"users": users}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Password hashing and account management")
    ap.add_argument("password_arg", nargs="?", metavar="password",
                    help="password to hash (legacy form)")
    ap.add_argument("--user", help="username to add or update")
    ap.add_argument("--role", choices=ROLES, default="member")
    ap.add_argument("--password", dest="password_opt", help="password (omit to be prompted)")
    ap.add_argument("--note", default="")
    ap.add_argument("--deactivate", action="store_true", help="mark the user inactive")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--file", default="users.json", help="users file (default users.json)")
    args = ap.parse_args()

    if args.list:
        for u in load(Path(args.file)):
            print(f"{u.get('username'):20} {u.get('role', 'member'):7} "
                  f"{'active' if u.get('active', True) else 'inactive'}  {u.get('note', '')}")
        return 0

    if args.user:
        pw = args.password_opt or getpass.getpass(f"password for {args.user}: ")
        if len(pw) < 8:
            print("password is shorter than 8 characters", file=sys.stderr)
            return 2
        path = Path(args.file)
        users = load(path)
        entry = next((u for u in users if u.get("username") == args.user), None)
        if entry is None:
            entry = {"username": args.user}
            users.append(entry)
        entry["role"] = args.role
        entry["active"] = not args.deactivate
        entry["note"] = args.note
        if not args.deactivate:
            entry["password_hash"] = hash_password(pw)
        save(path, users)
        print(f"{'deactivated' if args.deactivate else 'saved'} {args.user} ({entry['role']}) in {path}")
        return 0

    pw = args.password_arg or args.password_opt
    if not pw:
        print("Usage: python scripts/hash_password.py <password>", file=sys.stderr)
        return 1
    print(hash_password(pw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
