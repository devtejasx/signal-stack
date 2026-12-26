"""Accounts, guests and limits. Only the standard library is used.

* Anyone can analyse a company as a guest. A guest is a random id in a cookie; what they add is only visible to them.
* Signing up keeps that work: the guest's companies move to the new account.
* Passwords are stored as scrypt hashes with their own salt. The session cookie is signed, HttpOnly and SameSite=Lax
  (so another website cannot send forms in the visitor's name).
* Demo companies (no owner) can be viewed by everybody; online they cannot be changed.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass

from . import config, db

COOKIE = "ss_session"
MAX_AGE = 60 * 60 * 24 * 60
_N, _R, _P = 2 ** 14, 8, 1
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")


@dataclass
class Visitor:
    owner: str            # "u:12" (account) or "g:ab12..." (guest)
    email: str = ""
    new: bool = False     # cookie must be set

    @property
    def signed_in(self) -> bool:
        return self.owner.startswith("u:")


def _secret() -> bytes:
    if config.SECRET_KEY:
        return config.SECRET_KEY.encode()
    # No key configured: create one and keep it with the data, so log-ins survive restarts and work across servers.
    row = db.one("SELECT response FROM llm_cache WHERE prompt_hash='session-key'")
    if not row:
        db.execute("INSERT INTO llm_cache(prompt_hash, provider, response, created_at) VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                   ("session-key", "system", secrets.token_hex(32), db.now()))
        row = db.one("SELECT response FROM llm_cache WHERE prompt_hash='session-key'")
    return row["response"].encode()


def sign(owner: str) -> str:
    body = f"{owner}|{int(time.time()) + MAX_AGE}"
    mac = hmac.new(_secret(), body.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(body.encode()).decode() + "." + base64.urlsafe_b64encode(mac).decode()


def visitor(cookie: str | None) -> Visitor:
    try:
        body64, mac64 = (cookie or "").split(".")
        body = base64.urlsafe_b64decode(body64)
        if hmac.compare_digest(hmac.new(_secret(), body, hashlib.sha256).digest(), base64.urlsafe_b64decode(mac64)):
            owner, until = body.decode().split("|")
            if int(until) > time.time():
                if owner.startswith("g:"):
                    return Visitor(owner)
                u = db.one("SELECT email FROM users WHERE id=?", (int(owner[2:]),))
                if u:
                    return Visitor(owner, u["email"])
    except (ValueError, UnicodeDecodeError):
        pass
    return Visitor("g:" + secrets.token_hex(12), new=True)


# --------------------------------------------------------------------------- passwords and accounts
def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, maxmem=64 * 1024 * 1024)


def _store(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${salt.hex()}${_hash(password, salt).hex()}"


def _matches(password: str, stored: str) -> bool:
    try:
        _, salt, want = stored.split("$")
        return hmac.compare_digest(_hash(password, bytes.fromhex(salt)).hex(), want)
    except ValueError:
        return False


def sign_up(email: str, password: str, guest: str) -> tuple[str | None, str]:
    """-> (owner, "") or (None, what is wrong)"""
    email = email.strip().lower()
    if not _EMAIL.match(email) or len(email) > 200:
        return None, "Please enter a valid email address."
    if not 8 <= len(password) <= 200:
        return None, "Please use a password with at least 8 characters."
    if too_many(guest, "signup", 5, 1):
        return None, "Too many new accounts from here today. Please try again tomorrow."
    if db.one("SELECT 1 FROM users WHERE email=?", (email,)):
        return None, "There is already an account with this email. Please log in instead."
    owner = f"u:{db.insert('users', {'email': email, 'password': _store(password), 'created_at': db.now()})}"
    count(guest, "signup")
    adopt(guest, owner)
    return owner, ""


def log_in(email: str, password: str, guest: str) -> tuple[str | None, str]:
    email = email.strip().lower()
    if too_many(f"login:{email}", "login_failed", 8, 1 / 96):  # 8 wrong tries in 15 minutes
        return None, "Too many wrong tries. Please wait 15 minutes."
    u = db.one("SELECT * FROM users WHERE email=?", (email,))
    # Hash something in both cases, so the answer time does not reveal whether the email has an account.
    if not _matches(password, u["password"] if u else _DUMMY) or not u:
        count(f"login:{email}", "login_failed")
        return None, "The email or password is not right."
    adopt(guest, f"u:{u['id']}")
    return f"u:{u['id']}", ""


def adopt(guest: str, owner: str) -> None:
    if guest.startswith("g:"):
        db.execute("UPDATE companies SET owner=? WHERE owner=?", (owner, guest))


_DUMMY = _store("not a real password")


# --------------------------------------------------------------------------- who may do what
def can_view(company: dict, v: Visitor) -> bool:
    return not company.get("owner") or company["owner"] == v.owner


def can_change(company: dict, v: Visitor) -> bool:
    return company["owner"] == v.owner if company.get("owner") else not config.DEMO_READ_ONLY


def count(who: str, kind: str) -> None:
    db.insert("usage_events", {"who": who, "kind": kind, "created_at": db.now()})


def too_many(who: str, kind: str, limit: int, days: float) -> bool:
    return (db.scalar("SELECT COUNT(*) FROM usage_events WHERE who=? AND kind=? AND created_at>=?", (who, kind, db.ago(days))) or 0) >= limit


def scan_limit(v: Visitor, address: str) -> str:
    """'' when a new analysis may start, else the reason in plain words. Limits only apply online."""
    if not config.LIMITS:
        return ""
    if too_many(v.owner, "scan", 15 if v.signed_in else 3, 1) or (not v.signed_in and too_many(f"ip:{address}", "scan", 6, 1)):
        return ("You have reached today's limit of new companies." if v.signed_in else
                "Guests can analyse 3 new companies a day. Create a free account to do more.")
    if too_many("everyone", "scan", 200, 1):
        return "The site is very busy today. Please try again tomorrow."
    return ""


def count_scan(v: Visitor, address: str) -> None:
    for who in (v.owner, f"ip:{address}", "everyone"):
        count(who, "scan")
