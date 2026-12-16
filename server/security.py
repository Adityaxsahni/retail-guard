"""Staff login tokens, PIN hashing, roles, and edge webhook signatures."""
import base64
import hashlib
import hmac
import json
import secrets
import time

from fastapi import Depends, Header, HTTPException, Query, Request

from .config import get_settings

ROLE_RANK = {"CASHIER": 1, "SUPERVISOR": 2, "ADMIN": 3}


# ---------------------------------------------------------------- PINs
def hash_pin(pin: str) -> str:
    salt = secrets.token_hex(8)
    h = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 120_000).hex()
    return f"pbkdf2${salt}${h}"


def check_pin(pin: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
    except ValueError:
        return False
    return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", pin.encode(), salt.encode(), 120_000).hex(), h)


# ---------------------------------------------------------------- tokens
def _b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(user_id, username, role, hours=None):
    s = get_settings()
    payload = {"uid": user_id, "u": username, "r": role, "exp": int(time.time() + 3600 * (hours or s.token_hours))}
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64(hmac.new(s.token_secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(tok):
    try:
        body, sig = tok.split(".")
    except (ValueError, AttributeError):
        return None
    good = _b64(hmac.new(get_settings().token_secret.encode(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        return None
    p = json.loads(_unb64(body))
    return p if p.get("exp", 0) > time.time() else None


class Staff:
    def __init__(self, p):
        self.id, self.username, self.role = p["uid"], p["u"], p["r"]

    def at_least(self, role):
        return ROLE_RANK[self.role] >= ROLE_RANK[role]


def current_staff(authorization: str = Header(None), token: str = Query(None, include_in_schema=False)):
    """Bearer token from POST /api/auth/login (or ?token= for <img>/<video> src)."""
    raw = (authorization or "").removeprefix("Bearer ").strip() or token
    p = read_token(raw) if raw else None
    if not p:
        raise HTTPException(401, "login needed", headers={"WWW-Authenticate": "Bearer"})
    return Staff(p)


def require(role):
    def dep(staff: Staff = Depends(current_staff)):
        if not staff.at_least(role):
            raise HTTPException(403, f"needs role {role} or higher")
        return staff
    return dep


# ---------------------------------------------------------------- edge signatures
def sign(body: bytes, ts: str, secret: str, meta: str = "") -> str:
    """HMAC-SHA256 over  ts + "." + meta + "." + body  (meta = X-Edge-Meta header, may be empty)."""
    return hmac.new(secret.encode(), ts.encode() + b"." + meta.encode() + b"." + body, hashlib.sha256).hexdigest()


async def verify_edge(request: Request, x_edge_timestamp: str = Header(...), x_edge_signature: str = Header(...),
                      x_edge_node: str = Header(...), x_edge_meta: str = Header("")):
    """Edge requests carry X-Edge-Timestamp + HMAC-SHA256(secret, ts + '.' + body).
    The optional X-Edge-Meta header (JSON) is signed too. Requests older than 5 minutes are refused (replay protection)."""
    body = await request.body()
    try:
        age = abs(time.time() - float(x_edge_timestamp))
    except ValueError:
        raise HTTPException(401, "bad timestamp")
    if age > 300:
        raise HTTPException(401, "stale request")
    if not hmac.compare_digest(sign(body, x_edge_timestamp, get_settings().edge_secret, x_edge_meta), x_edge_signature):
        raise HTTPException(401, "bad signature")
    return x_edge_node
