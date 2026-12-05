"""
Simple single-user auth for the web app.

Stateless signed-cookie sessions (HMAC-SHA256, no extra dependency). The cookie
holds {user, issued_at} plus a signature; the server verifies the signature and
the age on every request. "Remember this device" controls only the *cookie*
lifetime: a session cookie (cleared on browser close) vs a persistent one
(REMEMBER_DAYS). The signed token is accepted up to REMEMBER_DAYS in both cases.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Optional

from config import SECRET_KEY, AUTH_USERNAME, AUTH_PASSWORD, REMEMBER_DAYS


def _sign(raw: str) -> str:
    return hmac.new(SECRET_KEY.encode(), raw.encode(), hashlib.sha256).hexdigest()


def make_token(username: str) -> str:
    """Create a signed auth token for the given user."""
    payload = {"u": username, "t": int(time.time())}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return f"{raw}.{_sign(raw)}"


def verify_token(token: Optional[str]) -> Optional[str]:
    """Return the username if the token is valid and not expired, else None."""
    if not token or "." not in token:
        return None
    try:
        raw, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, _sign(raw)):
            return None
        payload = json.loads(base64.urlsafe_b64decode(raw.encode()))
        if (time.time() - float(payload["t"])) > REMEMBER_DAYS * 86400:
            return None
        return payload.get("u")
    except Exception:
        return None


def check_credentials(username: str, password: str) -> bool:
    """Constant-time check of the configured single user's credentials.

    Compared as UTF-8 bytes: compare_digest raises TypeError on non-ASCII str,
    so a login typed in the Cyrillic layout used to crash with HTTP 500.
    """
    u_ok = hmac.compare_digest((username or "").encode("utf-8"), AUTH_USERNAME.encode("utf-8"))
    p_ok = hmac.compare_digest((password or "").encode("utf-8"), AUTH_PASSWORD.encode("utf-8"))
    return u_ok and p_ok
