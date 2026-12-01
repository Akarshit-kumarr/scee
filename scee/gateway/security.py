"""Authentication primitives: password hashing, JWT issue/verify, QR tokens.

Implemented on the Python standard library (`hashlib.pbkdf2_hmac`, `hmac`) so
the project has no native-crypto build dependency. The synopsis names
OAuth 2.0 / JWT and Auth0; `verify_token` is the single seam an external
identity provider would replace.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any, Optional

PBKDF2_ROUNDS = 240_000
_ALGORITHM = "HS256"


class TokenError(Exception):
    """Raised when a token is malformed, tampered with or expired."""


# --------------------------------------------------------------------------- #
# Passwords
# --------------------------------------------------------------------------- #
def hash_password(password: str, *, rounds: int = PBKDF2_ROUNDS) -> str:
    if not password or len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, rounds)
    return f"pbkdf2_sha256${rounds}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, rounds, salt_hex, digest_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", (password or "").encode(), bytes.fromhex(salt_hex), int(rounds)
        )
        return hmac.compare_digest(candidate.hex(), digest_hex)
    except (ValueError, AttributeError):
        return False


def needs_rehash(stored: str, *, rounds: int = PBKDF2_ROUNDS) -> bool:
    try:
        _, stored_rounds, _, _ = stored.split("$")
        return int(stored_rounds) < rounds
    except ValueError:
        return True


# --------------------------------------------------------------------------- #
# JWT (HS256)
# --------------------------------------------------------------------------- #
def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _sign(message: bytes, secret: str) -> str:
    return _b64url_encode(hmac.new(secret.encode(), message, hashlib.sha256).digest())


@dataclass(frozen=True)
class TokenClaims:
    sub: int
    role: str
    email: str
    name: str
    exp: int
    iat: int
    jti: str

    @property
    def is_expired(self) -> bool:
        return self.exp < int(time.time())


def create_access_token(
    *, user_id: int, role: str, email: str, name: str, secret: str, ttl_minutes: int = 720
) -> tuple[str, int]:
    """Return (token, expires_in_seconds)."""
    issued_at = int(time.time())
    expires_in = ttl_minutes * 60
    header = {"alg": _ALGORITHM, "typ": "JWT"}
    payload = {
        "sub": str(user_id),
        "role": role,
        "email": email,
        "name": name,
        "iat": issued_at,
        "exp": issued_at + expires_in,
        "jti": secrets.token_urlsafe(12),
        "iss": "scee",
    }
    segments = [
        _b64url_encode(json.dumps(header, separators=(",", ":")).encode()),
        _b64url_encode(json.dumps(payload, separators=(",", ":")).encode()),
    ]
    signing_input = ".".join(segments).encode()
    segments.append(_sign(signing_input, secret))
    return ".".join(segments), expires_in


def verify_token(token: str, secret: str) -> TokenClaims:
    if not token or token.count(".") != 2:
        raise TokenError("malformed token")
    header_b64, payload_b64, signature = token.split(".")

    expected = _sign(f"{header_b64}.{payload_b64}".encode(), secret)
    if not hmac.compare_digest(expected, signature):
        raise TokenError("signature mismatch")

    try:
        header = json.loads(_b64url_decode(header_b64))
        payload = json.loads(_b64url_decode(payload_b64))
    except (ValueError, json.JSONDecodeError) as exc:
        raise TokenError("undecodable token") from exc

    if header.get("alg") != _ALGORITHM:
        raise TokenError("unexpected algorithm")

    claims = TokenClaims(
        sub=int(payload.get("sub", 0)),
        role=str(payload.get("role", "")),
        email=str(payload.get("email", "")),
        name=str(payload.get("name", "")),
        exp=int(payload.get("exp", 0)),
        iat=int(payload.get("iat", 0)),
        jti=str(payload.get("jti", "")),
    )
    if claims.is_expired:
        raise TokenError("token expired")
    if claims.sub <= 0:
        raise TokenError("missing subject")
    return claims


# --------------------------------------------------------------------------- #
# Opaque tokens, QR check-in codes and certificate verification hashes
# --------------------------------------------------------------------------- #
def new_qr_token() -> str:
    return secrets.token_urlsafe(24)


def certificate_serial(event_id: int, user_id: int) -> str:
    return f"SCEE-{event_id:05d}-{user_id:05d}-{secrets.token_hex(3).upper()}"


def certificate_hash(serial: str, secret: str) -> str:
    """Tamper-evident digest; the public verify endpoint recomputes it."""
    return hmac.new(secret.encode(), serial.encode(), hashlib.sha256).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a or "", b or "")


def anonymise(value: str, salt: str) -> str:
    """One-way pseudonym for analytics on users who opted out of profiling."""
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]


def bearer_from_header(header_value: Optional[str]) -> Optional[str]:
    if not header_value:
        return None
    parts = header_value.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def signature_for_payload(payload: dict[str, Any], secret: str) -> str:
    """HMAC used by edge devices to authenticate occupancy uploads."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()
