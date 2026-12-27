"""Security helpers: bearer token auth, safe ID/path validation, Host/Origin."""

from __future__ import annotations

import hmac
import re
from pathlib import Path

from fastapi import HTTPException, Request, status

__all__ = [
    "SAFE_ID_RE",
    "resolve_safe_child",
    "validate_host_header",
    "validate_id",
    "validate_origin_header",
    "verify_bearer_token",
]

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_id(identifier: str, label: str = "id") -> str:
    """Reject arbitrary paths, separators, and traversal characters."""
    if not SAFE_ID_RE.fullmatch(identifier):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: must match {SAFE_ID_RE.pattern}.",
        )
    return identifier


def resolve_safe_child(root: Path, child_id: str, label: str = "artifact") -> Path:
    """Resolve ``root / child_id`` strictly inside ``root``."""
    safe_id = validate_id(child_id, label=label)
    base = root.resolve()
    candidate = (base / safe_id).resolve()
    if candidate.parent != base:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} path.",
        )
    return candidate


def verify_bearer_token(request: Request, expected_token: str) -> None:
    """Verify ``Authorization: Bearer <token>`` using constant-time compare."""
    header = request.headers.get("authorization", "")
    prefix = "Bearer "
    if not header.startswith(prefix):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed bearer token.",
        )
    supplied = header[len(prefix) :].strip()
    if not supplied or not hmac.compare_digest(supplied, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )


def validate_host_header(request: Request, allowed_hosts: tuple[str, ...]) -> None:
    """Validate Host header against allowlist (stripping port)."""
    host = request.headers.get("host", "")
    hostname = host.split(":", 1)[0].strip().lower()
    if hostname not in allowed_hosts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Untrusted Host header.",
        )


def validate_origin_header(request: Request, allowed_origins: tuple[str, ...]) -> None:
    """Reject cross-origin browser requests not in the explicit allowlist."""
    origin = request.headers.get("origin")
    if origin is not None and origin not in allowed_origins:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Untrusted Origin header.",
        )
