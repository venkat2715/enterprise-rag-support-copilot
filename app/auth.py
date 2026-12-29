"""API-key authentication with role-based access control (RBAC).

Clients send ``X-API-Key: <key>``. Each key maps to one role:
``viewer`` (read/query) < ``agent`` (triage + drafts) < ``admin`` (ingest,
approve, delete). This is a demo-grade scheme, not a substitute for real
identity (OIDC/SSO) in production.
"""

from __future__ import annotations

import hmac
from enum import IntEnum

from fastapi import Depends, Header, HTTPException, status

from app.config import get_settings


class Role(IntEnum):
    VIEWER = 1
    AGENT = 2
    ADMIN = 3


ROLE_BY_NAME = {"viewer": Role.VIEWER, "agent": Role.AGENT, "admin": Role.ADMIN}


def authenticate(x_api_key: str | None = Header(default=None)) -> Role:
    """Resolve the caller's role from their API key, or raise 401."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    for name, key in get_settings().api_keys.items():
        if key and hmac.compare_digest(x_api_key, key):
            return ROLE_BY_NAME[name]
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key"
    )


def require_role(minimum: Role):
    """Dependency factory: allow ``minimum`` role and above, else 403."""

    def dependency(role: Role = Depends(authenticate)) -> Role:
        if role < minimum:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires {minimum.name.lower()} role or above",
            )
        return role

    return dependency
