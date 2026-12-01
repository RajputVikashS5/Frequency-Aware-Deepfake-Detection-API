"""Bearer-token authentication for analysis history endpoints."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional, cast

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError

logger = logging.getLogger(__name__)

_bearer_scheme = HTTPBearer(auto_error=False)
_JWT_ALGORITHM = "HS256"


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Identity and roles extracted from a signature-verified JWT."""

    subject: str
    roles: frozenset[str]


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid bearer credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedPrincipal:
    """Verify a bearer JWT and return its authenticated subject and roles."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    secret = os.getenv("AUTH_JWT_SECRET", "").strip()
    issuer = os.getenv("AUTH_JWT_ISSUER", "").strip()
    audience = os.getenv("AUTH_JWT_AUDIENCE", "").strip()
    if len(secret) < 32 or not issuer or not audience:
        logger.error("JWT authentication is not configured with a strong key, issuer, and audience")
        raise _unauthorized()

    try:
        claims: dict[str, Any] = jwt.decode(
            credentials.credentials,
            secret,
            algorithms=[_JWT_ALGORITHM],
            issuer=issuer,
            audience=audience,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except InvalidTokenError:
        raise _unauthorized() from None

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        raise _unauthorized()

    roles_claim = claims.get("roles", [])
    if not isinstance(roles_claim, list):
        raise _unauthorized()

    roles: set[str] = set()
    for role in cast(list[object], roles_claim):
        if not isinstance(role, str):
            raise _unauthorized()
        roles.add(role)

    return AuthenticatedPrincipal(subject=subject, roles=frozenset(roles))


def get_current_user(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> str:
    """Return the verified principal's subject."""
    return principal.subject


def is_admin(principal: AuthenticatedPrincipal) -> bool:
    """Return True only when the verified token grants the admin role."""
    return "admin" in principal.roles
