"""Bearer-token authentication for history and optional analysis ownership."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, cast

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError

from .settings import settings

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


def _verify_credentials(
    credentials: Optional[HTTPAuthorizationCredentials],
) -> Optional[AuthenticatedPrincipal]:
    if credentials is None:
        return None
    if credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    secret = settings.auth_jwt_secret.get_secret_value().strip()
    issuer = settings.auth_jwt_issuer.strip()
    audience = settings.auth_jwt_audience.strip()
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


def get_optional_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Optional[AuthenticatedPrincipal]:
    """Return a verified principal when credentials are supplied; otherwise None."""
    return _verify_credentials(credentials)


def get_current_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedPrincipal:
    """Verify a bearer JWT and require an authenticated subject."""
    principal = _verify_credentials(credentials)
    if principal is None:
        raise _unauthorized()
    return principal


def get_current_user(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> str:
    """Return the verified principal's subject."""
    return principal.subject


def is_admin(principal: AuthenticatedPrincipal) -> bool:
    """Return True only when the verified token grants the admin role."""
    return "admin" in principal.roles
