"""Authentication endpoints for exchanging trusted identity-provider tokens."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, HTTPException, status
from google.auth import exceptions as google_auth_exceptions
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import id_token
from pydantic import BaseModel, ConfigDict, Field

from ..settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])

_JWT_ALGORITHM = "HS256"
_ACCESS_TOKEN_LIFETIME = timedelta(hours=1)


class GoogleCredentialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credential: str = Field(min_length=1, max_length=8192)


@router.post("/google")
def exchange_google_credential(payload: GoogleCredentialRequest) -> dict[str, object]:
    """Verify a Google ID token and return a short-lived API bearer token."""
    client_id = settings.google_oauth_client_id.strip()
    secret = settings.auth_jwt_secret.get_secret_value().strip()
    issuer = settings.auth_jwt_issuer.strip()
    audience = settings.auth_jwt_audience.strip()
    if not client_id or len(secret) < 32 or not issuer or not audience:
        logger.error("Google sign-in is unavailable because authentication is not configured")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google sign-in is not configured.",
        )

    try:
        claims = id_token.verify_oauth2_token(
            payload.credential,
            GoogleAuthRequest(),
            audience=client_id,
        )
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google credential.",
        ) from None
    except google_auth_exceptions.GoogleAuthError as exc:
        logger.warning("Google credential verification failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google sign-in is temporarily unavailable.",
        ) from exc

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google credential.",
        )

    now = datetime.now(timezone.utc)
    access_token = jwt.encode(
        {
            "sub": f"google:{subject}",
            "iss": issuer,
            "aud": audience,
            "iat": now,
            "exp": now + _ACCESS_TOKEN_LIFETIME,
        },
        secret,
        algorithm=_JWT_ALGORITHM,
    )

    email = claims.get("email") if claims.get("email_verified") is True else None
    name = claims.get("name")
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": int(_ACCESS_TOKEN_LIFETIME.total_seconds()),
        "user": {
            "email": email if isinstance(email, str) else None,
            "name": name if isinstance(name, str) else "Google user",
        },
    }
