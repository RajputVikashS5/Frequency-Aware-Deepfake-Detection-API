"""Tests for Google ID-token exchange into API bearer tokens."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.app.routes.auth import router
from backend.app.settings import settings

_TEST_SECRET = "test-google-auth-signing-secret-with-32-bytes"
_TEST_ISSUER = "https://test-issuer.example/"
_TEST_AUDIENCE = "spectraguard-test-api"


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(settings, "google_oauth_client_id", "test-google-client-id")
    monkeypatch.setattr(settings, "auth_jwt_secret", SecretStr(_TEST_SECRET))
    monkeypatch.setattr(settings, "auth_jwt_issuer", _TEST_ISSUER)
    monkeypatch.setattr(settings, "auth_jwt_audience", _TEST_AUDIENCE)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_google_credential_is_exchanged_for_api_jwt(monkeypatch):
    import jwt

    from backend.app.routes import auth

    monkeypatch.setattr(
        auth.id_token,
        "verify_oauth2_token",
        lambda credential, request, audience: {
            "sub": "google-user-123",
            "email": "user@example.com",
            "email_verified": True,
            "name": "Test User",
        },
    )

    response = _client(monkeypatch).post(
        "/api/v1/auth/google",
        json={"credential": "verified-google-id-token"},
    )

    assert response.status_code == 200
    data = response.json()
    claims = jwt.decode(
        data["access_token"],
        _TEST_SECRET,
        algorithms=["HS256"],
        issuer=_TEST_ISSUER,
        audience=_TEST_AUDIENCE,
    )
    assert claims["sub"] == "google:google-user-123"
    assert data["token_type"] == "bearer"
    assert data["expires_in"] == 3600
    assert data["user"] == {"email": "user@example.com", "name": "Test User"}


def test_invalid_google_credential_is_rejected(monkeypatch):
    from backend.app.routes import auth

    def reject_credential(credential, request, audience):
        raise ValueError("invalid token")

    monkeypatch.setattr(auth.id_token, "verify_oauth2_token", reject_credential)

    response = _client(monkeypatch).post(
        "/api/v1/auth/google",
        json={"credential": "invalid-google-id-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid Google credential."


def test_google_auth_requires_configured_backend_signing_settings(monkeypatch):
    client = _client(monkeypatch)
    monkeypatch.setattr(settings, "google_oauth_client_id", "")

    response = client.post(
        "/api/v1/auth/google",
        json={"credential": "google-id-token"},
    )

    assert response.status_code == 503
