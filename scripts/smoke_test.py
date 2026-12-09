#!/usr/bin/env python
"""Run local, Compose-backed checks for the persistence and history flows.

Start PostgreSQL, Redis and MinIO with ``docker compose up -d postgres redis
minio minio-client``, then start the API separately and run this script from
the repository root. The script migrates the configured database and creates
temporary, owner-scoped test analyses which it deletes when possible.

The database and API must be local unless ``--allow-remote`` is explicitly
provided. Retention is scoped to the unique test owner and skipped if that
owner already has expired records.
No credentials, response bodies, signed URLs, or object keys are printed.
"""

from __future__ import annotations

import argparse
import asyncio
import binascii
import json
import os
import struct
import subprocess
import sys
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _chunk(name: bytes, data: bytes) -> bytes:
    checksum = binascii.crc32(name + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + name + data + struct.pack("!I", checksum)


def _test_png(width: int = 128, height: int = 128) -> bytes:
    """Create a small valid RGB PNG without relying on optional image packages."""
    row = b"\x00" + bytes((71, 103, 149)) * width
    pixels = zlib.compress(row * height)
    header = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", pixels)
        + _chunk(b"IEND", b"")
    )


def _multipart_png() -> tuple[bytes, str]:
    boundary = "smoke-" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="smoke-test.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode("ascii")
    body += _test_png()
    body += f"\r\n--{boundary}--\r\n".encode("ascii")
    return body, f"multipart/form-data; boundary={boundary}"


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    body: Optional[bytes] = None,
) -> tuple[Optional[int], Optional[bytes], Optional[str]]:
    try:
        request = Request(url, data=body, headers=headers or {}, method=method)
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read(), None
    except HTTPError as exc:
        try:
            return exc.code, exc.read(), None
        except Exception:
            return exc.code, b"", None
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return None, None, type(exc).__name__


def _json_body(body: Optional[bytes]) -> Optional[dict]:
    if not body:
        return None
    try:
        value = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _bearer_tokens() -> Optional[tuple[str, str]]:
    secret = os.environ.get("AUTH_JWT_SECRET", "").strip()
    issuer = os.environ.get("AUTH_JWT_ISSUER", "").strip()
    audience = os.environ.get("AUTH_JWT_AUDIENCE", "").strip()
    if len(secret) < 32 or not issuer or not audience:
        return None

    try:
        import jwt

        now = datetime.utcnow()
        def token(subject: str) -> str:
            return jwt.encode(
                {
                    "sub": subject,
                    "roles": [],
                    "iss": issuer,
                    "aud": audience,
                    "iat": now,
                    "exp": now + timedelta(minutes=10),
                },
                secret,
                algorithm="HS256",
            )

        return token("smoke-a-" + uuid.uuid4().hex), token(
            "smoke-b-" + uuid.uuid4().hex
        )
    except Exception:
        return None


def _loopback(hostname: Optional[str]) -> bool:
    return hostname in {"localhost", "127.0.0.1", "::1"}


async def _database_health() -> tuple[bool, object, object]:
    from sqlalchemy import text

    from backend.app.db.session import async_engine
    from backend.app.settings import settings

    async with async_engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
    return True, async_engine, settings


async def _expired_ids(session, cutoff: datetime, owner_id: str) -> list[str]:
    from sqlalchemy import select

    from backend.app.db.models import Analysis

    result = await session.execute(
        select(Analysis.id).where(
            Analysis.created_at < cutoff,
            Analysis.owner_id == owner_id,
        )
    )
    return [str(value) for value in result.scalars().all()]


def _contains_analysis(payload: Optional[dict], analysis_id: str) -> bool:
    if payload is None or not isinstance(payload.get("analyses"), list):
        return False
    return any(
        isinstance(item, dict) and item.get("id") == analysis_id
        for item in payload["analyses"]
    )


async def _retention_run(
    analysis_id: str,
    owner_id: str,
    settings,
) -> tuple[bool, str]:
    from sqlalchemy import select, update

    from backend.app.db.models import Analysis
    from backend.app.db.session import SessionLocal
    from backend.app.history_service import delete_expired, write_retention_audit

    retention_days = int(settings.metadata_retention_days)
    old_created_at = datetime.utcnow() - timedelta(days=retention_days, minutes=5)

    async with SessionLocal() as session:
        cutoff = datetime.utcnow() - timedelta(days=retention_days)
        before = await _expired_ids(session, cutoff, owner_id)
        if before:
            return False, "Skipped: expired records already exist for the test owner"

        await session.execute(
            update(Analysis)
            .where(Analysis.id == analysis_id)
            .values(created_at=old_created_at)
        )
        await session.commit()

    async with SessionLocal() as session:
        cutoff = datetime.utcnow() - timedelta(days=retention_days)
        unrelated = [
            item
            for item in await _expired_ids(session, cutoff, owner_id)
            if item != analysis_id
        ]
        if unrelated:
            await session.execute(
                update(Analysis)
                .where(Analysis.id == analysis_id)
                .values(created_at=datetime.utcnow())
            )
            await session.commit()
            return False, "Skipped: another record became eligible for retention"

        count = await delete_expired(
            session,
            retention_days=retention_days,
            settings=settings,
            owner_id=owner_id,
        )
        await write_retention_audit(
            session,
            retention_days=retention_days,
            deleted_count=count,
        )
        await session.commit()
        remaining = await session.execute(
            select(Analysis.id).where(Analysis.id == analysis_id)
        )
        if count != 1 or remaining.scalar_one_or_none() is not None:
            return False, "Retention did not remove the isolated test record"
    return True, "Expired test row processed by the production retention function"


async def _run(args: argparse.Namespace) -> int:
    checks: list[Check] = []

    def report(name: str, status: str, detail: str) -> None:
        checks.append(Check(name, status, detail))

    def skip(name: str, detail: str) -> None:
        report(name, "SKIP", detail)

    base_url = args.base_url.rstrip("/")
    api_host = urlsplit(base_url).hostname
    api_local = _loopback(api_host) or args.allow_remote

    api_status, _, api_error = _request(base_url + "/health")
    api_ok = api_status == 200
    report(
        "API health",
        "PASS" if api_ok else "FAIL",
        "HTTP 200" if api_ok else f"Unavailable ({api_error or 'non-200 response'})",
    )

    api_no_auth_status, _, api_auth_error = _request(base_url + "/api/v1/analyses")
    auth_401_ok = api_no_auth_status == 401
    report(
        "Missing credentials rejected",
        "PASS" if auth_401_ok else ("SKIP" if not api_ok else "FAIL"),
        "HTTP 401" if auth_401_ok else (
            "API unavailable" if not api_ok else
            f"Expected HTTP 401 ({api_auth_error or 'unexpected response'})"
        ),
    )

    try:
        from backend.app.settings import settings

        migration_url = settings.migration_database_url.get_secret_value().strip()
        db_host = urlsplit(
            migration_url or settings.database_url.get_secret_value()
        ).hostname
        db_local = _loopback(db_host) or args.allow_remote
    except Exception:
        settings = None
        db_local = False

    db_engine = None
    db_ok = False
    if not db_local:
        skip("PostgreSQL health", "Remote database blocked; pass --allow-remote only for disposable infrastructure")
        skip("Alembic migrations", "Database is not an allowed local target")
    else:
        try:
            db_ok, db_engine, settings = await _database_health()
            report("PostgreSQL health", "PASS", "SELECT 1 succeeded")
        except Exception as exc:
            report("PostgreSQL health", "FAIL", f"Connection failed ({type(exc).__name__})")
            skip("Alembic migrations", "PostgreSQL health check failed")

        if db_ok:
            migration = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "alembic",
                    "-c",
                    "alembic.ini",
                    "upgrade",
                    "head",
                ],
                cwd=REPO_ROOT / "backend",
                capture_output=True,
                text=True,
                check=False,
            )
            report(
                "Alembic migrations",
                "PASS" if migration.returncode == 0 else "FAIL",
                "upgrade head succeeded" if migration.returncode == 0 else
                "upgrade head failed (output suppressed to avoid exposing connection settings)",
            )

    redis_ok = False
    redis_client = None
    try:
        import redis

        redis_url = (
            os.environ.get("REDIS_TEST_URL", "").strip()
            or (settings.redis_url.get_secret_value() if settings else "")
            or "redis://127.0.0.1:6379/0"
        )
        redis_client = redis.Redis.from_url(
            redis_url,
            socket_connect_timeout=TIMEOUT_SECONDS,
            socket_timeout=TIMEOUT_SECONDS,
        )
        redis_client.ping()
        redis_ok = True
        report("Redis health", "PASS", "PING succeeded")
    except Exception as exc:
        report("Redis health", "FAIL", f"Unavailable ({type(exc).__name__})")

    if redis_ok:
        try:
            from backend.app.rate_limiter import RateLimiter

            limiter = RateLimiter(limit=10, window=60, redis_client=redis_client)
            client_ip = "smoke-" + uuid.uuid4().hex
            key = limiter._redis_key(client_ip)
            try:
                with ThreadPoolExecutor(max_workers=50) as executor:
                    outcomes = list(
                        executor.map(lambda _: limiter.allow(client_ip), range(50))
                    )
                allowed = sum(1 for ok, _ in outcomes if ok)
                correct = allowed == 10 and redis_client.zcard(key) == 10
                report(
                    "Redis rate limiting",
                    "PASS" if correct else "FAIL",
                    f"{allowed}/50 concurrent requests allowed; expected exactly 10",
                )
            finally:
                redis_client.delete(key)
        except Exception as exc:
            report("Redis rate limiting", "FAIL", f"Concurrency check failed ({type(exc).__name__})")
    else:
        skip("Redis rate limiting", "Redis health check failed")

    minio_url = (
        os.environ.get("SMOKE_MINIO_HEALTH_URL", "").strip()
        or (settings.s3_endpoint_url if settings else "")
        or "http://127.0.0.1:9000"
    ).rstrip("/")
    minio_status, _, minio_error = _request(minio_url + "/minio/health/live")
    minio_ok = minio_status == 200
    report(
        "MinIO health",
        "PASS" if minio_ok else "FAIL",
        "HTTP 200" if minio_ok else f"Unavailable ({minio_error or 'non-200 response'})",
    )

    if not api_ok:
        for name in (
            "Upload persistence",
            "History and owner isolation",
            "Artifact retrieval",
            "Authorized deletion",
            "Retention row cleanup",
            "Retention object cleanup",
        ):
            skip(name, "API health check failed")
    elif not api_local:
        for name in (
            "Upload persistence",
            "History and owner isolation",
            "Artifact retrieval",
            "Authorized deletion",
            "Retention row cleanup",
            "Retention object cleanup",
        ):
            skip(name, "Remote API blocked; use --allow-remote only for a disposable environment")
    else:
        tokens = _bearer_tokens()
        if tokens is None:
            for name in (
                "Upload persistence",
                "History and owner isolation",
                "Artifact retrieval",
                "Authorized deletion",
                "Retention row cleanup",
                "Retention object cleanup",
            ):
                skip(name, "Set AUTH_JWT_SECRET (32+ chars), AUTH_JWT_ISSUER and AUTH_JWT_AUDIENCE")
        else:
            token_a, token_b = tokens
            headers_a = {"Authorization": f"Bearer {token_a}"}
            headers_b = {"Authorization": f"Bearer {token_b}"}
            upload_body, upload_type = _multipart_png()
            upload_status, upload_response, _ = _request(
                base_url + "/api/v1/analyze",
                method="POST",
                headers={**headers_a, "Content-Type": upload_type},
                body=upload_body,
            )
            upload_json = _json_body(upload_response)
            analysis_id = (
                str(upload_json.get("id"))
                if upload_status == 200
                and upload_json
                and upload_json.get("persisted") is True
                and upload_json.get("id")
                else None
            )

            if analysis_id:
                report("Upload persistence", "PASS", "Analysis returned persisted=true with an ID")
            else:
                report(
                    "Upload persistence",
                    "FAIL",
                    f"Expected HTTP 200 and persisted=true ({upload_status or 'no response'})",
                )

            artifacts: list[dict] = []
            signed_url: Optional[str] = None
            owner_detail: Optional[dict] = None
            if analysis_id:
                detail_status, detail_body, _ = _request(
                    base_url + f"/api/v1/analyses/{analysis_id}",
                    headers=headers_a,
                )
                owner_detail = _json_body(detail_body)
                owner_detail_ok = (
                    detail_status == 200
                    and owner_detail is not None
                    and owner_detail.get("id") == analysis_id
                    and isinstance(owner_detail.get("owner_id"), str)
                    and owner_detail["owner_id"].startswith("smoke-a-")
                )
                list_status, list_body, _ = _request(
                    base_url + "/api/v1/analyses?limit=100",
                    headers=headers_a,
                )
                list_json = _json_body(list_body)
                owner_list_ok = (
                    list_status == 200
                    and _contains_analysis(list_json, analysis_id)
                )

                foreign_list_status, foreign_list_body, _ = _request(
                    base_url + "/api/v1/analyses?limit=100",
                    headers=headers_b,
                )
                foreign_list_json = _json_body(foreign_list_body)
                foreign_detail_status, _, _ = _request(
                    base_url + f"/api/v1/analyses/{analysis_id}",
                    headers=headers_b,
                )
                foreign_delete_status, _, _ = _request(
                    base_url + f"/api/v1/analyses/{analysis_id}",
                    method="DELETE",
                    headers=headers_b,
                )
                foreign_list_ok = (
                    foreign_list_status == 200
                    and not _contains_analysis(foreign_list_json, analysis_id)
                    and foreign_list_json is not None
                    and isinstance(foreign_list_json.get("analyses"), list)
                )
                isolation_ok = (
                    owner_detail_ok
                    and owner_list_ok
                    and foreign_list_ok
                    and foreign_detail_status == 404
                    and foreign_delete_status == 404
                )
                report(
                    "History and owner isolation",
                    "PASS" if isolation_ok else "FAIL",
                    "Owner can list/read; other owner cannot list/read/delete the record"
                    if isolation_ok else "History or cross-owner assertion failed",
                )

                artifacts = (
                    owner_detail.get("artifacts", [])
                    if owner_detail is not None
                    and isinstance(owner_detail.get("artifacts", []), list)
                    else []
                )
                artifact = next(
                    (
                        item
                        for item in artifacts
                        if isinstance(item, dict)
                        and item.get("artifact_type") == "uploaded_image"
                    ),
                    None,
                )
                artifact_id = str(artifact.get("id")) if artifact else None
                if artifact_id:
                    artifact_path = (
                        f"/api/v1/analyses/{analysis_id}/artifacts/"
                        f"{artifact_id}/presigned-url"
                    )
                    url_status, url_body, _ = _request(
                        base_url + artifact_path,
                        headers=headers_a,
                    )
                    url_json = _json_body(url_body)
                    signed_url = (
                        url_json.get("url")
                        if url_status == 200 and url_json
                        and isinstance(url_json.get("url"), str)
                        else None
                    )
                    foreign_url_status, _, _ = _request(
                        base_url + artifact_path,
                        headers=headers_b,
                    )
                    object_status = None
                    if signed_url:
                        object_status, _, _ = _request(signed_url)
                    artifact_ok = (
                        bool(signed_url)
                        and object_status == 200
                        and foreign_url_status == 404
                    )
                    report(
                        "Artifact retrieval",
                        "PASS" if artifact_ok else "FAIL",
                        "Owner-only presigned URL retrieved the retained object"
                        if artifact_ok else "Artifact URL, object download, or owner check failed",
                    )
                else:
                    skip("Artifact retrieval", "No uploaded-image artifact was retained")

                delete_status, _, _ = _request(
                    base_url + f"/api/v1/analyses/{analysis_id}",
                    method="DELETE",
                    headers=headers_a,
                )
                gone_status, _, _ = _request(
                    base_url + f"/api/v1/analyses/{analysis_id}",
                    headers=headers_a,
                )
                gone_list_status, gone_list_body, _ = _request(
                    base_url + "/api/v1/analyses?limit=100",
                    headers=headers_a,
                )
                gone_list_json = _json_body(gone_list_body)
                object_gone = True
                if signed_url:
                    object_gone_status, _, _ = _request(signed_url)
                    object_gone = (
                        object_gone_status is not None
                        and object_gone_status >= 400
                    )
                deletion_ok = (
                    delete_status == 200
                    and gone_status == 404
                    and gone_list_status == 200
                    and gone_list_json is not None
                    and isinstance(gone_list_json.get("analyses"), list)
                    and not _contains_analysis(gone_list_json, analysis_id)
                    and object_gone
                )
                report(
                    "Authorized deletion",
                    "PASS" if deletion_ok else "FAIL",
                    "Owner deletion removed the row and any retained object"
                    if deletion_ok else "Delete, row removal, or object removal assertion failed",
                )
            else:
                for name in (
                    "History and owner isolation",
                    "Artifact retrieval",
                    "Authorized deletion",
                    "Retention row cleanup",
                    "Retention object cleanup",
                ):
                    skip(name, "No persisted test analysis was created")

            if (
                db_ok
                and settings is not None
                and api_local
                and analysis_id
                and owner_detail is not None
            ):
                retention_body, retention_type = _multipart_png()
                retention_status, retention_response, _ = _request(
                    base_url + "/api/v1/analyze",
                    method="POST",
                    headers={**headers_a, "Content-Type": retention_type},
                    body=retention_body,
                )
                retention_json = _json_body(retention_response)
                retention_id = (
                    str(retention_json.get("id"))
                    if retention_status == 200
                    and retention_json
                    and retention_json.get("persisted") is True
                    and retention_json.get("id")
                    else None
                )
                if retention_id:
                    retention_detail_status, retention_detail_body, _ = _request(
                        base_url + f"/api/v1/analyses/{retention_id}",
                        headers=headers_a,
                    )
                    retention_detail = _json_body(retention_detail_body)
                    retention_artifacts = (
                        retention_detail.get("artifacts", [])
                        if retention_detail_status == 200
                        and retention_detail is not None
                        and isinstance(retention_detail.get("artifacts", []), list)
                        else []
                    )
                    retention_artifact = next(
                        (
                            item
                            for item in retention_artifacts
                            if isinstance(item, dict)
                            and item.get("artifact_type") == "uploaded_image"
                        ),
                        None,
                    )
                    retention_artifact_url = None
                    retention_object_before = None
                    if retention_artifact:
                        retention_artifact_path = (
                            f"/api/v1/analyses/{retention_id}/artifacts/"
                            f"{retention_artifact.get('id')}/presigned-url"
                        )
                        retention_url_status, retention_url_body, _ = _request(
                            base_url + retention_artifact_path,
                            headers=headers_a,
                        )
                        retention_url_json = _json_body(retention_url_body)
                        if retention_url_status == 200 and retention_url_json:
                            retention_artifact_url = retention_url_json.get("url")
                        if isinstance(retention_artifact_url, str):
                            retention_object_before, _, _ = _request(
                                retention_artifact_url
                            )

                    try:
                        retention_ok, retention_detail = await _retention_run(
                            retention_id,
                            str(owner_detail.get("owner_id", "")),
                            settings,
                        )
                        report(
                            "Retention row cleanup",
                            "PASS" if retention_ok else "SKIP",
                            retention_detail,
                        )
                        if retention_artifact:
                            if not retention_ok:
                                skip(
                                    "Retention object cleanup",
                                    "Retention was skipped by the owner-scope safety check",
                                )
                            elif not isinstance(retention_artifact_url, str):
                                report(
                                    "Retention object cleanup",
                                    "FAIL",
                                    "Could not obtain an artifact retrieval URL",
                                )
                            else:
                                retention_object_after, _, _ = _request(
                                    retention_artifact_url
                                )
                                object_cleanup_ok = (
                                    retention_object_before == 200
                                    and retention_object_after is not None
                                    and retention_object_after >= 400
                                )
                                report(
                                    "Retention object cleanup",
                                    "PASS" if object_cleanup_ok else "FAIL",
                                    "Retention removed the stored object"
                                    if object_cleanup_ok else
                                    "Object was not retrievable before retention or remained afterward",
                                )
                        elif artifact:
                            report(
                                "Retention object cleanup",
                                "FAIL",
                                "Expected retained upload artifact was not created",
                            )
                        else:
                            skip(
                                "Retention object cleanup",
                                "No retained-upload artifact is configured",
                            )
                        if not retention_ok:
                            _request(
                                base_url + f"/api/v1/analyses/{retention_id}",
                                method="DELETE",
                                headers=headers_a,
                            )
                    except Exception as exc:
                        report(
                            "Retention row cleanup",
                            "FAIL",
                            f"Retention execution failed ({type(exc).__name__})",
                        )
                        if artifact:
                            report(
                                "Retention object cleanup",
                                "FAIL",
                                "Retention could not complete its object-and-row cleanup",
                            )
                        else:
                            skip(
                                "Retention object cleanup",
                                "No retained-upload artifact is configured",
                            )
                        _request(
                            base_url + f"/api/v1/analyses/{retention_id}",
                            method="DELETE",
                            headers=headers_a,
                        )
                else:
                    report(
                        "Retention row cleanup",
                        "FAIL",
                        "Could not create the persisted retention test record",
                    )
                    skip(
                        "Retention object cleanup",
                        "No persisted retention test record was created",
                    )
            elif analysis_id:
                skip(
                    "Retention row cleanup",
                    "Requires a local database, persisted upload, and available history",
                )
                skip(
                    "Retention object cleanup",
                    "Requires a local database, persisted upload, and available history",
                )

    if redis_client is not None:
        try:
            redis_client.close()
        except Exception:
            pass
    if db_engine is not None:
        try:
            await db_engine.dispose()
        except Exception:
            pass

    print("\nSmoke test results")
    for check in checks:
        print(f"[{check.status}] {check.name}: {check.detail}")
    failures = sum(check.status == "FAIL" for check in checks)
    skipped = sum(check.status == "SKIP" for check in checks)
    print(f"\nSummary: {len(checks) - failures - skipped} passed, {failures} failed, {skipped} skipped")
    return 0 if failures == 0 and skipped == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SMOKE_BASE_URL", "http://127.0.0.1:8000"),
        help="Local API base URL (default: SMOKE_BASE_URL or localhost:8000)",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow remote API/database targets; use only with disposable infrastructure",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
