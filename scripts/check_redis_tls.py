#!/usr/bin/env python3
"""Redis TLS diagnostic for SpectraGuard.

Determines the actual Redis provider endpoint and whether a TLS connection is
available, WITHOUT assuming the provider and WITHOUT disabling certificate
verification.

Tests performed (each with a short timeout, certificate verification ON):
  1. Non-TLS PING on the configured host:port            (redis://)
  2. TLS PING on the configured host:port                 (rediss://)
  3. TLS PING on common alternative ports (6379, 10745)

Results are saved to reports/storage/REDIS_TLS_DIAGNOSIS.json. No credentials
are printed.
"""

from __future__ import annotations

import json
import socket
import ssl
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import redis
from backend.app.settings import get_settings


def _ping(host: str, port: int, password: str | None, tls: bool, timeout: float = 5.0) -> dict[str, Any]:
    """Attempt a single PING. Returns {ok, detail, raw_error}."""
    result: dict[str, Any] = {"host": host, "port": port, "tls": tls, "ok": False}
    try:
        if tls:
            # Certificate verification stays ON (default ssl_cert_reqs=required).
            client = redis.Redis(
                host=host,
                port=port,
                password=password,
                ssl=True,
                ssl_cert_reqs="required",
                socket_timeout=timeout,
                socket_connect_timeout=timeout,
            )
        else:
            client = redis.Redis(
                host=host,
                port=port,
                password=password,
                socket_timeout=timeout,
                socket_connect_timeout=timeout,
            )
        pong = client.ping()
        result["ok"] = bool(pong)
        result["detail"] = "PING responded" if pong else "PING returned false"
    except redis.exceptions.ResponseError as exc:
        result["detail"] = f"RESPONSE_ERROR (protocol/endpoint mismatch): {exc}"
        result["raw_error"] = "WRONG_VERSION_NUMBER" if "WRONG VERSION" in str(exc) else str(exc)
    except (ssl.SSLError, OSError) as exc:
        result["detail"] = f"TLS certificate problem: {type(exc).__name__}: {exc}"
        result["raw_error"] = type(exc).__name__
    except (socket.gaierror, socket.timeout, ConnectionRefusedError, OSError) as exc:
        result["detail"] = f"network: {type(exc).__name__}: {exc}"
        result["raw_error"] = type(exc).__name__
    except Exception as exc:
        result["detail"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        result["raw_error"] = type(exc).__name__
    return result


def _tcp_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> int:
    settings = get_settings()
    url = settings.redis_url
    # Unwrap SecretStr if needed
    url_str = url.get_secret_value() if hasattr(url, 'get_secret_value') else str(url)
    parsed = redis.Redis.from_url(url_str)
    host = parsed.connection_pool.connection_kwargs.get("host", "localhost")
    port = int(parsed.connection_pool.connection_kwargs.get("port", 6379))
    password = parsed.connection_pool.connection_kwargs.get("password")

    print("=" * 60)
    print("SPECTRAGUARD REDIS TLS DIAGNOSIS")
    print("=" * 60)
    print(f"Host: {host}")
    print(f"Configured port: {port}")
    print(f"Credentials: {'present' if password else 'none'} (value not printed)")

    tests: list[dict[str, Any]] = []
    print("\n--- Test 1: non-TLS PING on configured endpoint ---")
    t1 = _ping(host, port, password, tls=False)
    tests.append({"name": "non-tls-configured", **t1})
    print(f"  [{'PASS' if t1['ok'] else 'FAIL'}] {t1['detail']}")

    print("\n--- Test 2: TLS PING on configured endpoint (cert verification ON) ---")
    t2 = _ping(host, port, password, tls=True)
    tests.append({"name": "tls-configured-port", **t2})
    print(f"  [{'PASS' if t2['ok'] else 'FAIL'}] {t2['detail']}")

    print("\n--- Test 3: TLS on common alternative ports ---")
    for alt in sorted({6379, 10745} - {port}):
        print(f"  TCP open on port {alt}: {_tcp_open(host, alt)}")
        if not _tcp_open(host, alt):
            continue
        ta = _ping(host, alt, password, tls=True)
        tests.append({"name": f"tls-alt-port-{alt}", **ta})
        print(f"  TLS PING port {alt}: [{ 'PASS' if ta['ok'] else 'FAIL'}] {ta['detail']}")

    tls_ok = t1 and False  # placeholder
    configured_tls_ok = t2["ok"]
    any_tls_ok = any(t["ok"] for t in tests if t.get("tls"))

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "provider_domain": host,
        "configured_host": host,
        "configured_port": port,
        "credentials_present": bool(password),
        "non_tls_ping_ok": t1["ok"],
        "tls_ping_on_configured_port_ok": configured_tls_ok,
        "tls_ping_any_tested_endpoint_ok": any_tls_ok,
        "certificate_verification": "required (never disabled)",
        "tests": tests,
    }

    # Identify provider domain family (evidence-based, no assumption)
    dom = host.lower()
    if "upstash.io" in dom:
        report["provider_family"] = "upstash"
        report["note"] = ("Upstash managed Redis: TLS endpoint is the same hostname on port 6379 "
                          "with a rediss:// scheme; non-TLS is also supported. The configured "
                          "port may be the non-TLS port only.")
    elif dom.endswith(".db.redis.io"):
        report["provider_family"] = "db.redis.io managed service (exact provider must be confirmed by the user)"
        report["note"] = ("Managed Redis with a *.db.redis.io hostname. TLS support depends on the "
                          "provider's dashboard (certificate issuance / TLS toggle). The test results "
                          "above are the evidence; do not switch schemes until the TLS endpoint is "
                          "confirmed to accept a verified TLS PING.")
    else:
        report["provider_family"] = "unknown"

    out = Path("reports/storage/REDIS_TLS_DIAGNOSIS.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n--- VERDICT ---")
    if configured_tls_ok:
        print("TLS works on the configured endpoint. Use rediss:// with the same host/port and keep cert verification ON.")
    elif any_tls_ok:
        print("TLS works on a different tested endpoint. Update REDIS_URL to that rediss:// endpoint.")
    else:
        print("TLS is not available on any tested endpoint (or no TLS endpoint is provisioned).")
        print("This does NOT block local GPU training. It DOES block classifying the")
        print("production storage layer as fully secure until the provider enables TLS.")
    print(f"\nReport saved to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
