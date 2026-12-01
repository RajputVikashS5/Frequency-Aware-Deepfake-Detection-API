#!/usr/bin/env python
"""Cloud configuration checker (hybrid storage guide, phase 4; Task 15C).

Written but NOT run in this task (no network, no cloud, no services). It
prints ``PASS``/``FAIL``/``SKIP`` per check and exits non-zero if any check
fails. It never prints a secret, a full URL, or an object key.

Checks:
  a. settings     - Settings load and ``safe_summary()`` prints.
  b. database     - connect as the application role, ``select 1``; report TLS
                    in use; fail if the role is a superuser; fail if it has
                    UPDATE/DELETE/TRUNCATE on ``audit_log``. Read-only.
  c. storage      - ping; put a small canary under ``_healthcheck/``, get it
                    back, compare bytes, delete it, then generate a presigned
                    URL without fetching it. Report the credential source.
  d. redis        - only if ``redis_url`` is set: ping.

``--skip`` accepts ``database``, ``storage`` or ``redis`` (comma-separated).

Run it yourself from your development environment with development
credentials; see the definition-of-done section for the exact commands.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import uuid
from typing import Callable, List, Optional, Tuple

# A check result: (status, message) where status is PASS / FAIL / SKIP.
Check = Tuple[str, str]


# ---------------------------------------------------------------------------
# Check a. Settings
# ---------------------------------------------------------------------------

def check_settings(settings) -> List[Check]:
    """Settings load and safe_summary() prints. Never print a full URL or key."""
    results: List[Check] = []
    summary = settings.safe_summary()
    # safe_summary is the only permitted representation of the settings.
    print("settings.safe_summary(): " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    results.append(("PASS", "settings loaded and safe_summary printed"))
    return results


# ---------------------------------------------------------------------------
# Check b. Database (application role)
# ---------------------------------------------------------------------------

# The database probe is an object with:
#   .execute(sql) -> List[dict]
#   .close()
# All queries are read-only SELECTs; nothing is written.

def _plain_pg_url(url: str) -> str:
    """Strip an asyncpg/SQLAlchemy driver suffix to a plain postgresql URL."""
    url = re.sub(r"^postgresql\+[a-z0-9]+://", "postgresql://", url, count=1)
    return url


def _connect_database(settings):
    """Open a read-only connection as the application role.

    Uses psycopg2 when available (the synchronous driver the app already
    relies on); otherwise psycopg3. Raises ModuleNotFoundError when neither
    is installed; the caller then reports the database check as SKIP.
    """
    url = settings.database_url.get_secret_value()
    plain = _plain_pg_url(url)
    try:
        import psycopg2  # type: ignore

        conn = psycopg2.connect(plain)
        conn.set_session(readonly=True, autocommit=False)
        return _PsycopgProbe(conn, psycopg2)
    except ModuleNotFoundError:
        pass
    try:
        import psycopg  # type: ignore  # psycopg (v3)

        conn = psycopg.connect(plain)
        conn.set_session(readonly=True, autocommit=True)
        return _PsycopgProbe(conn, psycopg)
    except ModuleNotFoundError:
        raise


class _PsycopgProbe:
    def __init__(self, conn, driver_mod):
        self._conn = conn
        self._cur = conn.cursor()

    def execute(self, sql: str) -> List[dict]:
        self._cur.execute(sql)
        cols = [c[0] for c in self._cur.description]
        return [dict(zip(cols, row)) for row in self._cur.fetchall()]

    def close(self):
        try:
            self._conn.commit()
        except Exception:
            self._conn.rollback()
        self._conn.close()


def check_database(probe) -> List[Check]:
    """Run the read-only database checks against an open probe."""
    results: List[Check] = []

    # select 1
    try:
        rows = probe.execute("select 1 as ok")
        results.append(("PASS", "select 1 succeeded"))
    except Exception as exc:  # pragma: no cover - depends on live DB
        results.append(("FAIL", f"could not run select 1: {type(exc).__name__}"))
        return results

    # TLS in use
    try:
        rows = probe.execute(
            "select ssl from pg_stat_ssl where pid = pg_backend_pid()"
        )
        ssl_in_use = bool(rows and rows[0].get("ssl"))
        results.append((
            "PASS" if ssl_in_use else "FAIL",
            "TLS in use" if ssl_in_use else "TLS NOT in use (connection is not encrypted)",
        ))
    except Exception as exc:  # pragma: no cover - pg_stat_ssl may be unavailable
        results.append(("SKIP", f"pg_stat_ssl check unavailable: {type(exc).__name__}"))

    # superuser check
    try:
        rows = probe.execute(
            "select rolsuper from pg_roles where rolname = current_user"
        )
        is_superuser = bool(rows and rows[0].get("rolsuper"))
        results.append(
            ("FAIL" if is_superuser else "PASS",
             "application role is a superuser (must not be)"
             if is_superuser
             else "application role is not a superuser")
        )
    except Exception as exc:  # pragma: no cover
        results.append(("SKIP", f"superuser check unavailable: {type(exc).__name__}"))

    # audit_log dangerous privileges
    bad = []
    for priv in ("UPDATE", "DELETE", "TRUNCATE"):
        try:
            rows = probe.execute(
                f"select has_table_privilege(current_user, 'audit_log', '{priv}') as has"
            )
            if rows and rows[0].get("has"):
                bad.append(priv)
        except Exception as exc:  # pragma: no cover
            results.append(("SKIP", f"privilege check for {priv} unavailable: {type(exc).__name__}"))
    if bad:
        results.append((
            "FAIL",
            f"application role has {'/'.join(bad)} on audit_log (must be read/insert-only)",
        ))
    else:
        results.append(("PASS", "application role has no UPDATE/DELETE/TRUNCATE on audit_log"))

    return results


# ---------------------------------------------------------------------------
# Check c. Storage
# ---------------------------------------------------------------------------

async def check_storage(store) -> List[Check]:
    """Ping, canary round-trip under _healthcheck/, and presigned URL (no fetch)."""
    results: List[Check] = []

    try:
        ok = await store.ping()
        results.append(("PASS" if ok else "FAIL", "ping" + ("" if ok else " failed")))
    except Exception as exc:  # pragma: no cover
        results.append(("FAIL", f"ping raised {type(exc).__name__}"))
        return results

    canary = b"deepfake-health-check-" + str(uuid.uuid4()).encode()
    key = f"_healthcheck/canary-{uuid.uuid4().hex}.bin"

    # put -> get -> compare
    try:
        await store.put(key, canary, content_type="application/octet-stream")
        got = await store.get(key)
        if got == canary:
            results.append(("PASS", "canary round-trip bytes match"))
        else:
            results.append(("FAIL", "canary round-trip bytes differ"))
    except Exception as exc:  # pragma: no cover
        results.append(("FAIL", f"canary round-trip raised {type(exc).__name__}"))

    # delete
    try:
        await store.delete(key)
        results.append(("PASS", "canary deleted"))
    except Exception as exc:  # pragma: no cover
        results.append(("FAIL", f"delete raised {type(exc).__name__}"))

    # presigned URL: generate, but never print it or fetch it.
    try:
        url = await store.presigned_url(key)
        if url:
            results.append(("PASS", "presigned URL generated (not printed, not fetched)"))
        else:
            results.append(("SKIP", "backend cannot presign URLs (local storage)"))
    except Exception as exc:  # pragma: no cover
        results.append(("FAIL", f"presigned URL generation raised {type(exc).__name__}"))

    # credential source (static keys vs default chain), never the keys themselves.
    source = getattr(store, "credential_source", lambda: "unknown")()
    results.append(("INFO", f"credential source: {source}"))
    return results


# ---------------------------------------------------------------------------
# Check d. Redis
# ---------------------------------------------------------------------------

def check_redis(client) -> List[Check]:
    try:
        client.ping()
        return [("PASS", "redis ping succeeded")]
    except Exception as exc:  # pragma: no cover
        return [("FAIL", f"redis ping raised {type(exc).__name__}")]


def _connect_redis(settings):
    url = settings.redis_url.get_secret_value()
    if not url:
        return None
    import redis  # type: ignore

    return redis.from_url(url)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _run(skip: List[Callable[[List[Check]], None]], settings) -> int:
    """Run all checks except those in ``skip``. Return a non-zero code on failure."""
    failures = 0

    def add(results: List[Check]) -> None:
        nonlocal failures
        for status, msg in results:
            print(f"{status:4s}  {msg}")
            if status == "FAIL":
                failures += 1

    if "database" not in skip:
        probe = _connect_database(settings)
        try:
            add(check_database(probe))
        except ModuleNotFoundError:
            print("SKIP    database check: no supported driver installed (psycopg2/psycopg)")
        finally:
            try:
                probe.close()
            except Exception:
                pass

    if "storage" not in skip:
        from backend.app.storage import build_store

        store = build_store(settings)
        add(asyncio.run(check_storage(store)))

    if "redis" not in skip:
        client = _connect_redis(settings)
        if client is None:
            print("SKIP    redis not configured (redis_url unset)")
        else:
            add(check_redis(client))

    return 1 if failures else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cloud configuration checker")
    parser.add_argument(
        "--skip",
        default="",
        help="Comma-separated checks to skip: database,storage,redis",
    )
    args = parser.parse_args(argv)
    skip = [s.strip().lower() for s in args.skip.split(",") if s.strip()]

    from backend.app.settings import get_settings

    settings = get_settings()
    add_settings = check_settings(settings)
    failures = 0
    for status, msg in add_settings:
        print(f"{status:4s}  {msg}")
        if status == "FAIL":
            failures += 1

    failures += _run(skip, settings)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
