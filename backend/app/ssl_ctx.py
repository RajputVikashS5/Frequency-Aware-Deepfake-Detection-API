"""SSL context construction for the PostgreSQL asyncpg driver.

This module uses only the standard-library ``ssl`` module so that the TLS
behaviour can be unit-tested without a running database, SQLAlchemy or the
asyncpg driver.

``build_ssl_context`` returns an ``ssl.SSLContext`` (or ``None``) for the
supported modes:

- ``verify-full`` — certificate verification ON and hostname checking ON.
  Built from ``ssl.create_default_context(cafile=<ca file or None>)``.
- ``disable``     — no TLS context (returns ``None``).
"""

from __future__ import annotations

import ssl
from typing import Optional


def build_ssl_context(mode: Optional[str], ca_file: Optional[str] = None) -> Optional[ssl.SSLContext]:
    """Build an ``ssl.SSLContext`` according to the TLS mode.

    * ``verify-full`` — create_default_context with cafile, hostname checking on.
    * ``disable`` / None — no TLS context.

    Unknown modes and ``require`` fail closed rather than silently weakening
    certificate or hostname verification.
    """
    if mode is None:
        return None
    mode = mode.strip().lower()
    if not mode:
        return None

    if mode == "disable":
        return None

    if mode == "verify-full":
        ctx = ssl.create_default_context(cafile=ca_file)
        # create_default_context leaves check_hostname=True and
        # verify_mode=CERT_REQUIRED by default.
        return ctx

    if mode == "require":
        # "require" mode disables certificate verification and hostname checking.
        # This is insecure for production and must fail closed per the docstring.
        raise ValueError(
            f"TLS mode {mode!r} does not verify certificates or hostnames; "
            "use 'verify-full' instead. For development-only connections to "
            "cloud databases without local CA certificates, use 'disable'."
        )

    raise ValueError(f"Unsupported database TLS mode {mode!r}")
