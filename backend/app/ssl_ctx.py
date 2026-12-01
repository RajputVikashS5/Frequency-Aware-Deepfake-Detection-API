"""SSL context construction for the PostgreSQL asyncpg driver.

This module uses only the standard-library ``ssl`` module so that the TLS
behaviour can be unit-tested without a running database, SQLAlchemy or the
asyncpg driver.

``build_ssl_context`` returns an ``ssl.SSLContext`` (or ``None``) for the
three supported modes:

- ``verify-full`` — certificate verification ON and hostname checking ON.
  Built from ``ssl.create_default_context(cafile=<ca file or None>)``.
- ``require``     — encrypts the connection but does NOT verify the
  certificate (``verify_mode == CERT_NONE`` and ``check_hostname is False``).
- ``disable``     — no TLS context (returns ``None``).

A ``None``/empty/unknown mode also returns ``None`` (no TLS).
"""

from __future__ import annotations

import ssl
from typing import Optional


def build_ssl_context(mode: Optional[str], ca_file: Optional[str] = None) -> Optional[ssl.SSLContext]:
    """Build an ``ssl.SSLContext`` according to the TLS mode.

    * ``verify-full`` — create_default_context with cafile, hostname checking on.
    * ``require``     — context with check_hostname False and CERT_NONE
      (encrypts but does not verify the certificate).
    * ``disable`` / None / unknown — no TLS context.
    """
    if mode is None:
        return None
    mode = mode.strip().lower()

    if mode == "disable":
        return None

    if mode == "verify-full":
        ctx = ssl.create_default_context(cafile=ca_file)
        # create_default_context leaves check_hostname=True and
        # verify_mode=CERT_REQUIRED by default.
        return ctx

    if mode == "require":
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # check_hostname MUST be set to False before setting verify_mode
        # to CERT_NONE, otherwise Python raises:
        # "ValueError: Cannot set verify_mode to CERT_NONE when check_hostname is enabled."
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    # Unknown mode -> no TLS.
    return None
