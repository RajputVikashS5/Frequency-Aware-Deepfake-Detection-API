"""Logging redaction for the storage layer (hybrid storage guide, phase 4).

``SecretRedactionFilter`` is a ``logging.Filter`` that replaces, in a log
record's message and its format arguments:

- the value of any ``X-Amz-Signature``, ``X-Amz-Credential`` or
  ``X-Amz-Security-Token`` query parameter, and
- the ``user:password`` portion of any ``scheme://user:password@host`` URL

with the literal ``[REDACTED]``.

Ordinary text is left unchanged. Install it on the root logger at
application startup with :func:`install_secret_redaction` so no credential or
presigned-URL fragment leaks into logs.
"""

from __future__ import annotations

import logging
import re
import threading

_REDACTED = "[REDACTED]"

# X-Amz-Signature / X-Amz-Credential / X-Amz-Security-Token query values.
# Replace only the value (the token up to the next &, whitespace, or quote).
_AWS_PARAM_RE = re.compile(
    r"(X-Amz-(?:Signature|Credential|Security-Token)=)[^&\s\"'<>]+"
)

# scheme://user:password@host  ->  scheme://[REDACTED]@host
_URL_CREDS_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/@\s]+:[^/@\s]+@(?=[^/]+)"
)


def _redact(text: str) -> str:
    """Redact secrets in ``text``. Non-string input is returned unchanged."""
    if not isinstance(text, str) or not text:
        return text
    text = _AWS_PARAM_RE.sub(lambda m: m.group(1) + _REDACTED, text)
    text = _URL_CREDS_RE.sub(lambda m: m.group(1) + _REDACTED + "@", text)
    return text


class SecretRedactionFilter(logging.Filter):
    """A ``logging.Filter`` that redacts secrets in messages and arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _redact(record.msg)

        # Format arguments: %(name)s-style dicts and %-style tuples/sequences.
        args = record.args
        if isinstance(args, dict):
            record.args = {
                k: _redact(v) if isinstance(v, str) else v for k, v in args.items()
            }
        elif isinstance(args, (list, tuple)):
            record.args = tuple(_redact(v) if isinstance(v, str) else v for v in args)

        # Exception text is rendered separately and can also carry secrets.
        if isinstance(getattr(record, "exc_text", None), str):
            record.exc_text = _redact(record.exc_text)

        return True


_installed = threading.Lock()
_is_installed = False


def install_secret_redaction() -> None:
    """Attach :class:`SecretRedactionFilter` to the root logger (idempotent)."""
    global _is_installed
    with _installed:
        if _is_installed:
            return
        root = logging.getLogger()
        root.addFilter(SecretRedactionFilter())
        _is_installed = True


def redact(text: str) -> str:
    """Public helper to redact a string (used by tests and ad-hoc logging)."""
    return _redact(text)
