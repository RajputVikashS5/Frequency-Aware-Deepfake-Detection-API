"""Compatibility imports for the canonical settings module.

New code should import from :mod:`backend.app.settings`. This module remains
for older callers and proxies the canonical settings instance, unwrapping
``SecretStr`` values for legacy consumers.
"""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from .settings import Settings, get_settings


class _LegacySettingsView:
    def __init__(self) -> None:
        object.__setattr__(self, "_settings", get_settings())

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._settings, name)
        if isinstance(value, SecretStr):
            return value.get_secret_value()
        return value

    def __repr__(self) -> str:
        return repr(self._settings)


settings = _LegacySettingsView()

__all__ = ["Settings", "get_settings", "settings"]
