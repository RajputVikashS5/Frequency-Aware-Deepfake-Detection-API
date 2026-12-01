"""Alembic migration package for the storage layer.

Contains ``env.py`` (the migration environment) and ``resolve_url.py``
(pure, unit-testable URL resolution). Adding ``__init__.py`` makes the
module importable as ``backend.migrations.resolve_url``; Alembic's
revision discovery in ``versions/`` is unaffected.
"""
