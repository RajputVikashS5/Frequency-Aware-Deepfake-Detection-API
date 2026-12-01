"""Register configured checkpoints using the database owner role."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# Importing config loads the development .env when appropriate. The migration
# URL is then selected before importing the app's database session factory.
import backend.app.config  # noqa: E402

migration_url = os.getenv("MIGRATION_DATABASE_URL", "").strip()
if not migration_url:
    raise SystemExit(
        "MIGRATION_DATABASE_URL must be set to a deepfake_owner connection URL."
    )

os.environ["DATABASE_URL"] = migration_url

from backend.app.main import ai_model_registry, deepfake_model_registry  # noqa: E402
from backend.app.persistence_service import register_model_versions  # noqa: E402


async def _register() -> dict[str, str]:
    return await register_model_versions(
        [ai_model_registry, deepfake_model_registry]
    )


if __name__ == "__main__":
    registered = asyncio.run(_register())
    print(f"Registered or verified {len(registered)} model version(s).")
