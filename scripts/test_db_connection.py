"""Test Supabase PostgreSQL connection with transaction pooler."""
import asyncio
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `backend` is importable.
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from sqlalchemy.ext.asyncio import create_async_engine
from backend.app.settings import settings


async def test():
    """Execute the standard read-only health checks."""
    connect_args = {}
    if settings.database_pooled_endpoint:
        from backend.app.db.session import _pooled_endpoint_engine_kwargs
        connect_args.update(_pooled_endpoint_engine_kwargs())
        print(f"Pooler kwargs: {list(connect_args.keys())}")

    engine = create_async_engine(
        settings.database_url.get_secret_value(),
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=settings.database_pool_pre_ping,
        pool_recycle=settings.database_pool_recycle,
        pool_timeout=10,
        connect_args=connect_args,
        echo=settings.database_echo,
    )

    try:
        async with engine.begin() as conn:
            r = await conn.exec_driver_sql("SELECT 1")
            print(f"SELECT 1: {list(r)}")
            r = await conn.exec_driver_sql("SELECT current_database()")
            print(f"Current DB: {list(r)}")
            r = await conn.exec_driver_sql("SELECT current_role")
            print(f"Current role: {list(r)}")
    except Exception as e:
        print(f"Connection error: {type(e).__name__}: {str(e)[:300]}")
    finally:
        await engine.dispose()


asyncio.run(test())
