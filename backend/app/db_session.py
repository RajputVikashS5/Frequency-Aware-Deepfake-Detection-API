"""Database session management and connection pooling."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, pool
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .config import settings

logger = logging.getLogger(__name__)


class DatabaseConfig:
    """Database configuration and connection settings."""

    def __init__(self) -> None:
        self.database_url = settings.database_url
        self.pool_size = getattr(settings, "database_pool_size", 20)
        self.max_overflow = getattr(settings, "database_max_overflow", 10)
        self.pool_pre_ping = getattr(settings, "database_pool_pre_ping", True)
        self.echo = getattr(settings, "database_echo", False)
        self.pool_recycle = getattr(settings, "database_pool_recycle", 3600)
        self._engine: Engine | None = None
        self._session_factory: sessionmaker | None = None

    def get_engine(self) -> Engine:
        """Get or create database engine with connection pooling."""
        if self._engine is None:
            self._engine = create_engine(
                self.database_url,
                poolclass=pool.QueuePool,
                pool_size=self.pool_size,
                max_overflow=self.max_overflow,
                pool_pre_ping=self.pool_pre_ping,
                pool_recycle=self.pool_recycle,
                echo=self.echo,
                future=True,
            )
            self._setup_engine_listeners(self._engine)
            logger.info(
                f"Database engine created: pool_size={self.pool_size}, "
                f"max_overflow={self.max_overflow}"
            )
        return self._engine

    def _setup_engine_listeners(self, engine: Engine) -> None:
        """Setup SQLAlchemy event listeners for connection monitoring."""

        @event.listens_for(engine, "connect")
        def receive_connect(dbapi_conn, connection_record):
            logger.debug("New database connection established")

        @event.listens_for(engine, "checkout")
        def receive_checkout(dbapi_conn, connection_record, connection_proxy):
            logger.debug("Connection checked out from pool")

        @event.listens_for(engine, "checkin")
        def receive_checkin(dbapi_conn, connection_record):
            logger.debug("Connection returned to pool")

    def get_session_factory(self) -> sessionmaker:
        """Get or create session factory."""
        if self._session_factory is None:
            engine = self.get_engine()
            self._session_factory = sessionmaker(
                bind=engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            logger.info("Database session factory created")
        return self._session_factory

    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """
        Context manager for database sessions.

        Usage:
            with db_config.get_session() as session:
                result = session.query(Model).all()
        """
        session_factory = self.get_session_factory()
        session = session_factory()
        try:
            yield session
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.error(f"Database session error: {exc}")
            raise
        finally:
            session.close()

    def close(self) -> None:
        """Close database engine and dispose of connections."""
        if self._engine is not None:
            self._engine.dispose()
            logger.info("Database engine disposed")
            self._engine = None
            self._session_factory = None


# Global database configuration instance
db_config = DatabaseConfig()


def get_db() -> Generator[Session, None, None]:
    """
    Dependency for FastAPI endpoints to get database session.

    Usage in FastAPI:
        @app.get("/endpoint")
        async def endpoint(db: Session = Depends(get_db)):
            # Use db session
            pass
    """
    with db_config.get_session() as session:
        yield session


def init_db() -> None:
    """Initialize database tables (create all if they don't exist)."""
    from .database import Base

    engine = db_config.get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized")


def check_db_health() -> dict[str, bool | str]:
    """
    Check database connection health.

    Returns:
        Dictionary with health status and details.
    """
    try:
        engine = db_config.get_engine()
        with engine.connect() as conn:
            conn.execute("SELECT 1")
        return {
            "healthy": True,
            "status": "connected",
            "database_url": db_config.database_url.split("@")[-1],  # Hide credentials
        }
    except Exception as exc:
        logger.error(f"Database health check failed: {exc}")
        return {
            "healthy": False,
            "status": "disconnected",
            "error": str(exc),
        }
