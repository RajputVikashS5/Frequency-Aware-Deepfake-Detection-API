"""SQLAlchemy declarative base for the storage layer."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for the four new tables.

    The legacy tables in backend/app/database.py use a separate Base
    and are managed outside of Alembic.
    """

    pass