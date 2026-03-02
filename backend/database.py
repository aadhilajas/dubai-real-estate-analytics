"""
backend/database.py
--------------------
Async SQLAlchemy database layer.

Provides:
  - Async engine (create_async_engine)
  - Session factory (AsyncSessionLocal)
  - Base declarative model class
  - Dependency ``get_db()`` for FastAPI route injection
  - ``create_tables()`` for startup table creation
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from backend.config import get_settings

log = logging.getLogger("backend.database")


# ─────────────────────────────────────────────────────────────────────────────
# Declarative base
# ─────────────────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """
    Single declarative base shared by all ORM models.
    All models must inherit from this class.
    """
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Engine & session factory (lazily initialised)
# ─────────────────────────────────────────────────────────────────────────────

_engine = None
_AsyncSessionLocal: async_sessionmaker[AsyncSession] | None = None


def _get_engine():
    """Return the async engine, creating it on first call."""
    global _engine
    if _engine is None:
        settings = get_settings()
        
        engine_kwargs = {"echo": settings.DB_ECHO}
        if "sqlite" not in settings.DATABASE_URL:
            # PostgreSQL connection pool settings (invalid for SQLite NullPool)
            engine_kwargs.update({
                "pool_size": settings.DB_POOL_SIZE,
                "max_overflow": settings.DB_MAX_OVERFLOW,
                "pool_timeout": settings.DB_POOL_TIMEOUT,
                "pool_pre_ping": True,
            })
            
        _engine = create_async_engine(
            settings.DATABASE_URL,
            **engine_kwargs
        )
        log.info("Async database engine created: %s", settings.DATABASE_URL.split("@")[-1])
    return _engine


def _get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the session factory, creating it on first call."""
    global _AsyncSessionLocal
    if _AsyncSessionLocal is None:
        _AsyncSessionLocal = async_sessionmaker(
            bind=_get_engine(),
            class_=AsyncSession,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _AsyncSessionLocal


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI dependency
# ─────────────────────────────────────────────────────────────────────────────


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency — yields an ``AsyncSession`` and guarantees cleanup.

    Usage in a route:
        @router.get("/example")
        async def my_route(db: AsyncSession = Depends(get_db)):
            ...

    The session is committed on success or rolled back on exception.
    It is always closed when the request completes.
    """
    session_factory = _get_session_factory()
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ─────────────────────────────────────────────────────────────────────────────
# Table creation (called at app startup)
# ─────────────────────────────────────────────────────────────────────────────


async def create_tables() -> None:
    """
    Create all ORM-defined tables in the database if they do not yet exist.

    Called from the FastAPI lifespan context manager on startup.
    In production, prefer Alembic migrations instead.
    """
    # Import all models here so they are registered with Base.metadata
    import backend.models.property    # noqa: F401
    import backend.models.prediction  # noqa: F401

    async with _get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("Database tables created / verified.")


async def dispose_engine() -> None:
    """Dispose the engine connection pool gracefully (called at shutdown)."""
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        log.info("Database engine disposed.")
