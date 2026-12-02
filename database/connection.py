"""Database connection management (SQLAlchemy). Credentials come from environment variables."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import Session, sessionmaker

from src import config

logger = logging.getLogger(__name__)


class DatabaseConfigError(RuntimeError):
    """Raised when database settings are missing."""


def build_url(include_database: bool = True) -> URL | str:
    """Build the SQLAlchemy URL from DATABASE_URL or DB_* variables (password never hardcoded)."""
    if config.DATABASE_URL:
        return config.DATABASE_URL
    if not config.DB_USER:
        raise DatabaseConfigError("DB_USER is not set. Copy .env.example to .env and fill in your MySQL credentials.")
    return URL.create(
        "mysql+mysqlconnector", username=config.DB_USER, password=config.DB_PASSWORD or None,
        host=config.DB_HOST, port=config.DB_PORT, database=config.DB_NAME if include_database else None,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create (once) the engine used by the application."""
    return create_engine(build_url(), pool_pre_ping=True, pool_recycle=1800, future=True)


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False, future=True)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on error."""
    session = get_session_factory(engine)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_connection(engine: Engine | None = None) -> tuple[bool, str]:
    """Return (is_healthy, message) without raising."""
    try:
        with (engine or get_engine()).connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 - health check reports any failure
        logger.warning("Database health check failed: %s", exc)
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"
