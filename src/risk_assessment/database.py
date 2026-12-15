"""SQLAlchemy database engine, session factory, and schema initialization."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from config.settings import PROJECT_ROOT

DEFAULT_DB_PATH = (
    PROJECT_ROOT / "data" / "processed" / "risk_assessment" / "weather_risk.db"
)


class Base(DeclarativeBase):
    """Declarative base for all Module 7 SQLAlchemy models."""


def resolve_database_url(database_url: str | None = None) -> str:
    """Resolve DATABASE_URL from argument, env, or default local SQLite file."""
    raw = (database_url or os.getenv("DATABASE_URL", "")).strip()
    if raw:
        return raw
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create SQLAlchemy Engine configured for SQLite or PostgreSQL."""
    url = resolve_database_url(database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    if url.startswith("sqlite:///") and not url.endswith(":memory:"):
        db_file = Path(url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, connect_args=connect_args, future=True)


def get_session_factory(engine: Engine) -> sessionmaker:
    """Create a session factory bound to the given Engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def init_db(engine: Engine) -> None:
    """Initialize all Module 7 database tables idempotently."""
    import src.risk_assessment.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
