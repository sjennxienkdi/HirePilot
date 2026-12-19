"""SQLite + SQLAlchemy session and engine management."""

from __future__ import annotations

from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import settings


connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    echo=False,
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    """Initialize all database tables and apply safe incremental SQLite column migrations."""
    # Import ORM models so SQLAlchemy metadata registers all tables
    from sqlalchemy import text
    from backend.models import orm  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # Safe incremental migration for existing SQLite files
    if settings.database_url.startswith("sqlite"):
        with engine.begin() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(feishu_event_logs)")).fetchall()}
            if "idempotency_key" not in cols:
                conn.execute(text("ALTER TABLE feishu_event_logs ADD COLUMN idempotency_key VARCHAR(128) DEFAULT ''"))
            if "external_id" not in cols:
                conn.execute(text("ALTER TABLE feishu_event_logs ADD COLUMN external_id VARCHAR(128) DEFAULT ''"))


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
