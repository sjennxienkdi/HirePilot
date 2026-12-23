"""SQLite + SQLAlchemy session and engine management."""

from __future__ import annotations

from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import settings


connect_args = (
    {"check_same_thread": False, "timeout": 15}
    if settings.database_url.startswith("sqlite")
    else {}
)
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

    if settings.database_url.startswith("sqlite"):
        with engine.begin() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL"))
            conn.execute(text("PRAGMA synchronous=NORMAL"))
            conn.execute(text("PRAGMA busy_timeout=15000"))

    Base.metadata.create_all(bind=engine)

    # Safe incremental migration for existing SQLite files
    if settings.database_url.startswith("sqlite"):
        with engine.begin() as conn:
            fsk_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(feishu_event_logs)")).fetchall()}
            if "idempotency_key" not in fsk_cols:
                conn.execute(text("ALTER TABLE feishu_event_logs ADD COLUMN idempotency_key VARCHAR(128) DEFAULT ''"))
            if "external_id" not in fsk_cols:
                conn.execute(text("ALTER TABLE feishu_event_logs ADD COLUMN external_id VARCHAR(128) DEFAULT ''"))

            jd_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(job_descriptions)")).fetchall()}
            if "custom_weights_json" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN custom_weights_json TEXT DEFAULT '{}'"))
            if "hard_criteria_json" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN hard_criteria_json TEXT DEFAULT '{}'"))
            if "status" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN status VARCHAR(24) DEFAULT 'active'"))
            if "headcount" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN headcount INTEGER DEFAULT 1"))
            if "close_reason" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN close_reason VARCHAR(255) DEFAULT ''"))
            if "closed_at" not in jd_cols:
                conn.execute(text("ALTER TABLE job_descriptions ADD COLUMN closed_at DATETIME"))

            cand_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(candidates)")).fetchall()}
            if "hr_calibrated_score" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN hr_calibrated_score FLOAT"))
            if "hr_decision" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN hr_decision VARCHAR(64) DEFAULT ''"))
            if "hr_note" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN hr_note TEXT DEFAULT ''"))
            if "feishu_doc_url" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN feishu_doc_url VARCHAR(512) DEFAULT ''"))
            if "feishu_doc_token" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN feishu_doc_token VARCHAR(128) DEFAULT ''"))
            if "feishu_file_token" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN feishu_file_token VARCHAR(256) DEFAULT ''"))
            if "feishu_resume_url" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN feishu_resume_url VARCHAR(512) DEFAULT ''"))
            if "last_contacted_at" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN last_contacted_at DATETIME"))
            if "archived_reason" not in cand_cols:
                conn.execute(text("ALTER TABLE candidates ADD COLUMN archived_reason VARCHAR(255) DEFAULT ''"))

            int_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(interview_sessions)")).fetchall()}
            if "invite_token" not in int_cols:
                conn.execute(text("ALTER TABLE interview_sessions ADD COLUMN invite_token VARCHAR(96) DEFAULT ''"))
            if "transcript_doc_url" not in int_cols:
                conn.execute(text("ALTER TABLE interview_sessions ADD COLUMN transcript_doc_url VARCHAR(512) DEFAULT ''"))
            if "transcript_doc_token" not in int_cols:
                conn.execute(text("ALTER TABLE interview_sessions ADD COLUMN transcript_doc_token VARCHAR(128) DEFAULT ''"))


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
