"""SQLAlchemy ORM models for HirePilot AI."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("jd"))
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    department: Mapped[str] = mapped_column(String(120), default="技术与产品中心")
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    parsed_json: Mapped[str] = mapped_column(Text, default="{}")
    custom_weights_json: Mapped[str] = mapped_column(Text, default="{}")
    hard_criteria_json: Mapped[str] = mapped_column(Text, default="{}")
    source_filename: Mapped[str] = mapped_column(String(255), default="手动输入")
    # Lifecycle status: active (招聘中) | paused (暂停招聘) | closed (已招满/结束)
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    headcount: Mapped[int] = mapped_column(Integer, default=1)
    close_reason: Mapped[str] = mapped_column(String(255), default="")
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    candidates: Mapped[list["Candidate"]] = relationship(
        "Candidate", back_populates="job_description", cascade="all, delete-orphan"
    )


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("cand"))
    jd_id: Mapped[str] = mapped_column(String(32), ForeignKey("job_descriptions.id"), index=True)

    name: Mapped[str] = mapped_column(String(120), default="未命名候选人")
    email: Mapped[str] = mapped_column(String(180), default="")
    phone: Mapped[str] = mapped_column(String(64), default="")
    location: Mapped[str] = mapped_column(String(120), default="")
    years_experience: Mapped[float] = mapped_column(Float, default=0.0)
    education_level: Mapped[str] = mapped_column(String(80), default="")
    source_filename: Mapped[str] = mapped_column(String(255), default="")

    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    parsed_json: Mapped[str] = mapped_column(Text, default="{}")
    evaluation_json: Mapped[str] = mapped_column(Text, default="{}")
    questions_json: Mapped[str] = mapped_column(Text, default="[]")
    harness_trace_json: Mapped[str] = mapped_column(Text, default="[]")

    overall_score: Mapped[float] = mapped_column(Float, default=0.0, index=True)
    hr_calibrated_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    hr_decision: Mapped[str] = mapped_column(String(64), default="")
    hr_note: Mapped[str] = mapped_column(Text, default="")
    semantic_similarity: Mapped[float] = mapped_column(Float, default=0.0)
    grounding_rate: Mapped[float] = mapped_column(Float, default=1.0)
    recommendation: Mapped[str] = mapped_column(String(64), default="待评估")
    # Pipeline status: screened | advance_interview | interviewing | talent_pool | rejected | offer | expired
    pipeline_status: Mapped[str] = mapped_column(String(40), default="screened", index=True)
    feishu_record_id: Mapped[str] = mapped_column(String(128), default="")
    feishu_doc_url: Mapped[str] = mapped_column(String(512), default="")
    feishu_doc_token: Mapped[str] = mapped_column(String(128), default="")
    feishu_file_token: Mapped[str] = mapped_column(String(256), default="")
    feishu_resume_url: Mapped[str] = mapped_column(String(512), default="")
    last_contacted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    archived_reason: Mapped[str] = mapped_column(String(255), default="")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    job_description: Mapped["JobDescription"] = relationship("JobDescription", back_populates="candidates")


class InterviewSession(Base):
    __tablename__ = "interview_sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("int"))
    invite_token: Mapped[str] = mapped_column(String(96), default="", index=True)
    jd_id: Mapped[str] = mapped_column(String(32), ForeignKey("job_descriptions.id"), index=True)
    candidate_id: Mapped[str] = mapped_column(String(32), ForeignKey("candidates.id"), index=True)
    candidate_name: Mapped[str] = mapped_column(String(120), default="")

    persona_id: Mapped[str] = mapped_column(String(40), default="warm_hr")
    persona_name: Mapped[str] = mapped_column(String(120), default="亲和力 HRBP")
    status: Mapped[str] = mapped_column(String(32), default="active")  # active | completed
    current_turn: Mapped[int] = mapped_column(Integer, default=0)
    max_turns: Mapped[int] = mapped_column(Integer, default=11)

    transcript_json: Mapped[str] = mapped_column(Text, default="[]")
    state_json: Mapped[str] = mapped_column(Text, default="{}")
    report_json: Mapped[str] = mapped_column(Text, default="{}")
    harness_trace_json: Mapped[str] = mapped_column(Text, default="[]")

    overall_score: Mapped[float] = mapped_column(Float, default=0.0)
    recommendation: Mapped[str] = mapped_column(String(64), default="")
    transcript_doc_url: Mapped[str] = mapped_column(String(512), default="")
    transcript_doc_token: Mapped[str] = mapped_column(String(128), default="")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class FeishuEventLog(Base):
    __tablename__ = "feishu_event_logs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("fsk"))
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)  # screening_card | interview_card | bitable_sync | card_callback | chatops | lark_cli_*
    direction: Mapped[str] = mapped_column(String(20), default="outbound")  # outbound | inbound
    mode: Mapped[str] = mapped_column(String(20), default="simulated")  # live | dry_run | simulated
    candidate_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    session_id: Mapped[str] = mapped_column(String(32), default="")
    idempotency_key: Mapped[str] = mapped_column(String(128), default="", index=True)
    external_id: Mapped[str] = mapped_column(String(128), default="")
    title: Mapped[str] = mapped_column(String(255), default="")
    status: Mapped[str] = mapped_column(String(32), default="success")  # success | dry_run | failed
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    response_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class HiringFeedback(Base):
    """HR Human-in-the-Loop Calibration & Question Curation Flywheel records."""

    __tablename__ = "hiring_feedbacks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("fb"))
    jd_id: Mapped[str] = mapped_column(String(32), ForeignKey("job_descriptions.id"), index=True)
    candidate_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    candidate_name: Mapped[str] = mapped_column(String(120), default="")
    # score_calibration | question_rating | hiring_outcome
    feedback_type: Mapped[str] = mapped_column(String(40), default="score_calibration", index=True)
    ai_score: Mapped[float] = mapped_column(Float, default=0.0)
    hr_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ai_recommendation: Mapped[str] = mapped_column(String(64), default="")
    hr_decision: Mapped[str] = mapped_column(String(64), default="")
    question_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_text: Mapped[str] = mapped_column(Text, default="")
    rating: Mapped[str] = mapped_column(String(16), default="")  # up | down | ""
    note: Mapped[str] = mapped_column(Text, default="")
    dimension_snapshot_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AgentMemory(Base):
    """Persistent long-term organization, JD, and HR preference memory for Feishu Copilot & Flywheel."""

    __tablename__ = "agent_memories"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("mem"))
    # org | jd | user
    scope: Mapped[str] = mapped_column(String(24), default="org", index=True)
    jd_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    chat_id: Mapped[str] = mapped_column(String(128), default="", index=True)
    # hiring_preference | interview_rule | scheduling_preference | workflow_preference
    category: Mapped[str] = mapped_column(String(40), default="hiring_preference", index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(String(120), default="HR")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PendingResumeUpload(Base):
    """Staged resume awaiting HR JD confirmation when multiple JDs exist and no default JD is locked."""

    __tablename__ = "pending_resume_uploads"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: new_id("pend"))
    chat_id: Mapped[str] = mapped_column(String(128), default="", index=True)
    reply_message_id: Mapped[str] = mapped_column(String(128), default="")
    operator: Mapped[str] = mapped_column(String(120), default="")
    filename: Mapped[str] = mapped_column(String(255), default="")
    file_path: Mapped[str] = mapped_column(String(512), default="")
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    candidate_preview_name: Mapped[str] = mapped_column(String(120), default="")
    ranked_jds_json: Mapped[str] = mapped_column(Text, default="[]")
    # pending | completed | cancelled
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    selected_jd_id: Mapped[str] = mapped_column(String(32), default="")
    created_candidate_id: Mapped[str] = mapped_column(String(32), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FeishuChatMemory(Base):
    """Persistent 24-hour rolling conversation history + working entity pointers per Feishu chat_id."""

    __tablename__ = "feishu_chat_memories"

    chat_key: Mapped[str] = mapped_column(String(160), primary_key=True)
    messages_json: Mapped[str] = mapped_column(Text, default="[]")
    last_candidate_id: Mapped[str] = mapped_column(String(32), default="")
    last_candidate_name: Mapped[str] = mapped_column(String(120), default="")
    last_jd_id: Mapped[str] = mapped_column(String(32), default="")
    last_jd_title: Mapped[str] = mapped_column(String(160), default="")
    last_event_id: Mapped[str] = mapped_column(String(128), default="")
    last_pending_id: Mapped[str] = mapped_column(String(32), default="")
    last_card_type: Mapped[str] = mapped_column(String(40), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
