"""HirePilot AI - FastAPI Application Entrypoint.

Serves:
- Scenario 1: Intelligent Resume Screening, SQLite Structured Talent Index & Critic-Reflected Question Engine
- Scenario 2: Multi-Persona Adaptive AI Mock Interviewer Agent + Neural Voice TTS + Live Report
- Bonus: Feishu (Lark) Interactive Approval Cards, Bitable Sync, Callback Webhook & ChatOps Bot
- Built-in SPA hosting for compiled React frontend (`frontend/dist`) for one-command deployment
"""

from __future__ import annotations

import json
import mimetypes
import queue
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.agents.feishu_agent import clear_chat_memory, run_feishu_copilot_agent
from backend.agents.interview_graph import (
    generate_final_interview_report,
    generate_opening_turn,
    generate_second_round_questions_from_interview,
    run_interview_turn,
    should_generate_second_round_questions,
)
from backend.agents.screening_graph import (
    generate_questions_for_candidate,
    parse_job_description,
    run_screening_pipeline,
)
from backend.core.config import (
    BASE_DIR,
    PROVIDER_PRESETS,
    RuntimeConfigUpdate,
    mask_secret,
    persist_env_values,
    settings,
    update_runtime_settings,
)
from backend.core.database import get_db, init_db
from backend.core.document_parser import DocumentParseError, extract_document
from backend.core.security import (
    enforce_live_cli_write_policy,
    require_api_auth,
    verify_feishu_callback_origin,
)
from backend.core.talent_index import talent_index
from backend.services.question_bank import get_question_bank_stats
from backend.services.workbook import (
    add_custom_question_to_candidate,
    compute_effective_max_turns,
    delete_candidate_workbook_question,
    normalize_workbook_questions,
    update_candidate_workbook_question,
)
from backend.harness.grounding import recalculate_evaluation_with_weights
from backend.harness.llm_gateway import llm_gateway
from backend.models.orm import Candidate, FeishuEventLog, HiringFeedback, InterviewSession, JobDescription
from backend.models.schemas import (
    CandidateBatchStatusUpdate,
    CandidateCalibrationRequest,
    CandidateReactivateRequest,
    CandidateStatusUpdate,
    CustomQuestionCreateRequest,
    CustomQuestionUpdateRequest,
    FeishuActiveJDRequest,
    FeishuAgentChatRequest,
    FeishuBitableBootstrapRequest,
    FeishuBookMeetingRequest,
    FeishuChatOpsRequest,
    FeishuDocCreateRequest,
    FeishuPushRequest,
    FeishuSandboxActionRequest,
    FeishuSandboxResumeDropRequest,
    HardFilterRequest,
    HarnessStepTrace,
    InterviewInviteCreateRequest,
    InterviewMessageRequest,
    InterviewStartRequest,
    JDCreateRequest,
    JDHardCriteriaConfig,
    JDStatusUpdateRequest,
    JDUpdateRequest,
    JDWeightsUpdateRequest,
    LarkCLIAgendaRequest,
    LarkCLIDocRequest,
    LarkCLIIMRequest,
    LarkCLIScheduleRequest,
    ParsedJD,
    ParsedResume,
    QuestionFeedbackRequest,
    TTSRequest,
    TalentSearchRequest,
    TalentSweepRequest,
    VectorSearchRequest,
)
from backend.prompts.templates import INTERVIEWER_PERSONAS, list_personas_public, list_prompts_public
from backend.services.feishu import (
    PIPELINE_STATUS_LABELS,
    _compute_quick_interview_slots,
    _format_vc_meeting_no,
    bootstrap_bitable_table,
    build_interview_booked_card,
    build_interview_report_card,
    build_interview_transcript_markdown,
    build_screening_card,
    create_feishu_doc_via_openapi,
    create_feishu_interview_event,
    create_feishu_transcript_doc_via_openapi,
    ensure_candidate_feishu_resume_url,
    handle_card_callback,
    handle_chatops_command,
    list_bot_chats,
    list_feishu_calendar_events,
    push_interactive_card,
    query_feishu_freebusy,
    resolve_feishu_active_jd,
    schedule_live_bitable_delete,
    schedule_live_bitable_upsert,
    send_im_message,
    sync_all_candidates_to_bitable,
    sync_candidate_to_bitable,
    test_feishu_app_connection,
)
from backend.services.feishu_ws import (
    dispatch_feishu_im_message_payload,
    feishu_ws_manager,
    process_incoming_feishu_resume_file,
)
from backend.services.hard_filter import (
    detect_university_info,
    evaluate_candidate_hard_criteria,
    format_hard_criteria_summary,
    has_active_hard_criteria,
    normalize_hard_criteria,
    parse_education_rank,
)
from backend.services.flywheel import (
    build_calibration_memory_xml,
    compute_flywheel_insights,
    delete_agent_memory,
    get_jd_active_weights,
    list_agent_memories,
    normalize_weights,
    record_candidate_calibration,
    record_question_feedback,
)
from backend.services.interview_invite import (
    create_candidate_ai_invite,
    finish_public_candidate_interview,
    process_public_candidate_turn,
    serialize_public_interview_session,
)
from backend.services.lark_cli import (
    create_interview_guide_doc,
    get_lark_cli_status,
    query_interviewer_agenda,
    schedule_interview_via_cli,
    send_im_summary_via_cli,
)
from backend.services.lifecycle import (
    JD_STATUS_LABELS,
    check_jd_fill_status,
    compute_candidate_activity,
    reactivate_candidate_talent,
    sweep_expired_talent_pool,
    update_jd_lifecycle_status,
)
from backend.services.sample_data import (
    SAMPLE_DIR,
    SAMPLE_JDS,
    SAMPLE_RESUME_DIR,
    SAMPLE_RESUMES,
    ensure_sample_files_generated,
)
from backend.services.asr import transcribe_audio_bytes
from backend.services.tts import synthesize_speech_mp3


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    init_db()
    # Pre-generate real PDF/DOCX sample resumes under sample_data/ on startup
    try:
        ensure_sample_files_generated()
    except Exception:
        pass
    # Run lightweight startup talent-pool TTL hygiene sweep (archives candidates untouched > TALENT_POOL_TTL_DAYS)
    try:
        from backend.core import database as db_module

        with db_module.SessionLocal() as startup_db:
            sweep_expired_talent_pool(startup_db, dry_run=False)
    except Exception:
        pass
    # Auto-connect official Feishu WebSocket Long Connection when App credentials are present
    try:
        feishu_ws_manager.start_if_configured()
    except Exception:
        pass
    yield
    try:
        feishu_ws_manager.stop()
    except Exception:
        pass


app = FastAPI(
    title="HirePilot AI · 智能招聘与模拟面试 Agent 平台",
    description="企业级 AI 招聘助手 MVP：LangGraph 多智能体编排 + Harness 防幻觉治理 + SQLite 结构化人才库与 NL2Filter 精准检索 + 飞书深度融合",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Serialization & File Storage Helpers
# ============================================================

def _iso_utc(dt: datetime | None) -> str:
    """Serialize SQLite naive/aware datetimes strictly as UTC ISO-8601 so browsers render accurate local time."""
    if dt is None:
        return ""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _safe_filename(filename: str) -> str:
    base = Path(filename or "resume.pdf").name
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip()
    return cleaned[:160] or "resume.pdf"


def _save_uploaded_resume_file(candidate_id: str, filename: str, raw_bytes: bytes) -> Path | None:
    if not raw_bytes:
        return None
    upload_root = Path(settings.upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    target = upload_root / f"{candidate_id}__{_safe_filename(filename)}"
    try:
        target.write_bytes(raw_bytes)
        return target
    except Exception:
        return None


def _resolve_resume_file(cand: Candidate) -> Path | None:
    upload_root = Path(settings.upload_dir)
    if upload_root.exists():
        matches = sorted(upload_root.glob(f"{cand.id}__*"))
        for match in matches:
            if match.is_file():
                return match
    if cand.source_filename:
        safe_name = Path(cand.source_filename).name
        sample_candidate = (SAMPLE_RESUME_DIR / safe_name).resolve()
        try:
            sample_candidate.relative_to(SAMPLE_RESUME_DIR.resolve())
            if sample_candidate.is_file():
                return sample_candidate
        except ValueError:
            pass
    return None


def _cleanup_candidate_related(db: Session, candidate_id: str) -> None:
    db.query(InterviewSession).filter(InterviewSession.candidate_id == candidate_id).delete()
    db.query(HiringFeedback).filter(HiringFeedback.candidate_id == candidate_id).delete()
    upload_root = Path(settings.upload_dir)
    if upload_root.exists():
        for f in upload_root.glob(f"{candidate_id}__*"):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass


def _recalculate_jd_candidates_with_weights(
    db: Session,
    jd: JobDescription,
    weights: dict[str, float],
) -> int:
    """Deterministically recalculate all existing candidates in a JD with zero LLM latency."""
    cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    updated_ids: list[str] = []
    for cand in cands:
        try:
            eval_data = json.loads(cand.evaluation_json or "{}")
        except json.JSONDecodeError:
            continue
        if not eval_data.get("dimensions"):
            continue
        new_eval, meta = recalculate_evaluation_with_weights(eval_data, weights)
        if not meta.get("updated"):
            continue
        cand.evaluation_json = json.dumps(new_eval, ensure_ascii=False)
        cand.overall_score = float(new_eval.get("overall_score", cand.overall_score))
        cand.grounding_rate = float(new_eval.get("grounding_rate", cand.grounding_rate))
        cand.recommendation = str(new_eval.get("recommendation", cand.recommendation))
        updated_ids.append(cand.id)
    if updated_ids:
        db.commit()
        schedule_live_bitable_upsert(updated_ids, reason="岗位权重重算")
    return len(updated_ids)


def _serialize_jd(jd: JobDescription, candidate_count: int = 0, hired_count: int = 0) -> dict[str, Any]:
    active_weights, has_custom_weights = get_jd_active_weights(jd)
    st = jd.status or "active"
    hc = normalize_hard_criteria(getattr(jd, "hard_criteria_json", "{}"))
    return {
        "id": jd.id,
        "title": jd.title,
        "department": jd.department,
        "status": st,
        "status_label": JD_STATUS_LABELS.get(st, "招聘中"),
        "headcount": max(1, int(jd.headcount or 1)),
        "hired_count": hired_count,
        "close_reason": jd.close_reason or "",
        "closed_at": _iso_utc(jd.closed_at) if jd.closed_at else "",
        "raw_text": jd.raw_text,
        "parsed": json.loads(jd.parsed_json or "{}"),
        "custom_weights": active_weights,
        "has_custom_weights": has_custom_weights,
        "hard_criteria": hc,
        "has_hard_criteria": has_active_hard_criteria(hc),
        "hard_criteria_summary": format_hard_criteria_summary(hc),
        "source_filename": jd.source_filename,
        "candidate_count": candidate_count,
        "created_at": _iso_utc(jd.created_at),
    }


def _serialize_candidate(c: Candidate, include_raw: bool = False) -> dict[str, Any]:
    from backend.agents.local_intelligence import enrich_parsed_resume_dict

    act = compute_candidate_activity(c)
    parsed_obj = enrich_parsed_resume_dict(json.loads(c.parsed_json or "{}"), c.raw_text or "")
    uni_info = detect_university_info(parsed_obj, c.raw_text or "")
    edu_rank = parse_education_rank(c.education_level or str(parsed_obj.get("education_level") or ""))
    data: dict[str, Any] = {
        "id": c.id,
        "jd_id": c.jd_id,
        "name": c.name,
        "email": c.email,
        "phone": c.phone,
        "location": c.location,
        "years_experience": c.years_experience,
        "education_level": c.education_level,
        "education_rank": edu_rank,
        "school_name": uni_info["school_name"],
        "school_tier": uni_info["school_tier"],
        "source_filename": c.source_filename,
        "has_original_file": _resolve_resume_file(c) is not None,
        "parsed": parsed_obj,
        "evaluation": json.loads(c.evaluation_json or "{}"),
        "questions": normalize_workbook_questions(c.questions_json),
        "harness_trace": json.loads(c.harness_trace_json or "[]"),
        "overall_score": c.overall_score,
        "hr_calibrated_score": c.hr_calibrated_score,
        "hr_decision": c.hr_decision or "",
        "hr_note": c.hr_note or "",
        "score_scale": "0-10",
        "semantic_similarity": c.semantic_similarity,
        "grounding_rate": c.grounding_rate,
        "recommendation": c.recommendation,
        "pipeline_status": c.pipeline_status,
        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
        "activity_state": act["activity_state"],
        "activity_label": act["activity_label"],
        "inactive_days": act["inactive_days"],
        "remaining_days": act["remaining_days"],
        "ttl_days": act["ttl_days"],
        "archived_reason": c.archived_reason or "",
        "last_contacted_at": _iso_utc(c.last_contacted_at) if c.last_contacted_at else "",
        "feishu_record_id": c.feishu_record_id,
        "feishu_doc_url": c.feishu_doc_url or "",
        "feishu_resume_url": getattr(c, "feishu_resume_url", "") or "",
        "feishu_doc_token": c.feishu_doc_token or "",
        "created_at": _iso_utc(c.created_at),
        "updated_at": _iso_utc(c.updated_at),
    }
    if include_raw:
        data["raw_text"] = c.raw_text
    return data


def _candidate_should_advance(c: Candidate) -> bool:
    """Use the deterministic recommendation flag, with a score fallback for legacy rows."""
    try:
        evaluation = json.loads(c.evaluation_json or "{}")
    except json.JSONDecodeError:
        evaluation = {}
    flag = evaluation.get("should_advance")
    return bool(flag) if isinstance(flag, bool) else c.overall_score >= 6.8


def _serialize_session(s: InterviewSession, jd_title: str = "") -> dict[str, Any]:
    from backend.services.interview_invite import (
        _resolve_invite_base_url,
        build_candidate_ai_invitation_text,
    )

    token = (getattr(s, "invite_token", "") or "").strip()
    invite_url = f"{_resolve_invite_base_url()}/?invite={token}" if token else ""
    invitation_text = (
        build_candidate_ai_invitation_text(
            candidate_name=s.candidate_name,
            jd_title=jd_title or s.jd_id,
            invite_url=invite_url,
            persona_name=s.persona_name,
            max_turns=s.max_turns,
        )
        if invite_url
        else ""
    )
    parsed_state = json.loads(s.state_json or "{}")
    return {
        "id": s.id,
        "jd_id": s.jd_id,
        "jd_title": jd_title,
        "candidate_id": s.candidate_id,
        "candidate_name": s.candidate_name,
        "persona_id": s.persona_id,
        "persona_name": s.persona_name,
        "status": s.status,
        "current_turn": s.current_turn,
        "max_turns": s.max_turns,
        "invite_token": token,
        "invite_url": invite_url,
        "invitation_text": invitation_text,
        "transcript": json.loads(s.transcript_json or "[]"),
        "state": parsed_state,
        "report": json.loads(s.report_json or "{}") if s.report_json and s.report_json != "{}" else None,
        "second_round_questions": parsed_state.get("second_round_questions") or [],
        "harness_trace": json.loads(s.harness_trace_json or "[]"),
        "overall_score": s.overall_score,
        "score_scale": "0-10",
        "recommendation": s.recommendation,
        "transcript_doc_url": getattr(s, "transcript_doc_url", "") or "",
        "transcript_doc_token": getattr(s, "transcript_doc_token", "") or "",
        "created_at": _iso_utc(s.created_at),
        "completed_at": _iso_utc(s.completed_at) if s.completed_at else None,
    }


def _serialize_feishu_log(log: FeishuEventLog) -> dict[str, Any]:
    return {
        "id": log.id,
        "event_type": log.event_type,
        "direction": log.direction,
        "mode": log.mode,
        "candidate_id": log.candidate_id,
        "session_id": log.session_id,
        "idempotency_key": log.idempotency_key,
        "external_id": log.external_id,
        "title": log.title,
        "status": log.status,
        "payload": json.loads(log.payload_json or "{}"),
        "response": json.loads(log.response_json or "{}"),
        "created_at": _iso_utc(log.created_at),
    }


def _persist_screened_candidate(
    db: Session,
    *,
    candidate_id: str,
    jd: JobDescription,
    filename: str,
    raw_resume_text: str,
    result: dict[str, Any],
) -> Candidate:
    """Persist completed LangGraph screening artifacts into SQLite."""
    parsed_resume = result["parsed_resume"]
    evaluation = result["evaluation"]
    questions = result["questions"]
    traces = result.get("traces", [])

    cand = Candidate(
        id=candidate_id,
        jd_id=jd.id,
        name=parsed_resume.get("name", "未命名候选人"),
        email=parsed_resume.get("email", ""),
        phone=parsed_resume.get("phone", ""),
        location=parsed_resume.get("location", ""),
        years_experience=float(parsed_resume.get("years_experience", 0.0)),
        education_level=parsed_resume.get("education_level", ""),
        source_filename=filename,
        raw_text=raw_resume_text,
        parsed_json=json.dumps(parsed_resume, ensure_ascii=False),
        evaluation_json=json.dumps(evaluation, ensure_ascii=False),
        questions_json=json.dumps(questions, ensure_ascii=False),
        harness_trace_json=json.dumps(traces, ensure_ascii=False),
        overall_score=float(evaluation.get("overall_score", 0.0)),
        semantic_similarity=float(evaluation.get("semantic_similarity", 0.0)),
        grounding_rate=float(evaluation.get("grounding_rate", 1.0)),
        recommendation=evaluation.get("recommendation", "待评估"),
        pipeline_status="screened",
    )
    db.add(cand)
    db.commit()
    db.refresh(cand)
    return cand


def _screen_single_resume(
    db: Session,
    *,
    jd: JobDescription,
    filename: str,
    raw_resume_text: str,
    raw_bytes: bytes | None = None,
    generate_questions_mode: str = "all",
) -> Candidate:
    """Persist and execute full LangGraph Scenario-1 pipeline for a single resume (with Flywheel memory)."""
    candidate_id = f"cand_{uuid.uuid4().hex[:10]}"
    if raw_bytes:
        _save_uploaded_resume_file(candidate_id, filename, raw_bytes)
    parsed_jd = json.loads(jd.parsed_json or "{}")
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)

    result = run_screening_pipeline(
        candidate_id=candidate_id,
        jd_id=jd.id,
        filename=filename,
        raw_jd_text=jd.raw_text,
        parsed_jd=parsed_jd,
        raw_resume_text=raw_resume_text,
        calibration_memory=calibration_memory,
        custom_weights=custom_weights,
        flywheel_meta=flywheel_meta,
        generate_questions_mode=generate_questions_mode,
    )
    return _persist_screened_candidate(
        db,
        candidate_id=candidate_id,
        jd=jd,
        filename=filename,
        raw_resume_text=raw_resume_text,
        result=result,
    )


def _screen_batch_concurrent(
    db: Session,
    *,
    jd: JobDescription,
    items: list[tuple[str, str]] | list[tuple[str, str, bytes | None]],
    max_workers: int = 3,
    generate_questions_mode: str = "all",
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """Run LangGraph screening concurrently (thread-safe: LLM/RAG in workers, DB commit on main thread)."""
    if not items:
        return [], []
    parsed_jd = json.loads(jd.parsed_json or "{}")
    raw_jd_text = jd.raw_text
    jd_id = jd.id
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd_id)

    def _worker(job: tuple[str, str, str, bytes | None]):
        cid, fname, raw_txt, raw_bytes = job
        if raw_bytes:
            _save_uploaded_resume_file(cid, fname, raw_bytes)
        res = run_screening_pipeline(
            candidate_id=cid,
            jd_id=jd_id,
            filename=fname,
            raw_jd_text=raw_jd_text,
            parsed_jd=parsed_jd,
            raw_resume_text=raw_txt,
            calibration_memory=calibration_memory,
            custom_weights=custom_weights,
            flywheel_meta=flywheel_meta,
            generate_questions_mode=generate_questions_mode,
        )
        return cid, fname, raw_txt, res

    jobs: list[tuple[str, str, str, bytes | None]] = []
    for item in items:
        if len(item) == 3:
            fname, txt, rbytes = item  # type: ignore[misc]
        else:
            fname, txt = item  # type: ignore[misc]
            rbytes = None
        jobs.append((f"cand_{uuid.uuid4().hex[:10]}", fname, txt, rbytes))
    saved: list[Candidate] = []
    errors: list[dict[str, str]] = []

    if len(jobs) == 1:
        cid, fname, txt, _ = jobs[0]
        try:
            _, _, _, res = _worker(jobs[0])
            saved.append(
                _persist_screened_candidate(
                    db, candidate_id=cid, jd=jd, filename=fname, raw_resume_text=txt, result=res
                )
            )
        except Exception as exc:
            errors.append({"filename": fname, "error": f"解析处理异常: {exc}"})
        return saved, errors

    with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        future_map = {pool.submit(_worker, j): j for j in jobs}
        for fut, (_, fname, _, _) in future_map.items():
            try:
                cid, fn, txt, res = fut.result()
                saved.append(
                    _persist_screened_candidate(
                        db, candidate_id=cid, jd=jd, filename=fn, raw_resume_text=txt, result=res
                    )
                )
            except Exception as exc:
                errors.append({"filename": fname, "error": f"解析处理异常: {exc}"})
    return saved, errors


# ============================================================
# 1. Health, Dashboard & Structured Talent Pool Search
# ============================================================

@app.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    talent_stats = talent_index.get_facets_and_stats(db)
    return {
        "status": "ok",
        "app": "HirePilot AI",
        "score_scale": "0-10",
        "demo_mode": not settings.is_llm_configured,
        "llm_model": settings.llm_model if settings.is_llm_configured else "Demo 智能分析引擎",
        "talent_index": talent_stats,
        "vector_store": talent_stats,
        "question_bank": get_question_bank_stats(),
        "api_auth_enabled": settings.is_api_auth_enabled,
        "enable_live_feishu_cli_writes": settings.enable_live_feishu_cli_writes,
        "feishu_verification_configured": settings.is_feishu_verification_configured,
        "feishu_app_configured": settings.is_feishu_app_configured,
        "feishu_app_bot_live": settings.is_feishu_app_bot_ready,
        "feishu_ws_connected": feishu_ws_manager.state == "connected",
        "feishu_webhook_live": settings.is_feishu_webhook_configured,
        "feishu_bitable_live": settings.is_feishu_bitable_configured,
    }


@app.get("/api/dashboard", dependencies=[Depends(require_api_auth)])
def get_dashboard(db: Session = Depends(get_db)):
    jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    sessions = db.query(InterviewSession).order_by(InterviewSession.created_at.desc()).all()
    feishu_logs = db.query(FeishuEventLog).order_by(FeishuEventLog.created_at.desc()).limit(8).all()
    talent_stats = talent_index.get_facets_and_stats(db)

    total = len(candidates)
    avg_score = round(sum(c.overall_score for c in candidates) / max(1, total), 1)
    avg_grounding = round(sum(c.grounding_rate for c in candidates) / max(1, total) * 100, 1) if total else 0.0
    recommended = sum(1 for c in candidates if _candidate_should_advance(c))
    advanced = sum(1 for c in candidates if c.pipeline_status in ("advance_interview", "interviewing", "offer"))

    status_counts = {k: 0 for k in PIPELINE_STATUS_LABELS}
    for c in candidates:
        status_counts[c.pipeline_status] = status_counts.get(c.pipeline_status, 0) + 1

    flywheel_summary = compute_flywheel_insights(db)

    jd_title_map = {j.id: j.title for j in jds}
    return {
        "metrics": {
            "total_jds": len(jds),
            "total_candidates": total,
            "recommended_candidates": recommended,
            "advanced_candidates": advanced,
            "total_interviews": len(sessions),
            "completed_interviews": sum(1 for s in sessions if s.status == "completed"),
            "avg_match_score": avg_score,
            "score_scale": "0-10",
            "avg_grounding_rate": avg_grounding,
            "feishu_events_count": db.query(FeishuEventLog).count(),
            "flywheel_signals": flywheel_summary["total_signals"],
        },
        "pipeline_distribution": [
            {"status": k, "label": v, "count": status_counts.get(k, 0)}
            for k, v in PIPELINE_STATUS_LABELS.items()
        ],
        "top_candidates": [
            {**_serialize_candidate(c), "jd_title": jd_title_map.get(c.jd_id, "")}
            for c in candidates[:6]
        ],
        "recent_sessions": [
            _serialize_session(s, jd_title=jd_title_map.get(s.jd_id, ""))
            for s in sessions[:5]
        ],
        "recent_feishu_logs": [_serialize_feishu_log(l) for l in feishu_logs],
        "talent_index": talent_stats,
        "vector_store": talent_stats,
        "question_bank": get_question_bank_stats(),
        "flywheel": flywheel_summary,
        "demo_mode": not settings.is_llm_configured,
    }


@app.post("/api/talent/search", dependencies=[Depends(require_api_auth)])
def talent_search(req: TalentSearchRequest, db: Session = Depends(get_db)):
    """Structured SQLite talent search with NL2Filter parsing and field-weighted exact matching."""
    return talent_index.search_candidates(
        db,
        query=req.query,
        top_k=req.top_k,
        jd_id=req.jd_id,
        min_years=req.min_years,
        min_education=req.min_education,
        min_score=req.min_score,
        pipeline_status=req.pipeline_status,
        location=req.location,
        skills=req.skills,
        deduplicate_by_person=req.deduplicate_by_person,
    )


@app.post("/api/vector/search", dependencies=[Depends(require_api_auth)])
def vector_search_compat(req: VectorSearchRequest, db: Session = Depends(get_db)):
    """Backward-compatible route forwarding to SQLite Structured Talent Index."""
    return talent_index.search_candidates(
        db,
        query=req.query,
        top_k=req.top_k,
        jd_id=req.jd_id,
    )


# ============================================================
# 2. Job Description (JD) Endpoints
# ============================================================

@app.get("/api/jds", dependencies=[Depends(require_api_auth)])
def list_jds(db: Session = Depends(get_db)):
    jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    items = []
    for jd in jds:
        cnt = db.query(Candidate).filter(Candidate.jd_id == jd.id).count()
        hired = db.query(Candidate).filter(Candidate.jd_id == jd.id, Candidate.pipeline_status == "offer").count()
        items.append(_serialize_jd(jd, candidate_count=cnt, hired_count=hired))
    return {"items": items}


@app.post("/api/jds", dependencies=[Depends(require_api_auth)])
def create_jd(req: JDCreateRequest, db: Session = Depends(get_db)):
    parsed, trace = parse_job_description(req.raw_text, req.title, req.department)
    hc_norm = normalize_hard_criteria(req.hard_criteria.model_dump() if req.hard_criteria else None)
    jd = JobDescription(
        title=req.title.strip() if req.title and req.title.strip() else parsed.title,
        department=req.department or parsed.department,
        status="active",
        headcount=req.headcount,
        raw_text=req.raw_text.strip(),
        parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
        hard_criteria_json=json.dumps(hc_norm, ensure_ascii=False),
        source_filename="手动粘贴 / 编辑",
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)
    return {"jd": _serialize_jd(jd, 0, 0), "trace": trace.model_dump()}


@app.post("/api/jds/upload", dependencies=[Depends(require_api_auth)])
async def upload_jd_file(
    file: UploadFile = File(...),
    department: str = Form(""),
    hard_criteria_json: str = Form(""),
    db: Session = Depends(get_db),
):
    content = await file.read()
    try:
        doc = extract_document(file.filename or "jd.txt", content)
    except DocumentParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed, trace = parse_job_description(doc.text, None, department)
    hc_norm = normalize_hard_criteria(hard_criteria_json)
    jd = JobDescription(
        title=parsed.title,
        department=department or parsed.department,
        raw_text=doc.text,
        parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
        hard_criteria_json=json.dumps(hc_norm, ensure_ascii=False),
        source_filename=doc.filename,
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)
    return {"jd": _serialize_jd(jd, 0), "trace": trace.model_dump(), "warnings": doc.warnings}


@app.put("/api/jds/{jd_id}", dependencies=[Depends(require_api_auth)])
def update_jd(jd_id: str, req: JDUpdateRequest, db: Session = Depends(get_db)):
    """Edit JD title/department/raw_text/hard_criteria and refresh its structured baseline."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    old_title = jd.title
    parsed, trace = parse_job_description(req.raw_text, req.title, req.department)
    jd.title = req.title.strip() if req.title and req.title.strip() else parsed.title
    jd.department = (req.department or "").strip() or parsed.department
    if req.headcount is not None:
        jd.headcount = req.headcount
    jd.raw_text = req.raw_text.strip()
    jd.parsed_json = json.dumps(parsed.model_dump(), ensure_ascii=False)
    if req.hard_criteria is not None:
        jd.hard_criteria_json = json.dumps(
            normalize_hard_criteria(req.hard_criteria.model_dump()), ensure_ascii=False
        )
    db.commit()
    db.refresh(jd)
    jd_cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    hired_cnt = sum(1 for c in jd_cands if c.pipeline_status == "offer")
    if jd.title != old_title and jd_cands:
        schedule_live_bitable_upsert([c.id for c in jd_cands], reason="岗位名称变更")
    return {"ok": True, "jd": _serialize_jd(jd, len(jd_cands), hired_cnt), "trace": trace.model_dump()}


@app.put("/api/jds/{jd_id}/hard-criteria", dependencies=[Depends(require_api_auth)])
def update_jd_hard_criteria_endpoint(
    jd_id: str,
    req: JDHardCriteriaConfig,
    db: Session = Depends(get_db),
):
    """Set or update a JD's persistent structured hard-criteria thresholds anytime."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    hc_norm = normalize_hard_criteria(req.model_dump())
    jd.hard_criteria_json = json.dumps(hc_norm, ensure_ascii=False)
    db.commit()
    db.refresh(jd)
    cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    hired_cnt = sum(1 for c in cands if c.pipeline_status == "offer")
    summary = format_hard_criteria_summary(hc_norm)
    return {
        "ok": True,
        "jd": _serialize_jd(jd, len(cands), hired_cnt),
        "hard_criteria": hc_norm,
        "hard_criteria_summary": summary,
        "message": (
            f"已保存「{jd.title}」硬性初筛门槛：{summary}"
            if summary
            else f"已清空「{jd.title}」硬性初筛门槛（当前不限）"
        ),
    }


@app.patch("/api/jds/{jd_id}/status", dependencies=[Depends(require_api_auth)])
def update_jd_status(jd_id: str, req: JDStatusUpdateRequest, db: Session = Depends(get_db)):
    """Transition a JobDescription between active (招聘中), paused (暂停招聘), and closed (已招满结束)."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    res = update_jd_lifecycle_status(
        db,
        jd,
        status=req.status,
        close_reason=req.close_reason,
        headcount=req.headcount,
    )
    cnt = db.query(Candidate).filter(Candidate.jd_id == jd.id).count()
    return {**res, "jd": _serialize_jd(jd, cnt, res["hired_count"])}


@app.delete("/api/jds/{jd_id}", dependencies=[Depends(require_api_auth)])
def delete_jd(jd_id: str, db: Session = Depends(get_db)):
    """Delete a JD along with its associated candidates, interview sessions, feedbacks, and uploaded files."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    jd_title = jd.title
    jd_cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    cand_ids = [c.id for c in jd_cands]
    bitable_rec_ids = [c.feishu_record_id for c in jd_cands if c.feishu_record_id]
    for cid in cand_ids:
        _cleanup_candidate_related(db, cid)
    db.query(HiringFeedback).filter(HiringFeedback.jd_id == jd.id).delete()
    db.query(InterviewSession).filter(InterviewSession.jd_id == jd.id).delete()
    db.delete(jd)
    db.commit()
    if bitable_rec_ids:
        schedule_live_bitable_delete(bitable_rec_ids, reason=f"删除岗位:{jd_title}")
    return {"ok": True, "deleted_id": jd_id, "removed_candidates": len(cand_ids)}


# ============================================================
# 3. Scenario 1: Batch Resume Screening & Question Engine
# ============================================================

@app.post("/api/screening/upload", dependencies=[Depends(require_api_auth)])
async def upload_and_screen_resumes(
    jd_id: str = Form(...),
    files: list[UploadFile] = File(...),
    auto_push_feishu: bool = Form(False),
    generate_questions_mode: str = Form("all"),
    db: Session = Depends(get_db),
):
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份 PDF / Word / TXT 简历")
    q_mode = generate_questions_mode if generate_questions_mode in {"all", "recommended_only", "skip"} else "all"

    extracted_items: list[tuple[str, str, bytes | None]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        fname = upload.filename or "resume.pdf"
        try:
            raw_bytes = await upload.read()
            doc = extract_document(fname, raw_bytes)
            extracted_items.append((doc.filename, doc.text, raw_bytes))
        except DocumentParseError as exc:
            errors.append({"filename": fname, "error": str(exc)})
        except Exception as exc:
            errors.append({"filename": fname, "error": f"读取文件异常: {exc}"})

    cands, run_errors = _screen_batch_concurrent(
        db, jd=jd, items=extracted_items, max_workers=3, generate_questions_mode=q_mode
    )
    errors.extend(run_errors)

    results: list[dict[str, Any]] = []
    bg_bitable_ids: list[str] = []
    for cand in cands:
        eval_data = json.loads(cand.evaluation_json or "{}")
        if auto_push_feishu and _candidate_should_advance(cand):
            ensure_candidate_feishu_resume_url(db, cand)
            q_list = json.loads(cand.questions_json or "[]")
            card = build_screening_card(cand, jd, eval_data, len(q_list))
            push_interactive_card(
                db,
                event_type="screening_card",
                title=f"自动初筛推送 · {cand.name}（{cand.overall_score:.1f} / 10）",
                candidate_id=cand.id,
                payload=card,
            )
            sync_candidate_to_bitable(db, cand, jd, reason="自动初筛入库")
        else:
            bg_bitable_ids.append(cand.id)
        results.append(_serialize_candidate(cand))

    if bg_bitable_ids:
        schedule_live_bitable_upsert(bg_bitable_ids, reason="新简历初筛入库")

    results.sort(key=lambda x: x["overall_score"], reverse=True)
    return {
        "jd_id": jd.id,
        "processed_count": len(results),
        "error_count": len(errors),
        "candidates": results,
        "errors": errors,
    }


@app.post("/api/screening/upload-stream", dependencies=[Depends(require_api_auth)])
async def upload_and_screen_resumes_stream(
    jd_id: str = Form(...),
    files: list[UploadFile] = File(...),
    auto_push_feishu: bool = Form(False),
    generate_questions_mode: str = Form("all"),
    db: Session = Depends(get_db),
):
    """Concurrent SSE streaming batch resume screening reporting live per-file, per-LangGraph-node progress."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份 PDF / Word / TXT 简历")
    q_mode = generate_questions_mode if generate_questions_mode in {"all", "recommended_only", "skip"} else "all"

    # Read uploaded file bytes up front before entering streaming generator
    raw_uploads: list[tuple[str, bytes]] = []
    for upload in files:
        raw_uploads.append((upload.filename or "resume.pdf", await upload.read()))

    parsed_jd = json.loads(jd.parsed_json or "{}")
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)
    total_files = len(raw_uploads)

    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def event_generator():
        from backend.agents.screening_graph import NODE_STAGE_LABELS, screening_workflow

        yield _sse(
            {
                "type": "init",
                "total_files": total_files,
                "filenames": [fn for fn, _ in raw_uploads],
                "flywheel_active": bool(flywheel_meta.get("active")),
                "generate_questions_mode": q_mode,
            }
        )
        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        event_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()

        def _process_one(idx: int, fname: str, raw_bytes: bytes) -> None:
            event_q.put(
                (
                    "sse",
                    {
                        "type": "file_start",
                        "index": idx,
                        "total": total_files,
                        "filename": fname,
                        "label": "正在解析文档与版面重排...",
                    },
                )
            )
            try:
                doc = extract_document(fname, raw_bytes)
            except DocumentParseError as exc:
                event_q.put(("error", {"index": idx, "total": total_files, "filename": fname, "error": str(exc)}))
                return
            except Exception as exc:
                event_q.put(
                    ("error", {"index": idx, "total": total_files, "filename": fname, "error": f"读取文件异常: {exc}"})
                )
                return

            cid = f"cand_{uuid.uuid4().hex[:10]}"
            _save_uploaded_resume_file(cid, doc.filename, raw_bytes)
            try:
                initial_state = {
                    "candidate_id": cid,
                    "jd_id": jd.id,
                    "filename": doc.filename,
                    "raw_jd_text": jd.raw_text,
                    "parsed_jd": parsed_jd,
                    "raw_resume_text": doc.text,
                    "calibration_memory": calibration_memory,
                    "custom_weights": custom_weights,
                    "flywheel_meta": flywheel_meta,
                    "generate_questions_mode": q_mode,
                    "reflection_round": 0,
                    "traces": [],
                }
                merged_state: dict[str, Any] = dict(initial_state)
                stage_step = 0
                for step_event in screening_workflow.stream(initial_state):
                    for node_name, node_output in step_event.items():
                        if isinstance(node_output, dict):
                            merged_state.update(node_output)
                        stage_step += 1
                        event_q.put(
                            (
                                "sse",
                                {
                                    "type": "stage",
                                    "index": idx,
                                    "total": total_files,
                                    "filename": doc.filename,
                                    "node": node_name,
                                    "label": NODE_STAGE_LABELS.get(node_name, node_name),
                                    "step": stage_step,
                                },
                            )
                        )
                event_q.put(
                    (
                        "persist",
                        {
                            "index": idx,
                            "total": total_files,
                            "candidate_id": cid,
                            "filename": doc.filename,
                            "raw_text": doc.text,
                            "result": merged_state,
                        },
                    )
                )
            except Exception as exc:
                event_q.put(
                    ("error", {"index": idx, "total": total_files, "filename": fname, "error": f"解析处理异常: {exc}"})
                )

        finished_files = 0
        max_workers = min(3, max(1, total_files))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, (fname, raw_bytes) in enumerate(raw_uploads, start=1):
                pool.submit(_process_one, idx, fname, raw_bytes)

            while finished_files < total_files:
                kind, payload = event_q.get()
                if kind == "sse":
                    yield _sse(payload)
                elif kind == "error":
                    finished_files += 1
                    err_item = {"filename": payload["filename"], "error": payload["error"]}
                    errors.append(err_item)
                    yield _sse({"type": "file_error", "index": payload["index"], "total": total_files, **err_item})
                elif kind == "persist":
                    finished_files += 1
                    cand = _persist_screened_candidate(
                        db,
                        candidate_id=payload["candidate_id"],
                        jd=jd,
                        filename=payload["filename"],
                        raw_resume_text=payload["raw_text"],
                        result=payload["result"],
                    )
                    eval_data = json.loads(cand.evaluation_json or "{}")
                    if auto_push_feishu and _candidate_should_advance(cand):
                        ensure_candidate_feishu_resume_url(db, cand)
                        q_list = json.loads(cand.questions_json or "[]")
                        card = build_screening_card(cand, jd, eval_data, len(q_list))
                        push_interactive_card(
                            db,
                            event_type="screening_card",
                            title=f"自动初筛推送 · {cand.name}（{cand.overall_score:.1f} / 10）",
                            candidate_id=cand.id,
                            payload=card,
                        )
                        sync_candidate_to_bitable(db, cand, jd, reason="流式初筛入库")
                    else:
                        schedule_live_bitable_upsert([cand.id], reason="新简历初筛入库")
                    serialized = _serialize_candidate(cand)
                    results.append(serialized)
                    yield _sse(
                        {
                            "type": "candidate_done",
                            "index": payload["index"],
                            "total": total_files,
                            "filename": payload["filename"],
                            "candidate": serialized,
                        }
                    )

        results.sort(key=lambda x: x["overall_score"], reverse=True)
        yield _sse(
            {
                "type": "complete",
                "jd_id": jd.id,
                "processed_count": len(results),
                "error_count": len(errors),
                "candidates": results,
                "errors": errors,
            }
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/candidates", dependencies=[Depends(require_api_auth)])
def list_candidates(jd_id: str | None = None, db: Session = Depends(get_db)):
    q = db.query(Candidate)
    if jd_id:
        q = q.filter(Candidate.jd_id == jd_id)
    rows = q.order_by(Candidate.overall_score.desc(), Candidate.created_at.desc()).all()
    return {"items": [_serialize_candidate(c) for c in rows]}


@app.get("/api/candidates/{candidate_id}", dependencies=[Depends(require_api_auth)])
def get_candidate_detail(candidate_id: str, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    return {
        "candidate": _serialize_candidate(cand, include_raw=True),
        "jd": _serialize_jd(jd) if jd else None,
    }


@app.post("/api/candidates/hard-filter", dependencies=[Depends(require_api_auth)])
def hard_filter_candidates_endpoint(
    req: HardFilterRequest,
    db: Session = Depends(get_db),
):
    """Evaluate structured hard criteria (years / degree / 985·211 / skills / score / city),
    preview pass/fail reasons, or one-click reject / move non-compliant candidates to talent pool."""
    q = db.query(Candidate)
    if req.jd_id:
        q = q.filter(Candidate.jd_id == req.jd_id)
    rows = q.order_by(Candidate.overall_score.desc()).all()

    excluded = set(req.exclude_statuses or [])
    passed_items: list[dict[str, Any]] = []
    failed_items: list[dict[str, Any]] = []
    affected_ids: list[str] = []
    skipped_final_count = 0

    now_utc = datetime.now(timezone.utc)
    target_status = "rejected" if req.action == "reject" else "talent_pool"

    for cand in rows:
        ev = evaluate_candidate_hard_criteria(
            cand,
            min_years=req.min_years,
            max_years=req.max_years,
            min_education=req.min_education,
            school_tier=req.school_tier,
            required_skills=req.required_skills,
            skill_match_mode=req.skill_match_mode,
            min_score=req.min_score,
            location=req.location,
        )
        entry = {
            "id": cand.id,
            "jd_id": cand.jd_id,
            "name": cand.name,
            "pipeline_status": cand.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
            "overall_score": ev["overall_score"],
            "years_experience": ev["years_experience"],
            "education_level": ev["education_level"],
            "school_name": ev["school_name"],
            "school_tier": ev["school_tier"],
            "passed": ev["passed"],
            "failed_reasons": ev["failed_reasons"],
        }
        if ev["passed"]:
            passed_items.append(entry)
        else:
            failed_items.append(entry)
            if req.action in ("reject", "talent_pool"):
                if cand.pipeline_status in excluded:
                    skipped_final_count += 1
                    continue
                cand.pipeline_status = target_status
                cand.last_contacted_at = now_utc
                reason_str = "；".join(ev["failed_reasons"][:3])
                if req.action == "reject":
                    cand.archived_reason = f"硬性筛选淘汰：{reason_str}"[:250]
                else:
                    cand.archived_reason = f"硬性筛选转入人才库：{reason_str}"[:250]
                affected_ids.append(cand.id)

    if affected_ids:
        db.commit()
        lbl = PIPELINE_STATUS_LABELS.get(target_status, target_status)
        schedule_live_bitable_upsert(affected_ids, reason=f"硬性条件一键筛选->{lbl}")

    return {
        "ok": True,
        "action": req.action,
        "total_checked": len(rows),
        "passed_count": len(passed_items),
        "failed_count": len(failed_items),
        "affected_count": len(affected_ids),
        "skipped_final_count": skipped_final_count,
        "passed_ids": [x["id"] for x in passed_items],
        "failed_ids": [x["id"] for x in failed_items],
        "failed_items": failed_items,
        "passed_items": passed_items,
        "message": (
            f"预览完成：共检查 {len(rows)} 位候选人，{len(passed_items)} 人达标、{len(failed_items)} 人未满足硬性条件。"
            if req.action == "preview"
            else f"已一键将 {len(affected_ids)} 位未达标候选人更新为「{PIPELINE_STATUS_LABELS.get(target_status, target_status)}」"
            + (f"（跳过 {skipped_final_count} 位已处于终态/已录用候选人）" if skipped_final_count else "")
            + "，并自动同步飞书多维表格！"
        ),
    }


@app.patch("/api/candidates/batch-status", dependencies=[Depends(require_api_auth)])
def batch_update_candidate_status(
    req: CandidateBatchStatusUpdate,
    db: Session = Depends(get_db),
):
    """Batch-update pipeline status for multiple candidates in one HR click."""
    rows = db.query(Candidate).filter(Candidate.id.in_(req.candidate_ids)).all()
    if not rows:
        raise HTTPException(status_code=404, detail="未找到可更新的候选人")
    now_utc = datetime.now(timezone.utc)
    for cand in rows:
        cand.pipeline_status = req.pipeline_status
        cand.last_contacted_at = now_utc
        if req.pipeline_status not in ("rejected", "expired"):
            cand.archived_reason = ""
    db.commit()
    status_label = PIPELINE_STATUS_LABELS.get(req.pipeline_status, req.pipeline_status)
    schedule_live_bitable_upsert([c.id for c in rows], reason=f"批量状态->{status_label}")
    return {
        "ok": True,
        "updated_count": len(rows),
        "pipeline_status": req.pipeline_status,
        "pipeline_status_label": status_label,
    }


@app.patch("/api/candidates/{candidate_id}/status", dependencies=[Depends(require_api_auth)])
def update_candidate_status(
    candidate_id: str,
    req: CandidateStatusUpdate,
    db: Session = Depends(get_db),
):
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    cand.pipeline_status = req.pipeline_status
    cand.last_contacted_at = datetime.now(timezone.utc)
    if req.pipeline_status not in ("rejected", "expired"):
        cand.archived_reason = ""
    db.commit()
    db.refresh(cand)
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    fill_status = check_jd_fill_status(db, jd) if req.pipeline_status == "offer" and jd else None
    status_label = PIPELINE_STATUS_LABELS.get(req.pipeline_status, req.pipeline_status)
    schedule_live_bitable_upsert([cand.id], reason=f"流程推进->{status_label}")
    resp: dict[str, Any] = {"candidate": _serialize_candidate(cand)}
    if fill_status is not None:
        resp["jd_fill_status"] = fill_status
    return resp


@app.post("/api/lifecycle/sweep-talent", dependencies=[Depends(require_api_auth)])
def sweep_talent_pool_endpoint(req: TalentSweepRequest, db: Session = Depends(get_db)):
    """Inspect or archive candidates sitting untouched in `talent_pool`/`screened` past TTL days."""
    return sweep_expired_talent_pool(db, ttl_days=req.ttl_days, dry_run=req.dry_run)


@app.post("/api/candidates/{candidate_id}/reactivate", dependencies=[Depends(require_api_auth)])
def reactivate_candidate_endpoint(
    candidate_id: str,
    req: CandidateReactivateRequest,
    db: Session = Depends(get_db),
):
    """Reactivate an expired or dormant candidate and reset their activity TTL window."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    res = reactivate_candidate_talent(db, cand, target_status=req.target_status, note=req.note)
    return {**res, "candidate": _serialize_candidate(cand)}


@app.delete("/api/candidates/{candidate_id}", dependencies=[Depends(require_api_auth)])
def delete_candidate(candidate_id: str, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    rec_id = cand.feishu_record_id
    cand_name = cand.name
    _cleanup_candidate_related(db, cand.id)
    db.delete(cand)
    db.commit()
    if rec_id:
        schedule_live_bitable_delete([rec_id], reason=f"删除候选人:{cand_name}")
    return {"ok": True, "deleted_id": candidate_id}


@app.get("/api/candidates/{candidate_id}/resume-file", dependencies=[Depends(require_api_auth)])
def get_candidate_resume_file(candidate_id: str, db: Session = Depends(get_db)):
    """Serve the original uploaded PDF (inline preview) or DOCX/TXT file for HR verification."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    file_path = _resolve_resume_file(cand)
    if file_path is None or not file_path.exists():
        raise HTTPException(status_code=404, detail="该候选人暂无可下载的原始简历文件，请查看「简历原文」文本视图")
    media_type, _ = mimetypes.guess_type(str(file_path))
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        media_type = "application/pdf"
        disposition = "inline"
    elif ext == ".docx":
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        disposition = "attachment"
    else:
        media_type = media_type or "text/plain; charset=utf-8"
        disposition = "inline"
    display_name = cand.source_filename or file_path.name
    safe_ascii = f"resume_{cand.id}{ext or '.bin'}"
    utf8_name = quote(display_name)
    return FileResponse(
        str(file_path),
        media_type=media_type,
        headers={
            "Content-Disposition": f"{disposition}; filename=\"{safe_ascii}\"; filename*=UTF-8''{utf8_name}",
        },
    )


@app.post("/api/candidates/{candidate_id}/questions/generate", dependencies=[Depends(require_api_auth)])
def generate_candidate_questions_on_demand(candidate_id: str, db: Session = Depends(get_db)):
    """On-demand Generator + Critic self-reflection loop for candidates screened in fast/ROI mode."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    calibration_memory, _, _ = build_calibration_memory_xml(db, jd.id)
    gen_res = generate_questions_for_candidate(
        parsed_jd=json.loads(jd.parsed_json or "{}"),
        parsed_resume=json.loads(cand.parsed_json or "{}"),
        evaluation=json.loads(cand.evaluation_json or "{}"),
        calibration_memory=calibration_memory,
    )
    cand.questions_json = json.dumps(gen_res["questions"], ensure_ascii=False)
    existing_traces = json.loads(cand.harness_trace_json or "[]")
    cand.harness_trace_json = json.dumps(existing_traces + gen_res["traces"], ensure_ascii=False)
    db.commit()
    db.refresh(cand)
    return {
        "ok": True,
        "candidate": _serialize_candidate(cand),
        "question_count": len(gen_res["questions"]),
    }


@app.post("/api/candidates/{candidate_id}/questions/custom", dependencies=[Depends(require_api_auth)])
def add_custom_candidate_question(
    candidate_id: str,
    req: CustomQuestionCreateRequest,
    db: Session = Depends(get_db),
):
    """Allow HR or technical interviewers to append a custom must-ask question to a candidate's workbook."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    try:
        new_q = add_custom_question_to_candidate(
            db,
            cand,
            question=req.question,
            stage=req.stage,
            added_by=req.added_by,
            competency_focus=req.competency_focus,
            expected_good_answer=req.expected_good_answer,
            scoring_rubric=req.scoring_rubric,
            difficulty=req.difficulty,
            resume_anchor=req.resume_anchor,
            must_ask=req.must_ask,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_refreshed = False
    feishu_doc_url = cand.feishu_doc_url or ""
    if req.sync_feishu_doc and jd is not None and settings.is_feishu_app_configured:
        try:
            doc_res = create_feishu_doc_via_openapi(db, candidate=cand, jd=jd, sync_bitable=True)
            if doc_res.get("ok") and doc_res.get("doc_url"):
                doc_refreshed = True
                feishu_doc_url = str(doc_res["doc_url"])
        except Exception:
            pass

    return {
        "ok": True,
        "question": new_q,
        "candidate": _serialize_candidate(cand),
        "doc_refreshed": doc_refreshed,
        "feishu_doc_url": feishu_doc_url,
    }


@app.put("/api/candidates/{candidate_id}/questions/{question_id}", dependencies=[Depends(require_api_auth)])
def update_custom_candidate_question(
    candidate_id: str,
    question_id: int,
    req: CustomQuestionUpdateRequest,
    db: Session = Depends(get_db),
):
    """Edit an existing question in a candidate's interview workbook."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    updated = update_candidate_workbook_question(
        db,
        cand,
        question_id,
        question=req.question,
        stage=req.stage,
        added_by=req.added_by,
        competency_focus=req.competency_focus,
        expected_good_answer=req.expected_good_answer,
        scoring_rubric=req.scoring_rubric,
        difficulty=req.difficulty,
        must_ask=req.must_ask,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到编号为 Q{question_id} 的面试题")

    doc_refreshed = False
    if req.sync_feishu_doc and jd is not None and settings.is_feishu_app_configured:
        try:
            doc_res = create_feishu_doc_via_openapi(db, candidate=cand, jd=jd, sync_bitable=True)
            doc_refreshed = bool(doc_res.get("ok"))
        except Exception:
            pass

    return {
        "ok": True,
        "question": updated,
        "candidate": _serialize_candidate(cand),
        "doc_refreshed": doc_refreshed,
    }


@app.delete("/api/candidates/{candidate_id}/questions/{question_id}", dependencies=[Depends(require_api_auth)])
def delete_custom_candidate_question(
    candidate_id: str,
    question_id: int,
    db: Session = Depends(get_db),
):
    """Delete a question from a candidate's interview workbook."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    deleted = delete_candidate_workbook_question(db, cand, question_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到编号为 Q{question_id} 的面试题")
    return {
        "ok": True,
        "deleted_question_id": question_id,
        "candidate": _serialize_candidate(cand),
    }


@app.get("/api/candidates/{candidate_id}/decision-packet", dependencies=[Depends(require_api_auth)])
def export_hiring_decision_packet(candidate_id: str, db: Session = Depends(get_db)):
    """Export a one-page comprehensive Hiring Decision Packet combining screening, HR calibration & AI interview."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    eval_data = json.loads(cand.evaluation_json or "{}")
    parsed = json.loads(cand.parsed_json or "{}")
    questions = json.loads(cand.questions_json or "[]")
    latest_session = (
        db.query(InterviewSession)
        .filter(InterviewSession.candidate_id == cand.id, InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .first()
    )

    lines = [
        f"# 候选人综合录用评审单 · {cand.name}",
        "",
        f"> **应聘岗位**：{jd.title if jd else cand.jd_id}（{jd.department if jd else ''}）  ",
        f"> **当前流程状态**：{PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status)} | **来源文件**：{cand.source_filename or '-'}  ",
        f"> **基础信息**：{cand.education_level or '学历待核实'} · {cand.years_experience:g} 年经验 · {cand.location or '城市待核实'} · 邮箱：{cand.email or '-'} · 电话：{cand.phone or '-'}",
        "",
        "## 一、AI 简历初筛与原文证据链（0–10 分制）",
        f"- **综合匹配分**：**{cand.overall_score:.1f} / 10**（推荐结论：{cand.recommendation} · 原文引文核验率：{int(round(cand.grounding_rate * 100))}%）",
        f"- **命中核心技能**：{', '.join(eval_data.get('matched_skills') or []) or '无'}",
        f"- **缺失技能项**：{', '.join(eval_data.get('missing_skills') or []) or '无明显硬性缺口'}",
        f"- **综合评语**：{eval_data.get('detailed_rationale', '')}",
        "",
        "| 评估维度 | 权重 | 得分 (0–10) | 证据核验 | 原文摘录 |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for dim in eval_data.get("dimensions", []):
        v_map = {"verified": "原文精确核验", "partial": "语义部分匹配", "unverified": "待人工复核"}
        quote_clean = str(dim.get("evidence_quote", "")).replace("|", "｜").replace("\n", " ")
        lines.append(
            f"| {dim.get('dimension')} | {int(round(float(dim.get('weight', 0)) * 100))}% | **{float(dim.get('score', 0)):.1f}** | {v_map.get(dim.get('verification_status', ''), '待核验')} | {quote_clean} |"
        )

    red_flags = eval_data.get("red_flags", [])
    if red_flags:
        lines.extend(["", "### 重点风险排查项（RedFlags）"])
        for rf in red_flags:
            lines.append(f"- **[{str(rf.get('severity', 'medium')).upper()}] {rf.get('category')}**：{rf.get('description')}")

    if cand.hr_calibrated_score is not None or cand.hr_note:
        lines.extend(
            [
                "",
                "## 二、HR 人工校准与团队复核意见",
                f"- **HR 校准分**：{f'{cand.hr_calibrated_score:.1f} / 10' if cand.hr_calibrated_score is not None else '未单独打分'} | **复核结论**：{cand.hr_decision or '-'}",
                f"- **偏好/复核说明**：{cand.hr_note or '无'}",
            ]
        )

    lines.extend(["", "## 三、AI 模拟面试评估结论"])
    if latest_session and latest_session.report_json and latest_session.report_json != "{}":
        rep = json.loads(latest_session.report_json)
        cov = rep.get("coverage_status", "complete")
        score_str = f"{latest_session.overall_score:.1f} / 10" if cov == "complete" else "证据不足（暂不评分）"
        lines.extend(
            [
                f"- **面试官人设**：{latest_session.persona_name} | **完成轮次**：{latest_session.current_turn} 轮",
                f"- **面试结论**：**{score_str}** · {rep.get('hiring_recommendation', '')}",
                f"- **核心总结**：{rep.get('executive_summary', '')}",
            ]
        )
        if rep.get("highlights"):
            lines.append("- **面试亮点（轮次引用）**：" + "；".join(rep["highlights"]))
        if rep.get("potential_risks"):
            lines.append("- **待核实风险**：" + "；".join(rep["potential_risks"]))
        if rep.get("next_round_suggestions"):
            lines.append("- **下一轮定向考察建议**：")
            for idx, sug in enumerate(rep["next_round_suggestions"], start=1):
                lines.append(f"  {idx}. {sug}")
    else:
        lines.append("- 尚未完成 AI 模拟面试，建议结合下方高优先定制面试题开展一轮技术/业务访谈。")

    if parsed.get("projects"):
        lines.extend(["", "## 四、核心项目经历摘要"])
        for p in parsed["projects"][:4]:
            impact = f"（量化成果：{p.get('quantified_impact')}）" if p.get("quantified_impact") else ""
            lines.append(f"- **{p.get('name')}** [{p.get('role', '')}]：{p.get('description', '')}{impact}")

    if questions:
        lines.extend(["", f"## 五、精选定向面试追问（共 {len(questions)} 题，摘录前 6 题）"])
        for q in questions[:6]:
            lines.append(f"- **Q{q.get('id')} [{q.get('category')}·{q.get('difficulty')}]**：{q.get('question')}")
            lines.append(f"  - *考察点*：{q.get('competency_focus')} | *评分标准*：{q.get('scoring_rubric')}")

    safe_ascii = f"decision_packet_{cand.id}.md"
    utf8_name = quote(f"{cand.name}_综合录用评审单.md")
    return PlainTextResponse(
        "\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=\"{safe_ascii}\"; filename*=UTF-8''{utf8_name}",
        },
    )


@app.get("/api/candidates/{candidate_id}/questions/export", dependencies=[Depends(require_api_auth)])
def export_questions_markdown(candidate_id: str, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    questions = json.loads(cand.questions_json or "[]")
    lines = [
        f"# 定制面试题库：{cand.name}（应聘：{jd.title if jd else ''}）",
        f"- AI 匹配度评分：**{cand.overall_score:.1f} / 10** | 建议：{cand.recommendation}",
        f"- 题目总数：**{len(questions)} 道**",
        "",
    ]
    for q in questions:
        lines.extend(
            [
                f"## Q{q['id']}. [{q['category']} · {q['difficulty']}] {q['question']}",
                f"- **核心考察点**：{q['competency_focus']}",
                f"- **简历/JD锚点**：{q.get('resume_anchor', '')}",
                f"- **高分回答参考**：{q['expected_good_answer']}",
                f"- **评分标准**：{q['scoring_rubric']}",
                f"- **进阶追问方向**：{q.get('follow_up_hint', '')}",
                "",
            ]
        )
    safe_ascii = f"interview_questions_{cand.id}.md"
    utf8_name = quote(f"{cand.name}_定制面试题库.md")
    return PlainTextResponse(
        "\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=\"{safe_ascii}\"; filename*=UTF-8''{utf8_name}",
        },
    )


# ============================================================
# 3.5 Human-in-the-Loop Calibration Flywheel Endpoints
# ============================================================

@app.get("/api/flywheel/insights", dependencies=[Depends(require_api_auth)])
def get_flywheel_insights(jd_id: str | None = None, db: Session = Depends(get_db)):
    """Return live Calibration Flywheel metrics, AI-HR agreement rate, curated questions & weight suggestions."""
    return compute_flywheel_insights(db, jd_id=jd_id or None)


@app.post("/api/candidates/{candidate_id}/feedback", dependencies=[Depends(require_api_auth)])
def submit_candidate_calibration(
    candidate_id: str,
    req: CandidateCalibrationRequest,
    db: Session = Depends(get_db),
):
    """Record HR score/decision calibration into the self-improving Flywheel."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    fb = record_candidate_calibration(
        db,
        candidate=cand,
        hr_score=req.hr_score,
        hr_decision=req.hr_decision,
        note=req.note,
        sync_pipeline_status=req.sync_pipeline_status,
    )
    schedule_live_bitable_upsert([cand.id], reason="HR校准反馈")
    insights = compute_flywheel_insights(db, jd_id=cand.jd_id)
    return {
        "ok": True,
        "feedback_id": fb.id,
        "candidate": _serialize_candidate(cand),
        "flywheel": insights,
    }


@app.post("/api/candidates/{candidate_id}/questions/{question_id}/feedback", dependencies=[Depends(require_api_auth)])
def submit_question_feedback(
    candidate_id: str,
    question_id: int,
    req: QuestionFeedbackRequest,
    db: Session = Depends(get_db),
):
    """Record HR upvote/downvote on a tailored interview question to guide future question generation."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    try:
        fb, questions = record_question_feedback(
            db,
            candidate=cand,
            question_id=question_id,
            rating=req.rating,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    insights = compute_flywheel_insights(db, jd_id=cand.jd_id)
    return {
        "ok": True,
        "feedback_id": fb.id,
        "questions": questions,
        "flywheel": insights,
    }


@app.put("/api/jds/{jd_id}/weights", dependencies=[Depends(require_api_auth)])
def update_jd_custom_weights(
    jd_id: str,
    req: JDWeightsUpdateRequest,
    db: Session = Depends(get_db),
):
    """Apply HR-confirmed 5-dimension weights to a JD and deterministically recalculate existing scores."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="岗位 JD 不存在")
    normalized = normalize_weights(req.weights)
    jd.custom_weights_json = json.dumps(normalized, ensure_ascii=False)
    db.commit()
    db.refresh(jd)
    recalculated_count = (
        _recalculate_jd_candidates_with_weights(db, jd, normalized) if req.recalculate_existing else 0
    )
    cnt = db.query(Candidate).filter(Candidate.jd_id == jd.id).count()
    return {
        "ok": True,
        "jd": _serialize_jd(jd, candidate_count=cnt),
        "flywheel": compute_flywheel_insights(db, jd_id=jd.id),
        "recalculated_count": recalculated_count,
    }


@app.delete("/api/jds/{jd_id}/weights", dependencies=[Depends(require_api_auth)])
def reset_jd_custom_weights(jd_id: str, db: Session = Depends(get_db)):
    """Reset a JD back to the default 5-dimension weighting scheme and immediately re-score candidates."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="岗位 JD 不存在")
    jd.custom_weights_json = "{}"
    db.commit()
    db.refresh(jd)
    default_weights, _ = get_jd_active_weights(jd)
    recalculated_count = _recalculate_jd_candidates_with_weights(db, jd, default_weights)
    cnt = db.query(Candidate).filter(Candidate.jd_id == jd.id).count()
    return {
        "ok": True,
        "jd": _serialize_jd(jd, candidate_count=cnt),
        "flywheel": compute_flywheel_insights(db, jd_id=jd.id),
        "recalculated_count": recalculated_count,
    }


@app.post("/api/candidates/{candidate_id}/rescreen", dependencies=[Depends(require_api_auth)])
def rescreen_candidate_with_flywheel(candidate_id: str, db: Session = Depends(get_db)):
    """Re-run Scenario-1 pipeline on an existing candidate using the latest Flywheel calibration memory & weights."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")

    parsed_jd = json.loads(jd.parsed_json or "{}")
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)
    result = run_screening_pipeline(
        candidate_id=cand.id,
        jd_id=jd.id,
        filename=cand.source_filename,
        raw_jd_text=jd.raw_text,
        parsed_jd=parsed_jd,
        raw_resume_text=cand.raw_text,
        calibration_memory=calibration_memory,
        custom_weights=custom_weights,
        flywheel_meta=flywheel_meta,
    )
    cand.parsed_json = json.dumps(result["parsed_resume"], ensure_ascii=False)
    cand.evaluation_json = json.dumps(result["evaluation"], ensure_ascii=False)
    cand.questions_json = json.dumps(result["questions"], ensure_ascii=False)
    cand.harness_trace_json = json.dumps(result.get("traces", []), ensure_ascii=False)
    cand.overall_score = float(result["evaluation"].get("overall_score", 0.0))
    cand.semantic_similarity = float(result["evaluation"].get("semantic_similarity", 0.0))
    cand.grounding_rate = float(result["evaluation"].get("grounding_rate", 1.0))
    cand.recommendation = result["evaluation"].get("recommendation", "待评估")
    db.commit()
    db.refresh(cand)
    schedule_live_bitable_upsert([cand.id], reason="飞轮记忆重筛")
    return {"ok": True, "candidate": _serialize_candidate(cand), "flywheel_meta": flywheel_meta}


# ============================================================
# 4. Scenario 2: AI Mock Interviewer Agent + Neural Voice TTS
# ============================================================

@app.get("/api/interview/personas", dependencies=[Depends(require_api_auth)])
def get_interview_personas():
    return {"personas": list_personas_public()}


@app.post("/api/interview/sessions", dependencies=[Depends(require_api_auth)])
def start_interview(req: InterviewStartRequest, db: Session = Depends(get_db)):
    jd = db.query(JobDescription).filter(JobDescription.id == req.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not jd or not cand:
        raise HTTPException(status_code=404, detail="岗位 JD 或候选人不存在")

    persona = INTERVIEWER_PERSONAS[req.persona_id]
    parsed_jd = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
    parsed_resume = ParsedResume.model_validate(json.loads(cand.parsed_json or "{}"))
    calibration_memory, _, flywheel_meta = build_calibration_memory_xml(db, jd.id)
    workbook_questions = normalize_workbook_questions(cand.questions_json)
    eff_max_turns = compute_effective_max_turns(workbook_questions, req.max_turns)

    opening, trace = generate_opening_turn(
        jd=parsed_jd,
        resume=parsed_resume,
        persona_id=req.persona_id,
        calibration_memory=calibration_memory,
        workbook_questions=workbook_questions,
    )

    init_traces = [trace.model_dump()]
    if flywheel_meta.get("active"):
        init_traces.insert(
            0,
            HarnessStepTrace(
                node="flywheel_interview_memory",
                status="success",
                latency_ms=2,
                retries=0,
                detail=(
                    f"已向模拟面试官注入本岗位团队用人偏好记忆"
                    f"（{flywheel_meta.get('calibration_count', 0)} 条校准偏好 · "
                    f"{flywheel_meta.get('question_feedback_count', 0)} 条好题风格）"
                ),
                timestamp=_iso_utc(datetime.now(timezone.utc)),
            ).model_dump(),
        )

    transcript = [
        {
            "role": "interviewer",
            "turn": 0,
            "content": opening.reply_text,
            "strategy_used": opening.strategy_used,
            "strategy_label": opening.strategy_label,
            "strategy_reason": opening.strategy_reason,
            "topic_covered": opening.topic_covered,
            "suggested_candidate_hints": opening.suggested_candidate_hints,
            "workbook_question_id": opening.workbook_question_id,
            "workbook_question_source": opening.workbook_question_source,
            "workbook_question_added_by": opening.workbook_question_added_by,
            "workbook_question_text": opening.workbook_question_text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ]
    state = {
        "consecutive_probes": 0,
        "topic_index": 0,
        "turn_analyses": [],
        "flywheel_active": bool(flywheel_meta.get("active")),
        "flywheel_signals": int(flywheel_meta.get("signal_count", 0)),
        "workbook_loaded_count": len(workbook_questions),
    }

    session = InterviewSession(
        jd_id=jd.id,
        candidate_id=cand.id,
        candidate_name=cand.name,
        persona_id=persona.id,
        persona_name=persona.name,
        status="active",
        current_turn=0,
        max_turns=eff_max_turns,
        invite_token=f"inv_{uuid.uuid4().hex[:16]}",
        transcript_json=json.dumps(transcript, ensure_ascii=False),
        state_json=json.dumps(state, ensure_ascii=False),
        harness_trace_json=json.dumps(init_traces, ensure_ascii=False),
    )
    if cand.pipeline_status in ("screened", "advance_interview"):
        cand.pipeline_status = "interviewing"
    db.add(session)
    db.commit()
    db.refresh(session)
    schedule_live_bitable_upsert([cand.id], reason="进入AI模拟面试")
    serialized = _serialize_session(session, jd_title=jd.title)
    return {
        "session": serialized,
        "invite_token": serialized["invite_token"],
        "invite_url": serialized["invite_url"],
        "invitation_text": serialized["invitation_text"],
    }


@app.post("/api/interview/sessions/quick-upload", dependencies=[Depends(require_api_auth)])
async def quick_upload_and_start_interview(
    jd_text: str = Form(""),
    jd_file: UploadFile | None = File(None),
    resume_file: UploadFile = File(...),
    persona_id: str = Form("warm_hr"),
    max_turns: int = Form(11),
    db: Session = Depends(get_db),
):
    """Scenario 2 standalone entrypoint: upload 1 JD + 1 Resume directly and start interviewing."""
    if persona_id not in INTERVIEWER_PERSONAS:
        raise HTTPException(status_code=400, detail="不支持的面试官人设")

    # Parse JD from file or pasted text
    if jd_file is not None and jd_file.filename:
        try:
            jd_doc = extract_document(jd_file.filename, await jd_file.read())
            final_jd_text = jd_doc.text
            jd_src = jd_doc.filename
        except DocumentParseError as exc:
            raise HTTPException(status_code=400, detail=f"JD 解析失败: {exc}") from exc
    elif jd_text.strip():
        final_jd_text = jd_text.strip()
        jd_src = "面试间直接输入"
    else:
        raise HTTPException(status_code=400, detail="请上传 JD 文件或粘贴 JD 文本")

    try:
        resume_bytes = await resume_file.read()
        resume_doc = extract_document(resume_file.filename or "resume.pdf", resume_bytes)
    except DocumentParseError as exc:
        raise HTTPException(status_code=400, detail=f"简历解析失败: {exc}") from exc

    parsed_jd, _ = parse_job_description(final_jd_text)
    jd = JobDescription(
        title=parsed_jd.title,
        department=parsed_jd.department,
        raw_text=final_jd_text,
        parsed_json=json.dumps(parsed_jd.model_dump(), ensure_ascii=False),
        source_filename=jd_src,
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)

    cand = _screen_single_resume(
        db,
        jd=jd,
        filename=resume_doc.filename,
        raw_resume_text=resume_doc.text,
        raw_bytes=resume_bytes,
    )
    req = InterviewStartRequest(jd_id=jd.id, candidate_id=cand.id, persona_id=persona_id, max_turns=max_turns)  # type: ignore[arg-type]
    return start_interview(req, db)


@app.get("/api/interview/sessions", dependencies=[Depends(require_api_auth)])
def list_interview_sessions(db: Session = Depends(get_db)):
    rows = db.query(InterviewSession).order_by(InterviewSession.created_at.desc()).all()
    backfilled = False
    for s in rows:
        if s.status == "active" and not (getattr(s, "invite_token", "") or "").strip():
            s.invite_token = f"inv_{uuid.uuid4().hex[:16]}"
            backfilled = True
    if backfilled:
        db.commit()
    jd_map = {j.id: j.title for j in db.query(JobDescription).all()}
    return {"items": [_serialize_session(s, jd_title=jd_map.get(s.jd_id, "")) for s in rows]}


@app.get("/api/interview/sessions/{session_id}", dependencies=[Depends(require_api_auth)])
def get_interview_session(session_id: str, db: Session = Depends(get_db)):
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    if session.status == "active" and not (getattr(session, "invite_token", "") or "").strip():
        session.invite_token = f"inv_{uuid.uuid4().hex[:16]}"
        db.commit()
        db.refresh(session)
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    return {"session": _serialize_session(session, jd_title=jd.title if jd else "")}


@app.post("/api/interview/sessions/{session_id}/message", dependencies=[Depends(require_api_auth)])
def send_interview_message(
    session_id: str,
    req: InterviewMessageRequest,
    db: Session = Depends(get_db),
):
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    if session.status == "completed":
        raise HTTPException(status_code=400, detail="该场面试已结束并生成评估报告")

    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        raise HTTPException(status_code=404, detail="关联岗位或候选人记录缺失")

    transcript: list[dict[str, Any]] = json.loads(session.transcript_json or "[]")
    state: dict[str, Any] = json.loads(session.state_json or "{}")
    traces: list[dict[str, Any]] = json.loads(session.harness_trace_json or "[]")
    eval_data = json.loads(cand.evaluation_json or "{}")
    calibration_memory, _, flywheel_meta = build_calibration_memory_xml(db, jd.id)

    next_turn = session.current_turn + 1
    transcript.append(
        {
            "role": "candidate",
            "turn": next_turn,
            "content": req.message.strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    turn_result = run_interview_turn(
        persona_id=session.persona_id,
        parsed_jd=json.loads(jd.parsed_json or "{}"),
        parsed_resume=json.loads(cand.parsed_json or "{}"),
        screening_red_flags=eval_data.get("red_flags", []),
        workbook_questions=normalize_workbook_questions(cand.questions_json),
        transcript=transcript,
        candidate_message=req.message.strip(),
        turn_index=next_turn,
        max_turns=session.max_turns,
        consecutive_probes=int(state.get("consecutive_probes", 0)),
        topic_index=int(state.get("topic_index", 0)),
        clarification_count=int(state.get("clarification_count", 0)),
        consecutive_clarifications=int(state.get("consecutive_clarifications", 0)),
        calibration_memory=calibration_memory,
        flywheel_meta=flywheel_meta,
    )

    analysis = turn_result["analysis"]
    reply = turn_result["reply"]
    traces.extend(turn_result.get("traces", []))

    transcript.append(
        {
            "role": "interviewer",
            "turn": next_turn,
            "content": reply["reply_text"],
            "strategy_used": reply["strategy_used"],
            "strategy_label": reply["strategy_label"],
            "strategy_reason": reply.get("strategy_reason", ""),
            "topic_covered": reply.get("topic_covered", ""),
            "suggested_candidate_hints": reply.get("suggested_candidate_hints", []),
            "workbook_question_id": reply.get("workbook_question_id"),
            "workbook_question_source": reply.get("workbook_question_source", ""),
            "workbook_question_added_by": reply.get("workbook_question_added_by", ""),
            "workbook_question_text": reply.get("workbook_question_text", ""),
            "anomaly_type": reply.get("anomaly_type", ""),
            "anomaly_evidence": reply.get("anomaly_evidence", ""),
            "analysis_snapshot": analysis,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    turn_analyses = list(state.get("turn_analyses", [])) + [analysis]
    state["consecutive_probes"] = turn_result.get("consecutive_probes", 0)
    state["topic_index"] = turn_result.get("topic_index", 0)
    state["clarification_count"] = int(turn_result.get("clarification_count", state.get("clarification_count", 0)))
    state["consecutive_clarifications"] = int(turn_result.get("consecutive_clarifications", 0))
    state["turn_analyses"] = turn_analyses
    state["flywheel_active"] = bool(flywheel_meta.get("active"))
    state["flywheel_signals"] = int(flywheel_meta.get("signal_count", 0))

    max_turns_delta = int(turn_result.get("max_turns_delta", 0))
    if max_turns_delta > 0 and session.max_turns < 14:
        session.max_turns = min(14, session.max_turns + max_turns_delta)

    session.current_turn = next_turn
    session.transcript_json = json.dumps(transcript, ensure_ascii=False)
    session.state_json = json.dumps(state, ensure_ascii=False)
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    # Auto-complete & generate report if Agent chose wrap_up
    if reply["strategy_used"] == "wrap_up":
        parsed_jd_obj = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
        parsed_res_obj = ParsedResume.model_validate(json.loads(cand.parsed_json or "{}"))
        report, rep_trace = generate_final_interview_report(
            jd=parsed_jd_obj,
            resume=parsed_res_obj,
            persona_id=session.persona_id,
            transcript=transcript,
            turn_analyses=turn_analyses,
        )
        traces.append(rep_trace.model_dump())
        report_dict = report.model_dump()
        if should_generate_second_round_questions(report_dict):
            try:
                r2_qs, r2_trace = generate_second_round_questions_from_interview(
                    jd=parsed_jd_obj,
                    resume=parsed_res_obj,
                    report=report_dict,
                    transcript=transcript,
                    calibration_memory=calibration_memory,
                )
                state["second_round_questions"] = r2_qs
                traces.append(r2_trace.model_dump())
            except Exception:
                pass
        session.status = "completed"
        session.completed_at = datetime.now(timezone.utc)
        session.report_json = json.dumps(report_dict, ensure_ascii=False)
        session.state_json = json.dumps(state, ensure_ascii=False)
        session.overall_score = report.overall_score
        session.recommendation = report.hiring_recommendation
        session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    db.commit()
    db.refresh(session)
    if reply["strategy_used"] == "wrap_up":
        if settings.is_feishu_app_configured and not (session.transcript_doc_url or "").strip():
            try:
                create_feishu_transcript_doc_via_openapi(
                    db,
                    session=session,
                    candidate=cand,
                    jd=jd,
                    sync_bitable=False,
                )
            except Exception:
                pass
        schedule_live_bitable_upsert([cand.id], reason="AI模拟面试出分")
    return {"session": _serialize_session(session, jd_title=jd.title), "latest_analysis": analysis}


@app.post("/api/interview/sessions/{session_id}/end", dependencies=[Depends(require_api_auth)])
def end_interview_and_generate_report(session_id: str, db: Session = Depends(get_db)):
    """Manually end an active interview early and immediately compile the evaluation report."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    if session.status == "completed" and session.report_json and session.report_json != "{}":
        return {"session": _serialize_session(session, jd_title=jd.title if jd else "")}

    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        raise HTTPException(status_code=404, detail="关联岗位或候选人记录缺失")

    transcript = json.loads(session.transcript_json or "[]")
    state = json.loads(session.state_json or "{}")
    traces = json.loads(session.harness_trace_json or "[]")
    candidate_turn_count = sum(
        1 for item in transcript if item.get("role") == "candidate" and str(item.get("content", "")).strip()
    )
    if candidate_turn_count == 0:
        raise HTTPException(status_code=400, detail="请至少完成 1 轮候选人回答后再结束面试")

    parsed_jd_obj = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
    parsed_res_obj = ParsedResume.model_validate(json.loads(cand.parsed_json or "{}"))
    report, rep_trace = generate_final_interview_report(
        jd=parsed_jd_obj,
        resume=parsed_res_obj,
        persona_id=session.persona_id,
        transcript=transcript,
        turn_analyses=state.get("turn_analyses", []),
    )
    traces.append(rep_trace.model_dump())
    report_dict = report.model_dump()
    if should_generate_second_round_questions(report_dict):
        try:
            cal_mem, _, _ = build_calibration_memory_xml(db, jd.id)
            r2_qs, r2_trace = generate_second_round_questions_from_interview(
                jd=parsed_jd_obj,
                resume=parsed_res_obj,
                report=report_dict,
                transcript=transcript,
                calibration_memory=cal_mem,
            )
            state["second_round_questions"] = r2_qs
            traces.append(r2_trace.model_dump())
        except Exception:
            pass

    session.status = "completed"
    session.completed_at = datetime.now(timezone.utc)
    session.report_json = json.dumps(report_dict, ensure_ascii=False)
    session.state_json = json.dumps(state, ensure_ascii=False)
    session.overall_score = report.overall_score
    session.recommendation = report.hiring_recommendation
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)
    db.commit()
    db.refresh(session)
    if settings.is_feishu_app_configured and not (session.transcript_doc_url or "").strip():
        try:
            create_feishu_transcript_doc_via_openapi(
                db,
                session=session,
                candidate=cand,
                jd=jd,
                sync_bitable=False,
            )
        except Exception:
            pass
    schedule_live_bitable_upsert([cand.id], reason="AI模拟面试报告生成")
    return {"session": _serialize_session(session, jd_title=jd.title)}


@app.post("/api/interview/sessions/{session_id}/second-round-questions", dependencies=[Depends(require_api_auth)])
def generate_session_second_round_questions(session_id: str, db: Session = Depends(get_db)):
    """Generate or refresh 10 tailored 2nd-round human interviewer questions based on Round-1 AI interview outcomes."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    if session.status != "completed" or not session.report_json or session.report_json == "{}":
        raise HTTPException(status_code=400, detail="请先完成本场 AI 初面并生成初面评估报告后再生成复试建议面试题")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        raise HTTPException(status_code=404, detail="关联岗位或候选人记录缺失")

    transcript = json.loads(session.transcript_json or "[]")
    state = json.loads(session.state_json or "{}")
    traces = json.loads(session.harness_trace_json or "[]")
    report_dict = json.loads(session.report_json or "{}")
    cal_mem, _, _ = build_calibration_memory_xml(db, jd.id)

    r2_qs, r2_trace = generate_second_round_questions_from_interview(
        jd=ParsedJD.model_validate(json.loads(jd.parsed_json or "{}")),
        resume=ParsedResume.model_validate(json.loads(cand.parsed_json or "{}")),
        report=report_dict,
        transcript=transcript,
        calibration_memory=cal_mem,
    )
    state["second_round_questions"] = r2_qs
    traces.append(r2_trace.model_dump())
    session.state_json = json.dumps(state, ensure_ascii=False)
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)
    db.commit()
    db.refresh(session)
    return {
        "ok": True,
        "question_count": len(r2_qs),
        "second_round_questions": r2_qs,
        "session": _serialize_session(session, jd_title=jd.title),
    }


@app.post("/api/interview/sessions/{session_id}/resume", dependencies=[Depends(require_api_auth)])
def resume_incomplete_interview(session_id: str, db: Session = Depends(get_db)):
    """Re-open an early-ended interview whose evidence coverage is incomplete so HR can collect more turns."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    if session.status == "active":
        return {"ok": True, "session": _serialize_session(session, jd_title=jd.title if jd else "")}

    report = json.loads(session.report_json or "{}") if session.report_json else {}
    if report.get("coverage_status") == "complete":
        raise HTTPException(status_code=400, detail="该场面试已形成完整评估报告，无需重复续面，可开启新一场模拟面试")

    session.status = "active"
    session.completed_at = None
    session.report_json = "{}"
    if session.max_turns <= session.current_turn:
        session.max_turns = min(14, session.current_turn + 3)
    db.commit()
    db.refresh(session)
    schedule_live_bitable_upsert([session.candidate_id], reason="模拟面试续面中")
    return {"ok": True, "session": _serialize_session(session, jd_title=jd.title if jd else "")}


@app.get("/api/interview/sessions/{session_id}/transcript.md", dependencies=[Depends(require_api_auth)])
def export_interview_transcript_markdown(
    session_id: str,
    download: bool = Query(False),
    db: Session = Depends(get_db),
):
    """Return or download the complete verbatim AI interview transcript & evaluation report in Markdown."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="关联候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    md = build_interview_transcript_markdown(session, cand, jd)
    headers: dict[str, str] = {}
    if download:
        safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", cand.name or "候选人").strip("_") or "候选人"
        fname = f"{safe_name}_AI初面完整文字稿.md"
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(fname)}"
    return PlainTextResponse(md, media_type="text/markdown; charset=utf-8", headers=headers)


@app.post("/api/interview/sessions/{session_id}/transcript-doc", dependencies=[Depends(require_api_auth)])
def create_interview_transcript_feishu_doc(
    session_id: str,
    db: Session = Depends(get_db),
):
    """Create or refresh a dedicated Feishu Cloud Doc for this interview session's full verbatim transcript."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="关联候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    res = create_feishu_transcript_doc_via_openapi(
        db,
        session=session,
        candidate=cand,
        jd=jd,
        sync_bitable=True,
    )
    return {
        "ok": bool(res.get("ok")),
        "doc_url": session.transcript_doc_url or res.get("doc_url", ""),
        "mode": res.get("mode", "simulated"),
        "detail": res.get("detail") or res.get("error") or "",
        "session": _serialize_session(session, jd_title=jd.title if jd else ""),
    }


@app.post("/api/tts/synthesize", dependencies=[Depends(require_api_auth)])
async def tts_synthesize(req: TTSRequest):
    mp3_path = await synthesize_speech_mp3(req.text, req.persona_id)
    if mp3_path is None or not mp3_path.exists():
        # Signal frontend cleanly to use browser Web Speech API
        return Response(status_code=204)
    return FileResponse(str(mp3_path), media_type="audio/mpeg", filename="interviewer.mp3")


@app.post("/api/asr/transcribe", dependencies=[Depends(require_api_auth)])
async def asr_transcribe(file: UploadFile = File(...)):
    """Server-side Speech-to-Text for HR's built-in AI Mock Interviewer (16kHz PCM WAV)."""
    audio_bytes = await file.read()
    res = transcribe_audio_bytes(
        audio_bytes,
        filename=file.filename or "speech.wav",
        content_type=file.content_type or "audio/wav",
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("error") or "语音识别失败"))
    return res


# ============================================================
# 4b. Plan A: Standalone Candidate AI First-Round Interview Portal
# ============================================================

@app.post("/api/interview/invites", dependencies=[Depends(require_api_auth)])
def create_interview_invite(
    req: InterviewInviteCreateRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """HR creates an isolated, token-scoped AI First-Round Interview invite link for a candidate."""
    base_url = (req.public_base_url or "").strip()
    if not base_url:
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        if origin.startswith(("http://", "https://")):
            base_url = origin
    res = create_candidate_ai_invite(
        db,
        candidate_id=req.candidate_id,
        persona_id=req.persona_id,
        max_turns=req.max_turns,
        force_new=req.force_new,
        notify_feishu_chat=req.notify_feishu_chat,
        chat_id=req.chat_id,
        public_base_url=base_url,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=str(res.get("error") or "生成 AI 初面邀请失败"))
    return res


@app.get("/api/public/interview/{invite_token}")
def get_public_candidate_interview(invite_token: str, db: Session = Depends(get_db)):
    """Token-scoped public endpoint for the isolated candidate AI interview portal (zero HR admin exposure)."""
    session = db.query(InterviewSession).filter(InterviewSession.invite_token == invite_token).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试邀请链接无效或已失效")
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    return {"ok": True, "session": serialize_public_interview_session(session, jd)}


@app.post("/api/public/interview/{invite_token}/message")
def send_public_candidate_message(
    invite_token: str,
    req: InterviewMessageRequest,
    db: Session = Depends(get_db),
):
    """Submit one candidate answer on the isolated portal; auto-generates report & pushes to HR Feishu DM on finish."""
    res = process_public_candidate_turn(db, invite_token=invite_token, message=req.message)
    if not res.get("ok"):
        raise HTTPException(status_code=int(res.get("status_code") or 400), detail=str(res.get("error") or "提交回答失败"))
    return res


@app.post("/api/public/interview/{invite_token}/finish")
def finish_public_candidate_session(invite_token: str, db: Session = Depends(get_db)):
    """Allow candidate to submit & wrap up the AI interview early; compiles report & pushes to HR Feishu DM."""
    res = finish_public_candidate_interview(db, invite_token=invite_token)
    if not res.get("ok"):
        raise HTTPException(status_code=int(res.get("status_code") or 400), detail=str(res.get("error") or "提交结束失败"))
    return res


@app.post("/api/public/interview/{invite_token}/tts")
async def synthesize_public_candidate_tts(
    invite_token: str,
    req: TTSRequest,
    db: Session = Depends(get_db),
):
    """Token-scoped TTS endpoint for the standalone candidate interview room (does not require HR API token)."""
    session = db.query(InterviewSession).filter(InterviewSession.invite_token == invite_token).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试邀请链接无效")
    mp3_path = await synthesize_speech_mp3(req.text, session.persona_id or req.persona_id)
    if mp3_path is None or not mp3_path.exists():
        return Response(status_code=204)
    return FileResponse(str(mp3_path), media_type="audio/mpeg", filename="interviewer.mp3")


@app.post("/api/public/interview/{invite_token}/asr")
async def transcribe_public_candidate_asr(
    invite_token: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Token-scoped server-side ASR endpoint for the standalone candidate AI interview room."""
    session = db.query(InterviewSession).filter(InterviewSession.invite_token == invite_token).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试邀请链接无效")
    if session.status == "completed":
        raise HTTPException(status_code=400, detail="本场面试已结束")
    audio_bytes = await file.read()
    res = transcribe_audio_bytes(
        audio_bytes,
        filename=file.filename or "speech.wav",
        content_type=file.content_type or "audio/wav",
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("error") or "语音识别失败"))
    return res


# ============================================================
# 5. Bonus: Feishu (Lark) Deep Enterprise Integration
# ============================================================

@app.get("/api/feishu/status", dependencies=[Depends(require_api_auth)])
def feishu_status(db: Session = Depends(get_db)):
    logs = db.query(FeishuEventLog).order_by(FeishuEventLog.created_at.desc()).limit(30).all()
    candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    jds_obj_map = {j.id: j for j in db.query(JobDescription).all()}
    active_jd = resolve_feishu_active_jd(db)

    bitable_rows = []
    for c in candidates:
        ev = json.loads(c.evaluation_json or "{}")
        act = compute_candidate_activity(c)
        jd_obj = jds_obj_map.get(c.jd_id)
        jd_st = (jd_obj.status or "active") if jd_obj else "active"
        bitable_rows.append(
            {
                "candidate_id": c.id,
                "record_id": c.feishu_record_id or "待同步",
                "feishu_doc_url": c.feishu_doc_url or "",
        "feishu_resume_url": getattr(c, "feishu_resume_url", "") or "",
                "feishu_doc_token": c.feishu_doc_token or "",
                "name": c.name,
                "source_filename": c.source_filename,
                "jd_id": c.jd_id,
                "job_title": jd_obj.title if jd_obj else "",
                "jd_status": jd_st,
                "jd_status_label": JD_STATUS_LABELS.get(jd_st, "招聘中"),
                "overall_score": c.overall_score,
                "score_scale": "0-10",
                "grounding_rate": int(round(c.grounding_rate * 100)),
                "recommendation": c.recommendation,
                "pipeline_status": c.pipeline_status,
                "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                "activity_state": act["activity_state"],
                "activity_label": act["activity_label"],
                "remaining_days": act["remaining_days"],
                "matched_skills": ev.get("matched_skills", [])[:5],
                "synced": bool(c.feishu_record_id),
            }
        )

    bitable_url = (
        f"https://feishu.cn/base/{settings.feishu_bitable_app_token.strip()}?table={settings.feishu_bitable_table_id.strip()}"
        if settings.is_feishu_bitable_configured
        else ""
    )

    return {
        "app_configured": settings.is_feishu_app_configured,
        "app_bot_live": settings.is_feishu_app_bot_ready,
        "default_chat_id": settings.feishu_default_chat_id.strip(),
        "ws_status": feishu_ws_manager.get_status(),
        "active_jd_id": settings.feishu_active_jd_id.strip(),
        "active_jd_locked": bool(settings.feishu_active_jd_id.strip()),
        "active_jd_title": active_jd.title if (settings.feishu_active_jd_id.strip() and active_jd) else "自动匹配多岗并反问确认",
        "auto_doc_on_advance": settings.feishu_auto_doc_on_advance,
        "auto_sync_bitable": settings.feishu_auto_sync_bitable,
        "bitable_url": bitable_url,
        "calendar_id": settings.feishu_calendar_id.strip(),
        "memories": list_agent_memories(db, limit=15),
        "webhook_live": settings.is_feishu_webhook_configured,
        "bitable_live": settings.is_feishu_bitable_configured,
        "verification_configured": settings.is_feishu_verification_configured,
        "allow_live_cli_writes": settings.enable_live_feishu_cli_writes,
        "mode": (
            "live_app_bot"
            if settings.is_feishu_app_bot_ready
            else ("live" if (settings.is_feishu_app_configured or settings.is_feishu_webhook_configured or settings.is_feishu_bitable_configured) else "interactive_sandbox")
        ),
        "bitable_rows": bitable_rows,
        "logs": [_serialize_feishu_log(l) for l in logs],
    }


@app.get("/api/feishu/chats", dependencies=[Depends(require_api_auth)])
def feishu_list_chats():
    """Fetch real Feishu group chats the Enterprise App Bot has joined."""
    return list_bot_chats()


@app.post("/api/feishu/test-connection", dependencies=[Depends(require_api_auth)])
def feishu_test_connection():
    """Verify Feishu Enterprise Custom App credentials, bot activation, and joined groups."""
    res = test_feishu_app_connection()
    res["ws_status"] = feishu_ws_manager.get_status()
    return res


@app.post("/api/feishu/ws/restart", dependencies=[Depends(require_api_auth)])
def feishu_ws_restart():
    """Start or restart the official `lark-oapi` WebSocket Long Connection background worker."""
    return {"ok": True, "ws_status": feishu_ws_manager.restart()}


@app.post("/api/feishu/bitable/bootstrap", dependencies=[Depends(require_api_auth)])
def feishu_bitable_bootstrap(req: FeishuBitableBootstrapRequest, db: Session = Depends(get_db)):
    """One-click create OR initialize/verify all 14 standard columns in Feishu Bitable."""
    return bootstrap_bitable_table(
        db,
        app_token=req.app_token,
        table_id=req.table_id,
        name=req.name,
        folder_token=req.folder_token,
    )


@app.post("/api/feishu/docs/create", dependencies=[Depends(require_api_auth)])
def feishu_create_doc_openapi(req: FeishuDocCreateRequest, db: Session = Depends(get_db)):
    """Create a Feishu Cloud Doc interview workbook directly via Open API (`docx/v1`) and persist URL."""
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    return create_feishu_doc_via_openapi(
        db,
        candidate=cand,
        jd=jd,
        folder_token=req.folder_token,
        sync_bitable=req.sync_bitable,
        notify_chat=req.notify_chat,
        chat_id=req.chat_id,
    )


@app.put("/api/feishu/active-jd", dependencies=[Depends(require_api_auth)])
def feishu_set_active_jd(req: FeishuActiveJDRequest, db: Session = Depends(get_db)):
    """Set & persist the default target JD used when resumes are dropped directly into Feishu groups."""
    if req.jd_id.strip():
        jd = db.query(JobDescription).filter(JobDescription.id == req.jd_id.strip()).first()
        if not jd:
            raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
        if (jd.status or "active") != "active":
            raise HTTPException(status_code=400, detail="该岗位当前已暂停或已招满结束，请先重新开启招聘后再设为默认筛岗岗位")
        settings.feishu_active_jd_id = jd.id
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": jd.id})
        except Exception:
            pass
        return {"ok": True, "active_jd_id": jd.id, "active_jd_title": jd.title}
    settings.feishu_active_jd_id = ""
    try:
        persist_env_values({"FEISHU_ACTIVE_JD_ID": ""})
    except Exception:
        pass
    jd = resolve_feishu_active_jd(db)
    return {"ok": True, "active_jd_id": jd.id if jd else "", "active_jd_title": jd.title if jd else ""}


@app.post("/api/feishu/sandbox/receive-resume", dependencies=[Depends(require_api_auth)])
def feishu_sandbox_receive_resume(req: FeishuSandboxResumeDropRequest, db: Session = Depends(get_db)):
    """Simulate dropping a PDF/DOCX resume directly into a Feishu recruiting group -> LangGraph -> Card 2.0 -> Bitable."""
    ensure_sample_files_generated()
    chosen_name = req.sample_filename.strip()
    if not chosen_name:
        chosen_name = SAMPLE_RESUMES[-1]["filename"]
    file_path = (SAMPLE_RESUME_DIR / Path(chosen_name).name).resolve()
    try:
        file_path.relative_to(SAMPLE_RESUME_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="非法的样本文件名") from exc
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"未找到示例简历文件：{chosen_name}")

    return process_incoming_feishu_resume_file(
        db,
        filename=file_path.name,
        raw_bytes=file_path.read_bytes(),
        jd_id=req.jd_id,
        chat_id=settings.feishu_default_chat_id.strip(),
        operator=req.operator,
        mode="live" if settings.is_feishu_app_bot_ready else "simulated",
    )


@app.post("/api/feishu/push-screening", dependencies=[Depends(require_api_auth)])
def feishu_push_screening(req: FeishuPushRequest, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")

    ensure_candidate_feishu_resume_url(db, cand)
    eval_data = json.loads(cand.evaluation_json or "{}")
    questions = json.loads(cand.questions_json or "[]")
    card_payload = build_screening_card(cand, jd, eval_data, len(questions))

    card_log = push_interactive_card(
        db,
        event_type="screening_card",
        title=f"简历初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
        candidate_id=cand.id,
        payload=card_payload,
        chat_id=req.chat_id,
    )
    bitable_log = sync_candidate_to_bitable(db, cand, jd) if req.sync_bitable else None

    return {
        "ok": True,
        "mode": card_log.mode,
        "card_log": _serialize_feishu_log(card_log),
        "bitable_log": _serialize_feishu_log(bitable_log) if bitable_log else None,
    }


def _resolve_default_hr_open_id(db: Session) -> str:
    """Best-effort lookup of HR's Feishu open_id from recent callbacks/agent logs so Web UI bookings invite HR's calendar."""
    recent = (
        db.query(FeishuEventLog)
        .filter(FeishuEventLog.event_type.in_(["card_callback", "feishu_agent", "im_chatops"]))
        .order_by(FeishuEventLog.created_at.desc())
        .limit(15)
        .all()
    )
    for row in recent:
        for blob in (row.payload_json or "", row.response_json or ""):
            m = re.search(r"ou_[a-zA-Z0-9]{10,}", blob)
            if m:
                return m.group(0)
    return ""


@app.get("/api/feishu/meetings/slots", dependencies=[Depends(require_api_auth)])
def feishu_meeting_slots(
    duration_minutes: int = Query(default=60, ge=15, le=240),
    max_slots: int = Query(default=4, ge=1, le=8),
    db: Session = Depends(get_db),
):
    """Query recommended conflict-free Feishu interview slots for the Web UI booking modal."""
    hr_open_id = _resolve_default_hr_open_id(db) if settings.is_feishu_app_configured else ""
    slots = _compute_quick_interview_slots(
        db,
        user_open_id=hr_open_id,
        duration_minutes=duration_minutes,
        max_slots=max_slots,
    )
    return {
        "ok": True,
        "mode": "live" if settings.is_feishu_app_configured else "simulated",
        "slots": slots,
        "duration_minutes": duration_minutes,
    }


@app.post("/api/feishu/meetings/book", dependencies=[Depends(require_api_auth)])
def feishu_book_meeting(req: FeishuBookMeetingRequest, db: Session = Depends(get_db)):
    """Create a real Feishu Calendar + Video Meeting (`https://vc.feishu.cn/j/...`) from the Web UI,
    advance candidate status, sync Bitable, and optionally push the confirmation card to Feishu DM."""
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")

    hr_open_id = _resolve_default_hr_open_id(db) if settings.is_feishu_app_configured else ""
    normalized_start = req.start_time.strip().replace("T", " ")[:16]
    normalized_end = req.end_time.strip().replace("T", " ")[:16] if req.end_time.strip() else ""

    res = create_feishu_interview_event(
        db,
        candidate=cand,
        jd=jd,
        start_str=normalized_start,
        end_str=normalized_end,
        duration_minutes=req.duration_minutes,
        organizer_open_id=hr_open_id,
        interviewer_name=req.interviewer_name.strip() or "面试官",
        auto_create_doc=True,
        notes=req.notes.strip(),
        check_conflict=req.check_conflict,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=str(res.get("message") or "预约飞书面试会议失败"))

    vc_url = str(res.get("vc_url") or "").strip()
    meeting_no = _format_vc_meeting_no(vc_url)
    start_fmt = str(res.get("start_time") or normalized_start)
    end_fmt = str(res.get("end_time") or normalized_end)

    invite_lines = [
        f"【面试邀请】{cand.name} 您好！诚邀您参加「{jd.title}」线上面试。",
        f"• 面试时间：{start_fmt} ~ {end_fmt}（北京时间）",
        "• 面试方式：飞书视频会议",
    ]
    if vc_url:
        invite_lines.append(f"• 入会链接：{vc_url}" + (f"（会议号：{meeting_no}）" if meeting_no else ""))
    invite_lines.append("请提前 5 分钟点击链接入会，期待与您交流！")
    invitation_text = "\n".join(invite_lines)

    feishu_card_sent = False
    target_chat = (req.chat_id or settings.feishu_default_chat_id or "").strip()
    if req.notify_feishu_chat and settings.is_feishu_app_configured and target_chat:
        try:
            booked_card = build_interview_booked_card(cand, jd, res)
            send_res = send_im_message(target_chat, card=booked_card)
            feishu_card_sent = bool(send_res.get("ok"))
        except Exception:
            feishu_card_sent = False

    return {
        **res,
        "meeting_no": meeting_no,
        "invitation_text": invitation_text,
        "feishu_card_sent": feishu_card_sent,
        "candidate": _serialize_candidate(cand),
    }


@app.post("/api/feishu/push-interview", dependencies=[Depends(require_api_auth)])
def feishu_push_interview(req: FeishuPushRequest, db: Session = Depends(get_db)):
    if not req.session_id:
        raise HTTPException(status_code=400, detail="请提供 session_id")
    session = db.query(InterviewSession).filter(InterviewSession.id == req.session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    if not cand or not jd:
        raise HTTPException(status_code=404, detail="候选人或岗位不存在")

    report = json.loads(session.report_json or "{}")
    if not report:
        raise HTTPException(status_code=400, detail="面试尚未生成评估报告")

    card_payload = build_interview_report_card(session, cand, jd, report)
    report_is_complete = report.get("coverage_status") == "complete"
    report_title = (
        f"AI 面试评估报告卡片 · {cand.name}（{session.overall_score:.1f} / 10）"
        if report_is_complete
        else f"AI 面试初步记录卡片 · {cand.name}（待补充证据）"
    )
    card_log = push_interactive_card(
        db,
        event_type="interview_card",
        title=report_title,
        candidate_id=cand.id,
        session_id=session.id,
        payload=card_payload,
        chat_id=req.chat_id,
    )
    bitable_log = (
        sync_candidate_to_bitable(
            db,
            cand,
            jd,
            interview_score=session.overall_score if report_is_complete else None,
            interview_coverage_status=report.get("coverage_status", "insufficient"),
        )
        if req.sync_bitable
        else None
    )
    return {
        "ok": True,
        "mode": card_log.mode,
        "card_log": _serialize_feishu_log(card_log),
        "bitable_log": _serialize_feishu_log(bitable_log) if bitable_log else None,
    }


@app.post("/api/feishu/sync-bitable", dependencies=[Depends(require_api_auth)])
def feishu_sync_bitable(req: FeishuPushRequest, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    latest_session = (
        db.query(InterviewSession)
        .filter(InterviewSession.candidate_id == cand.id, InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .first()
    )
    log = sync_candidate_to_bitable(
        db,
        cand,
        jd,
        interview_score=latest_session.overall_score if latest_session else None,
    )
    return {"ok": True, "log": _serialize_feishu_log(log)}


@app.post("/api/feishu/sync-bitable-all", dependencies=[Depends(require_api_auth)])
def feishu_sync_bitable_all(db: Session = Depends(get_db)):
    """Batch-sync all candidates into Feishu Bitable in 1-2 requests via batch_create/batch_update."""
    return sync_all_candidates_to_bitable(db)


@app.post("/api/feishu/sandbox/card-action", dependencies=[Depends(require_api_auth)])
def feishu_sandbox_card_action(req: FeishuSandboxActionRequest, db: Session = Depends(get_db)):
    """Authenticated UI sandbox endpoint for simulating interactive approval card button clicks."""
    return handle_card_callback(
        db,
        {
            "operator": req.operator,
            "action": {
                "value": {
                    "action": req.action,
                    "candidate_id": req.candidate_id,
                    "session_id": req.session_id,
                    "pending_id": req.pending_id,
                    "jd_id": req.jd_id,
                    "decision_stage": req.decision_stage,
                }
            },
        },
    )


@app.post("/api/feishu/webhook/card")
async def feishu_card_webhook(request: Request, db: Session = Depends(get_db)):
    """Official Feishu Interactive Card Callback endpoint with Verification Token enforcement."""
    body = await request.json()
    verify_feishu_callback_origin(body, request)
    return handle_card_callback(db, body)


@app.post("/api/feishu/webhook/event")
async def feishu_event_webhook(request: Request, db: Session = Depends(get_db)):
    """Official Feishu Bot Event Subscription endpoint with Verification Token enforcement,
    real IM reply dispatch, file-drop resume screening, and `event_id` deduplication."""
    body = await request.json()
    verify_feishu_callback_origin(body, request)
    if "challenge" in body:
        return {"challenge": body["challenge"]}
    if body.get("event", {}).get("message"):
        return dispatch_feishu_im_message_payload(
            body,
            mode="live" if settings.is_feishu_app_configured else "simulated",
        )
    text = body.get("text", "")
    return handle_chatops_command(db, text or "/帮助", operator="飞书群成员")


@app.post("/api/feishu/chatops/simulate", dependencies=[Depends(require_api_auth)])
def feishu_chatops_simulate(req: FeishuChatOpsRequest, db: Session = Depends(get_db)):
    """Execute either legacy slash ChatOps commands or the natural-language Feishu Hiring Copilot Agent."""
    if req.reset_memory:
        clear_chat_memory(req.chat_id or f"op:{req.operator}")
    cleaned = re.sub(r"<at\b[^>]*>.*?</at>", " ", req.text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"@_user_\d+", " ", cleaned).replace("@HirePilot", " ").replace("@招聘助手", " ").strip()
    legacy_prefixes = ("/", "统计", "漏斗", "概况", "高分", "推荐", "岗位列表", "切换岗位", "搜人", "题本", "推进", "淘汰")
    if (
        cleaned.startswith(legacy_prefixes)
        or cleaned.lower() in ("", "帮助", "help", "你好", "您好", "hi", "hello", "在吗", "开始", "菜单")
    ):
        return handle_chatops_command(db, req.text, operator=req.operator, chat_id=req.chat_id)
    return run_feishu_copilot_agent(
        db,
        req.text,
        operator=req.operator,
        chat_id=req.chat_id or settings.feishu_default_chat_id.strip(),
        mode="live" if settings.is_feishu_app_configured else "simulated",
    )


@app.post("/api/feishu/agent/chat", dependencies=[Depends(require_api_auth)])
def feishu_agent_chat(req: FeishuAgentChatRequest, db: Session = Depends(get_db)):
    """Direct entrypoint for the multi-turn natural-language Feishu Hiring Copilot Agent."""
    chat_key = req.chat_id or settings.feishu_default_chat_id.strip() or f"op:{req.operator}"
    if req.reset_memory:
        clear_chat_memory(chat_key)
    return run_feishu_copilot_agent(
        db,
        req.text,
        operator=req.operator,
        chat_id=req.chat_id or settings.feishu_default_chat_id.strip(),
        mode="live" if settings.is_feishu_app_configured else "simulated",
    )


@app.get("/api/feishu/calendar/events", dependencies=[Depends(require_api_auth)])
def feishu_calendar_events(days_ahead: int = 7, db: Session = Depends(get_db)):
    """List upcoming HirePilot interview events via Feishu Calendar v4 Open API."""
    return list_feishu_calendar_events(db, days_ahead=days_ahead)


@app.get("/api/feishu/memories", dependencies=[Depends(require_api_auth)])
def feishu_list_memories(jd_id: str = "", category: str = "", db: Session = Depends(get_db)):
    """List persistent long-term HR/organization preference memories stored for Feishu Copilot & Flywheel."""
    return {"ok": True, "items": list_agent_memories(db, jd_id=jd_id, category=category, limit=30)}


@app.delete("/api/feishu/memories/{memory_id}", dependencies=[Depends(require_api_auth)])
def feishu_delete_memory(memory_id: str, db: Session = Depends(get_db)):
    """Delete a persisted Agent memory entry."""
    deleted = delete_agent_memory(db, memory_id=memory_id)
    return {"ok": deleted > 0, "deleted_count": deleted}


@app.get("/api/feishu/logs", dependencies=[Depends(require_api_auth)])
def list_feishu_logs(db: Session = Depends(get_db)):
    logs = db.query(FeishuEventLog).order_by(FeishuEventLog.created_at.desc()).limit(50).all()
    return {"items": [_serialize_feishu_log(l) for l in logs]}


# ---------- Official lark-cli (`@larksuite/cli`) Suite Endpoints ----------

@app.get("/api/feishu/cli/status", dependencies=[Depends(require_api_auth)])
def feishu_cli_status():
    """Probe local `lark-cli` binary, OAuth status, and server live-write policy."""
    return get_lark_cli_status()


@app.post("/api/feishu/cli/create-doc", dependencies=[Depends(require_api_auth)])
def feishu_cli_create_doc(req: LarkCLIDocRequest, db: Session = Depends(get_db)):
    """Create a Feishu Cloud Doc interview guide via `lark-cli docs +create --as user`."""
    enforce_live_cli_write_policy(req.dry_run)
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    res = create_interview_guide_doc(
        db,
        candidate=cand,
        jd=jd,
        dry_run=req.dry_run,
        folder_token=req.folder_token,
        idempotency_key=req.idempotency_key,
    )
    if not res["ok"]:
        code = 504 if res.get("error_code") == "cli_timeout" else (401 if res.get("error_code") == "unauthenticated" else 502)
        return JSONResponse(status_code=code, content=res)
    return res


@app.post("/api/feishu/cli/calendar-agenda", dependencies=[Depends(require_api_auth)])
def feishu_cli_calendar_agenda(req: LarkCLIAgendaRequest, db: Session = Depends(get_db)):
    """Inspect interviewer Feishu Calendar & compute buffered conflict-free interview slots."""
    res = query_interviewer_agenda(
        db,
        dry_run=req.dry_run,
        interviewer_name=req.interviewer_name,
        buffer_minutes=req.buffer_minutes,
        slot_minutes=req.slot_minutes,
    )
    if not res["ok"]:
        code = 504 if res.get("error_code") == "cli_timeout" else (401 if res.get("error_code") == "unauthenticated" else 503 if res.get("error_code") == "not_installed" else 502)
        return JSONResponse(status_code=code, content=res)
    return res


@app.post("/api/feishu/cli/schedule-interview", dependencies=[Depends(require_api_auth)])
def feishu_cli_schedule_interview(req: LarkCLIScheduleRequest, db: Session = Depends(get_db)):
    """Schedule Feishu Calendar interview event with server live-write guard, conflict check & idempotency."""
    enforce_live_cli_write_policy(req.dry_run)
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    res = schedule_interview_via_cli(
        db,
        candidate=cand,
        jd=jd,
        slot_start=req.slot_start,
        slot_end=req.slot_end,
        interviewer_name=req.interviewer_name,
        doc_url=req.doc_url,
        dry_run=req.dry_run,
        buffer_minutes=req.buffer_minutes,
        idempotency_key=req.idempotency_key,
    )
    status_code = int(res.pop("status_code", 200 if res["ok"] else 502))
    if not res["ok"]:
        return JSONResponse(status_code=status_code, content=res)
    return res


@app.post("/api/feishu/cli/send-im", dependencies=[Depends(require_api_auth)])
def feishu_cli_send_im(req: LarkCLIIMRequest, db: Session = Depends(get_db)):
    """Send structured hiring summary via `lark-cli im +messages-send --as bot`."""
    enforce_live_cli_write_policy(req.dry_run)
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")
    res = send_im_summary_via_cli(
        db,
        candidate=cand,
        jd=jd,
        chat_id=req.chat_id,
        doc_url=req.doc_url,
        doc_draft_ready=req.doc_draft_ready,
        dry_run=req.dry_run,
        idempotency_key=req.idempotency_key,
    )
    if not res["ok"]:
        code = 504 if res.get("error_code") == "cli_timeout" else (401 if res.get("error_code") == "unauthenticated" else 502)
        return JSONResponse(status_code=code, content=res)
    return res


# ============================================================
# 6. Settings, Prompt Inspector & One-Click Demo Seeder
# ============================================================

@app.get("/api/settings", dependencies=[Depends(require_api_auth)])
def get_settings_view(db: Session = Depends(get_db)):
    talent_stats = talent_index.get_facets_and_stats(db)
    return {
        "demo_mode": settings.demo_mode,
        "effective_live_llm": settings.is_llm_configured,
        "app_host": settings.app_host,
        "api_auth_enabled": settings.is_api_auth_enabled,
        "enable_live_feishu_cli_writes": settings.enable_live_feishu_cli_writes,
        "feishu_verification_configured": settings.is_feishu_verification_configured,
        "llm_provider": settings.llm_provider,
        "llm_base_url": settings.llm_base_url,
        "llm_model": settings.llm_model,
        "llm_temperature": settings.llm_temperature,
        "llm_api_key_masked": mask_secret(settings.llm_api_key),
        "llm_api_key_configured": bool(settings.llm_api_key.strip()),
        "feishu_app_configured": settings.is_feishu_app_configured,
        "feishu_app_id_masked": mask_secret(settings.feishu_app_id),
        "feishu_default_chat_id": settings.feishu_default_chat_id.strip(),
        "feishu_enable_ws": settings.feishu_enable_ws,
        "feishu_auto_doc_on_advance": settings.feishu_auto_doc_on_advance,
        "feishu_auto_sync_bitable": settings.feishu_auto_sync_bitable,
        "talent_pool_ttl_days": settings.talent_pool_ttl_days,
        "feishu_ws_status": feishu_ws_manager.get_status(),
        "feishu_webhook_configured": settings.is_feishu_webhook_configured,
        "feishu_bitable_configured": settings.is_feishu_bitable_configured,
        "feishu_webhook_url_masked": mask_secret(settings.feishu_webhook_url),
        "enable_edge_tts": settings.enable_edge_tts,
        "provider_presets": PROVIDER_PRESETS,
        "talent_index": talent_stats,
        "vector_store": talent_stats,
        "question_bank": get_question_bank_stats(),
    }


@app.put("/api/settings", dependencies=[Depends(require_api_auth)])
def put_settings(patch: RuntimeConfigUpdate, db: Session = Depends(get_db)):
    update_runtime_settings(patch, persist=True)
    # Hot-apply WebSocket Long Connection when Feishu App credentials or toggle change
    if any(
        getattr(patch, field) is not None
        for field in ("feishu_app_id", "feishu_app_secret", "feishu_enable_ws")
    ):
        if settings.feishu_enable_ws and settings.is_feishu_app_configured:
            feishu_ws_manager.restart()
        else:
            feishu_ws_manager.stop()
    return {"ok": True, "persisted_to_env": True, "settings": get_settings_view(db)}


@app.post("/api/settings/test-llm", dependencies=[Depends(require_api_auth)])
def test_llm_connection():
    return llm_gateway.test_connection()


@app.get("/api/prompts", dependencies=[Depends(require_api_auth)])
def get_prompts_catalog():
    return {"prompts": list_prompts_public(), "personas": list_personas_public()}


@app.post("/api/screening/rescreen-samples", dependencies=[Depends(require_api_auth)])
def rescreen_sample_resumes_for_jd(jd_id: str = Form(...), db: Session = Depends(get_db)):
    """Run full Scenario-1 LangGraph pipeline for all reference resumes against any chosen JD."""
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")

    ensure_sample_files_generated()
    existing_filenames = {
        c.source_filename for c in db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    }

    pending_items: list[tuple[str, str]] = []
    for item in SAMPLE_RESUMES:
        fname = item["filename"]
        if fname in existing_filenames:
            continue
        file_path = SAMPLE_RESUME_DIR / fname
        doc = extract_document(fname, file_path.read_bytes())
        pending_items.append((fname, doc.text))

    saved_cands, _ = _screen_batch_concurrent(db, jd=jd, items=pending_items, max_workers=3)
    if saved_cands:
        schedule_live_bitable_upsert([c.id for c in saved_cands], reason="批量样本初筛入库")
    newly_created = [_serialize_candidate(c) for c in saved_cands]

    all_cands = (
        db.query(Candidate)
        .filter(Candidate.jd_id == jd.id)
        .order_by(Candidate.overall_score.desc())
        .all()
    )
    return {
        "ok": True,
        "jd_id": jd.id,
        "newly_created": len(newly_created),
        "candidates": [_serialize_candidate(c) for c in all_cands],
    }


@app.post("/api/demo/load-samples", dependencies=[Depends(require_api_auth)])
def load_demo_samples(db: Session = Depends(get_db)):
    """One-click loader: imports all 5 enterprise JDs (incl. Nuclear Fusion R&D) and screens sample resumes on the primary JD."""
    ensure_sample_files_generated()

    # Parse missing JDs concurrently for fast live-LLM startup
    missing_jds = [
        jd_spec
        for jd_spec in SAMPLE_JDS
        if not db.query(JobDescription).filter(JobDescription.title == jd_spec["title"]).first()
    ]
    parsed_jd_map: dict[str, Any] = {}
    if missing_jds:
        with ThreadPoolExecutor(max_workers=min(4, len(missing_jds))) as pool:
            futs = {
                pool.submit(
                    parse_job_description,
                    spec["raw_text"],
                    spec["title"],
                    spec["department"],
                ): spec["title"]
                for spec in missing_jds
            }
            for fut, title in futs.items():
                parsed_jd_map[title] = fut.result()[0]

    jd_objects: list[JobDescription] = []
    for jd_spec in SAMPLE_JDS:
        jd = db.query(JobDescription).filter(JobDescription.title == jd_spec["title"]).first()
        if not jd:
            parsed_jd = parsed_jd_map[jd_spec["title"]]
            jd = JobDescription(
                title=jd_spec["title"],
                department=jd_spec["department"],
                raw_text=jd_spec["raw_text"],
                parsed_json=json.dumps(parsed_jd.model_dump(), ensure_ascii=False),
                source_filename=jd_spec["filename"],
            )
            db.add(jd)
            db.commit()
            db.refresh(jd)
        jd_objects.append(jd)

    primary_jd = jd_objects[0]
    existing_filenames = {
        c.source_filename for c in db.query(Candidate).filter(Candidate.jd_id == primary_jd.id).all()
    }

    # In Live LLM mode, screen 3 representative resumes (Nuclear Fusion specialist + 2 strong AI engineers) concurrently
    target_resumes = [SAMPLE_RESUMES[-1], SAMPLE_RESUMES[0], SAMPLE_RESUMES[1]] if settings.is_llm_configured else SAMPLE_RESUMES
    pending_items: list[tuple[str, str]] = []
    for item in target_resumes:
        fname = item["filename"]
        if fname in existing_filenames:
            continue
        file_path = SAMPLE_RESUME_DIR / fname
        doc = extract_document(fname, file_path.read_bytes())
        pending_items.append((fname, doc.text))

    saved_cands, _ = _screen_batch_concurrent(db, jd=primary_jd, items=pending_items, max_workers=3)
    created_candidates: list[dict[str, Any]] = []
    bg_demo_sync_ids: list[str] = []
    for cand in sorted(saved_cands, key=lambda x: x.overall_score, reverse=True):
        # Auto-push Feishu card & Bitable sync for top candidate(s) on 0–10 scale
        if _candidate_should_advance(cand) and len(created_candidates) < 2:
            ensure_candidate_feishu_resume_url(db, cand)
            eval_data = json.loads(cand.evaluation_json or "{}")
            questions = json.loads(cand.questions_json or "[]")
            card = build_screening_card(cand, primary_jd, eval_data, len(questions))
            push_interactive_card(
                db,
                event_type="screening_card",
                title=f"简历初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
                candidate_id=cand.id,
                payload=card,
            )
            sync_candidate_to_bitable(db, cand, primary_jd, reason="演示包初筛入库")
        else:
            bg_demo_sync_ids.append(cand.id)

        created_candidates.append(_serialize_candidate(cand))

    if bg_demo_sync_ids:
        schedule_live_bitable_upsert(bg_demo_sync_ids, reason="演示包初筛入库")

    all_cands = (
        db.query(Candidate)
        .filter(Candidate.jd_id == primary_jd.id)
        .order_by(Candidate.overall_score.desc())
        .all()
    )
    return {
        "ok": True,
        "jd": _serialize_jd(primary_jd, len(all_cands)),
        "jds_loaded": len(jd_objects),
        "newly_created": len(created_candidates),
        "candidates": [_serialize_candidate(c) for c in all_cands],
    }


@app.get("/api/demo/files", dependencies=[Depends(require_api_auth)])
def list_sample_files():
    files = ensure_sample_files_generated()
    return {"sample_dir": str(SAMPLE_DIR), "files": files}


# ============================================================
# 7. Built-in Frontend SPA Serving (Single-Command Launch)
# ============================================================

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        requested = FRONTEND_DIST / full_path
        if full_path and requested.is_file():
            return FileResponse(str(requested))
        return FileResponse(str(index_file))
    return PlainTextResponse(
        "HirePilot AI Backend is running. Build frontend with `cd frontend && npm run build` or run Vite dev server on :5173.",
        status_code=200,
    )
