"""HirePilot AI - FastAPI Application Entrypoint.

Serves:
- Scenario 1: Intelligent Resume Screening, SQLite Structured Talent Index & Critic-Reflected Question Engine
- Scenario 2: Multi-Persona Adaptive AI Mock Interviewer Agent + Neural Voice TTS + Live Report
- Bonus: Feishu (Lark) Interactive Approval Cards, Bitable Sync, Callback Webhook & ChatOps Bot
- Built-in SPA hosting for compiled React frontend (`frontend/dist`) for one-command deployment
"""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.agents.interview_graph import (
    generate_final_interview_report,
    generate_opening_turn,
    run_interview_turn,
)
from backend.agents.screening_graph import parse_job_description, run_screening_pipeline
from backend.core.config import (
    BASE_DIR,
    PROVIDER_PRESETS,
    RuntimeConfigUpdate,
    mask_secret,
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
from backend.harness.llm_gateway import llm_gateway
from backend.models.orm import Candidate, FeishuEventLog, InterviewSession, JobDescription
from backend.models.schemas import (
    CandidateStatusUpdate,
    FeishuChatOpsRequest,
    FeishuPushRequest,
    FeishuSandboxActionRequest,
    InterviewMessageRequest,
    InterviewStartRequest,
    JDCreateRequest,
    LarkCLIAgendaRequest,
    LarkCLIDocRequest,
    LarkCLIIMRequest,
    LarkCLIScheduleRequest,
    ParsedJD,
    ParsedResume,
    TTSRequest,
    TalentSearchRequest,
    VectorSearchRequest,
)
from backend.prompts.templates import INTERVIEWER_PERSONAS, list_personas_public, list_prompts_public
from backend.services.feishu import (
    PIPELINE_STATUS_LABELS,
    build_interview_report_card,
    build_screening_card,
    handle_card_callback,
    handle_chatops_command,
    push_interactive_card,
    sync_candidate_to_bitable,
)
from backend.services.lark_cli import (
    create_interview_guide_doc,
    get_lark_cli_status,
    query_interviewer_agenda,
    schedule_interview_via_cli,
    send_im_summary_via_cli,
)
from backend.services.sample_data import (
    SAMPLE_DIR,
    SAMPLE_JDS,
    SAMPLE_RESUME_DIR,
    SAMPLE_RESUMES,
    ensure_sample_files_generated,
)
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
    yield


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
# Serialization Helpers
# ============================================================

def _serialize_jd(jd: JobDescription, candidate_count: int = 0) -> dict[str, Any]:
    return {
        "id": jd.id,
        "title": jd.title,
        "department": jd.department,
        "raw_text": jd.raw_text,
        "parsed": json.loads(jd.parsed_json or "{}"),
        "source_filename": jd.source_filename,
        "candidate_count": candidate_count,
        "created_at": jd.created_at.isoformat() if jd.created_at else "",
    }


def _serialize_candidate(c: Candidate, include_raw: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": c.id,
        "jd_id": c.jd_id,
        "name": c.name,
        "email": c.email,
        "phone": c.phone,
        "location": c.location,
        "years_experience": c.years_experience,
        "education_level": c.education_level,
        "source_filename": c.source_filename,
        "parsed": json.loads(c.parsed_json or "{}"),
        "evaluation": json.loads(c.evaluation_json or "{}"),
        "questions": json.loads(c.questions_json or "[]"),
        "harness_trace": json.loads(c.harness_trace_json or "[]"),
        "overall_score": c.overall_score,
        "score_scale": "0-10",
        "semantic_similarity": c.semantic_similarity,
        "grounding_rate": c.grounding_rate,
        "recommendation": c.recommendation,
        "pipeline_status": c.pipeline_status,
        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
        "feishu_record_id": c.feishu_record_id,
        "created_at": c.created_at.isoformat() if c.created_at else "",
        "updated_at": c.updated_at.isoformat() if c.updated_at else "",
    }
    if include_raw:
        data["raw_text"] = c.raw_text
    return data


def _serialize_session(s: InterviewSession) -> dict[str, Any]:
    return {
        "id": s.id,
        "jd_id": s.jd_id,
        "candidate_id": s.candidate_id,
        "candidate_name": s.candidate_name,
        "persona_id": s.persona_id,
        "persona_name": s.persona_name,
        "status": s.status,
        "current_turn": s.current_turn,
        "max_turns": s.max_turns,
        "transcript": json.loads(s.transcript_json or "[]"),
        "state": json.loads(s.state_json or "{}"),
        "report": json.loads(s.report_json or "{}") if s.report_json and s.report_json != "{}" else None,
        "harness_trace": json.loads(s.harness_trace_json or "[]"),
        "overall_score": s.overall_score,
        "score_scale": "0-10",
        "recommendation": s.recommendation,
        "created_at": s.created_at.isoformat() if s.created_at else "",
        "completed_at": s.completed_at.isoformat() if s.completed_at else None,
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
        "created_at": log.created_at.isoformat() if log.created_at else "",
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
) -> Candidate:
    """Persist and execute full LangGraph Scenario-1 pipeline for a single resume."""
    candidate_id = f"cand_{uuid.uuid4().hex[:10]}"
    parsed_jd = json.loads(jd.parsed_json or "{}")

    result = run_screening_pipeline(
        candidate_id=candidate_id,
        jd_id=jd.id,
        filename=filename,
        raw_jd_text=jd.raw_text,
        parsed_jd=parsed_jd,
        raw_resume_text=raw_resume_text,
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
    items: list[tuple[str, str]],
    max_workers: int = 3,
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """Run LangGraph screening concurrently (thread-safe: LLM/RAG in workers, DB commit on main thread)."""
    if not items:
        return [], []
    parsed_jd = json.loads(jd.parsed_json or "{}")
    raw_jd_text = jd.raw_text
    jd_id = jd.id

    def _worker(job: tuple[str, str, str]):
        cid, fname, raw_txt = job
        res = run_screening_pipeline(
            candidate_id=cid,
            jd_id=jd_id,
            filename=fname,
            raw_jd_text=raw_jd_text,
            parsed_jd=parsed_jd,
            raw_resume_text=raw_txt,
        )
        return cid, fname, raw_txt, res

    jobs = [(f"cand_{uuid.uuid4().hex[:10]}", fname, txt) for fname, txt in items]
    saved: list[Candidate] = []
    errors: list[dict[str, str]] = []

    if len(jobs) == 1:
        cid, fname, txt = jobs[0]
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
        for fut, (_, fname, _) in future_map.items():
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
        "api_auth_enabled": settings.is_api_auth_enabled,
        "enable_live_feishu_cli_writes": settings.enable_live_feishu_cli_writes,
        "feishu_verification_configured": settings.is_feishu_verification_configured,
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
    recommended = sum(1 for c in candidates if c.overall_score >= 6.8)
    advanced = sum(1 for c in candidates if c.pipeline_status in ("advance_interview", "interviewing", "offer"))

    status_counts = {k: 0 for k in PIPELINE_STATUS_LABELS}
    for c in candidates:
        status_counts[c.pipeline_status] = status_counts.get(c.pipeline_status, 0) + 1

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
        },
        "pipeline_distribution": [
            {"status": k, "label": v, "count": status_counts.get(k, 0)}
            for k, v in PIPELINE_STATUS_LABELS.items()
        ],
        "top_candidates": [_serialize_candidate(c) for c in candidates[:6]],
        "recent_sessions": [_serialize_session(s) for s in sessions[:5]],
        "recent_feishu_logs": [_serialize_feishu_log(l) for l in feishu_logs],
        "talent_index": talent_stats,
        "vector_store": talent_stats,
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
        items.append(_serialize_jd(jd, candidate_count=cnt))
    return {"items": items}


@app.post("/api/jds", dependencies=[Depends(require_api_auth)])
def create_jd(req: JDCreateRequest, db: Session = Depends(get_db)):
    parsed, trace = parse_job_description(req.raw_text, req.title, req.department)
    jd = JobDescription(
        title=req.title.strip() if req.title and req.title.strip() else parsed.title,
        department=req.department or parsed.department,
        raw_text=req.raw_text.strip(),
        parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
        source_filename="手动粘贴 / 编辑",
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)
    return {"jd": _serialize_jd(jd, 0), "trace": trace.model_dump()}


@app.post("/api/jds/upload", dependencies=[Depends(require_api_auth)])
async def upload_jd_file(
    file: UploadFile = File(...),
    department: str = Form("AI 效能工程部"),
    db: Session = Depends(get_db),
):
    content = await file.read()
    try:
        doc = extract_document(file.filename or "jd.txt", content)
    except DocumentParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed, trace = parse_job_description(doc.text, None, department)
    jd = JobDescription(
        title=parsed.title,
        department=department or parsed.department,
        raw_text=doc.text,
        parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
        source_filename=doc.filename,
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)
    return {"jd": _serialize_jd(jd, 0), "trace": trace.model_dump(), "warnings": doc.warnings}


# ============================================================
# 3. Scenario 1: Batch Resume Screening & Question Engine
# ============================================================

@app.post("/api/screening/upload", dependencies=[Depends(require_api_auth)])
async def upload_and_screen_resumes(
    jd_id: str = Form(...),
    files: list[UploadFile] = File(...),
    auto_push_feishu: bool = Form(False),
    db: Session = Depends(get_db),
):
    jd = db.query(JobDescription).filter(JobDescription.id == jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="指定的岗位 JD 不存在")
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份 PDF / Word / TXT 简历")

    extracted_items: list[tuple[str, str]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        fname = upload.filename or "resume.pdf"
        try:
            raw_bytes = await upload.read()
            doc = extract_document(fname, raw_bytes)
            extracted_items.append((doc.filename, doc.text))
        except DocumentParseError as exc:
            errors.append({"filename": fname, "error": str(exc)})
        except Exception as exc:
            errors.append({"filename": fname, "error": f"读取文件异常: {exc}"})

    cands, run_errors = _screen_batch_concurrent(db, jd=jd, items=extracted_items, max_workers=3)
    errors.extend(run_errors)

    results: list[dict[str, Any]] = []
    for cand in cands:
        if auto_push_feishu and cand.overall_score >= 6.8:
            eval_data = json.loads(cand.evaluation_json or "{}")
            q_list = json.loads(cand.questions_json or "[]")
            card = build_screening_card(cand, jd, eval_data, len(q_list))
            push_interactive_card(
                db,
                event_type="screening_card",
                title=f"自动初筛推送 · {cand.name}（{cand.overall_score:.1f} / 10）",
                candidate_id=cand.id,
                payload=card,
            )
            sync_candidate_to_bitable(db, cand, jd)
        results.append(_serialize_candidate(cand))

    results.sort(key=lambda x: x["overall_score"], reverse=True)
    return {
        "jd_id": jd.id,
        "processed_count": len(results),
        "error_count": len(errors),
        "candidates": results,
        "errors": errors,
    }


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
    db.commit()
    db.refresh(cand)
    return {"candidate": _serialize_candidate(cand)}


@app.delete("/api/candidates/{candidate_id}", dependencies=[Depends(require_api_auth)])
def delete_candidate(candidate_id: str, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="未找到该候选人")
    db.delete(cand)
    db.commit()
    return {"ok": True, "deleted_id": candidate_id}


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
    return PlainTextResponse("\n".join(lines), media_type="text/markdown; charset=utf-8")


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

    opening, trace = generate_opening_turn(jd=parsed_jd, resume=parsed_resume, persona_id=req.persona_id)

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
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ]
    state = {
        "consecutive_probes": 0,
        "topic_index": 0,
        "turn_analyses": [],
    }

    session = InterviewSession(
        jd_id=jd.id,
        candidate_id=cand.id,
        candidate_name=cand.name,
        persona_id=persona.id,
        persona_name=persona.name,
        status="active",
        current_turn=0,
        max_turns=req.max_turns,
        transcript_json=json.dumps(transcript, ensure_ascii=False),
        state_json=json.dumps(state, ensure_ascii=False),
        harness_trace_json=json.dumps([trace.model_dump()], ensure_ascii=False),
    )
    if cand.pipeline_status in ("screened", "advance_interview"):
        cand.pipeline_status = "interviewing"
    db.add(session)
    db.commit()
    db.refresh(session)
    return {"session": _serialize_session(session)}


@app.post("/api/interview/sessions/quick-upload", dependencies=[Depends(require_api_auth)])
async def quick_upload_and_start_interview(
    jd_text: str = Form(""),
    jd_file: UploadFile | None = File(None),
    resume_file: UploadFile = File(...),
    persona_id: str = Form("strict_cto"),
    max_turns: int = Form(6),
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
        resume_doc = extract_document(resume_file.filename or "resume.pdf", await resume_file.read())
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

    cand = _screen_single_resume(db, jd=jd, filename=resume_doc.filename, raw_resume_text=resume_doc.text)
    req = InterviewStartRequest(jd_id=jd.id, candidate_id=cand.id, persona_id=persona_id, max_turns=max_turns)  # type: ignore[arg-type]
    return start_interview(req, db)


@app.get("/api/interview/sessions", dependencies=[Depends(require_api_auth)])
def list_interview_sessions(db: Session = Depends(get_db)):
    rows = db.query(InterviewSession).order_by(InterviewSession.created_at.desc()).all()
    return {"items": [_serialize_session(s) for s in rows]}


@app.get("/api/interview/sessions/{session_id}", dependencies=[Depends(require_api_auth)])
def get_interview_session(session_id: str, db: Session = Depends(get_db)):
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    return {"session": _serialize_session(session)}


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
        transcript=transcript,
        candidate_message=req.message.strip(),
        turn_index=next_turn,
        max_turns=session.max_turns,
        consecutive_probes=int(state.get("consecutive_probes", 0)),
        topic_index=int(state.get("topic_index", 0)),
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
            "analysis_snapshot": analysis,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    turn_analyses = list(state.get("turn_analyses", [])) + [analysis]
    state["consecutive_probes"] = turn_result.get("consecutive_probes", 0)
    state["topic_index"] = turn_result.get("topic_index", 0)
    state["turn_analyses"] = turn_analyses

    session.current_turn = next_turn
    session.transcript_json = json.dumps(transcript, ensure_ascii=False)
    session.state_json = json.dumps(state, ensure_ascii=False)
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    # Auto-complete & generate report if Agent chose wrap_up
    if reply["strategy_used"] == "wrap_up":
        report, rep_trace = generate_final_interview_report(
            jd=ParsedJD.model_validate(json.loads(jd.parsed_json or "{}")),
            resume=ParsedResume.model_validate(json.loads(cand.parsed_json or "{}")),
            persona_id=session.persona_id,
            transcript=transcript,
            turn_analyses=turn_analyses,
        )
        traces.append(rep_trace.model_dump())
        session.status = "completed"
        session.completed_at = datetime.now(timezone.utc)
        session.report_json = json.dumps(report.model_dump(), ensure_ascii=False)
        session.overall_score = report.overall_score
        session.recommendation = report.hiring_recommendation
        session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    db.commit()
    db.refresh(session)
    return {"session": _serialize_session(session), "latest_analysis": analysis}


@app.post("/api/interview/sessions/{session_id}/end", dependencies=[Depends(require_api_auth)])
def end_interview_and_generate_report(session_id: str, db: Session = Depends(get_db)):
    """Manually end an active interview early and immediately compile the evaluation report."""
    session = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="面试会话不存在")
    if session.status == "completed" and session.report_json and session.report_json != "{}":
        return {"session": _serialize_session(session)}

    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        raise HTTPException(status_code=404, detail="关联岗位或候选人记录缺失")

    transcript = json.loads(session.transcript_json or "[]")
    state = json.loads(session.state_json or "{}")
    traces = json.loads(session.harness_trace_json or "[]")

    report, rep_trace = generate_final_interview_report(
        jd=ParsedJD.model_validate(json.loads(jd.parsed_json or "{}")),
        resume=ParsedResume.model_validate(json.loads(cand.parsed_json or "{}")),
        persona_id=session.persona_id,
        transcript=transcript,
        turn_analyses=state.get("turn_analyses", []),
    )
    traces.append(rep_trace.model_dump())

    session.status = "completed"
    session.completed_at = datetime.now(timezone.utc)
    session.report_json = json.dumps(report.model_dump(), ensure_ascii=False)
    session.overall_score = report.overall_score
    session.recommendation = report.hiring_recommendation
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)
    db.commit()
    db.refresh(session)
    return {"session": _serialize_session(session)}


@app.post("/api/tts/synthesize", dependencies=[Depends(require_api_auth)])
async def tts_synthesize(req: TTSRequest):
    mp3_path = await synthesize_speech_mp3(req.text, req.persona_id)
    if mp3_path is None or not mp3_path.exists():
        # Signal frontend cleanly to use browser Web Speech API
        return Response(status_code=204)
    return FileResponse(str(mp3_path), media_type="audio/mpeg", filename="interviewer.mp3")


# ============================================================
# 5. Bonus: Feishu (Lark) Deep Enterprise Integration
# ============================================================

@app.get("/api/feishu/status", dependencies=[Depends(require_api_auth)])
def feishu_status(db: Session = Depends(get_db)):
    logs = db.query(FeishuEventLog).order_by(FeishuEventLog.created_at.desc()).limit(30).all()
    candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    jds_map = {j.id: j.title for j in db.query(JobDescription).all()}

    bitable_rows = []
    for c in candidates:
        ev = json.loads(c.evaluation_json or "{}")
        bitable_rows.append(
            {
                "candidate_id": c.id,
                "record_id": c.feishu_record_id or "待同步",
                "name": c.name,
                "job_title": jds_map.get(c.jd_id, ""),
                "overall_score": c.overall_score,
                "score_scale": "0-10",
                "grounding_rate": int(round(c.grounding_rate * 100)),
                "recommendation": c.recommendation,
                "pipeline_status": c.pipeline_status,
                "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                "matched_skills": ev.get("matched_skills", [])[:5],
                "synced": bool(c.feishu_record_id),
            }
        )

    return {
        "webhook_live": settings.is_feishu_webhook_configured,
        "bitable_live": settings.is_feishu_bitable_configured,
        "verification_configured": settings.is_feishu_verification_configured,
        "allow_live_cli_writes": settings.enable_live_feishu_cli_writes,
        "mode": "live" if (settings.is_feishu_webhook_configured or settings.is_feishu_bitable_configured) else "interactive_sandbox",
        "bitable_rows": bitable_rows,
        "logs": [_serialize_feishu_log(l) for l in logs],
    }


@app.post("/api/feishu/push-screening", dependencies=[Depends(require_api_auth)])
def feishu_push_screening(req: FeishuPushRequest, db: Session = Depends(get_db)):
    cand = db.query(Candidate).filter(Candidate.id == req.candidate_id).first()
    if not cand:
        raise HTTPException(status_code=404, detail="候选人不存在")
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        raise HTTPException(status_code=404, detail="关联岗位 JD 不存在")

    eval_data = json.loads(cand.evaluation_json or "{}")
    questions = json.loads(cand.questions_json or "[]")
    card_payload = build_screening_card(cand, jd, eval_data, len(questions))

    card_log = push_interactive_card(
        db,
        event_type="screening_card",
        title=f"简历初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
        candidate_id=cand.id,
        payload=card_payload,
    )
    bitable_log = sync_candidate_to_bitable(db, cand, jd) if req.sync_bitable else None

    return {
        "ok": True,
        "mode": card_log.mode,
        "card_log": _serialize_feishu_log(card_log),
        "bitable_log": _serialize_feishu_log(bitable_log) if bitable_log else None,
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
    card_log = push_interactive_card(
        db,
        event_type="interview_card",
        title=f"AI 面试评估报告卡片 · {cand.name}（{session.overall_score:.1f} / 10）",
        candidate_id=cand.id,
        session_id=session.id,
        payload=card_payload,
    )
    bitable_log = (
        sync_candidate_to_bitable(db, cand, jd, interview_score=session.overall_score)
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


@app.post("/api/feishu/sandbox/card-action", dependencies=[Depends(require_api_auth)])
def feishu_sandbox_card_action(req: FeishuSandboxActionRequest, db: Session = Depends(get_db)):
    """Authenticated UI sandbox endpoint for simulating interactive approval card button clicks."""
    return handle_card_callback(
        db,
        {
            "operator": req.operator,
            "action": {"value": {"action": req.action, "candidate_id": req.candidate_id}},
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
    """Official Feishu Bot Event Subscription endpoint with Verification Token enforcement."""
    body = await request.json()
    verify_feishu_callback_origin(body, request)
    if "challenge" in body:
        return {"challenge": body["challenge"]}
    msg_content = body.get("event", {}).get("message", {}).get("content", "")
    text = ""
    if msg_content:
        try:
            text = json.loads(msg_content).get("text", "")
        except Exception:
            text = str(msg_content)
    else:
        text = body.get("text", "")
    return handle_chatops_command(db, text or "/帮助", operator="飞书群成员")


@app.post("/api/feishu/chatops/simulate", dependencies=[Depends(require_api_auth)])
def feishu_chatops_simulate(req: FeishuChatOpsRequest, db: Session = Depends(get_db)):
    return handle_chatops_command(db, req.text, operator=req.operator)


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
        "feishu_webhook_configured": settings.is_feishu_webhook_configured,
        "feishu_bitable_configured": settings.is_feishu_bitable_configured,
        "feishu_webhook_url_masked": mask_secret(settings.feishu_webhook_url),
        "enable_edge_tts": settings.enable_edge_tts,
        "provider_presets": PROVIDER_PRESETS,
        "talent_index": talent_stats,
        "vector_store": talent_stats,
    }


@app.put("/api/settings", dependencies=[Depends(require_api_auth)])
def put_settings(patch: RuntimeConfigUpdate, db: Session = Depends(get_db)):
    update_runtime_settings(patch)
    return {"ok": True, "settings": get_settings_view(db)}


@app.post("/api/settings/test-llm", dependencies=[Depends(require_api_auth)])
def test_llm_connection():
    return llm_gateway.test_connection()


@app.get("/api/prompts", dependencies=[Depends(require_api_auth)])
def get_prompts_catalog():
    return {"prompts": list_prompts_public(), "personas": list_personas_public()}


@app.post("/api/screening/rescreen-samples", dependencies=[Depends(require_api_auth)])
def rescreen_sample_resumes_for_jd(jd_id: str = Form(...), db: Session = Depends(get_db)):
    """Run full Scenario-1 LangGraph pipeline for all 6 real reference resumes against any chosen JD."""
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
    """One-click loader: imports all 4 real enterprise JDs and screens 6 real PDF/DOCX resumes on the primary JD."""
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

    # In Live LLM mode, screen up to 3 representative resumes per click concurrently so browser never times out
    target_resumes = SAMPLE_RESUMES[:3] if settings.is_llm_configured else SAMPLE_RESUMES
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
    for cand in sorted(saved_cands, key=lambda x: x.overall_score, reverse=True):
        # Auto-push Feishu card & Bitable sync for top candidate(s) on 0–10 scale
        if cand.overall_score >= 6.8 and len(created_candidates) < 2:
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
            sync_candidate_to_bitable(db, cand, primary_jd)

        created_candidates.append(_serialize_candidate(cand))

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
