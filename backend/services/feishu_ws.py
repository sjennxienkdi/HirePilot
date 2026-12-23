"""Feishu (Lark) Official WebSocket Long Connection & Group Resume Pipeline Bridge.

Enables ZERO-public-IP, ZERO-ngrok real-time bidirectional Feishu integration from a local machine:
1. Official `lark-oapi` WebSocket Client (`lark.ws.Client`) running in a dedicated daemon thread
   with an isolated Python 3.12 `asyncio` event loop (prevents conflict with FastAPI/Uvicorn's loop).
2. `im.message.receive_v1` handler:
   - Drop a `.pdf` / `.docx` / `.txt` resume directly in a Feishu recruiting group or bot DM:
     Downloads via `im/v1/messages/{message_id}/resources/{file_key}` -> runs full Scenario-1
     LangGraph screening + Harness grounding + Critic 12-question loop -> replies in Feishu
     with an interactive Card JSON 2.0 approval card + syncs Bitable!
   - Send `@HirePilot /统计 | /高分候选人 | /岗位列表 | /切换岗位 | /搜人 | /题本 | /推进 | /淘汰`:
     Executes ChatOps and actively replies inside Feishu via `im/v1/messages/{message_id}/reply`.
3. `card.action.trigger` handler:
   - Executes `handle_card_callback` within <200ms (well under Feishu's 3s SLA).
   - Returns `P2CardActionTriggerResponse` with BOTH `toast` AND inline updated Card JSON 2.0
     (`card: {"type": "raw", "data": ...}`), then kicks off non-blocking Bitable sync +
     auto Feishu Cloud Doc workbook creation in the background.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.feishu_agent import (
    remember_chat_context,
    run_feishu_copilot_agent,
    stage_inbound_attachment,
)
from backend.agents.screening_graph import (
    generate_questions_for_candidate,
    parse_job_description,
    prefetch_parsed_resume,
    run_screening_pipeline,
)
from backend.core import database as db_module
from backend.core.config import persist_env_values, settings
from backend.core.document_parser import DocumentParseError, ExtractedDocument, extract_document
from backend.models.orm import Candidate, FeishuEventLog, JobDescription, PendingResumeUpload
from backend.services.feishu import (
    build_jd_created_card,
    build_jd_selection_card,
    build_screening_card,
    ensure_candidate_feishu_resume_url,
    classify_uploaded_document,
    download_im_file,
    download_im_image,
    handle_card_callback,
    handle_chatops_command,
    is_duplicate_feishu_event,
    patch_im_card,
    push_interactive_card,
    rank_jds_for_resume,
    recommend_existing_candidates_for_jd,
    reply_im_message,
    resolve_feishu_active_jd,
    send_im_message,
    sync_candidate_to_bitable,
    upload_resume_bytes_to_feishu_drive,
)
from backend.services.flywheel import build_calibration_memory_xml

logger = logging.getLogger("hirepilot.feishu_ws")

RESUME_EXTS = {".pdf", ".docx", ".txt", ".md"}
_EVENT_DEDUP_LOCK = threading.Lock()
_SEEN_EVENT_IDS: list[str] = []
_SEEN_EVENT_SET: set[str] = set()
_BG_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="feishu-worker")
_POST_SCREEN_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="feishu-post-screen")
_INFLIGHT_Q_LOCK = threading.Lock()
_INFLIGHT_QUESTION_EVENTS: dict[str, threading.Event] = {}
_PENDING_DRIVE_LOCK = threading.Lock()
_PENDING_DRIVE_FUTURES: dict[str, Any] = {}


def _needs_processing_ack(text: str, *, has_images: bool = False) -> bool:
    """Return whether a natural-language request is likely to run long enough to need progress feedback."""
    if has_images:
        return True
    clean = (text or "").strip()
    if any(
        phrase in clean
        for phrase in ("岗位列表", "招聘岗位列表", "有哪些岗位", "在招岗位", "几份简历", "多少份简历")
    ):
        return False
    if len(clean) >= 40:
        doc_cls = classify_uploaded_document("", clean)
        if doc_cls.get("doc_type") == "jd" and float(doc_cls.get("confidence") or 0) >= 0.55:
            return True
    if "约" in clean and any(marker in clean for marker in ("一面", "面试", "会议")):
        return True
    clean_lower = clean.lower()
    return any(
        marker in clean_lower
        for marker in (
            "简历",
            "jd",
            "约面",
            "预约",
            "报告",
            "云文档",
            "卡片",
            "筛选",
        )
    )


def ensure_candidate_questions_ready(db: Session, candidate_id: str, timeout: float = 95.0) -> int:
    """Wait for any in-flight Phase-2 background question generation (or generate on demand if still empty)."""
    ev: threading.Event | None = None
    with _INFLIGHT_Q_LOCK:
        ev = _INFLIGHT_QUESTION_EVENTS.get(candidate_id)
    if ev is not None:
        ev.wait(timeout=timeout)

    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        return 0
    existing = json.loads(cand.questions_json or "[]")
    if any(isinstance(q, dict) and str(q.get("source") or "ai") != "custom" for q in existing):
        return len(existing)
    if len(existing) >= 10:
        return len(existing)

    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        return len(existing)
    try:
        cal_mem, _, _ = build_calibration_memory_xml(db, jd.id)
        q_res = generate_questions_for_candidate(
            parsed_jd=json.loads(jd.parsed_json or "{}"),
            parsed_resume=json.loads(cand.parsed_json or "{}"),
            evaluation=json.loads(cand.evaluation_json or "{}"),
            calibration_memory=cal_mem,
        )
        ai_qs = q_res.get("questions") or []
        if ai_qs:
            # Preserve any HR/Tech custom must-ask questions already added in the interim
            custom_qs = [q for q in existing if isinstance(q, dict) and q.get("source") == "custom"]
            next_id = max((int(q.get("id", 0)) for q in ai_qs), default=len(ai_qs)) + 1
            for cq in custom_qs:
                cq["id"] = next_id
                next_id += 1
            merged = list(ai_qs) + custom_qs
            cand.questions_json = json.dumps(merged, ensure_ascii=False)
            traces = json.loads(cand.harness_trace_json or "[]")
            traces.extend(q_res.get("traces") or [])
            cand.harness_trace_json = json.dumps(traces, ensure_ascii=False)
            db.commit()
            db.refresh(cand)
            return len(merged)
    except Exception as exc:
        logger.warning("On-demand question generation failed for %s: %s", candidate_id, exc)
    return len(existing)


def schedule_async_post_screening(
    *,
    candidate_id: str,
    jd_id: str,
    card_message_id: str = "",
    sync_bitable: bool = True,
    bitable_reason: str = "飞书收件初筛入库",
    generate_questions: bool = True,
) -> None:
    """Phase-2 background worker: fast Bitable sync (+ optional 12-question workbook + in-place Card 2.0 PATCH)."""
    done_ev = threading.Event()
    if generate_questions:
        with _INFLIGHT_Q_LOCK:
            _INFLIGHT_QUESTION_EVENTS[candidate_id] = done_ev

    def _worker() -> None:
        try:
            with db_module.SessionLocal() as bg_db:
                cand = bg_db.query(Candidate).filter(Candidate.id == candidate_id).first()
                jd = bg_db.query(JobDescription).filter(JobDescription.id == jd_id).first()
                if not cand or not jd:
                    return

                # 1. Fast initial Bitable upsert right away (already async, zero delay on the card!)
                if sync_bitable and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
                    try:
                        sync_candidate_to_bitable(bg_db, cand, jd, reason=bitable_reason)
                    except Exception as exc:
                        logger.debug("Initial async Bitable sync skipped for %s: %s", candidate_id, exc)

                if not generate_questions:
                    if settings.is_feishu_app_configured and not (cand.feishu_resume_url or "").strip():
                        new_url = ensure_candidate_feishu_resume_url(bg_db, cand)
                        if new_url and card_message_id:
                            try:
                                bg_db.expire_all()
                                cand_r = bg_db.query(Candidate).filter(Candidate.id == candidate_id).first()
                                jd_r = bg_db.query(JobDescription).filter(JobDescription.id == jd_id).first()
                                if cand_r and jd_r:
                                    ev_data = json.loads(cand_r.evaluation_json or "{}")
                                    cur_qs = json.loads(cand_r.questions_json or "[]")
                                    refreshed = build_screening_card(
                                        cand_r,
                                        jd_r,
                                        ev_data,
                                        len(cur_qs),
                                        questions_pending=False,
                                    )
                                    patch_im_card(card_message_id, refreshed["card"])
                            except Exception:
                                pass
                    return

                # 2. Generate 12-question 5-stage workbook + Critic self-reflection
                cal_mem, _, _ = build_calibration_memory_xml(bg_db, jd.id)
                q_res = generate_questions_for_candidate(
                    parsed_jd=json.loads(jd.parsed_json or "{}"),
                    parsed_resume=json.loads(cand.parsed_json or "{}"),
                    evaluation=json.loads(cand.evaluation_json or "{}"),
                    calibration_memory=cal_mem,
                )
                ai_qs = q_res.get("questions") or []

                # Re-fetch candidate right before write so we NEVER overwrite HR status changes or custom questions!
                bg_db.expire_all()
                cand = bg_db.query(Candidate).filter(Candidate.id == candidate_id).first()
                jd = bg_db.query(JobDescription).filter(JobDescription.id == jd_id).first()
                if not cand or not jd:
                    return

                if ai_qs:
                    cur_qs = json.loads(cand.questions_json or "[]")
                    custom_qs = [q for q in cur_qs if isinstance(q, dict) and q.get("source") == "custom"]
                    next_id = max((int(q.get("id", 0)) for q in ai_qs), default=len(ai_qs)) + 1
                    for cq in custom_qs:
                        cq["id"] = next_id
                        next_id += 1
                    merged = list(ai_qs) + custom_qs
                    cand.questions_json = json.dumps(merged, ensure_ascii=False)
                    traces = json.loads(cand.harness_trace_json or "[]")
                    traces.extend(q_res.get("traces") or [])
                    cand.harness_trace_json = json.dumps(traces, ensure_ascii=False)
                    bg_db.commit()
                    bg_db.refresh(cand)
                else:
                    merged = json.loads(cand.questions_json or "[]")

                # 3. Ensure Drive resume URL exists & refresh Bitable with complete workbook metadata
                if settings.is_feishu_app_configured:
                    ensure_candidate_feishu_resume_url(bg_db, cand)
                if sync_bitable and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
                    try:
                        sync_candidate_to_bitable(bg_db, cand, jd, reason=f"{bitable_reason}（题本就绪）")
                    except Exception:
                        pass

                # 4. In-place PATCH the already-delivered Feishu card so "⏳ 后台生成中" flips cleanly to "✅ 12 题已就绪"!
                if card_message_id and settings.is_feishu_app_configured:
                    try:
                        ev_data = json.loads(cand.evaluation_json or "{}")
                        done_note = (
                            f"✅ **五段式定制题本（{len(merged)} 题）与多维表格已就绪**，可直接点击下方按钮推进面试、生成云文档题本或发起 AI 初面。"
                            if cand.pipeline_status == "screened"
                            else ""
                        )
                        refreshed = build_screening_card(
                            cand,
                            jd,
                            ev_data,
                            len(merged),
                            operator_note=done_note,
                            questions_pending=False,
                        )
                        patch_im_card(card_message_id, refreshed["card"])
                    except Exception as exc:
                        logger.warning("In-place card refresh failed for %s: %s", candidate_id, exc)
        except Exception as exc:
            logger.warning("Async post-screening failed for %s: %s", candidate_id, exc)
        finally:
            done_ev.set()
            with _INFLIGHT_Q_LOCK:
                if _INFLIGHT_QUESTION_EVENTS.get(candidate_id) is done_ev:
                    _INFLIGHT_QUESTION_EVENTS.pop(candidate_id, None)

    _POST_SCREEN_EXECUTOR.submit(_worker)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mark_event_seen(event_id: str) -> bool:
    """Return False if event_id was already seen in memory; otherwise record and return True."""
    clean = (event_id or "").strip()
    if not clean:
        return True
    with _EVENT_DEDUP_LOCK:
        if clean in _SEEN_EVENT_SET:
            return False
        _SEEN_EVENT_SET.add(clean)
        _SEEN_EVENT_IDS.append(clean)
        if len(_SEEN_EVENT_IDS) > 500:
            oldest = _SEEN_EVENT_IDS.pop(0)
            _SEEN_EVENT_SET.discard(oldest)
        return True


def _save_resume_bytes(candidate_id: str, filename: str, raw_bytes: bytes) -> None:
    if not raw_bytes:
        return
    base = Path(filename or "resume.pdf").name
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip()[:160] or "resume.pdf"
    upload_root = Path(settings.upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    try:
        (upload_root / f"{candidate_id}__{cleaned}").write_bytes(raw_bytes)
    except Exception:
        pass


def _save_pending_resume_bytes(pending_id: str, filename: str, raw_bytes: bytes) -> str:
    if not raw_bytes:
        return ""
    base = Path(filename or "resume.pdf").name
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip()[:160] or "resume.pdf"
    upload_root = Path(settings.upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    target = upload_root / f"pending_{pending_id}__{cleaned}"
    try:
        target.write_bytes(raw_bytes)
        return str(target)
    except Exception:
        return ""


def process_incoming_feishu_jd_file(
    db: Session,
    *,
    filename: str,
    doc_text: str,
    chat_id: str = "",
    reply_message_id: str = "",
    operator: str = "飞书用户",
    mode: str = "live",
    event_id: str = "",
    set_as_active: bool = False,
) -> dict[str, Any]:
    """Parse an uploaded JD file/text in Feishu, persist a new active JobDescription, and reply Card 2.0 cleanly."""
    parsed, _trace = parse_job_description(doc_text)
    jd = JobDescription(
        title=parsed.title,
        department=parsed.department,
        status="active",
        headcount=1,
        raw_text=doc_text.strip(),
        parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
        source_filename=filename or "飞书发送JD",
    )
    db.add(jd)
    db.commit()
    db.refresh(jd)

    if set_as_active:
        settings.feishu_active_jd_id = jd.id
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": jd.id})
        except Exception:
            pass

    # Clean JD creation: do NOT auto-mine the talent pool unless HR explicitly asks!
    card_payload = build_jd_created_card(
        jd, parsed.model_dump(), top_talent=None, is_active=(settings.feishu_active_jd_id == jd.id)
    )

    if mode == "live" and settings.is_feishu_app_configured:
        if reply_message_id:
            send_res = reply_im_message(reply_message_id, card=card_payload)
        elif chat_id or settings.feishu_default_chat_id:
            send_res = send_im_message(chat_id or settings.feishu_default_chat_id, card=card_payload)
        else:
            send_res = {"ok": False, "message_id": "", "response": {}}
        card_log = FeishuEventLog(
            event_type="jd_created_card",
            direction="outbound",
            mode="live",
            idempotency_key=f"evt:{event_id}" if event_id else "",
            external_id=str(send_res.get("message_id") or ""),
            title=f"飞书自动识别建岗 · {jd.title}",
            status="success" if send_res.get("ok") else "failed",
            payload_json=json.dumps(card_payload, ensure_ascii=False),
            response_json=json.dumps(send_res.get("response") or {}, ensure_ascii=False),
        )
        db.add(card_log)
        db.commit()
    else:
        card_log = push_interactive_card(
            db,
            event_type="jd_created_card",
            title=f"飞书自动识别建岗 · {jd.title}",
            candidate_id="",
            payload=card_payload,
            chat_id=chat_id,
        )

    if chat_id or operator:
        remember_chat_context(
            chat_id or f"op:{operator}",
            jd_id=jd.id,
            jd_title=jd.title,
            card_type="jd_created",
            system_note=f"已自动识别并新建岗位 JD「{jd.title}」（ID: {jd.id}，部门：{jd.department}，状态：招聘中）。",
        )

    return {
        "ok": True,
        "doc_type": "jd",
        "jd_id": jd.id,
        "jd_title": jd.title,
        "department": jd.department,
        "status": jd.status,
        "headcount": jd.headcount,
        "card_log_id": card_log.id,
    }


def stage_pending_resume_for_jd_selection(
    db: Session,
    *,
    filename: str,
    raw_text: str,
    raw_bytes: bytes = b"",
    chat_id: str = "",
    reply_message_id: str = "",
    operator: str = "飞书用户",
    mode: str = "live",
    event_id: str = "",
) -> dict[str, Any]:
    """Pre-match a resume against all active JDs, stage it in SQLite, and ask HR to pick a JD via Card JSON 2.0."""
    rank_res = rank_jds_for_resume(db, raw_text, filename, top_k=10)
    preview = rank_res["candidate_preview"]
    ranked_jds = rank_res["ranked_jds"]

    pend = PendingResumeUpload(
        chat_id=chat_id,
        reply_message_id=reply_message_id,
        operator=operator,
        filename=filename or "resume.pdf",
        raw_text=raw_text,
        candidate_preview_name=str(preview.get("name") or "新候选人"),
        ranked_jds_json=json.dumps(ranked_jds, ensure_ascii=False),
        status="pending",
    )
    db.add(pend)
    db.commit()
    db.refresh(pend)

    if raw_bytes:
        saved_path = _save_pending_resume_bytes(pend.id, filename, raw_bytes)
        if saved_path:
            pend.file_path = saved_path
            db.commit()

    # Speculative background pre-parse & Drive upload while HR reads the JD dropdown card (~5-15s free overlap!)
    if mode == "live" and settings.is_llm_configured:
        try:
            prefetch_parsed_resume(raw_text, filename)
        except Exception:
            pass
    if mode == "live" and settings.is_feishu_app_configured and raw_bytes:
        try:
            fut = _POST_SCREEN_EXECUTOR.submit(
                upload_resume_bytes_to_feishu_drive,
                filename or f"{pend.id}.pdf",
                raw_bytes,
            )
            with _PENDING_DRIVE_LOCK:
                if len(_PENDING_DRIVE_FUTURES) >= 32:
                    _PENDING_DRIVE_FUTURES.clear()
                _PENDING_DRIVE_FUTURES[pend.id] = fut
        except Exception:
            pass

    card_payload = build_jd_selection_card(pend, ranked_jds, preview)
    if mode == "live" and settings.is_feishu_app_configured:
        if reply_message_id:
            send_res = reply_im_message(reply_message_id, card=card_payload)
        elif chat_id or settings.feishu_default_chat_id:
            send_res = send_im_message(chat_id or settings.feishu_default_chat_id, card=card_payload)
        else:
            send_res = {"ok": False, "message_id": "", "response": {}}
        card_log = FeishuEventLog(
            event_type="jd_selection_card",
            direction="outbound",
            mode="live",
            idempotency_key=f"evt:{event_id}" if event_id else "",
            external_id=str(send_res.get("message_id") or ""),
            title=f"反问确认简历投递岗位 · {pend.candidate_preview_name}",
            status="success" if send_res.get("ok") else "failed",
            payload_json=json.dumps(card_payload, ensure_ascii=False),
            response_json=json.dumps(send_res.get("response") or {}, ensure_ascii=False),
        )
        db.add(card_log)
        db.commit()
    else:
        card_log = push_interactive_card(
            db,
            event_type="jd_selection_card",
            title=f"反问确认简历投递岗位 · {pend.candidate_preview_name}",
            candidate_id="",
            payload=card_payload,
            chat_id=chat_id,
        )

    if chat_id or operator:
        opts_txt = "；".join(
            f"{it['rank']}. {it['jd_title']}({it['match_score']:.1f}/10·{it['match_pct']}%)" for it in ranked_jds
        )
        remember_chat_context(
            chat_id or f"op:{operator}",
            pending_id=pend.id,
            candidate_name=pend.candidate_preview_name,
            system_note=(
                f"已收到候选人 {pend.candidate_preview_name} 的简历「{pend.filename}」（暂存 ID: {pend.id}），"
                f"当前未锁定默认岗位，已推送反问选岗卡片，候选岗位选项：{opts_txt}。"
                f"用户可直接回复「选第1个/选核聚变」确认后调用 confirm_pending_resume_jd 完成深度分析。"
            ),
        )

    return {
        "ok": True,
        "doc_type": "resume",
        "awaiting_jd_selection": True,
        "pending_id": pend.id,
        "candidate_preview": preview,
        "ranked_jds": ranked_jds,
        "card_log_id": card_log.id,
        "card_pushed": True,
        "agent_reply_hint": (
            f"已推送「{pend.candidate_preview_name}」的下拉选岗确认卡片到当前会话，请仅回复 1 句简短提示（≤35字），"
            "引导 HR 在卡片下拉框选择目标岗位或直接回复序号即可，切勿重复罗列各岗位匹配明细。"
        ),
    }


def finalize_pending_resume_screening(
    db: Session,
    *,
    pending_id: str,
    jd_id: str,
    operator: str = "飞书用户",
    chat_id: str = "",
    reply_message_id: str = "",
    mode: str = "live",
) -> dict[str, Any]:
    """Run full Scenario-1 LangGraph screening on a previously staged resume once HR chooses a JD."""
    pend = db.query(PendingResumeUpload).filter(PendingResumeUpload.id == pending_id).first()
    if not pend:
        return {"ok": False, "error": f"未找到待确认简历记录 {pending_id}"}
    if pend.status == "completed" and pend.created_candidate_id:
        return {
            "ok": True,
            "already_completed": True,
            "candidate_id": pend.created_candidate_id,
            "jd_id": pend.selected_jd_id,
            "message": "该简历已完成评估。",
        }

    raw_bytes = b""
    if pend.file_path and Path(pend.file_path).is_file():
        try:
            raw_bytes = Path(pend.file_path).read_bytes()
        except Exception:
            raw_bytes = b""
    if not raw_bytes:
        raw_bytes = pend.raw_text.encode("utf-8")

    # Mark completed before screening to guarantee idempotency on rapid double-clicks
    pend.status = "completed"
    pend.selected_jd_id = jd_id
    db.commit()

    eff_filename = pend.filename if Path(pend.filename).suffix.lower() in RESUME_EXTS and raw_bytes else "resume.txt"
    if pend.file_path and Path(pend.file_path).is_file():
        eff_filename = pend.filename

    res = process_incoming_feishu_resume_file(
        db,
        filename=eff_filename,
        raw_bytes=raw_bytes,
        jd_id=jd_id,
        chat_id=chat_id or pend.chat_id,
        reply_message_id=reply_message_id or pend.reply_message_id,
        operator=operator or pend.operator,
        mode=mode,
        force_direct_screen=True,
        pre_extracted_text=pend.raw_text or "",
        pending_id=pend.id,
    )
    if res.get("ok") and res.get("candidate_id"):
        pend.created_candidate_id = str(res["candidate_id"])
        db.commit()
    else:
        pend.status = "pending"
        db.commit()
    return res


def process_incoming_feishu_resume_file(
    db: Session,
    *,
    filename: str,
    raw_bytes: bytes,
    jd_id: str = "",
    chat_id: str = "",
    reply_message_id: str = "",
    operator: str = "飞书群成员",
    mode: str = "live",
    event_id: str = "",
    force_direct_screen: bool = False,
    pre_extracted_text: str = "",
    pending_id: str = "",
) -> dict[str, Any]:
    """Process an uploaded file dropped into Feishu:
    1. Automatically classifies JD vs Resume (auto-creates JD + talent rediscovery if JD!).
    2. For Resumes: if no default JD is locked and >= 2 JDs exist (and not forced), ranks all JDs
       and replies with an interactive Card JSON 2.0 asking HR which JD to target (with match scores & %)!
    3. Otherwise runs full Scenario-1 LangGraph screening, syncs Bitable, and pushes Screening Card 2.0.
    """
    if (pre_extracted_text or "").strip():
        clean_fn = Path(filename or "resume.pdf").name
        clean_txt = pre_extracted_text.strip()
        doc = ExtractedDocument(
            filename=clean_fn,
            extension=Path(clean_fn).suffix.lower() or ".pdf",
            text=clean_txt,
            page_count=1,
            char_count=len(clean_txt),
            warnings=[],
        )
    else:
        try:
            doc = extract_document(filename, raw_bytes)
        except DocumentParseError as exc:
            err = f"文档「{filename}」解析失败：{exc}"
            if mode == "live" and reply_message_id:
                reply_im_message(reply_message_id, text=f"⚠️ {err}")
            return {"ok": False, "error": err}

    # Step 1: Auto-classify JD vs Resume unless caller explicitly forced direct resume screening
    if not force_direct_screen and not jd_id.strip():
        cls_res = classify_uploaded_document(doc.filename, doc.text)
        if cls_res["doc_type"] == "jd":
            return process_incoming_feishu_jd_file(
                db,
                filename=doc.filename,
                doc_text=doc.text,
                chat_id=chat_id,
                reply_message_id=reply_message_id,
                operator=operator,
                mode=mode,
                event_id=event_id,
            )

    all_jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    if not all_jds:
        err = "当前系统尚未创建任何岗位 JD，你可以直接把岗位 JD 文件或文字发给我，我建好岗立刻帮你筛这份简历！"
        if mode == "live" and reply_message_id:
            reply_im_message(reply_message_id, text=f"⚠️ {err}")
        return {"ok": False, "error": err}

    active_jds = [j for j in all_jds if (j.status or "active") == "active"]
    if not force_direct_screen and not jd_id.strip() and not active_jds:
        err = "当前没有处于「招聘中」的活跃岗位 JD（已有岗位均已招满结束或暂停），请先发送新岗位 JD 或让我重新开启对应岗位！"
        if mode == "live" and reply_message_id:
            reply_im_message(reply_message_id, text=f"⚠️ {err}")
        return {"ok": False, "error": err}

    # Step 2: If no active default JD is explicitly locked AND >= 2 ACTIVE JDs exist -> pre-match & ask HR with options!
    locked_active = (
        settings.feishu_active_jd_id.strip()
        and any(j.id == settings.feishu_active_jd_id.strip() for j in active_jds)
    )
    if not force_direct_screen and not jd_id.strip() and not locked_active and len(active_jds) >= 2:
        return stage_pending_resume_for_jd_selection(
            db,
            filename=doc.filename,
            raw_text=doc.text,
            raw_bytes=raw_bytes,
            chat_id=chat_id,
            reply_message_id=reply_message_id,
            operator=operator,
            mode=mode,
            event_id=event_id,
        )

    jd = resolve_feishu_active_jd(db, jd_id_override=jd_id, active_only=not bool(jd_id.strip()))
    if not jd:
        jd = active_jds[0] if active_jds else all_jds[0]

    candidate_id = f"cand_{uuid.uuid4().hex[:10]}"
    _save_resume_bytes(candidate_id, doc.filename, raw_bytes)

    # Overlap Feishu Cloud Drive resume upload WITH LLM screening (~0s extra wall time!)
    use_fast_two_phase = mode == "live" and settings.is_llm_configured
    drive_fut = None
    if pending_id:
        with _PENDING_DRIVE_LOCK:
            drive_fut = _PENDING_DRIVE_FUTURES.pop(pending_id, None)
    if drive_fut is None and mode == "live" and settings.is_feishu_app_configured and raw_bytes:
        drive_fut = _POST_SCREEN_EXECUTOR.submit(
            upload_resume_bytes_to_feishu_drive,
            doc.filename or f"{candidate_id}.pdf",
            raw_bytes,
        )

    parsed_jd = json.loads(jd.parsed_json or "{}")
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)

    result = run_screening_pipeline(
        candidate_id=candidate_id,
        jd_id=jd.id,
        filename=doc.filename,
        raw_jd_text=jd.raw_text,
        parsed_jd=parsed_jd,
        raw_resume_text=doc.text,
        calibration_memory=calibration_memory,
        custom_weights=custom_weights,
        flywheel_meta=flywheel_meta,
        generate_questions_mode="skip",
    )

    parsed_resume = result["parsed_resume"]
    evaluation = result["evaluation"]
    questions = result["questions"]
    traces = result.get("traces", [])

    pre_drive_url = ""
    if drive_fut is not None:
        try:
            pre_drive_url = str(drive_fut.result(timeout=0.5) or "").strip()
        except Exception:
            pre_drive_url = ""

    cand = Candidate(
        id=candidate_id,
        jd_id=jd.id,
        name=parsed_resume.get("name", "未命名候选人"),
        email=parsed_resume.get("email", ""),
        phone=parsed_resume.get("phone", ""),
        location=parsed_resume.get("location", ""),
        years_experience=float(parsed_resume.get("years_experience", 0.0)),
        education_level=parsed_resume.get("education_level", ""),
        source_filename=doc.filename,
        raw_text=doc.text,
        parsed_json=json.dumps(parsed_resume, ensure_ascii=False),
        evaluation_json=json.dumps(evaluation, ensure_ascii=False),
        questions_json=json.dumps(questions, ensure_ascii=False),
        harness_trace_json=json.dumps(traces, ensure_ascii=False),
        overall_score=float(evaluation.get("overall_score", 0.0)),
        semantic_similarity=float(evaluation.get("semantic_similarity", 0.0)),
        grounding_rate=float(evaluation.get("grounding_rate", 1.0)),
        recommendation=evaluation.get("recommendation", "待评估"),
        pipeline_status="screened",
        feishu_resume_url=pre_drive_url,
    )
    db.add(cand)
    db.commit()
    db.refresh(cand)

    # Inject uploaded candidate into chat memory so HR can immediately say "把他推进面试 / 给他约一面 / 出个评审单"
    if chat_id or operator:
        remember_chat_context(
            chat_id or f"op:{operator}",
            candidate_id=cand.id,
            candidate_name=cand.name,
            jd_id=jd.id,
            system_note=(
                f"刚才已完成简历文件「{doc.filename}」的智能分析：候选人 {cand.name}（ID: {cand.id}），"
                f"岗位「{jd.title}」，匹配分 {cand.overall_score:.1f}/10，结论：{cand.recommendation}。"
            ),
        )

    # Record inbound resume drop audit event
    inbound_log = FeishuEventLog(
        event_type="feishu_resume_drop",
        direction="inbound",
        mode=mode,
        candidate_id=cand.id,
        idempotency_key=f"evt:{event_id}" if event_id else "",
        external_id=reply_message_id or chat_id,
        title=f"飞书群接收简历自动初筛 · {cand.name}（{cand.overall_score:.1f}/10）",
        status="success",
        payload_json=json.dumps(
            {"filename": doc.filename, "jd_id": jd.id, "jd_title": jd.title, "operator": operator, "chat_id": chat_id},
            ensure_ascii=False,
        ),
        response_json=json.dumps(
            {"candidate_id": cand.id, "overall_score": cand.overall_score, "recommendation": cand.recommendation},
            ensure_ascii=False,
        ),
    )
    db.add(inbound_log)
    db.commit()

    # In fast two-phase live mode, push the Screening Card IMMEDIATELY (~3x faster!) and run
    # 12-question workbook generation + Bitable sync + in-place card PATCH asynchronously!
    bitable_log = None
    if not use_fast_two_phase:
        if settings.feishu_auto_sync_bitable:
            try:
                bitable_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书群收件初筛入库")
            except Exception:
                bitable_log = None
        if mode == "live" and settings.is_feishu_app_configured and not cand.feishu_resume_url:
            ensure_candidate_feishu_resume_url(db, cand)
    elif not cand.feishu_resume_url and drive_fut is None and settings.is_feishu_app_configured:
        ensure_candidate_feishu_resume_url(db, cand)

    # Build Card JSON 2.0 approval card and deliver directly to the originating Feishu chat!
    # Questions are generated strictly on demand (when HR skips AI interview and clicks "AI 生成真人面试题本").
    card_payload = build_screening_card(
        cand,
        jd,
        evaluation,
        len(questions),
        questions_pending=False,
    )
    card_title = f"飞书群收件初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）"
    sent_card_msg_id = ""

    if mode == "live" and settings.is_feishu_app_configured:
        if reply_message_id:
            send_res = reply_im_message(reply_message_id, card=card_payload)
        elif chat_id or settings.feishu_default_chat_id:
            send_res = send_im_message(chat_id or settings.feishu_default_chat_id, card=card_payload)
        else:
            send_res = {"ok": False, "message_id": "", "response": {"error": "无可用回复目标会话"}}

        sent_card_msg_id = str(send_res.get("message_id") or "")
        card_log = FeishuEventLog(
            event_type="screening_card",
            direction="outbound",
            mode="live",
            candidate_id=cand.id,
            external_id=sent_card_msg_id,
            title=f"{card_title} [应用机器人]",
            status="success" if send_res.get("ok") else "failed",
            payload_json=json.dumps(card_payload, ensure_ascii=False),
            response_json=json.dumps(send_res.get("response") or {}, ensure_ascii=False),
        )
        db.add(card_log)
        db.commit()
    else:
        card_log = push_interactive_card(
            db,
            event_type="screening_card",
            title=card_title,
            candidate_id=cand.id,
            payload=card_payload,
            chat_id=chat_id,
        )
        sent_card_msg_id = str(getattr(card_log, "external_id", "") or "")

    if use_fast_two_phase:
        schedule_async_post_screening(
            candidate_id=cand.id,
            jd_id=jd.id,
            card_message_id=sent_card_msg_id,
            sync_bitable=True,
            bitable_reason="飞书收件初筛入库",
            generate_questions=False,
        )

    return {
        "ok": True,
        "candidate_id": cand.id,
        "candidate_name": cand.name,
        "jd_id": jd.id,
        "jd_title": jd.title,
        "overall_score": cand.overall_score,
        "recommendation": cand.recommendation,
        "question_count": len(questions),
        "questions_generating_async": False,
        "card_already_pushed": True,
        "card_log_id": card_log.id,
        "bitable_log_id": bitable_log.id if bitable_log else None,
        **(
            {
                "agent_reply_hint": (
                    f"初筛审批卡片已直接推送到当前飞书对话，请仅用 1-2 句简短中文确认（≤45字，含候选人「{cand.name}」与 {cand.overall_score:.1f}/10 分），"
                    "提示可直接点击「发起 AI 初面」或跳过 AI 面点击按钮按需生成 12 道真人面试题本，切勿复述卡片详细内容。"
                )
            }
            if use_fast_two_phase
            else {}
        ),
    }


def _extract_post_node_text(node: Any) -> str:
    """Recursively flatten a Feishu rich-text (`post`) element or line into clean plain text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_extract_post_node_text(child) for child in node)
    if isinstance(node, dict):
        tag = str(node.get("tag") or "").lower()
        if tag in ("text", "a", "md", "code_block"):
            return str(node.get("text") or "")
        if tag == "at":
            name = str(node.get("user_name") or node.get("text") or "").strip()
            return f"@{name}" if name else ""
        if tag == "hr":
            return "\n"
        # Nested containers (e.g. list items / spans / future Feishu rich-text blocks)
        parts: list[str] = []
        if node.get("text"):
            parts.append(str(node["text"]))
        for key in ("content", "children", "elements"):
            if key in node and node[key] is not None:
                val = node[key]
                if isinstance(val, list) and val and all(isinstance(x, list) for x in val):
                    parts.append("\n".join(_extract_post_node_text(line) for line in val))
                else:
                    parts.append(_extract_post_node_text(val))
        return "".join(parts)
    return ""


def _extract_feishu_message_text(
    msg_type: str,
    parsed_content: dict[str, Any],
    body: dict[str, Any],
) -> str:
    """Extract clean multi-line text from Feishu `text` OR `post` (rich-text) messages."""
    mtype = (msg_type or "text").lower().strip()
    if mtype == "post" or (
        not parsed_content.get("text")
        and (
            isinstance(parsed_content.get("content"), list)
            or any(
                isinstance(parsed_content.get(lang), dict) and "content" in parsed_content[lang]
                for lang in ("zh_cn", "en_us", "ja_jp")
            )
        )
    ):
        post_obj = parsed_content
        for lang in ("zh_cn", "en_us", "ja_jp"):
            if isinstance(parsed_content.get(lang), dict):
                post_obj = parsed_content[lang]
                break
        lines: list[str] = []
        title = str(post_obj.get("title") or "").strip()
        if title:
            lines.append(title)
        raw_lines = post_obj.get("content")
        if isinstance(raw_lines, list):
            for para in raw_lines:
                line_text = _extract_post_node_text(para).strip()
                if line_text:
                    lines.append(line_text)
        extracted = "\n".join(lines).strip()
        if extracted:
            return extracted

    return str(parsed_content.get("text") or body.get("text") or "").strip()


def _extract_feishu_post_image_keys(parsed_content: dict[str, Any]) -> list[str]:
    """Collect embedded `image_key`s from a Feishu rich-text (`post`) message (mixed text + screenshots)."""
    keys: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if str(node.get("tag") or "").lower() == "img" and node.get("image_key"):
                ik = str(node["image_key"]).strip()
                if ik and ik not in keys:
                    keys.append(ik)
            for k in ("content", "children", "elements", "zh_cn", "en_us", "ja_jp"):
                if k in node and node[k] is not None:
                    _walk(node[k])

    _walk(parsed_content)
    return keys[:4]


def dispatch_feishu_im_message_payload(
    body: dict[str, Any],
    *,
    mode: str = "live",
) -> dict[str, Any]:
    """Process a normalized `im.message.receive_v1` event from either WebSocket or HTTP Webhook."""
    header = body.get("header") if isinstance(body.get("header"), dict) else {}
    event = body.get("event") if isinstance(body.get("event"), dict) else {}
    sender = event.get("sender") if isinstance(event.get("sender"), dict) else {}
    message = event.get("message") if isinstance(event.get("message"), dict) else {}

    # Ignore bot's own outbound messages to prevent echo loops
    if sender.get("sender_type") == "app":
        return {"ok": True, "ignored": "bot_self_message"}

    message_id = str(message.get("message_id") or "")
    event_id = str(header.get("event_id") or message_id or "")
    if event_id and not _mark_event_seen(event_id):
        return {"ok": True, "duplicate": True}

    chat_id = str(message.get("chat_id") or "")
    chat_type = str(message.get("chat_type") or "group")
    msg_type = str(message.get("message_type") or "text")
    raw_content = message.get("content") or ""
    mentions = message.get("mentions") or []
    sender_id_obj = sender.get("sender_id") if isinstance(sender.get("sender_id"), dict) else {}
    operator = str(sender_id_obj.get("open_id") or sender_id_obj.get("user_id") or "飞书用户")

    # Zero-config HR UX: always prefer the user's 1-on-1 bot DM (`p2p`) as the default outbound push target
    # so Web UI pushes & Cloud Doc notices arrive directly in the bot private chat instead of an old group!
    auto_bound_chat = False
    if mode == "live" and chat_id:
        cur_default = settings.feishu_default_chat_id.strip()
        if (chat_type == "p2p" and cur_default != chat_id) or (not cur_default):
            settings.feishu_default_chat_id = chat_id
            auto_bound_chat = True
            try:
                persist_env_values({"FEISHU_DEFAULT_CHAT_ID": chat_id})
            except Exception:
                pass

    parsed_content: dict[str, Any] = {}
    if isinstance(raw_content, dict):
        parsed_content = raw_content
    elif isinstance(raw_content, str) and raw_content.strip():
        try:
            parsed_content = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed_content = {"text": raw_content}

    with db_module.SessionLocal() as db:
        if event_id and is_duplicate_feishu_event(db, event_id):
            return {"ok": True, "duplicate": True}

        # Case 1: File Dropped Directly into Feishu Group / Bot DM
        # Pure I/O layer: download bytes -> extract text -> stage into lossless attachment store -> hand straight to LLM Agent!
        if msg_type == "file":
            file_key = str(parsed_content.get("file_key") or "")
            file_name = str(parsed_content.get("file_name") or "resume.pdf")
            ext = Path(file_name).suffix.lower()
            if ext not in RESUME_EXTS:
                if chat_type == "p2p" and mode == "live" and message_id:
                    reply_im_message(
                        message_id,
                        text=f"收到文件「{file_name}」，目前支持读取 PDF / DOCX / TXT 文档交给 Agent 处理。",
                    )
                return {"ok": True, "ignored": f"unsupported_ext:{ext}"}
            if not file_key or not message_id:
                return {"ok": False, "error": "缺少 file_key 或 message_id"}

            if mode == "live" and settings.is_feishu_app_configured:
                try:
                    raw_bytes = download_im_file(message_id, file_key)
                except Exception as exc:
                    reply_im_message(message_id, text=f"❌ 下载文件失败：{exc}")
                    return {"ok": False, "error": str(exc)}

                # True Agent-First mode (when LLM is live): ZERO keyword routing!
                # Stage exact binary + extracted text in attachment store and let the LLM Agent itself
                # inspect the document and autonomously invoke the right tool(s)!
                if settings.is_llm_configured:
                    try:
                        doc = extract_document(file_name, raw_bytes)
                    except DocumentParseError as exc:
                        reply_im_message(message_id, text=f"❌ 无法解析文件「{file_name}」：{exc}")
                        return {"ok": False, "error": str(exc)}

                    # A JD file has a reliable local classification. Route it directly to
                    # the structured JD parser so the outer ReAct planner does not spend a
                    # second model round trip deciding which tool to call.
                    peek_cls = classify_uploaded_document(doc.filename, doc.text)
                    if peek_cls.get("doc_type") == "jd" and float(peek_cls.get("confidence") or 0) >= 0.55:
                        try:
                            reply_im_message(
                                message_id,
                                text=f"📋 已收到岗位 JD「{doc.filename}」，正在结构化建档并生成岗位卡片...",
                            )
                        except Exception:
                            pass
                        result = process_incoming_feishu_jd_file(
                            db,
                            filename=doc.filename,
                            doc_text=doc.text,
                            chat_id=chat_id,
                            reply_message_id=message_id,
                            operator=operator,
                            mode=mode,
                            event_id=event_id,
                        )
                        result["attachment_id"] = stage_inbound_attachment(
                            doc.filename, doc.text, raw_bytes, kind="file"
                        )
                        return result

                    att_id = stage_inbound_attachment(doc.filename, doc.text, raw_bytes, kind="file")
                    if peek_cls.get("doc_type") == "resume":
                        try:
                            prefetch_parsed_resume(doc.text, doc.filename)
                        except Exception:
                            pass
                    try:
                        reply_im_message(
                            message_id,
                            text=f"📎 已收到文件「{doc.filename}」（{len(doc.text)} 字），交给 HirePilot Agent 阅读并自主决策处理中...",
                        )
                    except Exception:
                        pass

                    file_prompt = (
                        f"用户刚刚上传了文件「{doc.filename}」（共 {len(doc.text)} 字，attachment_id={att_id}）。\n"
                        f"请根据以下正文内容自主判断这是岗位 JD、候选人简历还是其他文档，并调用最合适的工具处理"
                        f"（建岗调 create_job_description，简历评估调 analyze_resume_text，多岗预匹配调 match_resume_to_jds；"
                        f"调用工具时直接传 attachment_id=\"{att_id}\" 即可无损读取完整全文与原件）：\n\n"
                        f"<document_preview>\n{doc.text[:1600]}\n</document_preview>"
                    )
                    res = run_feishu_copilot_agent(
                        db,
                        file_prompt,
                        operator=operator,
                        chat_id=chat_id,
                        mode=mode,
                        event_id=event_id,
                        attachment_id=att_id,
                    )
                    tools_used = res.get("tools_used") or []
                    if tools_used and res.get("reply"):
                        chain = " → ".join(t["tool"] for t in tools_used[:6])
                        res["reply"] = f"{res['reply']}\n\n⚡ Agent 执行链：{chain}"
                    if auto_bound_chat and res.get("reply"):
                        channel_label = "当前私聊会话" if chat_type == "p2p" else "当前飞书群"
                        res["reply"] = (
                            f"{res['reply']}\n\n"
                            f"🔗 已自动绑定{channel_label}（`{chat_id}`）作为审批卡片推送通道，Web 端点击推送也将直达这里！"
                        )
                    if res.get("reply"):
                        reply_res = reply_im_message(message_id, text=res["reply"])
                        res["im_reply_ok"] = reply_res.get("ok", False)
                        res["im_reply_message_id"] = reply_res.get("message_id", "")
                    res["attachment_id"] = att_id
                    return res

                # Offline / demo fallback when no LLM API key is configured
                try:
                    peek_doc = extract_document(file_name, raw_bytes)
                    peek_cls = classify_uploaded_document(peek_doc.filename, peek_doc.text)
                    all_peek_jds = db.query(JobDescription).all()
                    active_peek_jds = [j for j in all_peek_jds if (j.status or "active") == "active"]
                    locked_active = (
                        settings.feishu_active_jd_id.strip()
                        and any(j.id == settings.feishu_active_jd_id.strip() for j in active_peek_jds)
                    )
                    if peek_cls["doc_type"] == "jd":
                        reply_im_message(
                            message_id,
                            text=f"📋 识别到你发送的是岗位 JD 文件「{file_name}」，正在结构化解析并建立新岗位 JD...",
                        )
                    elif locked_active or len(active_peek_jds) == 1:
                        active_jd = resolve_feishu_active_jd(db)
                        jd_hint = f"「{active_jd.title}」" if active_jd else "当前岗位"
                        reply_im_message(
                            message_id,
                            text=(
                                f"📄 已收到简历「{file_name}」，正在对照岗位 {jd_hint} 执行 "
                                f"LangGraph 结构化解析、原文证据链打分与 12 道自反思定制出题，请稍候..."
                            ),
                        )
                except Exception:
                    pass
            else:
                return {"ok": False, "error": "非 Live 模式下无法从飞书服务器拉取 file_key"}

            return process_incoming_feishu_resume_file(
                db,
                filename=file_name,
                raw_bytes=raw_bytes,
                chat_id=chat_id,
                reply_message_id=message_id,
                operator=operator,
                mode=mode,
                event_id=event_id,
            )

        # Case 1b: Image Message (`image`) -> Download image & hand straight to Multimodal Vision Agent!
        if msg_type == "image":
            image_key = str(parsed_content.get("image_key") or "").strip()
            if not image_key or not message_id:
                return {"ok": False, "error": "缺少 image_key 或 message_id"}
            if mode == "live" and settings.is_feishu_app_configured:
                try:
                    raw_img_bytes, img_mime = download_im_image(message_id, image_key)
                except Exception as exc:
                    reply_im_message(message_id, text=f"❌ 下载图片失败：{exc}")
                    return {"ok": False, "error": str(exc)}
                ext_map = {
                    "image/png": ".png",
                    "image/jpeg": ".jpg",
                    "image/webp": ".webp",
                    "image/gif": ".gif",
                }
                img_ext = ext_map.get(img_mime, ".jpg")
                img_filename = f"飞书图片_{image_key[-8:]}{img_ext}"
                att_id = stage_inbound_attachment(img_filename, "", raw_img_bytes, kind="image")
                b64 = base64.b64encode(raw_img_bytes).decode("ascii")
                data_url = f"data:{img_mime};base64,{b64}"
                try:
                    reply_im_message(
                        message_id,
                        text="🖼️ 已收到图片，交给 HirePilot 多模态 Agent 看图识别并自主处理中...",
                    )
                except Exception:
                    pass
                img_prompt = (
                    f"用户发送了一张图片（文件名：{img_filename}，attachment_id={att_id}）。"
                    "请仔细阅读图片中的全部文字与视觉内容，自主判断这是岗位 JD 截图、候选人简历截图还是其他内容，"
                    "并调用最合适的工具处理（建岗调 create_job_description 传入图中完整 JD 文字；"
                    "简历评估调 analyze_resume_text 传入图中完整简历文字并可带 attachment_id 保留原图；其他情况直接看图回答）。"
                )
                res = run_feishu_copilot_agent(
                    db,
                    img_prompt,
                    operator=operator,
                    chat_id=chat_id,
                    mode=mode,
                    event_id=event_id,
                    attachment_id=att_id,
                    image_data_urls=[data_url],
                )
                tools_used = res.get("tools_used") or []
                if tools_used and res.get("reply"):
                    chain = " → ".join(t["tool"] for t in tools_used[:6])
                    res["reply"] = f"{res['reply']}\n\n⚡ Agent 执行链：{chain}"
                if auto_bound_chat and res.get("reply"):
                    channel_label = "当前私聊会话" if chat_type == "p2p" else "当前飞书群"
                    res["reply"] = (
                        f"{res['reply']}\n\n"
                        f"🔗 已自动绑定{channel_label}（`{chat_id}`）作为审批卡片推送通道，Web 端点击推送也将直达这里！"
                    )
                if res.get("reply"):
                    reply_res = reply_im_message(message_id, text=res["reply"])
                    res["im_reply_ok"] = reply_res.get("ok", False)
                    res["im_reply_message_id"] = reply_res.get("message_id", "")
                res["attachment_id"] = att_id
                return res
            return {"ok": False, "error": "非 Live 模式下无法从飞书服务器拉取 image_key"}

        # Case 2: Text OR Rich-Text (`post`, including mixed text + inline screenshots!) Message
        text = _extract_feishu_message_text(msg_type, parsed_content, body)
        post_image_keys = _extract_feishu_post_image_keys(parsed_content) if msg_type == "post" else []
        post_image_data_urls: list[str] = []
        post_image_att_id = ""
        if post_image_keys and mode == "live" and settings.is_feishu_app_configured and message_id:
            for idx, ik in enumerate(post_image_keys):
                try:
                    raw_img_bytes, img_mime = download_im_image(message_id, ik)
                    if idx == 0:
                        post_image_att_id = stage_inbound_attachment(
                            f"飞书图文截图_{ik[-8:]}.png" if img_mime == "image/png" else f"飞书图文截图_{ik[-8:]}.jpg",
                            text,
                            raw_img_bytes,
                            kind="image",
                        )
                    post_image_data_urls.append(
                        f"data:{img_mime};base64,{base64.b64encode(raw_img_bytes).decode('ascii')}"
                    )
                except Exception:
                    continue

        if not text and not post_image_data_urls:
            if chat_type == "p2p" and mode == "live" and settings.is_feishu_app_configured and message_id:
                try:
                    reply_im_message(
                        message_id,
                        text=(
                            f"收到一条 `{msg_type}` 类型消息，暂未提取到可识别的内容。\n"
                            "请直接发送文字、富文本、截图图片，或拖入 PDF / Word / TXT 格式的岗位 JD 或候选人简历文件。"
                        ),
                    )
                except Exception:
                    pass
            return {"ok": True, "ignored": f"empty_text:{msg_type}"}

        # In group chats, only respond when bot is mentioned or user typed an explicit `/` command
        if chat_type == "group":
            has_trigger = (
                bool(mentions)
                or "@HirePilot" in text
                or "@招聘助手" in text
                or text.startswith("/")
            )
            if not has_trigger:
                return {"ok": True, "ignored": "group_non_mention_chatter"}

        # Pure Agent-First dispatch: only explicit `/` slash shortcuts (or empty @mention without images) hit legacy ChatOps;
        # ALL natural language (greetings, pasted JDs, resumes, screenshots, multi-step instructions) goes straight to the LLM Agent!
        stripped_text = re.sub(r"<at\b[^>]*>.*?</at>", " ", text, flags=re.IGNORECASE)
        stripped_text = re.sub(r"@_user_\d+", " ", stripped_text).replace("@HirePilot", " ").replace("@招聘助手", " ").strip()
        is_explicit_slash = stripped_text.startswith("/") or (stripped_text == "" and not post_image_data_urls)
        if is_explicit_slash:
            res = handle_chatops_command(
                db,
                text,
                operator=operator,
                mode=mode,
                event_id=event_id,
                chat_id=chat_id,
            )
        else:
            # Give HR immediate feedback for long natural-language operations. The
            # final result is still sent as a reply to the original message below.
            # This acknowledgement is deliberately separate so a slow model or
            # Feishu Open API call never looks like a stalled chat.
            if (
                mode == "live"
                and settings.is_feishu_app_configured
                and message_id
                and not post_image_data_urls
                and _needs_processing_ack(text)
            ):
                try:
                    reply_im_message(
                        message_id,
                        text="⏳ 已收到，正在处理。完成后我会把结果和可操作链接回传到这里。",
                    )
                except Exception:
                    pass
            if post_image_data_urls and mode == "live" and settings.is_feishu_app_configured and message_id:
                try:
                    reply_im_message(
                        message_id,
                        text=f"🖼️ 已收到图文消息（含 {len(post_image_data_urls)} 张图片），交给 HirePilot 多模态 Agent 识别处理中...",
                    )
                except Exception:
                    pass
            res = run_feishu_copilot_agent(
                db,
                text,
                operator=operator,
                chat_id=chat_id,
                mode=mode,
                event_id=event_id,
                attachment_id=post_image_att_id,
                image_data_urls=post_image_data_urls or None,
            )
            tools_used = res.get("tools_used") or []
            if tools_used and res.get("reply"):
                chain = " → ".join(t["tool"] for t in tools_used[:6])
                res["reply"] = f"{res['reply']}\n\n⚡ Agent 执行链：{chain}"

        if auto_bound_chat and res.get("reply"):
            channel_label = "当前私聊会话" if chat_type == "p2p" else "当前飞书群"
            res["reply"] = (
                f"{res['reply']}\n\n"
                f"🔗 已自动绑定{channel_label}（`{chat_id}`）作为审批卡片推送通道，Web 端点击推送也将直达这里！"
            )
        if mode == "live" and settings.is_feishu_app_configured and message_id and res.get("reply"):
            reply_res = reply_im_message(message_id, text=res["reply"])
            res["im_reply_ok"] = reply_res.get("ok", False)
            res["im_reply_message_id"] = reply_res.get("message_id", "")
        return res


class FeishuWebSocketManager:
    """Thread-safe lifecycle manager for official `lark-oapi` WebSocket Long Connection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any = None
        self._stop_requested = False

        self.state: str = "disabled"  # disabled | starting | connected | reconnecting | error | stopped
        self.last_error: str = ""
        self.connected_at: str = ""
        self.last_event_at: str = ""
        self.events_received: int = 0
        self.app_id_active: str = ""

    @property
    def sdk_available(self) -> bool:
        try:
            import lark_oapi  # noqa: F401
            return True
        except Exception:
            return False

    def get_status(self) -> dict[str, Any]:
        return {
            "sdk_available": self.sdk_available,
            "enabled": bool(settings.feishu_enable_ws),
            "app_configured": settings.is_feishu_app_configured,
            "state": self.state,
            "connected": self.state == "connected",
            "app_id_active": self.app_id_active,
            "connected_at": self.connected_at,
            "last_event_at": self.last_event_at,
            "events_received": self.events_received,
            "last_error": self.last_error,
        }

    def start_if_configured(self) -> dict[str, Any]:
        if not settings.feishu_enable_ws:
            self.state = "disabled"
            self.last_error = "FEISHU_ENABLE_WS=false"
            return self.get_status()
        if not settings.is_feishu_app_configured:
            self.state = "disabled"
            self.last_error = "未配置 FEISHU_APP_ID / FEISHU_APP_SECRET"
            return self.get_status()
        if not self.sdk_available:
            self.state = "error"
            self.last_error = "未安装 lark-oapi SDK（请执行 uv sync 或 pip install lark-oapi）"
            return self.get_status()

        with self._lock:
            if self._thread and self._thread.is_alive() and self.app_id_active == settings.feishu_app_id.strip():
                return self.get_status()

        self.stop()
        with self._lock:
            self._stop_requested = False
            self.state = "starting"
            self.last_error = ""
            self.app_id_active = settings.feishu_app_id.strip()
            app_id = settings.feishu_app_id.strip()
            app_secret = settings.feishu_app_secret.strip()
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(app_id, app_secret),
                name="feishu-ws-longconn",
                daemon=True,
            )
            self._thread.start()
        return self.get_status()

    def restart(self) -> dict[str, Any]:
        self.stop()
        return self.start_if_configured()

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            loop = self._loop
            client = self._client
            thread = self._thread
            self._loop = None
            self._client = None
            self._thread = None

        if client is not None:
            try:
                client._auto_reconnect = False
            except Exception:
                pass

        if loop and not loop.is_closed():
            try:
                async def _shutdown():
                    if client is not None and getattr(client, "_conn", None) is not None:
                        try:
                            await client._conn.close()
                        except Exception:
                            pass
                    loop.stop()

                asyncio.run_coroutine_threadsafe(_shutdown(), loop)
            except Exception:
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except Exception:
                    pass

        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

        if self.state != "disabled":
            self.state = "stopped"

    def _run_worker(self, app_id: str, app_secret: str) -> None:
        """Run `lark_oapi.ws.Client` inside an isolated asyncio event loop thread with resilient auto-retry."""
        import time as _time

        try:
            import lark_oapi as lark
            from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
            from lark_oapi.event.callback.model.p2_card_action_trigger import (
                P2CardActionTrigger,
                P2CardActionTriggerResponse,
            )
            from lark_oapi.ws import client as ws_mod
        except Exception as exc:
            self.state = "error"
            self.last_error = f"加载 lark-oapi 失败: {exc}"
            return

        attempt = 0
        while not self._stop_requested:
            attempt += 1
            worker_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(worker_loop)
            ws_mod.loop = worker_loop
            with self._lock:
                if self._stop_requested:
                    worker_loop.close()
                    return
                self._loop = worker_loop

            def _on_im_message(data: P2ImMessageReceiveV1) -> None:
                self.events_received += 1
                self.last_event_at = _utc_iso()
                try:
                    raw_dict = json.loads(lark.JSON.marshal(data))
                except Exception as exc:
                    logger.warning("Failed to serialize P2ImMessageReceiveV1: %s", exc)
                    return
                logger.info(
                    "Feishu WS received im.message.receive_v1 (total=%d)",
                    self.events_received,
                )
                _BG_EXECUTOR.submit(self._safe_dispatch_im, raw_dict)

            def _on_card_action(data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
                self.events_received += 1
                self.last_event_at = _utc_iso()
                logger.info(
                    "Feishu WS received card.action.trigger (total=%d)",
                    self.events_received,
                )
                try:
                    raw_dict = json.loads(lark.JSON.marshal(data))
                except Exception as exc:
                    return P2CardActionTriggerResponse(
                        {"toast": {"type": "error", "content": f"解析卡片回调失败: {exc}"}}
                    )

                with db_module.SessionLocal() as db:
                    result = handle_card_callback(db, raw_dict, mode="live", run_background_post_actions=True)

                resp_dict: dict[str, Any] = {}
                if result.get("toast"):
                    resp_dict["toast"] = result["toast"]
                if result.get("card"):
                    resp_dict["card"] = result["card"]
                return P2CardActionTriggerResponse(resp_dict)

            event_handler = (
                lark.EventDispatcherHandler.builder("", "")
                .register_p2_im_message_receive_v1(_on_im_message)
                .register_p2_card_action_trigger(_on_card_action)
                .build()
            )

            ws_client = ws_mod.Client(
                app_id=app_id,
                app_secret=app_secret,
                event_handler=event_handler,
                log_level=lark.LogLevel.INFO,
                auto_reconnect=True,
            )

            def _on_reconnecting() -> None:
                if not self._stop_requested:
                    self.state = "reconnecting"

            def _on_reconnected() -> None:
                if not self._stop_requested:
                    self.state = "connected"
                    self.connected_at = _utc_iso()
                    self.last_error = ""

            ws_client.on_reconnecting = _on_reconnecting
            ws_client.on_reconnected = _on_reconnected
            with self._lock:
                self._client = ws_client

            try:
                worker_loop.run_until_complete(ws_client._connect())
                if self._stop_requested:
                    break
                attempt = 0
                self.state = "connected"
                self.connected_at = _utc_iso()
                self.last_error = ""
                worker_loop.create_task(ws_client._ping_loop())
                worker_loop.run_forever()
            except Exception as exc:
                if self._stop_requested:
                    break
                self.state = "reconnecting"
                self.last_error = str(exc)[:300]
                logger.warning("Feishu WebSocket handshake/run error (attempt %d): %s", attempt, exc)
                backoff = min(2 * attempt, 15)
                for _ in range(backoff * 2):
                    if self._stop_requested:
                        break
                    _time.sleep(0.5)
            finally:
                try:
                    ws_client._auto_reconnect = False
                    if not worker_loop.is_closed():
                        pending = asyncio.all_tasks(worker_loop)
                        for t in pending:
                            t.cancel()
                        if pending:
                            worker_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                        worker_loop.close()
                except Exception:
                    pass

    @staticmethod
    def _safe_dispatch_im(raw_dict: dict[str, Any]) -> None:
        try:
            dispatch_feishu_im_message_payload(raw_dict, mode="live")
        except Exception as exc:
            logger.exception("Error dispatching Feishu IM event: %s", exc)


feishu_ws_manager = FeishuWebSocketManager()
