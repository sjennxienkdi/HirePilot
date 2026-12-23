"""Feishu Natural-Language Hiring Copilot Agent (ReAct Function-Calling + Multi-Turn Memory).

Empowers HR and hiring managers to manage the entire recruiting lifecycle directly in Feishu DM
(or group @mention / Web Console) using plain Chinese natural language — no rigid slash commands needed:
1. Resume Analysis: Analyze pasted resume text, dropped PDF/DOCX files, or re-screen against another JD.
2. Reports & Cloud Docs: Generate live Feishu Cloud Docs (Interview Workbook, Comprehensive Decision Packet,
   or Recruiting Pipeline Summary) and push interactive Card JSON 2.0 approval cards.
3. Live Bitable Maintenance: Query, filter, update pipeline status, record HR calibration score/decision/note,
   batch-update candidates, delete records, and clean/reconcile the 19-column Feishu Bitable in-place.
4. Calendar & Interview Scheduling (Feishu Calendar v4 Open API): Check user free/busy slots, book real
   Feishu video interviews (attaching Cloud Doc links & inviting HR as attendee), list upcoming interviews,
   reschedule, and cancel events.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.screening_graph import parse_job_description, run_screening_pipeline
from backend.core.config import persist_env_values, settings
from backend.core.talent_index import talent_index
from backend.harness.grounding import recalculate_evaluation_with_weights
from backend.harness.llm_gateway import llm_gateway
from backend.models.orm import (
    AgentMemory,
    Candidate,
    FeishuChatMemory,
    FeishuEventLog,
    HiringFeedback,
    InterviewSession,
    JobDescription,
    PendingResumeUpload,
)
from backend.services.feishu import (
    CN_TZ,
    PIPELINE_STATUS_LABELS,
    _compute_quick_interview_slots,
    build_decision_packet_markdown,
    build_interview_schedule_card,
    build_jd_created_card,
    build_recruiting_summary_markdown,
    build_screening_card,
    ensure_candidate_feishu_resume_url,
    classify_uploaded_document,
    create_custom_feishu_doc_via_openapi,
    create_feishu_doc_via_openapi,
    create_feishu_interview_event,
    delete_bitable_records,
    delete_feishu_calendar_event,
    list_feishu_calendar_events,
    push_interactive_card,
    query_feishu_freebusy,
    rank_jds_for_resume,
    recommend_existing_candidates_for_jd,
    resolve_feishu_active_jd,
    schedule_live_bitable_delete,
    schedule_live_bitable_upsert,
    sync_all_candidates_to_bitable,
    sync_candidate_to_bitable,
    update_feishu_calendar_event,
)
from backend.services.flywheel import (
    build_calibration_memory_xml,
    compute_flywheel_insights,
    delete_agent_memory,
    list_agent_memories,
    normalize_weights,
    record_candidate_calibration,
    record_question_feedback,
    save_agent_memory,
)
from backend.services.lifecycle import (
    JD_STATUS_LABELS,
    check_jd_fill_status,
    compute_candidate_activity,
    reactivate_candidate_talent,
    sweep_expired_talent_pool,
    update_jd_lifecycle_status,
)

logger = logging.getLogger("hirepilot.feishu_agent")

# ============================================================
# 1. Per-Chat Multi-Turn Memory Store (TTL 24h, SQLite-Persisted + Thread-Safe)
# ============================================================

_MEMORY_LOCK = threading.Lock()
_CHAT_MEMORY: dict[str, dict[str, Any]] = {}
_MEMORY_TTL_SECONDS = 24 * 3600
_MAX_HISTORY_MESSAGES = 30
_LLM_CONTEXT_HISTORY_MESSAGES = 16

# ============================================================
# 1b. Inbound Attachment & Long-Text Store (Lossless Tool Handoff)
# ============================================================

_ATTACHMENT_LOCK = threading.Lock()
_ATTACHMENT_STORE: dict[str, dict[str, Any]] = {}
_ATTACHMENT_TTL_SECONDS = 2 * 3600
_MAX_ATTACHMENTS = 100


def stage_inbound_attachment(
    filename: str,
    raw_text: str,
    raw_bytes: bytes = b"",
    *,
    kind: str = "file",
) -> str:
    """Stash full inbound file bytes + extracted text (or long pasted text) so the LLM Agent
    can pass a short `attachment_id` to tools without re-emitting thousands of tokens."""
    att_id = f"att_{uuid.uuid4().hex[:10]}"
    now_ts = time.time()
    with _ATTACHMENT_LOCK:
        # Evict expired entries and cap memory footprint
        expired = [k for k, v in _ATTACHMENT_STORE.items() if now_ts - float(v.get("created_at", 0)) > _ATTACHMENT_TTL_SECONDS]
        for k in expired:
            _ATTACHMENT_STORE.pop(k, None)
        while len(_ATTACHMENT_STORE) >= _MAX_ATTACHMENTS:
            oldest_k = min(_ATTACHMENT_STORE.keys(), key=lambda k: float(_ATTACHMENT_STORE[k].get("created_at", 0)))
            _ATTACHMENT_STORE.pop(oldest_k, None)
        _ATTACHMENT_STORE[att_id] = {
            "attachment_id": att_id,
            "filename": (filename or "uploaded_document.txt").strip(),
            "raw_text": raw_text or "",
            "raw_bytes": raw_bytes or b"",
            "kind": kind,
            "created_at": now_ts,
        }
    return att_id


def get_inbound_attachment(attachment_id: str) -> dict[str, Any] | None:
    key = (attachment_id or "").strip()
    if not key:
        return None
    with _ATTACHMENT_LOCK:
        item = _ATTACHMENT_STORE.get(key)
        if not item:
            return None
        if time.time() - float(item.get("created_at", 0)) > _ATTACHMENT_TTL_SECONDS:
            _ATTACHMENT_STORE.pop(key, None)
            return None
        return item



_STATUS_ALIAS_MAP: dict[str, str] = {
    "screened": "screened",
    "待评审": "screened",
    "待筛选": "screened",
    "初筛": "screened",
    "advance_interview": "advance_interview",
    "推进": "advance_interview",
    "推进面试": "advance_interview",
    "推进正式面试": "advance_interview",
    "已推进正式面试": "advance_interview",
    "正式面试": "advance_interview",
    "约面": "advance_interview",
    "一面": "advance_interview",
    "interviewing": "interviewing",
    "面试中": "interviewing",
    "ai/人工面试中": "interviewing",
    "模拟面试中": "interviewing",
    "talent_pool": "talent_pool",
    "人才库": "talent_pool",
    "放入人才库": "talent_pool",
    "已放入人才库": "talent_pool",
    "储备": "talent_pool",
    "待定": "talent_pool",
    "expired": "expired",
    "超时失效": "expired",
    "超时失效归档": "expired",
    "已失效": "expired",
    "过期": "expired",
    "rejected": "rejected",
    "淘汰": "rejected",
    "不合适": "rejected",
    "暂不合适": "rejected",
    "暂不推进": "rejected",
    "已淘汰": "rejected",
    "已淘汰归档": "rejected",
    "归档": "rejected",
    "offer": "offer",
    "录用": "offer",
    "发offer": "offer",
    "发 offer": "offer",
    "建议录用": "offer",
    "终面通过": "offer",
}


def _normalize_pipeline_status(raw: str) -> str | None:
    clean = (raw or "").strip().lower()
    if not clean:
        return None
    if clean in _STATUS_ALIAS_MAP:
        return _STATUS_ALIAS_MAP[clean]
    for k, v in _STATUS_ALIAS_MAP.items():
        if k in clean:
            return v
    return None


def _empty_memory_bucket(now: float) -> dict[str, Any]:
    return {
        "messages": [],
        "last_candidate_id": "",
        "last_candidate_name": "",
        "last_jd_id": "",
        "last_jd_title": "",
        "last_event_id": "",
        "last_pending_id": "",
        "last_card_type": "",
        "updated_at": now,
    }


def _load_memory_bucket_from_db(chat_key: str, now: float) -> dict[str, Any] | None:
    """Hydrate a chat's 24-hour rolling memory from SQLite so server restarts never cause amnesia."""
    try:
        from backend.core import database as db_module

        with db_module.SessionLocal() as mem_db:
            row = mem_db.query(FeishuChatMemory).filter(FeishuChatMemory.chat_key == chat_key).first()
            if not row:
                return None
            upd = row.updated_at
            upd_ts = (
                upd.replace(tzinfo=timezone.utc).timestamp()
                if upd and upd.tzinfo is None
                else (upd.timestamp() if upd else 0.0)
            )
            if now - upd_ts > _MEMORY_TTL_SECONDS:
                mem_db.delete(row)
                mem_db.commit()
                return None
            msgs = json.loads(row.messages_json or "[]")
            if not isinstance(msgs, list):
                msgs = []
            return {
                "messages": msgs[-_MAX_HISTORY_MESSAGES:],
                "last_candidate_id": row.last_candidate_id or "",
                "last_candidate_name": row.last_candidate_name or "",
                "last_jd_id": row.last_jd_id or "",
                "last_jd_title": row.last_jd_title or "",
                "last_event_id": row.last_event_id or "",
                "last_pending_id": row.last_pending_id or "",
                "last_card_type": row.last_card_type or "",
                "updated_at": upd_ts or now,
            }
    except Exception:
        return None


def _persist_memory_bucket_to_db(chat_key: str, snapshot: dict[str, Any]) -> None:
    """Write-through 24-hour chat memory to SQLite (non-fatal if DB unavailable)."""
    try:
        from backend.core import database as db_module

        with db_module.SessionLocal() as mem_db:
            row = mem_db.query(FeishuChatMemory).filter(FeishuChatMemory.chat_key == chat_key).first()
            if not row:
                row = FeishuChatMemory(chat_key=chat_key)
                mem_db.add(row)
            row.messages_json = json.dumps(
                (snapshot.get("messages") or [])[-_MAX_HISTORY_MESSAGES:], ensure_ascii=False
            )
            row.last_candidate_id = str(snapshot.get("last_candidate_id") or "")
            row.last_candidate_name = str(snapshot.get("last_candidate_name") or "")
            row.last_jd_id = str(snapshot.get("last_jd_id") or "")
            row.last_jd_title = str(snapshot.get("last_jd_title") or "")
            row.last_event_id = str(snapshot.get("last_event_id") or "")
            row.last_pending_id = str(snapshot.get("last_pending_id") or "")
            row.last_card_type = str(snapshot.get("last_card_type") or "")
            row.updated_at = datetime.now(timezone.utc)
            mem_db.commit()
    except Exception:
        pass


def _get_memory_bucket(chat_key: str) -> dict[str, Any]:
    now = time.time()
    need_db_load = False
    with _MEMORY_LOCK:
        # Opportunistic expiry cleanup
        expired = [k for k, v in _CHAT_MEMORY.items() if now - float(v.get("updated_at", 0)) > _MEMORY_TTL_SECONDS]
        for k in expired:
            _CHAT_MEMORY.pop(k, None)
        bucket = _CHAT_MEMORY.get(chat_key)
        if bucket is not None:
            bucket["updated_at"] = now
            return bucket
        need_db_load = True

    hydrated = _load_memory_bucket_from_db(chat_key, now) if need_db_load else None
    with _MEMORY_LOCK:
        bucket = _CHAT_MEMORY.get(chat_key)
        if bucket is None:
            bucket = hydrated if hydrated is not None else _empty_memory_bucket(now)
            _CHAT_MEMORY[chat_key] = bucket
        bucket["updated_at"] = now
        return bucket


def remember_chat_context(
    chat_key: str,
    *,
    candidate_id: str = "",
    candidate_name: str = "",
    jd_id: str = "",
    jd_title: str = "",
    event_id: str = "",
    clear_event_id: bool = False,
    pending_id: str = "",
    card_type: str = "",
    system_note: str = "",
) -> None:
    """Record contextual entity references (persisted for 24h in SQLite across restarts)."""
    clean_key = (chat_key or "").strip()
    if not clean_key:
        return
    bucket = _get_memory_bucket(clean_key)
    with _MEMORY_LOCK:
        if candidate_id:
            bucket["last_candidate_id"] = candidate_id
        if candidate_name:
            bucket["last_candidate_name"] = candidate_name
        if jd_id:
            bucket["last_jd_id"] = jd_id
        if jd_title:
            bucket["last_jd_title"] = jd_title
        if clear_event_id:
            bucket["last_event_id"] = ""
        elif event_id:
            bucket["last_event_id"] = event_id
        if pending_id:
            bucket["last_pending_id"] = pending_id
        if card_type:
            bucket["last_card_type"] = card_type
        if system_note:
            bucket["messages"].append({"role": "assistant", "content": system_note})
            bucket["messages"] = bucket["messages"][-_MAX_HISTORY_MESSAGES:]
        bucket["updated_at"] = time.time()
        snapshot = {
            **bucket,
            "messages": list(bucket["messages"]),
        }
    _persist_memory_bucket_to_db(clean_key, snapshot)


def clear_chat_memory(chat_key: str = "") -> None:
    """Clear conversation memory for a specific chat (or all chats if omitted) in both RAM and SQLite."""
    with _MEMORY_LOCK:
        if chat_key:
            _CHAT_MEMORY.pop(chat_key, None)
        else:
            _CHAT_MEMORY.clear()
    try:
        from backend.core import database as db_module

        with db_module.SessionLocal() as mem_db:
            if chat_key:
                mem_db.query(FeishuChatMemory).filter(FeishuChatMemory.chat_key == chat_key).delete()
            else:
                mem_db.query(FeishuChatMemory).delete()
            mem_db.commit()
    except Exception:
        pass


# ============================================================
# 2. Candidate / JD Resolution Helpers
# ============================================================

def _resolve_candidate(
    db: Session,
    *,
    candidate_id: str = "",
    name: str = "",
    jd_keyword: str = "",
    fallback_candidate_id: str = "",
) -> tuple[Candidate | None, dict[str, Any] | None]:
    """Resolve a single candidate unambiguously, returning `(cand, error_dict)`."""
    if candidate_id.strip():
        c = db.query(Candidate).filter(Candidate.id == candidate_id.strip()).first()
        if c:
            return c, None
        return None, {"ok": False, "error": f"未找到 ID 为 {candidate_id} 的候选人"}

    clean_name = (name or "").strip()
    if not clean_name and fallback_candidate_id.strip():
        c = db.query(Candidate).filter(Candidate.id == fallback_candidate_id.strip()).first()
        if c:
            return c, None

    if not clean_name:
        return None, {"ok": False, "error": "请指定候选人姓名或 ID（例如：赵博）"}

    jds_map = {j.id: j.title for j in db.query(JobDescription).all()}
    all_cands = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    exact = [c for c in all_cands if c.name.strip() == clean_name]
    matches = exact or [c for c in all_cands if clean_name.lower() in c.name.lower()]
    if jd_keyword.strip():
        kw = jd_keyword.strip().lower()
        filtered = [c for c in matches if kw in jds_map.get(c.jd_id, "").lower()]
        if filtered:
            matches = filtered

    if not matches:
        return None, {"ok": False, "error": f"未找到姓名包含「{clean_name}」的候选人"}
    if len(matches) > 1:
        unique_jd_ids = {m.jd_id for m in matches}
        # If multiple rows for the same candidate belong to the exact same JD (e.g. re-uploaded resume),
        # pick the highest-scored / latest record cleanly instead of falsely claiming multi-JD ambiguity.
        if len(unique_jd_ids) == 1:
            matches.sort(
                key=lambda m: (
                    m.overall_score,
                    (m.updated_at or m.created_at or datetime.min).timestamp()
                    if (m.updated_at or m.created_at)
                    else 0.0,
                ),
                reverse=True,
            )
            return matches[0], None
        # If an active Feishu JD matches uniquely and no jd_keyword was specified, prefer active JD when unambiguous?
        # Keep strict multi-JD disambiguation when candidate truly spans multiple distinct JDs so we never mutate the wrong JD!
        return None, {
            "ok": False,
            "ambiguous": True,
            "error": f"「{clean_name}」在多个岗位存在记录，请指明岗位关键词或 candidate_id。",
            "matches": [
                {
                    "candidate_id": m.id,
                    "name": m.name,
                    "jd_title": jds_map.get(m.jd_id, ""),
                    "overall_score": round(m.overall_score, 1),
                    "pipeline_status_label": PIPELINE_STATUS_LABELS.get(m.pipeline_status, m.pipeline_status),
                }
                for m in matches
            ],
        }
    return matches[0], None


def _resolve_jd_by_keyword(db: Session, jd_keyword: str = "", jd_id: str = "") -> JobDescription | None:
    if jd_id.strip():
        jd = db.query(JobDescription).filter(JobDescription.id == jd_id.strip()).first()
        if jd:
            return jd
    if jd_keyword.strip():
        kw = jd_keyword.strip().lower()
        all_jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
        # Priority 1: explicit title match (stronger signal than department match)
        for j in all_jds:
            if kw in j.title.lower():
                return j
        # Priority 2: department match
        for j in all_jds:
            if kw in (j.department or "").lower():
                return j
    return resolve_feishu_active_jd(db)


# ============================================================
# 3. OpenAI Function-Calling Tool Specifications (30 Tools)
# ============================================================

AGENT_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_recruiting_overview",
            "description": "获取当前 HirePilot 招聘漏斗总览：活跃/已关闭岗位数、总候选人数、平均分、各流程状态与人才库活跃度（即将过期/超时失效人数）、当前默认筛岗 JD 和飞书多维表格直链。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_jobs",
            "description": "列出岗位 JD（含 ID、岗位名、部门、活跃状态[招聘中/暂停招聘/已招满结束]、录用进度 hired/headcount、候选人数及是否为当前默认筛岗）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "only_active": {"type": "boolean", "description": "是否仅列出「招聘中」的活跃岗位，默认 false"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_active_job",
            "description": "切换飞书机器人收简历与默认分析时的目标岗位 JD。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "岗位名称或部门关键词，例如 '核聚变' 或 'Agent'"},
                    "jd_id": {"type": "string", "description": "可选：精确岗位 ID"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_candidates",
            "description": "结构化搜索或筛选候选人/人才库名单。注意：当用户口语问「人才库有哪些人 / 看看人才库」时，指的是全库所有活跃候选人，请不要传 pipeline_status='talent_pool'（留空即可返回全部活跃候选人，仅在用户明确问「暂存储备池/待定储备」时才传 pipeline_status='talent_pool'）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "自然语言检索词或技能关键词（可选）"},
                    "name": {"type": "string", "description": "候选人姓名关键词（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词过滤（可选）"},
                    "pipeline_status": {"type": "string", "description": "精确流程状态过滤（留空查全部活跃候选人）：screened(待评审)/advance_interview(推进面试)/interviewing(面试中)/talent_pool(暂存储备池)/expired(超时失效)/rejected(已淘汰)/offer(建议录用)"},
                    "min_score": {"type": "number", "description": "最低匹配分（0-10）"},
                    "max_score": {"type": "number", "description": "最高匹配分（0-10）"},
                    "include_expired": {"type": "boolean", "description": "是否包含已超时失效归档的历史候选人，默认 false"},
                    "limit": {"type": "integer", "description": "最多返回条数，默认 15"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_candidate_detail",
            "description": "查看某位候选人的完整档案：0-10 综合分与五维分、原文证据、风险提示、HR校准分/备注、模拟面试分、云文档题本直链和当前状态。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（若用户指代上文候选人如'他/她'可留空）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词消歧（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_resume_text",
            "description": "当用户发送了候选人简历（上传 PDF/Word/TXT 文件或粘贴简历正文）时调用：对照指定或活跃 JD 执行完整 LangGraph 结构化解析、0-10 原文证据打分与 12 道定制出题，入库并自动同步多维表格、上传简历原件链接并推送审批卡片；若未指定岗位且存在多个招聘中岗位，则自动预匹配并弹出选岗反问卡片。优先传 attachment_id 避免重复抄写正文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "attachment_id": {"type": "string", "description": "推荐：本轮消息附带的原文/文件附件 ID（如 att_xxxx），直接无损读取全文与 PDF/Word 原件"},
                    "resume_text": {"type": "string", "description": "可选：若无 attachment_id 时传入完整简历正文"},
                    "jd_keyword": {"type": "string", "description": "目标岗位关键词（可选，默认使用当前活跃 JD 或触发多岗反问）"},
                    "push_card": {"type": "boolean", "description": "是否同时向当前会话推送 Card JSON 2.0 审批卡片，默认 true"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rescreen_candidate",
            "description": "对已有候选人执行重新评估（可结合最新 HR 飞轮权重重筛，或切换到另一个岗位 JD 重新打分），并自动原地更新飞书多维表格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "target_jd_keyword": {"type": "string", "description": "可选：若需换一个岗位评估，填目标岗位关键词"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_candidate_record",
            "description": "修改单个候选人的流程状态、HR校准分(0-10)、HR复核结论或HR备注，并立即原地回写飞书多维表格对应行（绝不重复插行）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空则尝试使用上文提及的候选人）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词消歧（可选）"},
                    "pipeline_status": {
                        "type": "string",
                        "description": "新的流程状态：screened(待评审) / advance_interview(已推进正式面试) / interviewing(面试中) / talent_pool(人才库) / offer(建议录用) / rejected(淘汰归档)",
                    },
                    "hr_calibrated_score": {"type": "number", "description": "HR 人工校准打分（0 到 10 之间）"},
                    "hr_decision": {"type": "string", "description": "HR 复核结论（如 '强烈推荐推进面试' / '建议安排一面' / '待人工复核' / '暂不推进'）"},
                    "hr_note": {"type": "string", "description": "HR 复核备注或偏好说明"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "batch_update_candidates",
            "description": "按分数区间、岗位、当前状态或名单批量修改多位候选人的流程状态，并自动批量原地更新飞书多维表格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "new_pipeline_status": {
                        "type": "string",
                        "description": "目标状态：screened / advance_interview / interviewing / talent_pool / offer / rejected",
                    },
                    "jd_keyword": {"type": "string", "description": "按岗位筛选（可选）"},
                    "current_status": {"type": "string", "description": "仅修改处于该状态的候选人（可选）"},
                    "min_score": {"type": "number", "description": "最低匹配分阈值（含）"},
                    "max_score": {"type": "number", "description": "最高匹配分阈值（含）"},
                    "candidate_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "明确指定的候选人姓名列表（可选）",
                    },
                },
                "required": ["new_pipeline_status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_candidate_record",
            "description": "从系统与飞书多维表格中同步删除某位候选人记录（仅当用户明确要求删除/移除某候选人时调用）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词消歧（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sync_and_clean_bitable",
            "description": "执行飞书多维表格全量原地校准同步：仅保留当前开放（招聘中）岗位的候选人（自动撤下已关闭/暂停岗位的行）、补齐 21 列 ATS 标准字段（含活跃状态与末列「简历附件」直链预览）、清理空白行/重复行与空默认列。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "生成真实飞书云文档报告（自动开放组织内可编辑权限并返回直链）。支持四种报告：interview_guide(候选人五段式面试官题本)、interview_transcript(候选人 AI 初面完整逐字文字稿与五维复盘)、decision_packet(候选人综合录用评审单)、recruiting_summary(岗位/全局招聘进展汇总报告)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_type": {
                        "type": "string",
                        "enum": ["interview_guide", "interview_transcript", "decision_packet", "recruiting_summary"],
                        "description": "报告类型",
                    },
                    "name": {"type": "string", "description": "候选人姓名（当 report_type 为 interview_guide / interview_transcript / decision_packet 时使用）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词（用于消歧，或指定 recruiting_summary 的盘点岗位；留空则盘点全部岗位）"},
                },
                "required": ["report_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "push_candidate_card",
            "description": "向当前飞书私聊或招聘群推送候选人的交互式审批卡片（Card JSON 2.0，可直接点击推进/淘汰/发起AI初面/按需生成真人面试题本）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "push_jd_card",
            "description": "向当前飞书私聊或招聘群重新推送指定岗位 JD 的建岗与硬性初筛门槛下拉表单卡片（Card JSON 2.0）。当用户说「没看到建岗卡片/门槛选项」「重新发一遍建岗/门槛卡片」时优先调用本工具！",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "岗位名称关键词（可选，不填则默认取最近建岗/操作的岗位）"},
                    "jd_id": {"type": "string", "description": "岗位 ID（可选）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_calendar_freebusy",
            "description": "扫描当前用户飞书日历真实忙闲时段（含前后 15 分钟缓冲），返回未来几天或指定日期的无冲突面试推荐空档。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_date": {"type": "string", "description": "可选：指定日期 YYYY-MM-DD（例如 2026-12-21）"},
                    "days_ahead": {"type": "integer", "description": "向前扫描天数，默认 3"},
                    "slot_minutes": {"type": "integer", "description": "每场面试时长（分钟），默认 60"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_calendar_events",
            "description": "查询当前已预约的飞书招聘面试日程列表（包含 event_id、主题、时间段与飞书视频会议链接）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "days_ahead": {"type": "integer", "description": "查询未来多少天内的面试日程，默认 7"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "push_schedule_card",
            "description": "向当前飞书会话推送候选人的「飞书视频会议预约卡片（Card JSON 2.0）」，展示未来无冲突推荐空档一键按钮和自定义日期时间选择器。当用户想给候选人约飞书会议/一面但【未给出具体日期时间】时，务必优先调用本工具，绝不要擅自挑时间直接调用 schedule_interview 建日程！",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空则尝试使用上文候选人）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词（可选）"},
                    "target_date": {"type": "string", "description": "可选：指定日期 YYYY-MM-DD（如用户提到明天/后天但没给具体几点）"},
                    "duration_minutes": {"type": "integer", "description": "每场面试时长（分钟），默认 60"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_interview",
            "description": "在真实飞书日历为候选人预约正式面试日程（自带飞书视频会议 VC 链接 + 自动附带面试题本云文档 + 邀请当前 HR 为参会人直达其飞书日历 + 自动推进多维表格状态）。仅在用户明确给出了具体日期和时间（或明确说「直接约最早空档」）时才调用！",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空则尝试使用上文候选人）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词（可选）"},
                    "start_time": {"type": "string", "description": "面试开始时间，必须为绝对格式 YYYY-MM-DD HH:MM（北京时间）"},
                    "end_time": {"type": "string", "description": "可选：结束时间 YYYY-MM-DD HH:MM；留空则按 duration_minutes 自动计算"},
                    "duration_minutes": {"type": "integer", "description": "面试时长（分钟），默认 60"},
                    "interviewer_name": {"type": "string", "description": "面试官称呼，默认 '面试官'"},
                    "notes": {"type": "string", "description": "附加日程备注（可选）"},
                },
                "required": ["start_time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_or_cancel_calendar_event",
            "description": "修改/改期或取消已预约的飞书面试日程。可通过 event_id 或候选人姓名自动匹配最近的面试日程。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["reschedule", "cancel"], "description": "reschedule(改期/修改) 或 cancel(取消删除)"},
                    "event_id": {"type": "string", "description": "日程 event_id（可选，未提供时根据 candidate_name 自动查找）"},
                    "candidate_name": {"type": "string", "description": "候选人姓名关键词（用于定位日程）"},
                    "new_start_time": {"type": "string", "description": "当 action=reschedule 时，新的开始时间 YYYY-MM-DD HH:MM"},
                    "new_end_time": {"type": "string", "description": "可选：新的结束时间 YYYY-MM-DD HH:MM"},
                    "duration_minutes": {"type": "integer", "description": "当仅给 new_start_time 时的时长，默认 60"},
                    "new_summary": {"type": "string", "description": "可选：新的日程标题"},
                    "reason": {"type": "string", "description": "取消或改期原因（可选）"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_job_description",
            "description": "当用户发来一段岗位 JD 文本、截图或上传了岗位 JD 文件、要求建立新岗位时调用：自动结构化解析岗位名称、部门、必备技能与加分项，存入岗位库并推送建岗卡片。若用户同时交代了硬性门槛（最低年限/学历/985·211/必备技能/城市）可一并传入；若未交代，建岗后请顺手反问用户是否需要设定硬性初筛门槛。优先传 attachment_id 无损读取全文。注意：建岗后不要自动去人才库捞人。",
            "parameters": {
                "type": "object",
                "properties": {
                    "attachment_id": {"type": "string", "description": "推荐：本轮消息附带的原文/文件附件 ID（如 att_xxxx），直接无损读取完整 JD 正文，无需抄写全文"},
                    "raw_text": {"type": "string", "description": "可选：若无 attachment_id 时传入完整的岗位 JD 描述文本"},
                    "title": {"type": "string", "description": "可选：明确指定的岗位名称"},
                    "department": {"type": "string", "description": "可选：所属部门名称"},
                    "headcount": {"type": "integer", "description": "计划招聘人数（默认 1）"},
                    "set_as_active": {"type": "boolean", "description": "是否将该新岗位设为当前默认筛岗 JD，默认 false（不锁定时发简历会自动匹配活跃多岗并反问确认）"},
                    "min_years": {"type": "number", "description": "可选：建岗时直接设定的最低工作年限硬门槛"},
                    "min_education": {"type": "string", "enum": ["any", "college", "bachelor", "master", "phd"], "description": "可选：建岗时直接设定的最低学历硬门槛"},
                    "school_tier": {"type": "string", "enum": ["any", "985", "211", "top_global"], "description": "可选：建岗时直接设定的院校层次硬门槛"},
                    "required_skills": {"type": "array", "items": {"type": "string"}, "description": "可选：建岗时直接设定的必备技能硬门槛"},
                    "location": {"type": "string", "description": "可选：建岗时直接设定的城市硬门槛"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_job_status",
            "description": "管理岗位 JD 活跃生命周期状态：招满结束招聘(closed)、暂停招聘(paused)或重新开启招聘(active)，并可调整计划招聘人数 headcount。关闭或暂停后该岗位将不再参与自动筛岗与简历多岗匹配推荐。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "岗位名称或部门关键词（留空则尝试操作上文提及或当前默认岗位）"},
                    "jd_id": {"type": "string", "description": "可选：精确岗位 ID"},
                    "status": {
                        "type": "string",
                        "enum": ["active", "paused", "closed"],
                        "description": "目标状态：active(招聘中) / paused(暂停招聘) / closed(已招满结束)",
                    },
                    "close_reason": {"type": "string", "description": "关闭或暂停原因（如 '已录用赵博招满结束' / '需求暂缓'）"},
                    "headcount": {"type": "integer", "description": "可选：更新计划招聘人数"},
                },
                "required": ["status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_talent_lifecycle",
            "description": "人才库活跃状态与时间淘汰管理：巡检哪些人才库/待评审候选人已超期或即将过期(inspect)、立即将超时未活跃候选人归档为「超时失效归档」并同步多维表格(sweep)、或重新激活某位已过期/休眠候选人刷新其活跃有效期(reactivate)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["inspect", "sweep", "reactivate"],
                        "description": "inspect(巡检预演，不改数据) / sweep(执行超期淘汰归档) / reactivate(重新激活候选人)",
                    },
                    "ttl_days": {"type": "integer", "description": "可选：自定义人才库淘汰阈值天数（默认使用系统配置的 TALENT_POOL_TTL_DAYS，通常 90 天）"},
                    "name": {"type": "string", "description": "当 action=reactivate 时，要重新激活的候选人姓名"},
                    "candidate_id": {"type": "string", "description": "可选：候选人 ID"},
                    "target_status": {
                        "type": "string",
                        "enum": ["talent_pool", "screened", "advance_interview"],
                        "description": "重新激活后的目标流程状态，默认 talent_pool",
                    },
                    "note": {"type": "string", "description": "重新激活时的备注说明（可选）"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_active_job",
            "description": "取消锁定默认筛岗岗位，切回「智能多岗匹配与反问选岗模式」（后续发简历会自动算出与所有 JD 的匹配度并用选项卡片反问用户选哪个岗）。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_resume_to_jds",
            "description": "快速评估一份简历（上传文件/粘贴文本/已有候选人）与系统内全部在招岗位的匹配度，按 0-10 分和百分比排序返回 Top 4 最匹配岗位选项；对新收到的简历默认同时暂存并推送 Card 2.0 选岗下拉卡片。",
            "parameters": {
                "type": "object",
                "properties": {
                    "attachment_id": {"type": "string", "description": "推荐：本轮消息附带的简历附件 ID（如 att_xxxx）"},
                    "resume_text": {"type": "string", "description": "待评估的简历正文（与 attachment_id / candidate_name 任选其一）"},
                    "candidate_name": {"type": "string", "description": "已有候选人姓名（与 attachment_id / resume_text 任选其一）"},
                    "top_k": {"type": "integer", "description": "返回前几个最匹配岗位，默认 4"},
                    "push_card": {"type": "boolean", "description": "对新收到的简历是否同时暂存并推送 Card 2.0 选岗下拉卡片，默认 true"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confirm_pending_resume_jd",
            "description": "当系统刚暂存了一份待选岗位的简历、且用户通过自然语言回复选择某个岗位（如'选第1个'/'按核聚变那个岗筛'）时调用，立即对该简历执行完整 LangGraph 深度评估、12道出题并同步多维表格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pending_id": {"type": "string", "description": "待选岗简历的暂存 ID（留空自动取本会话最新待选简历）"},
                    "choice_rank": {"type": "integer", "description": "用户选择的推荐序号（如 1、2、3）"},
                    "jd_keyword": {"type": "string", "description": "或用户指定的岗位名称关键词"},
                    "jd_id": {"type": "string", "description": "可选：精确岗位 ID"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_org_memory",
            "description": "沉淀一条持久化长期记忆（写入 SQLite，重启不丢失）。用人偏好与面试规则会自动注入后续 LangGraph 简历筛选、出题和模拟面试的数据飞轮中；日程偏好会被约面 Agent 长期遵守。",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "要长期记住的规则/偏好，如'核聚变岗位重点看确定性校验与物理仿真，不强制要求飞书经验'或'面试官陈锋周三下午不方便约面'"},
                    "category": {
                        "type": "string",
                        "enum": ["hiring_preference", "interview_rule", "scheduling_preference", "workflow_preference"],
                        "description": "记忆分类：hiring_preference(用人标准偏好) / interview_rule(出题与面试要求) / scheduling_preference(约面日程习惯) / workflow_preference(流程协作偏好)",
                    },
                    "jd_keyword": {"type": "string", "description": "可选：若仅针对某一个岗位生效，填岗位关键词；留空则为全组织通用记忆"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_org_memories",
            "description": "查看 Agent 当前已经持久化记住的全部组织/岗位用人偏好、面试规则和约面日程习惯。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "可选：按岗位过滤"},
                    "category": {"type": "string", "description": "可选：按分类过滤"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_org_memory",
            "description": "遗忘/删除某条过时的长期记忆规则。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "记忆 ID（如 mem_xxx）"},
                    "keyword": {"type": "string", "description": "按内容关键词匹配删除"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_flywheel_insights",
            "description": "查看数据飞轮运行状态：AI-HR 评分一致率、累计校准次数、高赞/标踩面试题风格、已生效五维权重及长期记忆条数。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "可选：指定岗位关键词；留空查全组织"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_jd_weights",
            "description": "通过自然语言调整某个岗位的五维评分权重（自动归一化为100%），并瞬时零延迟重算该岗位全部已有候选人分数且同步原地更新飞书多维表格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "岗位关键词（留空则使用当前活跃 JD）"},
                    "weights": {
                        "type": "object",
                        "description": "五维权重映射，键名从 ['核心技能匹配', '项目深度与含金量', '工作经验契合度', '教育与基础素质', '加分项与成长潜力'] 中选取，值可为百分比(如35)或小数(0.35)",
                    },
                    "recalculate_existing": {"type": "boolean", "description": "是否立刻重算该岗位已有候选人分数并同步表格，默认 true"},
                },
                "required": ["weights"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rate_interview_question",
            "description": "对候选人定制面试题库中的某道题点赞(up)或点踩(down)以训练数据飞轮，让后续出题更贴合团队口味。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空取上文候选人）"},
                    "question_id": {"type": "integer", "description": "题目编号（如 1 到 12）"},
                    "rating": {"type": "string", "enum": ["up", "down"], "description": "up(好题点赞) 或 down(泛题点踩)"},
                    "note": {"type": "string", "description": "评价原因（可选）"},
                },
                "required": ["question_id", "rating"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_candidates",
            "description": "横向对比 2–4 位候选人的综合匹配分、五维得分、核心技能差异、风险项、HR 校准分与 AI 模拟面试表现，辅助录用决策。",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要对比的 2-4 位候选人姓名列表",
                    },
                    "jd_keyword": {"type": "string", "description": "可选：岗位关键词消歧"},
                },
                "required": ["candidate_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_candidates_for_jd",
            "description": "按需跨岗位人才库捞人（仅在用户主动提出需要从人才库捞人时调用）：扫描其他岗位中处于活跃有效期内（自动排除已超时失效、已淘汰、已录用）的候选人，推荐与目标岗位最匹配的 Top 候选人（附预估匹配分与剩余有效期）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "目标岗位关键词（留空取当前默认/最新岗位）"},
                    "top_k": {"type": "integer", "description": "返回推荐人数，默认 3"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_candidate_outreach",
            "description": "根据候选人真实档案、岗位亮点及已约面试日程/视频会议链接，一键起草专业可直接发送的面试邀请函、录用意向沟通、人才库关怀或礼貌拒信话术。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空取上文候选人）"},
                    "outreach_type": {
                        "type": "string",
                        "enum": ["interview_invite", "offer", "talent_pool", "rejection"],
                        "description": "话术类型：interview_invite(面试邀请函) / offer(录用沟通) / talent_pool(人才库储备关怀) / rejection(礼貌感谢拒信)",
                    },
                    "jd_keyword": {"type": "string", "description": "岗位关键词（可选）"},
                    "extra_notes": {"type": "string", "description": "附加信息，如面试地点/携带材料等"},
                },
                "required": ["outreach_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ai_interview_invite",
            "description": "为指定候选人生成专属独立 AI 初面邀请链接（候选人免登录打开浏览器即可语音/文字完成 11 轮五段式 AI 初面，结束后自动生成 5 维初面评估报告推送回飞书并同步多维表格），同时推送 AI 初面邀请卡片与可直接复制的邀请话术。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空则尝试使用上文候选人）"},
                    "candidate_id": {"type": "string", "description": "候选人 ID（可选）"},
                    "persona_id": {
                        "type": "string",
                        "enum": ["warm_hr", "strict_cto", "fusion_lead", "pragmatic_pm"],
                        "description": "AI 面试官风格，默认 warm_hr（林婉·亲和型HRBP初面官）",
                    },
                    "max_turns": {"type": "integer", "description": "总面试轮数，默认 11（标准五段式初面）"},
                    "force_new": {"type": "boolean", "description": "是否强制重新生成新链接（默认 false，已有进行中邀请时直接复用）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hard_filter_candidates",
            "description": "按硬性招聘条件（最低/最高工作年限、最低学历 college/bachelor/master/phd、院校背景 985/211/海外名校、必备技能、最低匹配分、所在城市）对候选人进行结构化筛选，支持仅预览不改库(preview)、一键淘汰未达标候选人(reject)或批量转入人才库(talent_pool)并自动同步飞书多维表格。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "可选：限定只筛选某个岗位的候选人"},
                    "min_years": {"type": "number", "description": "最低工作年限要求（如 3 表示至少 3 年）"},
                    "max_years": {"type": "number", "description": "可选：最高工作年限上限"},
                    "min_education": {
                        "type": "string",
                        "enum": ["any", "college", "bachelor", "master", "phd"],
                        "description": "最低学历：any(不限) / college(大专+) / bachelor(本科+) / master(硕士+) / phd(博士)",
                    },
                    "school_tier": {
                        "type": "string",
                        "enum": ["any", "985", "211", "top_global"],
                        "description": "院校硬性门槛：any(不限) / 985(仅985) / 211(985与211) / top_global(985/211/海外名校)",
                    },
                    "required_skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必备硬技能关键词列表（如 ['Python', 'LangGraph']）",
                    },
                    "skill_match_mode": {
                        "type": "string",
                        "enum": ["all", "any"],
                        "description": "all(全部命中，默认) / any(任一命中)",
                    },
                    "min_score": {"type": "number", "description": "最低 AI 匹配分（0-10）"},
                    "location": {"type": "string", "description": "所在或意向城市关键词（如 '杭州'）"},
                    "action": {
                        "type": "string",
                        "enum": ["preview", "reject", "talent_pool"],
                        "description": "preview(仅预览，默认) / reject(一键淘汰未达标并同步表格) / talent_pool(未达标批量转入人才库)",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_jd_hard_criteria",
            "description": "为指定岗位（或刚刚建立的岗位）持久化设定、修改或清空结构化硬性初筛门槛（工作年限、本硕学历、985/211/海外名校、必备技能、最低匹配分、城市）。保存后在前端与飞书初筛卡片永久生效，且可随时再次修改。",
            "parameters": {
                "type": "object",
                "properties": {
                    "jd_keyword": {"type": "string", "description": "岗位关键词（留空默认操作刚刚建立或上文提及的岗位）"},
                    "jd_id": {"type": "string", "description": "可选：精确岗位 ID"},
                    "min_years": {"type": "number", "description": "最低工作年限（如 3；传 0 表示不限）"},
                    "max_years": {"type": "number", "description": "可选：最高工作年限上限"},
                    "min_education": {
                        "type": "string",
                        "enum": ["any", "college", "bachelor", "master", "phd"],
                        "description": "最低学历：any(不限) / college(大专+) / bachelor(本科+) / master(硕士+) / phd(博士)",
                    },
                    "school_tier": {
                        "type": "string",
                        "enum": ["any", "985", "211", "top_global"],
                        "description": "院校层次：any(不限) / 985(仅985) / 211(985与211) / top_global(985/211/海外名校)",
                    },
                    "required_skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必备硬技能列表",
                    },
                    "min_score": {"type": "number", "description": "最低 AI 匹配分（0-10）"},
                    "location": {"type": "string", "description": "所在或意向城市"},
                    "clear": {"type": "boolean", "description": "是否清空该岗位的全部硬性门槛（设为 true 时重置为不限）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_custom_interview_question",
            "description": "向指定候选人的面试题本追加一道由技术面试官或 HR 特别指定的必问加题（AI 面试官后续开面时将 100% 优先问到该题，并可选自动刷新飞书云文档题本）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "候选人姓名（留空则默认操作上文刚提及的候选人）"},
                    "candidate_id": {"type": "string", "description": "可选：候选人 ID"},
                    "jd_keyword": {"type": "string", "description": "可选：岗位关键词（消歧用）"},
                    "question": {"type": "string", "description": "要加入题本的问题正文"},
                    "stage": {
                        "type": "string",
                        "enum": ["jd_skill", "project_probe", "closing_fit", "project_intro", "intro"],
                        "description": "问题归属阶段：jd_skill(技术问题，默认) / project_probe(项目追问) / closing_fit(开放问题/协作意向) / project_intro(项目概述) / intro(自我介绍)",
                    },
                    "added_by": {
                        "type": "string",
                        "description": "出题身份，如「技术面试官」或「HR」（默认「技术面试官」）",
                    },
                    "competency_focus": {"type": "string", "description": "可选：希望重点考察的能力点"},
                    "expected_good_answer": {"type": "string", "description": "可选：理想回答要点"},
                    "difficulty": {
                        "type": "string",
                        "enum": ["基础", "进阶", "专家"],
                        "description": "题目难度（默认进阶）",
                    },
                    "refresh_feishu_doc": {
                        "type": "boolean",
                        "description": "若候选人已有飞书云文档题本，是否同步生成包含该加题的最新云文档（默认 true）",
                    },
                },
                "required": ["question"],
            },
        },
    },
]


# ============================================================
# 4. Deterministic Tool Executor
# ============================================================

def _execute_tool(
    db: Session,
    tool_name: str,
    args: dict[str, Any],
    *,
    chat_key: str,
    chat_id: str,
    operator_open_id: str,
    mode: str,
    current_attachment_id: str = "",
) -> dict[str, Any]:
    bucket = _get_memory_bucket(chat_key)
    fallback_cid = str(bucket.get("last_candidate_id") or "")

    def _resolve_payload_text(text_key: str, default_filename: str) -> tuple[str, str, bytes]:
        explicit_att = str(args.get("attachment_id") or "").strip()
        provided_text = str(args.get(text_key) or "").strip()
        att_obj = get_inbound_attachment(explicit_att) if explicit_att else None
        if att_obj is None and current_attachment_id and (not provided_text or len(provided_text) < 40):
            att_obj = get_inbound_attachment(current_attachment_id)
        if att_obj is None and current_attachment_id:
            # Even when the Vision LLM transcribed `provided_text` from an image, keep the original image bytes!
            candidate_att = get_inbound_attachment(current_attachment_id)
            if candidate_att and candidate_att.get("kind") == "image":
                att_obj = candidate_att
        if att_obj is not None:
            att_text = str(att_obj.get("raw_text") or "").strip()
            final_text = att_text if len(att_text) >= len(provided_text) else provided_text
            return (
                final_text,
                str(att_obj.get("filename") or default_filename),
                bytes(att_obj.get("raw_bytes") or b""),
            )
        return provided_text, default_filename, b""

    if tool_name == "get_recruiting_overview":
        cands = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
        jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
        sessions = db.query(InterviewSession).all()
        active_jd = resolve_feishu_active_jd(db)
        dist = {
            PIPELINE_STATUS_LABELS[k]: sum(1 for c in cands if c.pipeline_status == k)
            for k in ("screened", "advance_interview", "interviewing", "offer", "talent_pool", "expired", "rejected")
            if any(c.pipeline_status == k for c in cands)
        }
        active_jobs = sum(1 for j in jds if (j.status or "active") == "active")
        paused_jobs = sum(1 for j in jds if (j.status or "active") == "paused")
        closed_jobs = sum(1 for j in jds if (j.status or "active") == "closed")
        expiring_soon_n = 0
        expired_n = 0
        for c in cands:
            act = compute_candidate_activity(c)
            if act["activity_state"] == "expiring_soon":
                expiring_soon_n += 1
            elif act["activity_state"] == "expired":
                expired_n += 1
        bt_url = (
            f"https://feishu.cn/base/{settings.feishu_bitable_app_token.strip()}?table={settings.feishu_bitable_table_id.strip()}"
            if settings.is_feishu_bitable_configured
            else ""
        )
        active_top = [c for c in cands if (c.pipeline_status or "screened") not in ("expired", "rejected")][:5]
        return {
            "ok": True,
            "total_jobs": len(jds),
            "active_jobs": active_jobs,
            "paused_jobs": paused_jobs,
            "closed_jobs": closed_jobs,
            "total_candidates": len(cands),
            "expired_candidates": expired_n,
            "expiring_soon_candidates": expiring_soon_n,
            "talent_pool_ttl_days": settings.talent_pool_ttl_days,
            "avg_score": round(sum(c.overall_score for c in cands) / max(1, len(cands)), 1),
            "interview_sessions": len(sessions),
            "active_jd": {"id": active_jd.id, "title": active_jd.title, "department": active_jd.department} if active_jd else None,
            "status_distribution": dist,
            "top_candidates": [
                {
                    "candidate_id": c.id,
                    "name": c.name,
                    "overall_score": round(c.overall_score, 1),
                    "recommendation": c.recommendation,
                    "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                    "activity_label": compute_candidate_activity(c)["activity_label"],
                }
                for c in active_top
            ],
            "bitable_url": bt_url,
        }

    if tool_name == "list_jobs":
        only_active = bool(args.get("only_active", False))
        jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
        if only_active:
            jds = [j for j in jds if (j.status or "active") == "active"]
        cands = db.query(Candidate).all()
        active_jd = resolve_feishu_active_jd(db)
        return {
            "ok": True,
            "active_jd_id": active_jd.id if active_jd else "",
            "jobs": [
                {
                    "jd_id": j.id,
                    "title": j.title,
                    "department": j.department,
                    "status": j.status or "active",
                    "status_label": JD_STATUS_LABELS.get(j.status or "active", "招聘中"),
                    "headcount": j.headcount or 1,
                    "hired_count": sum(1 for c in cands if c.jd_id == j.id and c.pipeline_status == "offer"),
                    "close_reason": j.close_reason or "",
                    "candidate_count": sum(1 for c in cands if c.jd_id == j.id),
                    "is_active": bool(settings.feishu_active_jd_id.strip() == j.id and (j.status or "active") == "active"),
                }
                for j in jds
            ],
        }

    if tool_name == "switch_active_job":
        jd = _resolve_jd_by_keyword(db, str(args.get("jd_keyword") or ""), str(args.get("jd_id") or ""))
        if not jd:
            return {"ok": False, "error": "未找到匹配的岗位 JD，请先查看岗位列表。"}
        if (jd.status or "active") != "active":
            return {
                "ok": False,
                "error": f"岗位「{jd.title}」当前状态为「{JD_STATUS_LABELS.get(jd.status or 'closed', jd.status)}」，请先重新开启招聘后再设为默认筛岗岗位。",
            }
        settings.feishu_active_jd_id = jd.id
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": jd.id})
        except Exception:
            pass
        remember_chat_context(chat_key, jd_id=jd.id)
        return {
            "ok": True,
            "active_jd_id": jd.id,
            "title": jd.title,
            "department": jd.department,
            "message": f"已将默认筛选岗位切换为「{jd.title}」（{jd.department}）。",
        }

    if tool_name == "search_candidates":
        query_str = str(args.get("query") or "").strip()
        name_kw = str(args.get("name") or "").strip().lower()
        jd_kw = str(args.get("jd_keyword") or "").strip().lower()
        status_filter = _normalize_pipeline_status(str(args.get("pipeline_status") or ""))
        min_score = args.get("min_score")
        max_score = args.get("max_score")
        include_expired = bool(args.get("include_expired", False)) or status_filter == "expired"
        limit = max(1, min(30, int(args.get("limit") or 10)))

        jds_map = {j.id: j.title for j in db.query(JobDescription).all()}
        if query_str and not name_kw and not status_filter and min_score is None and max_score is None:
            res = talent_index.search_candidates(db, query=query_str, top_k=limit * 2)
            hits = res.get("results") or []
            if jd_kw:
                hits = [h for h in hits if jd_kw in str(h.get("jd_title") or "").lower()]
            if not include_expired:
                hits = [h for h in hits if h.get("pipeline_status") != "expired"]
            if len(hits) == 1:
                remember_chat_context(chat_key, candidate_id=hits[0]["candidate_id"], candidate_name=hits[0]["name"])
            top_hits = hits[:limit]
            hit_ids = [h["candidate_id"] for h in top_hits if h.get("candidate_id")]
            cand_map = (
                {c.id: c for c in db.query(Candidate).filter(Candidate.id.in_(hit_ids)).all()}
                if hit_ids
                else {}
            )
            enriched_items: list[dict[str, Any]] = []
            for h in top_hits:
                c_obj = cand_map.get(h["candidate_id"])
                eval_d = json.loads(c_obj.evaluation_json or "{}") if c_obj else {}
                parsed_d = json.loads(c_obj.parsed_json or "{}") if c_obj else {}
                matched_sk = (eval_d.get("matched_skills") or parsed_d.get("skills") or [])[:6]
                enriched_items.append(
                    {
                        "candidate_id": h["candidate_id"],
                        "name": h["name"],
                        "jd_title": h.get("jd_title", ""),
                        "overall_score": round(float(h.get("overall_score", 0.0)), 1),
                        "years_experience": round(float(c_obj.years_experience), 1) if c_obj else 0.0,
                        "education_level": (c_obj.education_level or "") if c_obj else "",
                        "matched_skills": matched_sk,
                        "matched_terms": (h.get("matched_terms") or [])[:6],
                        "summary": str(parsed_d.get("summary") or "")[:90],
                        "recommendation": h.get("recommendation", ""),
                        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(h.get("pipeline_status", ""), h.get("pipeline_status", "")),
                    }
                )
            return {
                "ok": True,
                "total": len(hits),
                "parsed_filters": [f.get("label") for f in (res.get("parsed_filters") or [])],
                "candidates": enriched_items,
            }

        rows = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
        matched: list[Candidate] = []
        for c in rows:
            if not include_expired and c.pipeline_status == "expired":
                continue
            jd_title = jds_map.get(c.jd_id, "")
            if name_kw and name_kw not in c.name.lower():
                continue
            if jd_kw and jd_kw not in jd_title.lower():
                continue
            if status_filter and c.pipeline_status != status_filter:
                continue
            if min_score is not None and c.overall_score < float(min_score):
                continue
            if max_score is not None and c.overall_score > float(max_score):
                continue
            if query_str:
                hay = f"{c.name} {jd_title} {c.recommendation} {c.hr_note} {c.evaluation_json}".lower()
                if not any(tok in hay for tok in query_str.lower().split()):
                    continue
            matched.append(c)

        if len(matched) == 1:
            remember_chat_context(chat_key, candidate_id=matched[0].id, candidate_name=matched[0].name, jd_id=matched[0].jd_id)

        return {
            "ok": True,
            "total": len(matched),
            "candidates": [
                {
                    "candidate_id": c.id,
                    "name": c.name,
                    "jd_title": jds_map.get(c.jd_id, ""),
                    "overall_score": round(c.overall_score, 1),
                    "hr_calibrated_score": c.hr_calibrated_score,
                    "hr_decision": c.hr_decision or "",
                    "hr_note": c.hr_note or "",
                    "recommendation": c.recommendation,
                    "pipeline_status": c.pipeline_status,
                    "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                    "activity_label": compute_candidate_activity(c)["activity_label"],
                    "remaining_days": compute_candidate_activity(c)["remaining_days"],
                    "feishu_doc_url": c.feishu_doc_url or "",
                }
                for c in matched[:limit]
            ],
        }

    if tool_name == "get_candidate_detail":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "未找到候选人"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        ev = json.loads(cand.evaluation_json or "{}")
        qs = json.loads(cand.questions_json or "[]")
        sess = (
            db.query(InterviewSession)
            .filter(InterviewSession.candidate_id == cand.id, InterviewSession.status == "completed")
            .order_by(InterviewSession.completed_at.desc())
            .first()
        )
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)
        act = compute_candidate_activity(cand)
        return {
            "ok": True,
            "candidate_id": cand.id,
            "name": cand.name,
            "jd_title": jd.title if jd else "",
            "years_experience": cand.years_experience,
            "education_level": cand.education_level,
            "overall_score": round(cand.overall_score, 1),
            "grounding_rate_pct": int(round(cand.grounding_rate * 100)),
            "recommendation": cand.recommendation,
            "pipeline_status": cand.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
            "activity_state": act["activity_state"],
            "activity_label": act["activity_label"],
            "inactive_days": act["inactive_days"],
            "remaining_days": act["remaining_days"],
            "archived_reason": cand.archived_reason or "",
            "hr_calibrated_score": cand.hr_calibrated_score,
            "hr_decision": cand.hr_decision or "",
            "hr_note": cand.hr_note or "",
            "matched_skills": (ev.get("matched_skills") or [])[:10],
            "missing_skills": (ev.get("missing_skills") or [])[:6],
            "strengths": (ev.get("strengths") or [])[:4],
            "red_flags": [
                f"[{rf.get('severity', 'medium')}] {rf.get('category')}: {rf.get('description')}"
                for rf in (ev.get("red_flags") or [])[:4]
            ],
            "detailed_rationale": ev.get("detailed_rationale", ""),
            "question_count": len(qs),
            "interview_score": round(sess.overall_score, 1) if sess else None,
            "feishu_doc_url": cand.feishu_doc_url or "",
            "feishu_record_id": cand.feishu_record_id or "",
        }

    if tool_name == "analyze_resume_text":
        raw_text, source_filename, raw_bytes = _resolve_payload_text("resume_text", "飞书私聊粘贴简历.txt")
        if len(raw_text) < 20:
            return {"ok": False, "error": "文本过短（少于 20 字），请提供更完整的内容或直接上传 PDF/DOCX 文件。"}

        # Offline fallback safety guard only (when LLM is online, trust the Agent's own tool choice!)
        if not settings.is_llm_configured:
            cls = classify_uploaded_document(source_filename, raw_text)
            if cls["doc_type"] == "jd":
                return _execute_tool(
                    db,
                    "create_job_description",
                    {"raw_text": raw_text, "set_as_active": False},
                    chat_key=chat_key,
                    chat_id=chat_id,
                    operator_open_id=operator_open_id,
                    mode=mode,
                    current_attachment_id=current_attachment_id,
                )

        jd_kw = str(args.get("jd_keyword") or "").strip()
        all_jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
        if not all_jds:
            return {"ok": False, "error": "当前系统暂无岗位 JD，请先把岗位 JD 发给我建立岗位后再分析简历。"}

        active_jds = [j for j in all_jds if (j.status or "active") == "active"]
        if not jd_kw and not active_jds:
            return {
                "ok": False,
                "error": "当前没有处于「招聘中」的活跃岗位 JD（已有岗位均已招满结束或暂停），请先发一份新岗位 JD 或重新开启对应岗位！",
            }

        # Smart multi-JD disambiguation: if no JD was specified AND no active JD is locked AND >= 2 ACTIVE JDs exist,
        # pre-match active JDs only, stage pending resume (preserving raw PDF/DOCX bytes!), push interactive JD selection Card 2.0, and ask HR!
        locked_active = (
            settings.feishu_active_jd_id.strip()
            and any(j.id == settings.feishu_active_jd_id.strip() for j in active_jds)
        )
        if not jd_kw and not locked_active and len(active_jds) >= 2:
            from backend.services.feishu_ws import stage_pending_resume_for_jd_selection

            return stage_pending_resume_for_jd_selection(
                db,
                filename=source_filename,
                raw_text=raw_text,
                raw_bytes=raw_bytes,
                chat_id=chat_id,
                operator=operator_open_id or "飞书用户",
                mode=mode,
            )

        jd = _resolve_jd_by_keyword(db, jd_kw)
        if not jd:
            return {"ok": False, "error": "当前系统暂无匹配岗位 JD，请先创建岗位后再分析简历。"}

        cid = f"cand_{uuid.uuid4().hex[:10]}"
        if raw_bytes:
            try:
                base = Path(source_filename or "resume.pdf").name
                cleaned_fn = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip()[:160] or "resume.pdf"
                up_dir = Path(settings.upload_dir)
                up_dir.mkdir(parents=True, exist_ok=True)
                (up_dir / f"{cid}__{cleaned_fn}").write_bytes(raw_bytes)
            except Exception:
                pass

        # Live Feishu fast two-phase delivery: overlap Drive upload with LLM, push card immediately
        # after parse+match (~3x faster), then generate 12-question workbook + Bitable sync + in-place PATCH asynchronously!
        use_fast_two_phase = mode == "live" and settings.is_llm_configured
        drive_fut = None
        if mode == "live" and settings.is_feishu_app_configured and raw_bytes:
            from backend.services.feishu import upload_resume_bytes_to_feishu_drive
            from backend.services.feishu_ws import _POST_SCREEN_EXECUTOR

            drive_fut = _POST_SCREEN_EXECUTOR.submit(
                upload_resume_bytes_to_feishu_drive,
                source_filename or f"{cid}.pdf",
                raw_bytes,
            )

        parsed_jd = json.loads(jd.parsed_json or "{}")
        cal_mem, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)
        result = run_screening_pipeline(
            candidate_id=cid,
            jd_id=jd.id,
            filename=source_filename,
            raw_jd_text=jd.raw_text,
            parsed_jd=parsed_jd,
            raw_resume_text=raw_text,
            calibration_memory=cal_mem,
            custom_weights=custom_weights,
            flywheel_meta=flywheel_meta,
            generate_questions_mode="skip",
        )
        parsed_res = result["parsed_resume"]
        evaluation = result["evaluation"]
        questions = result["questions"]

        pre_drive_url = ""
        if drive_fut is not None:
            try:
                pre_drive_url = str(drive_fut.result(timeout=0.5) or "").strip()
            except Exception:
                pre_drive_url = ""

        cand = Candidate(
            id=cid,
            jd_id=jd.id,
            name=parsed_res.get("name") or "飞书候选人",
            email=parsed_res.get("email", ""),
            phone=parsed_res.get("phone", ""),
            location=parsed_res.get("location", ""),
            years_experience=float(parsed_res.get("years_experience", 0.0)),
            education_level=parsed_res.get("education_level", ""),
            source_filename=source_filename,
            raw_text=raw_text,
            parsed_json=json.dumps(parsed_res, ensure_ascii=False),
            evaluation_json=json.dumps(evaluation, ensure_ascii=False),
            questions_json=json.dumps(questions, ensure_ascii=False),
            harness_trace_json=json.dumps(result.get("traces", []), ensure_ascii=False),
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
        try:
            talent_index.upsert_candidate(
                candidate_id=cand.id,
                jd_id=jd.id,
                name=cand.name,
                summary=parsed_res.get("summary", ""),
                skills=parsed_res.get("skills", []),
                raw_text=raw_text,
                overall_score=cand.overall_score,
            )
        except Exception:
            pass
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=jd.id)

        bt_synced = False
        if not use_fast_two_phase and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            bt_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书Agent简历分析入库")
            bt_synced = bt_log.status == "success"

        card_pushed = False
        sent_card_msg_id = ""
        if args.get("push_card", True):
            if not cand.feishu_resume_url and drive_fut is None:
                ensure_candidate_feishu_resume_url(db, cand)
            card = build_screening_card(
                cand,
                jd,
                evaluation,
                len(questions),
                questions_pending=False,
            )
            card_log = push_interactive_card(
                db,
                event_type="screening_card",
                title=f"飞书 Agent 初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
                candidate_id=cand.id,
                payload=card,
                chat_id=chat_id,
            )
            sent_card_msg_id = str(getattr(card_log, "external_id", "") or "")
            card_pushed = True

        if use_fast_two_phase:
            from backend.services.feishu_ws import schedule_async_post_screening

            schedule_async_post_screening(
                candidate_id=cand.id,
                jd_id=jd.id,
                card_message_id=sent_card_msg_id,
                sync_bitable=True,
                bitable_reason="飞书Agent简历分析入库",
                generate_questions=False,
            )

        return {
            "ok": True,
            "candidate_id": cand.id,
            "name": cand.name,
            "jd_title": jd.title,
            "overall_score": round(cand.overall_score, 1),
            "grounding_rate_pct": int(round(cand.grounding_rate * 100)),
            "recommendation": cand.recommendation,
            "matched_skills": (evaluation.get("matched_skills") or [])[:8],
            "strengths": (evaluation.get("strengths") or [])[:3],
            "red_flags": [rf.get("category") for rf in (evaluation.get("red_flags") or [])[:3]],
            "question_count": len(questions),
            "questions_generating_async": False,
            "bitable_synced": bt_synced,
            "card_pushed": card_pushed,
            **(
                {
                    "agent_reply_hint": (
                        f"初筛审批卡片已直接推送到飞书对话，请仅用 1-2 句简短中文确认（≤45字，含「{cand.name}」与 {cand.overall_score:.1f}/10 分），"
                        "提示可直接点「发起 AI 初面」，或跳过 AI 面点击按钮按需生成 12 道真人面试题本，切勿重复展开卡片正文。"
                    )
                }
                if (use_fast_two_phase and card_pushed)
                else {}
            ),
        }

    if tool_name == "rescreen_candidate":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "未找到候选人"}
        target_jd_kw = str(args.get("target_jd_keyword") or "").strip()
        jd = _resolve_jd_by_keyword(db, target_jd_kw) if target_jd_kw else db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD"}

        parsed_jd = json.loads(jd.parsed_json or "{}")
        cal_mem, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)
        result = run_screening_pipeline(
            candidate_id=cand.id,
            jd_id=jd.id,
            filename=cand.source_filename,
            raw_jd_text=jd.raw_text,
            parsed_jd=parsed_jd,
            raw_resume_text=cand.raw_text,
            calibration_memory=cal_mem,
            custom_weights=custom_weights,
            flywheel_meta=flywheel_meta,
            generate_questions_mode="skip",
        )
        old_score = round(cand.overall_score, 1)
        cand.jd_id = jd.id
        cand.parsed_json = json.dumps(result["parsed_resume"], ensure_ascii=False)
        cand.evaluation_json = json.dumps(result["evaluation"], ensure_ascii=False)
        cand.questions_json = json.dumps(result["questions"], ensure_ascii=False)
        cand.harness_trace_json = json.dumps(result.get("traces", []), ensure_ascii=False)
        cand.overall_score = float(result["evaluation"].get("overall_score", 0.0))
        cand.semantic_similarity = float(result["evaluation"].get("semantic_similarity", 0.0))
        cand.grounding_rate = float(result["evaluation"].get("grounding_rate", 1.0))
        cand.recommendation = result["evaluation"].get("recommendation", "待评估")
        cand.last_contacted_at = datetime.now(timezone.utc)
        cand.archived_reason = ""
        db.commit()
        db.refresh(cand)
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=jd.id)

        bt_synced = False
        if settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            bt_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书Agent重筛")
            bt_synced = bt_log.status == "success"

        return {
            "ok": True,
            "candidate_id": cand.id,
            "name": cand.name,
            "jd_title": jd.title,
            "old_score": old_score,
            "new_score": round(cand.overall_score, 1),
            "recommendation": cand.recommendation,
            "question_count": len(result["questions"]),
            "bitable_synced": bt_synced,
        }

    if tool_name == "update_candidate_record":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "未找到候选人"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()

        changes: list[str] = []
        raw_status = str(args.get("pipeline_status") or "").strip()
        if raw_status:
            norm_status = _normalize_pipeline_status(raw_status)
            if not norm_status:
                return {"ok": False, "error": f"无法识别的流程状态「{raw_status}」"}
            old_lbl = PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status)
            cand.pipeline_status = norm_status
            new_lbl = PIPELINE_STATUS_LABELS.get(norm_status, norm_status)
            changes.append(f"流程状态：{old_lbl} → {new_lbl}")

        hr_score = args.get("hr_calibrated_score")
        hr_decision = str(args.get("hr_decision") or "").strip()
        hr_note = str(args.get("hr_note") or "").strip()

        if hr_score is not None or hr_decision:
            eff_score = float(hr_score) if hr_score is not None else (
                cand.hr_calibrated_score if cand.hr_calibrated_score is not None else cand.overall_score
            )
            eff_decision = hr_decision or cand.hr_decision or (
                "强烈推荐推进面试" if eff_score >= 8.2 else ("建议安排一面" if eff_score >= 6.8 else "待人工复核")
            )
            record_candidate_calibration(
                db,
                candidate=cand,
                hr_score=eff_score,
                hr_decision=eff_decision,
                note=hr_note,
                sync_pipeline_status=False,
            )
            if hr_score is not None:
                changes.append(f"HR校准分：{eff_score:.1f}/10")
            if hr_decision:
                changes.append(f"HR复核结论：{eff_decision}")
            if hr_note:
                changes.append(f"HR备注：{hr_note}")
        elif hr_note:
            cand.hr_note = hr_note
            changes.append(f"HR备注：{hr_note}")

        cand.last_contacted_at = datetime.now(timezone.utc)
        if cand.pipeline_status not in ("rejected", "expired"):
            cand.archived_reason = ""

        db.commit()
        db.refresh(cand)
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)

        fill_status = check_jd_fill_status(db, jd) if cand.pipeline_status == "offer" and jd else None
        bitable_synced = False
        bitable_record_id = cand.feishu_record_id or ""
        if jd and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            bt_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书Agent自然语言修改")
            bitable_synced = bt_log.status == "success"
            bitable_record_id = cand.feishu_record_id or ""

        resp: dict[str, Any] = {
            "ok": True,
            "candidate_id": cand.id,
            "name": cand.name,
            "jd_title": jd.title if jd else "",
            "changes": changes or ["无字段变化"],
            "pipeline_status": cand.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
            "hr_calibrated_score": cand.hr_calibrated_score,
            "hr_decision": cand.hr_decision or "",
            "hr_note": cand.hr_note or "",
            "bitable_synced": bitable_synced,
            "bitable_record_id": bitable_record_id,
        }
        if fill_status is not None:
            resp["jd_fill_status"] = fill_status
        return resp

    if tool_name == "batch_update_candidates":
        new_status = _normalize_pipeline_status(str(args.get("new_pipeline_status") or ""))
        if not new_status:
            return {"ok": False, "error": f"无效的目标状态：{args.get('new_pipeline_status')}"}
        jd_kw = str(args.get("jd_keyword") or "").strip().lower()
        cur_status = _normalize_pipeline_status(str(args.get("current_status") or ""))
        min_score = args.get("min_score")
        max_score = args.get("max_score")
        names_list = [str(n).strip().lower() for n in (args.get("candidate_names") or []) if str(n).strip()]

        if not any([jd_kw, cur_status, min_score is not None, max_score is not None, names_list]):
            return {"ok": False, "error": "批量修改必须至少提供一个筛选条件（分数区间、岗位、当前状态或名单），以防误操作全表。"}

        jds_map = {j.id: j.title for j in db.query(JobDescription).all()}
        targets: list[Candidate] = []
        for c in db.query(Candidate).all():
            if jd_kw and jd_kw not in jds_map.get(c.jd_id, "").lower():
                continue
            if cur_status and c.pipeline_status != cur_status:
                continue
            if min_score is not None and c.overall_score < float(min_score):
                continue
            if max_score is not None and c.overall_score > float(max_score):
                continue
            if names_list and not any(nk in c.name.lower() for nk in names_list):
                continue
            targets.append(c)

        if not targets:
            return {"ok": True, "updated_count": 0, "message": "未找到符合条件的候选人，未改动任何记录。"}

        now_utc = datetime.now(timezone.utc)
        for c in targets:
            c.pipeline_status = new_status
            c.last_contacted_at = now_utc
            if new_status not in ("rejected", "expired"):
                c.archived_reason = ""
        db.commit()

        new_lbl = PIPELINE_STATUS_LABELS.get(new_status, new_status)
        if settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            schedule_live_bitable_upsert([c.id for c in targets], reason=f"飞书Agent批量更新->{new_lbl}")

        return {
            "ok": True,
            "updated_count": len(targets),
            "new_status": new_status,
            "new_status_label": new_lbl,
            "affected_candidates": [f"{c.name}({c.overall_score:.1f}/10)" for c in targets[:15]],
            "bitable_sync_queued": bool(settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured),
        }

    if tool_name == "delete_candidate_record":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id="",  # Never accidentally delete fallback context without explicit name/id!
        )
        if err or not cand:
            return err or {"ok": False, "error": "删除操作请明确指定候选人姓名或 ID。"}
        cand_name = cand.name
        cand_id = cand.id
        rec_id = cand.feishu_record_id or ""

        db.query(InterviewSession).filter(InterviewSession.candidate_id == cand_id).delete()
        db.query(HiringFeedback).filter(HiringFeedback.candidate_id == cand_id).delete()
        db.delete(cand)
        db.commit()

        bt_deleted = False
        if rec_id and not rec_id.startswith("sim_") and settings.is_feishu_bitable_configured:
            del_res = delete_bitable_records([rec_id])
            bt_deleted = bool(del_res.get("ok"))
        elif rec_id:
            schedule_live_bitable_delete([rec_id], reason=f"飞书Agent删除:{cand_name}")

        return {
            "ok": True,
            "deleted_candidate_id": cand_id,
            "deleted_name": cand_name,
            "bitable_deleted": bt_deleted,
            "message": f"已删除候选人「{cand_name}」" + ("并同步移除飞书多维表格对应行。" if bt_deleted else "。"),
        }

    if tool_name == "sync_and_clean_bitable":
        return sync_all_candidates_to_bitable(db, clean_blank_and_duplicates=True)

    if tool_name == "generate_report":
        report_type = str(args.get("report_type") or "decision_packet").strip()
        if report_type == "recruiting_summary":
            jd_kw = str(args.get("jd_keyword") or "").strip()
            jd = _resolve_jd_by_keyword(db, jd_kw) if jd_kw else None
            scope_lbl = jd.title if jd else "全部在招岗位"
            md = build_recruiting_summary_markdown(db, jd=jd)
            title = f"HirePilot 招聘进展汇总报告 · {scope_lbl}（{datetime.now(CN_TZ).strftime('%m-%d')}）"
            res = create_custom_feishu_doc_via_openapi(
                db,
                title=title,
                markdown_content=md,
                jd=jd,
                doc_kind="recruiting_summary",
                save_as_candidate_doc=False,
                sync_bitable=False,
                notify_chat=False,
            )
            return {
                "ok": res.get("ok", False),
                "report_type": report_type,
                "title": title,
                "executed_live": res.get("executed_live", False),
                "doc_url": res.get("doc_url"),
                "summary_excerpt": md[:600],
                "message": res.get("message", ""),
            }

        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "未找到候选人"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"ok": False, "error": "候选人未关联岗位 JD"}
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=jd.id)

        if report_type == "interview_guide":
            res = create_feishu_doc_via_openapi(db, candidate=cand, jd=jd, sync_bitable=True, notify_chat=False)
            return {
                "ok": res.get("ok", False),
                "report_type": "interview_guide",
                "candidate_name": cand.name,
                "title": res.get("title"),
                "executed_live": res.get("executed_live", False),
                "doc_url": res.get("doc_url"),
                "message": res.get("message", ""),
            }

        if report_type == "interview_transcript":
            from backend.services.feishu import (
                build_interview_transcript_markdown,
                create_feishu_transcript_doc_via_openapi,
            )

            latest_sess = (
                db.query(InterviewSession)
                .filter(InterviewSession.candidate_id == cand.id)
                .order_by(InterviewSession.completed_at.desc(), InterviewSession.created_at.desc())
                .first()
            )
            if not latest_sess:
                return {"ok": False, "error": f"「{cand.name}」目前还没有 AI 面试记录，无法导出面试文字稿。"}
            res = create_feishu_transcript_doc_via_openapi(
                db,
                session=latest_sess,
                candidate=cand,
                jd=jd,
                sync_bitable=True,
                notify_chat=False,
            )
            md = build_interview_transcript_markdown(latest_sess, cand, jd)
            return {
                "ok": res.get("ok", False),
                "report_type": "interview_transcript",
                "candidate_name": cand.name,
                "session_id": latest_sess.id,
                "turns": latest_sess.current_turn,
                "title": res.get("title"),
                "executed_live": res.get("executed_live", False),
                "doc_url": latest_sess.transcript_doc_url or res.get("doc_url"),
                "summary_excerpt": md[:600],
                "message": res.get("message", ""),
            }

        # decision_packet
        md = build_decision_packet_markdown(db, cand, jd)
        title = f"综合录用评审单 · {cand.name}（{jd.title} · {cand.overall_score:.1f}/10）"
        res = create_custom_feishu_doc_via_openapi(
            db,
            title=title,
            markdown_content=md,
            candidate=cand,
            jd=jd,
            doc_kind="decision_packet",
            save_as_candidate_doc=not bool(cand.feishu_doc_url),
            sync_bitable=not bool(cand.feishu_doc_url),
            notify_chat=False,
        )
        return {
            "ok": res.get("ok", False),
            "report_type": "decision_packet",
            "candidate_name": cand.name,
            "title": title,
            "executed_live": res.get("executed_live", False),
            "doc_url": res.get("doc_url"),
            "summary_excerpt": md[:500],
            "message": res.get("message", ""),
        }

    if tool_name == "push_candidate_card":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "未找到候选人"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"ok": False, "error": "未找到候选人关联岗位 JD"}
        ensure_candidate_feishu_resume_url(db, cand)
        ev = json.loads(cand.evaluation_json or "{}")
        qs = json.loads(cand.questions_json or "[]")
        card = build_screening_card(cand, jd, ev, len(qs))
        log = push_interactive_card(
            db,
            event_type="screening_card",
            title=f"飞书 Agent 推送审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
            candidate_id=cand.id,
            payload=card,
            chat_id=chat_id,
        )
        remember_chat_context(
            chat_key,
            candidate_id=cand.id,
            candidate_name=cand.name,
            jd_id=jd.id,
            jd_title=jd.title,
            card_type="screening",
        )
        return {
            "ok": log.status == "success",
            "mode": log.mode,
            "candidate_name": cand.name,
            "message_id": log.external_id,
            "message": f"已将「{cand.name}」的交互式审批卡片推送至当前会话。",
        }

    if tool_name == "push_jd_card":
        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_id_arg = str(args.get("jd_id") or "").strip() or ("" if jd_kw else str(bucket.get("last_jd_id") or ""))
        jd = _resolve_jd_by_keyword(db, jd_kw, jd_id_arg)
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD，请提供岗位名称关键词或先发送岗位 JD。"}
        parsed_jd = json.loads(jd.parsed_json or "{}")
        card = build_jd_created_card(
            jd, parsed_jd, top_talent=None, is_active=(settings.feishu_active_jd_id == jd.id)
        )
        log = push_interactive_card(
            db,
            event_type="jd_created_card",
            title=f"飞书 Agent 岗位门槛表单卡片 · {jd.title}",
            candidate_id="",
            payload=card,
            chat_id=chat_id,
        )
        remember_chat_context(chat_key, jd_id=jd.id, jd_title=jd.title, card_type="jd_created")
        push_ok = getattr(log, "status", "success") == "success"
        return {
            "ok": push_ok,
            "mode": getattr(log, "mode", mode),
            "jd_id": jd.id,
            "jd_title": jd.title,
            "card_pushed": push_ok,
            "message_id": getattr(log, "external_id", ""),
            "message": (
                f"已将岗位「{jd.title}」的硬性初筛门槛下拉表单卡片重新推送到当前会话，你可以直接在卡片里逐项勾选保存！"
                if push_ok
                else f"推送岗位「{jd.title}」卡片失败，请直接回复门槛要求（如：本科+、1年+、必备Python）由我帮你保存。"
            ),
        }

    if tool_name == "check_calendar_freebusy":
        return query_feishu_freebusy(
            db,
            user_open_id=operator_open_id,
            days_ahead=int(args.get("days_ahead") or 3),
            slot_minutes=int(args.get("slot_minutes") or 60),
            target_date=str(args.get("target_date") or ""),
        )

    if tool_name == "list_calendar_events":
        res = list_feishu_calendar_events(db, days_ahead=int(args.get("days_ahead") or 7))
        if res.get("ok") and res.get("events"):
            remember_chat_context(chat_key, event_id=str(res["events"][0].get("event_id") or ""))
        return res

    if tool_name == "push_schedule_card":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "请指明要预约面试的候选人姓名"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"ok": False, "error": "未找到关联岗位 JD"}
        dur = max(15, min(240, int(args.get("duration_minutes") or 60)))
        t_date = str(args.get("target_date") or "").strip()
        slots = _compute_quick_interview_slots(
            db,
            user_open_id=operator_open_id,
            duration_minutes=dur,
            max_slots=4,
            target_date=t_date,
        )
        sched_card = build_interview_schedule_card(cand, jd, slots)
        card_log = push_interactive_card(
            db,
            event_type="schedule_card",
            title=f"飞书会议预约卡片 · {cand.name}",
            candidate_id=cand.id,
            payload=sched_card,
            chat_id=chat_id,
        )
        card_ok = getattr(card_log, "status", "success") == "success"
        remember_chat_context(
            chat_key,
            candidate_id=cand.id,
            candidate_name=cand.name,
            jd_id=jd.id,
            card_type="schedule",
        )
        return {
            "ok": True,
            "candidate_id": cand.id,
            "candidate_name": cand.name,
            "jd_title": jd.title,
            "card_pushed": card_ok,
            "recommended_slots": slots,
            "agent_reply_hint": (
                f"已为「{cand.name}」推送交互式飞书会议预约卡片（含 {len(slots)} 个无冲突空档一键预约按钮和自定义时间选择器），"
                "请用 1 句简短中文提示 HR 直接在卡片点选空档或回复具体时间即可，切勿重复罗列全部空档明细。"
                if card_ok
                else f"已查到 {len(slots)} 个无冲突空档，请简洁列出空档并询问 HR 确认哪一个时间。"
            ),
        }

    if tool_name == "schedule_interview":
        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "请指明要预约面试的候选人姓名"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"ok": False, "error": "未找到关联岗位 JD"}
        res = create_feishu_interview_event(
            db,
            candidate=cand,
            jd=jd,
            start_str=str(args.get("start_time") or ""),
            end_str=str(args.get("end_time") or ""),
            duration_minutes=int(args.get("duration_minutes") or 60),
            organizer_open_id=operator_open_id,
            interviewer_name=str(args.get("interviewer_name") or "面试官"),
            auto_create_doc=True,
            background_chat_id=chat_id if mode == "live" else "",
            notes=str(args.get("notes") or ""),
            check_conflict=True,
        )
        if res.get("ok"):
            remember_chat_context(
                chat_key,
                candidate_id=cand.id,
                candidate_name=cand.name,
                jd_id=jd.id,
                event_id=str(res.get("event_id") or ""),
            )
        return res

    if tool_name == "update_or_cancel_calendar_event":
        action = str(args.get("action") or "").strip().lower()
        event_id = str(args.get("event_id") or "").strip()
        cand_name = str(args.get("candidate_name") or "").strip()
        last_ev_id = str(bucket.get("last_event_id") or "").strip()

        def _extract_summary_candidate(summary: str) -> str:
            """Extract the exact candidate name segment from titles like '【正式面试】xxx - Agent 后端工程师'."""
            s = re.sub(r"^\s*【[^】]{1,20}】\s*", "", (summary or "").strip())
            s = re.split(r"\s+[-—–|｜]\s+", s, maxsplit=1)[0].strip()
            return s

        if not event_id:
            ev_list = list_feishu_calendar_events(db, days_ahead=14)
            if not ev_list.get("ok"):
                return ev_list
            events = ev_list.get("events") or []
            if cand_name:
                cand_low = cand_name.lower()
                exact_ev = [
                    e for e in events
                    if _extract_summary_candidate(str(e.get("summary") or "")).lower() == cand_low
                ]
                matched_ev = exact_ev or [
                    e for e in events if cand_low in str(e.get("summary") or "").lower()
                ]
                if not matched_ev:
                    return {"ok": False, "error": f"未来 14 天内未找到与「{cand_name}」相关的飞书面试日程。"}
                # Always prefer the current conversation's recently booked/referenced event when it matches!
                if last_ev_id and any(str(e.get("event_id") or "") == last_ev_id for e in matched_ev):
                    event_id = last_ev_id
                elif len(matched_ev) == 1:
                    event_id = str(matched_ev[0].get("event_id") or "")
                else:
                    return {
                        "ok": False,
                        "needs_disambiguation": True,
                        "error": f"找到 {len(matched_ev)} 场与「{cand_name}」相关的飞书面试日程，为避免误操作，请指明要修改/取消的具体日期时段或 event_id。",
                        "matched_events": [
                            {
                                "event_id": str(e.get("event_id") or ""),
                                "summary": str(e.get("summary") or ""),
                                "start_time": str(e.get("start_time") or ""),
                                "end_time": str(e.get("end_time") or ""),
                            }
                            for e in matched_ev[:6]
                        ],
                    }
            elif last_ev_id:
                event_id = last_ev_id
            else:
                return {"ok": False, "error": "请提供需要修改/取消的候选人姓名或日程 event_id。"}

        if action == "cancel":
            res = delete_feishu_calendar_event(db, event_id=event_id, reason=str(args.get("reason") or ""))
            if res.get("ok") and event_id and event_id == last_ev_id:
                remember_chat_context(chat_key, clear_event_id=True)
            return res
        res = update_feishu_calendar_event(
            db,
            event_id=event_id,
            start_str=str(args.get("new_start_time") or ""),
            end_str=str(args.get("new_end_time") or ""),
            duration_minutes=int(args.get("duration_minutes") or 60),
            summary=str(args.get("new_summary") or ""),
            description=str(args.get("reason") or ""),
        )
        if res.get("ok") and event_id:
            remember_chat_context(chat_key, event_id=event_id)
        return res

    if tool_name == "create_job_description":
        from backend.services.hard_filter import (
            format_hard_criteria_summary,
            has_active_hard_criteria,
            normalize_hard_criteria,
        )

        raw_jd, source_fn, _ = _resolve_payload_text("raw_text", "飞书对话识别建岗")
        if len(raw_jd) < 20:
            return {"ok": False, "error": "岗位 JD 内容过短（少于 20 字），请提供岗位职责或任职要求。"}
        title_hint = str(args.get("title") or "").strip() or None
        dept_hint = str(args.get("department") or "").strip() or None
        headcount = max(1, int(args.get("headcount") or 1))
        parsed, _trace = parse_job_description(raw_jd, title_hint, dept_hint)
        hc_norm = normalize_hard_criteria(
            {
                "min_years": args.get("min_years"),
                "min_education": args.get("min_education", "any"),
                "school_tier": args.get("school_tier", "any"),
                "required_skills": args.get("required_skills") or [],
                "location": args.get("location", ""),
            }
        )
        hc_has = has_active_hard_criteria(hc_norm)
        hc_summary = format_hard_criteria_summary(hc_norm)
        jd = JobDescription(
            title=title_hint or parsed.title,
            department=dept_hint or parsed.department,
            status="active",
            headcount=headcount,
            raw_text=raw_jd,
            parsed_json=json.dumps(parsed.model_dump(), ensure_ascii=False),
            hard_criteria_json=json.dumps(hc_norm, ensure_ascii=False),
            source_filename=source_fn,
        )
        db.add(jd)
        db.commit()
        db.refresh(jd)

        set_active = bool(args.get("set_as_active", False))
        if set_active:
            settings.feishu_active_jd_id = jd.id
            try:
                persist_env_values({"FEISHU_ACTIVE_JD_ID": jd.id})
            except Exception:
                pass

        # Clean JD creation: do NOT auto-mine the talent pool unless HR explicitly asks!
        card = build_jd_created_card(
            jd, parsed.model_dump(), top_talent=None, is_active=(settings.feishu_active_jd_id == jd.id)
        )
        jd_card_log = push_interactive_card(
            db,
            event_type="jd_created_card",
            title=f"飞书 Agent 建岗卡片 · {jd.title}",
            candidate_id="",
            payload=card,
            chat_id=chat_id,
        )
        card_pushed_ok = getattr(jd_card_log, "status", "success") == "success"
        remember_chat_context(chat_key, jd_id=jd.id, jd_title=jd.title, card_type="jd_created")
        return {
            "ok": True,
            "jd_id": jd.id,
            "title": jd.title,
            "department": jd.department,
            "status": jd.status,
            "status_label": JD_STATUS_LABELS.get(jd.status, "招聘中"),
            "headcount": jd.headcount,
            "must_have_skills": parsed.must_have_skills[:8],
            "nice_to_have_skills": parsed.nice_to_have_skills[:5],
            "min_years": parsed.min_years,
            "education_requirement": parsed.education_requirement,
            "hard_criteria": hc_norm,
            "hard_criteria_summary": hc_summary,
            "needs_hard_criteria_confirmation": not hc_has,
            "set_as_active": set_active,
            "card_pushed": card_pushed_ok,
            "message": (
                f"已成功识别并建立新岗位 JD「{jd.title}」（{jd.department} · 状态：招聘中 · 计划招 {headcount} 人"
                + (f" · 已设硬门槛：{hc_summary}）。" if hc_has else "）。")
                + (
                    (
                        "要不要顺便为这个岗位设定硬性初筛门槛（最低工作年限、本科/硕士学历、985/211/海外名校、最低匹配分、必备技能或城市）？"
                        "你可以直接在上方建岗卡片里按条件逐项下拉选择并保存，或直接回复告诉我要求（不需要的话以后随时也能再改）。"
                        if card_pushed_ok
                        else "（提示：建岗卡片本次推送超时未送达，如需我重发卡片请说「重发建岗卡片」，或直接回复硬门槛要求由我保存。）"
                    )
                    if not hc_has
                    else "后续随时可以在卡片、私聊或 Web 端调整该岗位硬性门槛。"
                )
            ),
        }

    if tool_name == "update_job_status":
        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_id_arg = str(args.get("jd_id") or "").strip() or ("" if jd_kw else str(bucket.get("last_jd_id") or ""))
        jd = _resolve_jd_by_keyword(db, jd_kw, jd_id_arg)
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD，请先提供岗位名称关键词或查看岗位列表。"}
        target_st = str(args.get("status") or "closed").strip().lower()
        hc_arg = args.get("headcount")
        res = update_jd_lifecycle_status(
            db,
            jd,
            status=target_st,
            close_reason=str(args.get("close_reason") or ""),
            headcount=int(hc_arg) if hc_arg is not None else None,
        )
        remember_chat_context(chat_key, jd_id=jd.id)
        lock_note = "（已自动解除默认筛岗锁定）" if res.get("released_active_lock") else ""
        bt_note = (
            f"；已自动从飞书多维表格撤下该岗位 {res['bitable_affected_count']} 条记录（本地历史完整保留）"
            if res.get("bitable_action") == "pruned"
            else (
                f"；已自动将该岗位 {res['bitable_affected_count']} 条候选人恢复同步至飞书多维表格"
                if res.get("bitable_action") == "restored"
                else ""
            )
        )
        reason_note = f" · 原因：{res['close_reason']}" if res.get("close_reason") else ""
        res["message"] = (
            f"已将岗位「{res['title']}」状态更新为「{res['status_label']}」"
            f"（录用进度 {res['hired_count']}/{res['headcount']}）{reason_note}{lock_note}{bt_note}。"
        )
        return res

    if tool_name == "manage_talent_lifecycle":
        act_name = str(args.get("action") or "inspect").strip().lower()
        ttl_arg = args.get("ttl_days")
        ttl_val = int(ttl_arg) if ttl_arg is not None else None
        if act_name == "reactivate":
            cand, err = _resolve_candidate(
                db,
                candidate_id=str(args.get("candidate_id") or ""),
                name=str(args.get("name") or ""),
                fallback_candidate_id=fallback_cid,
            )
            if err or not cand:
                return err or {"ok": False, "error": "请指明需要重新激活的候选人姓名或 ID。"}
            res = reactivate_candidate_talent(
                db,
                cand,
                target_status=str(args.get("target_status") or "talent_pool"),
                note=str(args.get("note") or ""),
            )
            remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)
            return res
        return sweep_expired_talent_pool(db, ttl_days=ttl_val, dry_run=(act_name != "sweep"))

    if tool_name == "clear_active_job":
        settings.feishu_active_jd_id = ""
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": ""})
        except Exception:
            pass
        return {
            "ok": True,
            "message": "已取消默认筛岗岗位锁定，切换为「智能多岗匹配反问模式」：后续发简历时会自动给出最匹配的 Top 岗位及匹配度选项供你确认。",
        }

    if tool_name == "match_resume_to_jds":
        res_text, filename, raw_bytes = _resolve_payload_text("resume_text", "简历匹配评估.txt")
        cand_name = str(args.get("candidate_name") or "").strip()
        is_existing_candidate = False
        if not res_text and (cand_name or fallback_cid):
            cand, err = _resolve_candidate(db, name=cand_name, fallback_candidate_id=fallback_cid)
            if err or not cand:
                return err or {"ok": False, "error": "请提供简历正文或已有候选人姓名"}
            res_text = cand.raw_text
            filename = cand.source_filename or cand.name
            is_existing_candidate = True
        if not res_text:
            return {"ok": False, "error": "请提供待匹配的简历内容或候选人姓名。"}

        want_push_card = bool(args.get("push_card", True)) and not is_existing_candidate and bool(chat_id)
        active_jds = (
            db.query(JobDescription)
            .filter(JobDescription.status == "active")
            .order_by(JobDescription.created_at.desc())
            .all()
        )
        if want_push_card and active_jds:
            from backend.services.feishu_ws import stage_pending_resume_for_jd_selection

            staged = stage_pending_resume_for_jd_selection(
                db,
                filename=filename,
                raw_text=res_text,
                raw_bytes=raw_bytes,
                chat_id=chat_id,
                operator=operator_open_id or "飞书用户",
                mode=mode,
            )
            if staged.get("pending_id"):
                remember_chat_context(
                    chat_key,
                    pending_id=str(staged["pending_id"]),
                    card_type="jd_selection",
                )
            return {
                **staged,
                "staged": True,
                "ok": bool(staged.get("ok", True)),
                "card_pushed": bool(staged.get("card_pushed", True)),
            }

        ranked = rank_jds_for_resume(db, res_text, filename, top_k=int(args.get("top_k") or 4))
        return {
            "ok": True,
            "staged": False,
            "card_pushed": False,
            **ranked,
            "agent_reply_hint": "注意：本次仅返回各岗预匹配评分，未推送选岗卡片、也未暂存简历，请直接简洁展示匹配排名，严禁声称已推送选岗卡片。",
        }

    if tool_name == "confirm_pending_resume_jd":
        from backend.services.feishu_ws import finalize_pending_resume_screening

        pend_id = str(args.get("pending_id") or bucket.get("last_pending_id") or "").strip()
        pend = db.query(PendingResumeUpload).filter(PendingResumeUpload.id == pend_id).first() if pend_id else None
        if pend is None or pend.status != "pending":
            q_p = db.query(PendingResumeUpload).filter(PendingResumeUpload.status == "pending")
            if chat_id:
                cand_p = q_p.filter(PendingResumeUpload.chat_id == chat_id).order_by(PendingResumeUpload.created_at.desc()).first()
                pend = cand_p or q_p.order_by(PendingResumeUpload.created_at.desc()).first()
            else:
                pend = q_p.order_by(PendingResumeUpload.created_at.desc()).first()
        if not pend:
            return {"ok": False, "error": "当前没有等待确认岗位的暂存简历。"}

        ranked = json.loads(pend.ranked_jds_json or "[]")
        target_jd_id = str(args.get("jd_id") or "").strip()
        choice_rank = args.get("choice_rank")
        jd_kw = str(args.get("jd_keyword") or "").strip()

        if not target_jd_id and choice_rank is not None:
            idx = int(choice_rank) - 1
            if 0 <= idx < len(ranked):
                target_jd_id = str(ranked[idx].get("jd_id") or "")
        if not target_jd_id and jd_kw:
            # First try matching within ranked options, then all JDs
            for item in ranked:
                if jd_kw.lower() in str(item.get("jd_title") or "").lower() or jd_kw.lower() in str(item.get("department") or "").lower():
                    target_jd_id = str(item.get("jd_id") or "")
                    break
            if not target_jd_id:
                jd_obj = _resolve_jd_by_keyword(db, jd_kw)
                if jd_obj:
                    target_jd_id = jd_obj.id
        if not target_jd_id:
            return {"ok": False, "error": "请指明要选择的岗位序号（如第 1 个）或岗位名称关键词。", "ranked_jds": ranked}

        fin_res = finalize_pending_resume_screening(
            db,
            pending_id=pend.id,
            jd_id=target_jd_id,
            operator=operator_open_id or "飞书用户",
            chat_id=chat_id or pend.chat_id,
            reply_message_id=pend.reply_message_id,
            mode=mode,
        )
        if fin_res.get("ok") and fin_res.get("candidate_id"):
            remember_chat_context(
                chat_key,
                candidate_id=str(fin_res["candidate_id"]),
                candidate_name=str(fin_res.get("candidate_name") or ""),
                jd_id=str(fin_res.get("jd_id") or target_jd_id),
            )
            with _MEMORY_LOCK:
                if chat_key in _CHAT_MEMORY:
                    _CHAT_MEMORY[chat_key]["last_pending_id"] = ""
        return fin_res

    if tool_name == "save_org_memory":
        content = str(args.get("content") or "").strip()
        category = str(args.get("category") or "hiring_preference").strip()
        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_obj = _resolve_jd_by_keyword(db, jd_kw) if jd_kw else None
        try:
            mem = save_agent_memory(
                db,
                content=content,
                category=category,
                scope="jd" if jd_obj else "org",
                jd_id=jd_obj.id if jd_obj else "",
                chat_id=chat_id,
                created_by=operator_open_id or "HR",
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        scope_desc = f"岗位「{jd_obj.title}」专属" if jd_obj else "全组织通用"
        return {
            "ok": True,
            "memory_id": mem.id,
            "scope": scope_desc,
            "category": mem.category,
            "content": mem.content,
            "injected_to_flywheel": mem.category in {"hiring_preference", "interview_rule"},
            "message": f"已持久化记住（{scope_desc} · {mem.category}）：「{mem.content}」"
            + ("，并已自动接入数据飞轮，后续简历筛选、定制出题与模拟面试都将参考此偏好！" if mem.category in {"hiring_preference", "interview_rule"} else "，后续对话与约面将长期遵守！"),
        }

    if tool_name == "list_org_memories":
        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_obj = _resolve_jd_by_keyword(db, jd_kw) if jd_kw else None
        mems = list_agent_memories(
            db,
            jd_id=jd_obj.id if jd_obj else "",
            category=str(args.get("category") or ""),
            limit=20,
        )
        return {"ok": True, "count": len(mems), "memories": mems}

    if tool_name == "delete_org_memory":
        deleted = delete_agent_memory(
            db,
            memory_id=str(args.get("memory_id") or ""),
            keyword=str(args.get("keyword") or ""),
        )
        return {
            "ok": deleted > 0,
            "deleted_count": deleted,
            "message": f"已遗忘并删除 {deleted} 条长期记忆规则。" if deleted > 0 else "未找到匹配的长期记忆条目。",
        }

    if tool_name == "get_flywheel_insights":
        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_obj = _resolve_jd_by_keyword(db, jd_kw) if jd_kw else None
        insights = compute_flywheel_insights(db, jd_id=jd_obj.id if jd_obj else None)
        return {"ok": True, **insights}

    if tool_name == "update_jd_weights":
        jd = _resolve_jd_by_keyword(db, str(args.get("jd_keyword") or ""))
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD"}
        raw_w = args.get("weights") or {}
        if not isinstance(raw_w, dict) or not raw_w:
            return {"ok": False, "error": "请提供需要调整的五维权重配置。"}
        # Convert percentage inputs (>1) to 0-1 decimals cleanly before normalization
        scaled: dict[str, float] = {}
        for k, v in raw_w.items():
            try:
                fv = float(v)
                scaled[k] = fv / 100.0 if fv > 1.0 else fv
            except (TypeError, ValueError):
                continue
        normalized = normalize_weights(scaled)
        jd.custom_weights_json = json.dumps(normalized, ensure_ascii=False)
        db.commit()
        db.refresh(jd)

        recalculated_ids: list[str] = []
        if args.get("recalculate_existing", True):
            for cand in db.query(Candidate).filter(Candidate.jd_id == jd.id).all():
                try:
                    ev = json.loads(cand.evaluation_json or "{}")
                except json.JSONDecodeError:
                    continue
                if not ev.get("dimensions"):
                    continue
                new_ev, meta = recalculate_evaluation_with_weights(ev, normalized)
                if meta.get("updated"):
                    cand.evaluation_json = json.dumps(new_ev, ensure_ascii=False)
                    cand.overall_score = float(new_ev.get("overall_score", cand.overall_score))
                    cand.grounding_rate = float(new_ev.get("grounding_rate", cand.grounding_rate))
                    cand.recommendation = str(new_ev.get("recommendation", cand.recommendation))
                    recalculated_ids.append(cand.id)
            if recalculated_ids:
                db.commit()
                schedule_live_bitable_upsert(recalculated_ids, reason="飞书Agent调整岗位权重重算")

        w_desc = " / ".join(f"{k} {int(round(v * 100))}%" for k, v in normalized.items())
        return {
            "ok": True,
            "jd_id": jd.id,
            "jd_title": jd.title,
            "active_weights": normalized,
            "recalculated_count": len(recalculated_ids),
            "message": f"已更新岗位「{jd.title}」的五维权重（{w_desc}），并瞬时重算了 {len(recalculated_ids)} 位已有候选人得分（已排队原地同步飞书多维表格）。",
        }

    if tool_name == "rate_interview_question":
        cand, err = _resolve_candidate(
            db,
            name=str(args.get("name") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "请指定候选人姓名"}
        q_id = int(args.get("question_id") or 1)
        rating = "down" if str(args.get("rating") or "up").lower() == "down" else "up"
        note = str(args.get("note") or "")
        try:
            fb, _qs = record_question_feedback(db, candidate=cand, question_id=q_id, rating=rating, note=note)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "feedback_id": fb.id,
            "candidate_name": cand.name,
            "question_id": q_id,
            "rating": rating,
            "question_text": fb.question_text,
            "message": f"已为「{cand.name}」的 Q{q_id} 记录{'👍 高赞好题' if rating == 'up' else '👎 标踩避坑'}反馈，数据飞轮将用于优化后续定制出题！",
        }

    if tool_name == "compare_candidates":
        raw_names = [str(n).strip() for n in (args.get("candidate_names") or []) if str(n).strip()]
        jd_kw = str(args.get("jd_keyword") or "").strip()
        if len(raw_names) < 2:
            return {"ok": False, "error": "请至少提供 2 位候选人姓名进行横向对比（例如：对比赵博和黄骥峥）。"}
        jds_map = {j.id: j.title for j in db.query(JobDescription).all()}
        compared: list[dict[str, Any]] = []
        missing_names: list[str] = []
        for nm in raw_names[:4]:
            c, err = _resolve_candidate(db, name=nm, jd_keyword=jd_kw)
            if not c and err and err.get("ambiguous") and err.get("matches"):
                # Pick highest-scoring match for side-by-side comparison while noting JD
                top_cid = err["matches"][0]["candidate_id"]
                c = db.query(Candidate).filter(Candidate.id == top_cid).first()
            if not c:
                missing_names.append(nm)
                continue
            ev = json.loads(c.evaluation_json or "{}")
            sess = (
                db.query(InterviewSession)
                .filter(InterviewSession.candidate_id == c.id, InterviewSession.status == "completed")
                .order_by(InterviewSession.completed_at.desc())
                .first()
            )
            compared.append(
                {
                    "candidate_id": c.id,
                    "name": c.name,
                    "jd_title": jds_map.get(c.jd_id, ""),
                    "overall_score": round(c.overall_score, 1),
                    "hr_calibrated_score": c.hr_calibrated_score,
                    "interview_score": round(sess.overall_score, 1) if sess else None,
                    "years_experience": c.years_experience,
                    "education_level": c.education_level,
                    "recommendation": c.recommendation,
                    "pipeline_status_label": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                    "dimensions": {
                        str(d.get("dimension")): round(float(d.get("score", 0.0)), 1)
                        for d in (ev.get("dimensions") or [])
                    },
                    "matched_skills": (ev.get("matched_skills") or [])[:6],
                    "missing_skills": (ev.get("missing_skills") or [])[:4],
                    "red_flags": [rf.get("category") for rf in (ev.get("red_flags") or [])[:3]],
                }
            )
        if len(compared) < 2:
            return {"ok": False, "error": f"有效匹配到的候选人不足 2 人（未找到：{', '.join(missing_names)}）。"}
        compared.sort(key=lambda x: x["overall_score"], reverse=True)
        return {
            "ok": True,
            "compared_count": len(compared),
            "leader": compared[0]["name"],
            "candidates": compared,
            "missing_names": missing_names,
        }

    if tool_name == "recommend_candidates_for_jd":
        jd = _resolve_jd_by_keyword(db, str(args.get("jd_keyword") or ""))
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD"}
        recs = recommend_existing_candidates_for_jd(db, jd, top_k=int(args.get("top_k") or 3))
        return {
            "ok": True,
            "jd_id": jd.id,
            "jd_title": jd.title,
            "recommendations": recs,
            "message": f"从现有人才库为岗位「{jd.title}」跨岗发掘出 {len(recs)} 位潜在匹配人选。" if recs else f"现有人才库中暂未发现与「{jd.title}」高度契合的跨岗候选人。",
        }

    if tool_name == "draft_candidate_outreach":
        cand, err = _resolve_candidate(
            db,
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if not cand and err and err.get("ambiguous") and err.get("matches"):
            # Drafting outreach copy is read-only: pick highest-scoring JD record cleanly
            cand = db.query(Candidate).filter(Candidate.id == err["matches"][0]["candidate_id"]).first()
        if not cand:
            return err or {"ok": False, "error": "请指定要起草沟通话术的候选人姓名"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        jd_title = jd.title if jd else "研发岗位"
        outreach_type = str(args.get("outreach_type") or "interview_invite")
        extra = str(args.get("extra_notes") or "").strip()

        # Check if there is a recent scheduled calendar event for this candidate
        recent_cal = (
            db.query(FeishuEventLog)
            .filter(FeishuEventLog.candidate_id == cand.id, FeishuEventLog.event_type == "feishu_calendar", FeishuEventLog.status == "success")
            .order_by(FeishuEventLog.created_at.desc())
            .first()
        )
        cal_payload = json.loads(recent_cal.payload_json or "{}") if recent_cal else {}
        cal_resp = json.loads(recent_cal.response_json or "{}") if recent_cal else {}
        ev_time = f"{cal_payload.get('start_time', '')} ~ {cal_payload.get('end_time', '')}".strip(" ~")
        vc_url = str(cal_resp.get("vc_url") or "")

        if outreach_type == "interview_invite":
            time_line = f"• 面试时间：{ev_time}\n" if ev_time else "• 面试时间：[请确认具体时段]\n"
            vc_line = f"• 飞书视频会议链接：{vc_url}\n" if vc_url else "• 面试方式：飞书视频面试（确认后发送会议链接）\n"
            draft = (
                f"【正式面试邀请函 · {jd_title}】\n"
                f"{cand.name} 您好：\n"
                f"非常感谢您应聘我们的「{jd_title}」岗位！您的工程实践背景与团队研发方向高度契合，我们诚挚邀请您参加技术/业务面试：\n"
                f"{time_line}{vc_line}"
                + (f"• 温馨提示：{extra}\n" if extra else "")
                + "请回复确认是否方便准时参加，如需调整时间请随时告知。期待与您深入交流！"
            )
        elif outreach_type == "offer":
            draft = (
                f"【录用意向沟通 · {jd_title}】\n"
                f"{cand.name} 您好：\n"
                f"恭喜您顺利通过「{jd_title}」岗位的全部面试评估！面试团队对您的专业深度与项目落地能力给予了高度评价。"
                f"我们非常期待邀请您加入团队，想约您方便的时间进一步沟通薪资方案、入职节奏与后续正式 Offer 事宜。"
                + (f"\n补充说明：{extra}" if extra else "")
            )
        elif outreach_type == "talent_pool":
            draft = (
                f"【人才库长期关怀 · {jd_title}】\n"
                f"{cand.name} 您好：\n"
                f"非常感谢您此前对「{jd_title}」岗位的关注与交流！虽然当前批次名额有限，但您扎实的技术背景给我们留下了深刻印象。"
                f"我们已将您的档案纳入核心高潜人才库，后续有高度匹配的新研发方向或岗位开放时将第一时间与您联系，期待未来合作！"
            )
        else:
            draft = (
                f"【应聘进展感谢信 · {jd_title}】\n"
                f"{cand.name} 您好：\n"
                f"非常感谢您抽出宝贵时间应聘「{jd_title}」岗位。经团队综合评估，您当前的经历与本岗位本阶段的细分侧重略有差异，很遗憾本次暂时无法继续推进后续流程。"
                f"祝您求职顺利，也期待未来有更合适的机会再次合作！"
            )
        return {
            "ok": True,
            "candidate_name": cand.name,
            "outreach_type": outreach_type,
            "draft_text": draft,
        }

    if tool_name == "create_ai_interview_invite":
        from backend.services.interview_invite import create_candidate_ai_invite

        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "请指明要发起 AI 初面的候选人姓名或 ID。"}
        persona_id = str(args.get("persona_id") or "warm_hr").strip() or "warm_hr"
        max_turns = max(5, min(15, int(args.get("max_turns") or 11)))
        force_new = bool(args.get("force_new", False))
        inv = create_candidate_ai_invite(
            db,
            candidate_id=cand.id,
            persona_id=persona_id,
            max_turns=max_turns,
            force_new=force_new,
            notify_feishu_chat=(mode == "live"),
            chat_id=chat_id,
        )
        if not inv.get("ok"):
            return inv
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)
        return inv

    if tool_name == "hard_filter_candidates":
        from backend.services.hard_filter import evaluate_candidate_hard_criteria

        jd_kw = str(args.get("jd_keyword") or "").strip()
        q = db.query(Candidate)
        jd_label = "全部岗位"
        if jd_kw:
            jd_obj = _resolve_jd_by_keyword(db, jd_kw)
            if not jd_obj:
                return {"ok": False, "error": f"未找到包含「{jd_kw}」的岗位 JD"}
            q = q.filter(Candidate.jd_id == jd_obj.id)
            jd_label = jd_obj.title
        rows = q.order_by(Candidate.overall_score.desc()).all()

        action = str(args.get("action") or "preview").strip().lower()
        if action not in ("preview", "reject", "talent_pool"):
            action = "preview"
        min_years = float(args["min_years"]) if args.get("min_years") is not None else None
        max_years = float(args["max_years"]) if args.get("max_years") is not None else None
        min_edu = str(args.get("min_education") or "any").strip()
        school_tier = str(args.get("school_tier") or "any").strip()
        req_skills = args.get("required_skills") or []
        skill_mode = str(args.get("skill_match_mode") or "all").strip()
        min_score = float(args["min_score"]) if args.get("min_score") is not None else None
        location = str(args.get("location") or "").strip()

        excluded = {"rejected", "offer", "expired"}
        passed: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        affected_ids: list[str] = []
        now_utc = datetime.now(timezone.utc)
        target_status = "rejected" if action == "reject" else "talent_pool"

        for c in rows:
            ev = evaluate_candidate_hard_criteria(
                c,
                min_years=min_years,
                max_years=max_years,
                min_education=min_edu,
                school_tier=school_tier,
                required_skills=req_skills,
                skill_match_mode=skill_mode,
                min_score=min_score,
                location=location,
            )
            item = {
                "id": c.id,
                "name": c.name,
                "score": ev["overall_score"],
                "years": ev["years_experience"],
                "education": ev["education_level"],
                "school": ev["school_name"],
                "school_tier": ev["school_tier"],
                "status": PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status),
                "failed_reasons": ev["failed_reasons"],
            }
            if ev["passed"]:
                passed.append(item)
            else:
                failed.append(item)
                if action in ("reject", "talent_pool") and c.pipeline_status not in excluded:
                    c.pipeline_status = target_status
                    c.last_contacted_at = now_utc
                    reason_str = "；".join(ev["failed_reasons"][:3])
                    c.archived_reason = (
                        f"硬性筛选淘汰：{reason_str}" if action == "reject" else f"硬性筛选转入人才库：{reason_str}"
                    )[:250]
                    affected_ids.append(c.id)

        if affected_ids:
            db.commit()
            lbl = PIPELINE_STATUS_LABELS.get(target_status, target_status)
            schedule_live_bitable_upsert(affected_ids, reason=f"飞书Agent硬性筛选->{lbl}")

        return {
            "ok": True,
            "scope": jd_label,
            "action": action,
            "total_checked": len(rows),
            "passed_count": len(passed),
            "failed_count": len(failed),
            "affected_count": len(affected_ids),
            "passed_top": passed[:10],
            "failed_items": failed[:15],
            "bitable_synced": bool(affected_ids and settings.is_feishu_bitable_configured),
        }

    if tool_name == "update_jd_hard_criteria":
        from backend.services.hard_filter import (
            evaluate_candidate_against_jd_criteria,
            format_hard_criteria_summary,
            normalize_hard_criteria,
        )

        jd_kw = str(args.get("jd_keyword") or "").strip()
        jd_id_arg = str(args.get("jd_id") or "").strip() or ("" if jd_kw else str(bucket.get("last_jd_id") or ""))
        jd = _resolve_jd_by_keyword(db, jd_kw, jd_id_arg)
        if not jd:
            return {"ok": False, "error": "未找到目标岗位 JD，请指明岗位名称或先查看岗位列表。"}

        if args.get("clear"):
            hc_norm = normalize_hard_criteria({})
        else:
            # Merge partial updates cleanly onto existing saved criteria so HR can say "把学历改成硕士" without wiping years!
            existing = normalize_hard_criteria(getattr(jd, "hard_criteria_json", "{}"))
            merged = dict(existing)
            for key in ("min_years", "max_years", "min_education", "school_tier", "required_skills", "min_score", "location"):
                if key in args and args[key] is not None:
                    merged[key] = args[key]
            hc_norm = normalize_hard_criteria(merged)

        jd.hard_criteria_json = json.dumps(hc_norm, ensure_ascii=False)
        db.commit()
        db.refresh(jd)
        summary = format_hard_criteria_summary(hc_norm)
        remember_chat_context(chat_key, jd_id=jd.id)

        # Preview impact on existing candidates under this JD (non-destructive)
        jd_cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
        passed_n = 0
        failed_names: list[str] = []
        for c in jd_cands:
            ev = evaluate_candidate_against_jd_criteria(c, jd)
            if ev["passed"]:
                passed_n += 1
            else:
                failed_names.append(f"{c.name}（{'；'.join(ev['failed_reasons'][:2])}）")

        return {
            "ok": True,
            "jd_id": jd.id,
            "jd_title": jd.title,
            "hard_criteria": hc_norm,
            "hard_criteria_summary": summary or "不限（已清空）",
            "existing_candidate_count": len(jd_cands),
            "existing_passed_count": passed_n,
            "existing_failed_count": len(failed_names),
            "existing_failed_preview": failed_names[:8],
            "message": (
                f"已为「{jd.title}」保存硬性初筛门槛：{summary}。后续简历初筛卡片和 Web 控制台都会自动标出达标状态，随时可修改。"
                if summary
                else f"已清空「{jd.title}」的硬性初筛门槛。"
            ),
        }

    if tool_name == "add_custom_interview_question":
        from backend.services.workbook import WORKBOOK_STAGE_LABELS, add_custom_question_to_candidate

        cand, err = _resolve_candidate(
            db,
            candidate_id=str(args.get("candidate_id") or ""),
            name=str(args.get("name") or ""),
            jd_keyword=str(args.get("jd_keyword") or ""),
            fallback_candidate_id=fallback_cid,
        )
        if err or not cand:
            return err or {"ok": False, "error": "请指明要补充面试题的候选人姓名"}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        q_text = str(args.get("question") or "").strip()
        if len(q_text) < 4:
            return {"ok": False, "error": "请提供具体的问题正文（至少 4 个字）"}

        new_q = add_custom_question_to_candidate(
            db,
            cand,
            question=q_text,
            stage=str(args.get("stage") or "jd_skill"),
            added_by=str(args.get("added_by") or "技术面试官"),
            competency_focus=str(args.get("competency_focus") or ""),
            expected_good_answer=str(args.get("expected_good_answer") or ""),
            difficulty=str(args.get("difficulty") or "进阶"),
            must_ask=True,
        )
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)

        refresh_doc = args.get("refresh_feishu_doc", True)
        doc_url = cand.feishu_doc_url or ""
        doc_refreshed = False
        if refresh_doc and jd is not None and settings.is_feishu_app_configured and cand.feishu_doc_url:
            try:
                doc_res = create_feishu_doc_via_openapi(db, candidate=cand, jd=jd, sync_bitable=True, notify_chat=False)
                if doc_res.get("ok") and doc_res.get("doc_url"):
                    doc_url = str(doc_res["doc_url"])
                    doc_refreshed = True
            except Exception:
                pass

        total_qs = len(json.loads(cand.questions_json or "[]"))
        stage_lbl = WORKBOOK_STAGE_LABELS.get(new_q["stage"], "岗位技术问题")
        return {
            "ok": True,
            "candidate_id": cand.id,
            "candidate_name": cand.name,
            "question_id": new_q["id"],
            "stage": new_q["stage"],
            "stage_label": stage_lbl,
            "added_by": new_q["added_by"],
            "question": new_q["question"],
            "total_questions": total_qs,
            "doc_refreshed": doc_refreshed,
            "feishu_doc_url": doc_url,
            "message": (
                f"已将「{new_q['added_by']}必问题」（Q{new_q['id']} · {stage_lbl}）加入「{cand.name}」的定制题本，"
                f"后续发起 AI 初面时系统将 100% 优先问到这道题。"
            ),
        }

    return {"ok": False, "error": f"未知工具：{tool_name}"}


# ============================================================
# 5. Deterministic Natural-Language Fallback (Demo / No-Tools Mode)
# ============================================================

_DAY_PATTERN = r"20\d{2}[-/]\d{1,2}[-/]\d{1,2}|大后天|后天|明天|明日|今天|今日"
_TIME_PATTERN = r"(上午|下午|晚上|中午)?\s*(\d{1,2})\s*(?:[:：](\d{2})|[点时]\s*(半|\d{1,2})?分?)"
_DURATION_PATTERN = r"(\d{1,3})\s*分钟|半小时|([一两二三四1-4])\s*(?:个)?小时"


def _requested_day(text: str, now: datetime) -> str:
    match = re.search(_DAY_PATTERN, text)
    if not match:
        return ""
    day = match.group()
    offsets = {"今日": 0, "今天": 0, "明天": 1, "明日": 1, "后天": 2, "大后天": 3}
    if day in offsets:
        return (now + timedelta(days=offsets[day])).date().isoformat()
    try:
        return datetime.strptime(day.replace("/", "-"), "%Y-%m-%d").date().isoformat()
    except ValueError:
        return ""


def _duration_minutes(text: str) -> int:
    match = re.search(_DURATION_PATTERN, text)
    if not match:
        return 60
    if match[1]:
        return int(match[1])
    if not match[2]:
        return 30
    hours = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4}
    return int(hours.get(match[2], match[2])) * 60


def _extract_chinese_datetime(text: str, now: datetime) -> str:
    """Keep '10点30分' as a clock time and '10点30分钟一面' as a duration."""
    day = _requested_day(text, now)
    clock = re.search(_TIME_PATTERN, re.sub(_DURATION_PATTERN, "", text))
    if not day or not clock:
        return ""
    period, hour, colon_minutes, point_minutes = clock.groups()
    hour = int(hour)
    minutes = 30 if point_minutes == "半" else int(colon_minutes or point_minutes or 0)
    if period in ("下午", "晚上") and hour < 12 or period == "中午" and hour < 6:
        hour += 12
    if hour > 23 or minutes > 59:
        return ""
    return f"{day} {hour:02d}:{minutes:02d}"


def _booking_reply(result: dict[str, Any]) -> str:
    if not result.get("ok"):
        return f"⚠️ {result.get('message') or result.get('error')}"
    lines = [f"📅 {result['message']}"]
    for key, label in (("vc_url", "飞书视频会议"), ("app_link", "查看日程"), ("doc_url", "面试题本")):
        if result.get(key):
            lines.append(f"• {label}：{result[key]}")
    if result.get("enrichment_deferred"):
        lines.append("• 题本正在生成，稍后发到这里。")
    return "\n".join(lines)


def _find_mentioned_candidate_name(db: Session, text: str) -> str:
    for c in db.query(Candidate).order_by(Candidate.overall_score.desc()).all():
        if c.name and c.name in text:
            return c.name
    return ""


def _find_mentioned_jd_keyword(db: Session, text: str) -> str:
    low = text.lower()
    jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    # Prefer longest exact title/department match first so specific JDs beat short substrings
    tokens: list[str] = []
    for j in jds:
        for token in (j.title, j.department):
            clean = (token or "").strip()
            if clean:
                tokens.append(clean)
    for clean in sorted(set(tokens), key=len, reverse=True):
        if clean.lower() in low:
            return clean
    for j in jds:
        for kw in ("核聚变", "聚变", "钉钉", "harness", "产品经理", "后端", "前端", "算法"):
            if kw in low and (kw in j.title.lower() or kw in (j.department or "").lower()):
                return kw
    return ""


def _run_deterministic_agent_fallback(
    db: Session,
    text: str,
    *,
    chat_key: str,
    chat_id: str,
    operator_open_id: str,
    mode: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Zero-config natural-language router invoking the exact same tools as the LLM ReAct Agent."""
    now = datetime.now(CN_TZ)
    tools_used: list[dict[str, Any]] = []

    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = _execute_tool(
            db, name, args, chat_key=chat_key, chat_id=chat_id, operator_open_id=operator_open_id, mode=mode
        )
        tools_used.append({"tool": name, "args": args, "ok": bool(res.get("ok", True))})
        return res

    mentioned_name = _find_mentioned_candidate_name(db, text)
    mentioned_jd_kw = _find_mentioned_jd_keyword(db, text)
    bucket = _get_memory_bucket(chat_key)

    # 0a. Check if user is replying to choose a JD for a pending staged resume ("选第1个" / "按核聚变那个筛")
    has_pending = bool(bucket.get("last_pending_id")) or (
        db.query(PendingResumeUpload)
        .filter(PendingResumeUpload.status == "pending")
        .first()
        is not None
    )
    if has_pending and any(k in text for k in ("选第", "第一个", "第二个", "第三个", "第四个", "选1", "选2", "选3", "用第", "按第", "就选", "就用")):
        rank_map = {"一": 1, "二": 2, "三": 3, "四": 4, "1": 1, "2": 2, "3": 3, "4": 4}
        m_rank = re.search(r"(?:第|选|用)\s*([1-4一二三四])", text)
        choice_rank = rank_map.get(m_rank.group(1)) if m_rank else None
        confirm_args: dict[str, Any] = {}
        if choice_rank:
            confirm_args["choice_rank"] = choice_rank
        if mentioned_jd_kw:
            confirm_args["jd_keyword"] = mentioned_jd_kw
        if confirm_args:
            res = _call("confirm_pending_resume_jd", confirm_args)
            if res.get("ok"):
                return (
                    f"✅ 已按岗位「**{res.get('jd_title', '')}**」完成深度评估！\n"
                    f"• 候选人：**{res.get('candidate_name', '')}** — **{float(res.get('overall_score', 0)):.1f} / 10**（{res.get('recommendation', '')}）\n"
                    f"• 已生成 {res.get('question_count', 0)} 道定制面试题，并同步写入飞书多维表格与推送审批卡片！",
                    tools_used,
                )
            return f"⚠️ {res.get('error') or '未能确认岗位'}", tools_used

    # 0b. Data Flywheel insights (placed before memory-list so "查看数据飞轮与长期记忆" shows both!)
    if any(k in text for k in ("数据飞轮", "飞轮", "一致率", "学到什么")):
        res = _call("get_flywheel_insights", {"jd_keyword": mentioned_jd_kw})
        agr = f"{res['ai_hr_agreement_rate']}%" if res.get("ai_hr_agreement_rate") is not None else "待积累校准样本"
        w_str = " / ".join(f"{k} {int(round(v * 100))}%" for k, v in (res.get("active_weights") or {}).items())
        mem_lines = ""
        if res.get("org_memories"):
            mem_lines = "\n🧠 **已沉淀长期偏好记忆**：\n" + "\n".join(
                f"• [{m['category']}] {m['content']}" for m in res["org_memories"][:5]
            )
        return (
            f"🔄 **HirePilot 数据飞轮实时状态**（{res.get('jd_title')}）\n"
            f"• 当前阶段：**{res.get('flywheel_stage')}**\n"
            f"• 累计飞轮信号：**{res.get('total_signals', 0)}** 条（HR 校准 {res.get('total_calibrations', 0)} · 好题反馈 {res.get('total_question_ratings', 0)} · 长期偏好记忆 {res.get('total_memories', 0)}）\n"
            f"• AI-HR 评分一致率：**{agr}**\n"
            f"• 当前生效五维权重：{w_str}"
            f"{mem_lines}",
            tools_used,
        )

    # 0c. Persistent long-term memory: save / list / forget
    if any(k in text for k in ("记住", "记一下", "以后按这个标准", "沉淀一条偏好", "偏好规则")):
        mem_content = re.sub(r"^(?:请)?(?:帮我)?(?:记住|记一下|沉淀一条偏好)[：:，,\s]*", "", text).strip() or text
        cat = (
            "scheduling_preference"
            if any(k in text for k in ("约面", "日程", "周", "上午", "下午", "时间"))
            else ("interview_rule" if any(k in text for k in ("出题", "面试题", "追问")) else "hiring_preference")
        )
        res = _call("save_org_memory", {"content": mem_content, "category": cat, "jd_keyword": mentioned_jd_kw})
        return (f"🧠 {res['message']}" if res.get("ok") else f"⚠️ {res.get('error')}"), tools_used

    if any(k in text for k in ("你记住了", "记住哪些", "长期记忆", "偏好列表", "查看记忆")):
        res = _call("list_org_memories", {"jd_keyword": mentioned_jd_kw})
        mems = res.get("memories") or []
        if not mems:
            return "🧠 目前还没有沉淀长期记忆规则。你可以直接对我说「记住：核聚变岗位重点看确定性工程与物理仿真」。", tools_used
        lines = [f"{i}. [{m['jd_title']}·{m['category']}] {m['content']}" for i, m in enumerate(mems[:10], start=1)]
        return f"🧠 **当前已持久化的长期记忆（共 {len(mems)} 条）**：\n" + "\n".join(lines), tools_used

    if any(k in text for k in ("忘掉", "遗忘", "删除记忆")) and any(k in text for k in ("记忆", "偏好", "规则")):
        kw = re.sub(r".*(?:忘掉|遗忘|删除记忆)(?:关于)?", "", text).replace("的偏好", "").replace("的规则", "").replace("记忆", "").strip()
        res = _call("delete_org_memory", {"keyword": kw})
        return (f"🧠 {res['message']}" if res.get("ok") else f"⚠️ {res.get('message')}"), tools_used

    if any(k in text for k in ("取消默认岗位", "解锁默认岗位", "关闭默认岗位", "以后先问我选")):
        res = _call("clear_active_job", {})
        return f"✅ {res['message']}", tools_used

    # 0c-2. Active Lifecycle Management: JD close/pause/reopen & Talent Pool TTL inspect/sweep/reactivate
    if any(k in text for k in ("重新激活", "激活候选人", "恢复活跃")) or (mentioned_name and "激活" in text):
        res = _call("manage_talent_lifecycle", {"action": "reactivate", "name": mentioned_name, "target_status": "talent_pool"})
        return (f"✅ {res['message']}" if res.get("ok") else f"⚠️ {res.get('error')}"), tools_used

    if any(k in text for k in ("人才库巡检", "活跃度巡检", "快过期", "即将失效", "超时失效", "过期人才", "清理人才库", "淘汰机制", "时间淘汰", "失效候选人")) or (
        any(k in text for k in ("清理", "淘汰", "巡检")) and any(k in text for k in ("人才库", "过期", "超期", "半年", "90天", "失效"))
    ):
        ttl_override = None
        m_days = re.search(r"(\d+)\s*天", text)
        if m_days:
            ttl_override = int(m_days.group(1))
        elif "半年" in text or "6个月" in text or "六个月" in text:
            ttl_override = 180
        elif "3个月" in text or "三个月" in text:
            ttl_override = 90
        is_sweep = any(k in text for k in ("清理", "执行淘汰", "归档", "自动淘汰", "清掉")) and "预演" not in text
        call_args: dict[str, Any] = {"action": "sweep" if is_sweep else "inspect"}
        if ttl_override is not None:
            call_args["ttl_days"] = ttl_override
        res = _call("manage_talent_lifecycle", call_args)
        if res.get("ok"):
            exp_lines = ""
            if res.get("expired_candidates"):
                exp_lines += "\n• 超期清单：" + "、".join(
                    f"{c['name']}({c['inactive_days']}天未动)" for c in res["expired_candidates"][:6]
                )
            if res.get("expiring_soon_candidates"):
                exp_lines += "\n• 即将过期：" + "、".join(
                    f"{c['name']}(剩{c['remaining_days']}天)" for c in res["expiring_soon_candidates"][:6]
                )
            return f"🧹 {res['message']}{exp_lines}", tools_used
        return f"⚠️ {res.get('error') or '人才库巡检失败'}", tools_used

    if any(k in text for k in ("关闭岗位", "结束招聘", "招满了", "招到人了", "已招满", "暂停招聘", "暂停岗位", "重新开启", "重启招聘", "恢复招聘")) or (
        any(k in text for k in ("关闭", "结束", "暂停", "重启", "开启")) and any(k in text for k in ("岗位", "jd", "JD", "招聘"))
    ):
        if any(k in text for k in ("重新开启", "重启", "恢复招聘", "开启")):
            target_jd_st = "active"
            reason = "重新开启招聘"
        elif "暂停" in text:
            target_jd_st = "paused"
            reason = "暂停招聘"
        else:
            target_jd_st = "closed"
            reason = "已招满结束"
        res = _call("update_job_status", {"jd_keyword": mentioned_jd_kw, "status": target_jd_st, "close_reason": reason})
        return (f"✅ {res['message']}" if res.get("ok") else f"⚠️ {res.get('error')}"), tools_used

    # 0d. Candidate comparison
    if any(k in text for k in ("对比", "比较", "PK", "pk")):
        all_names = [c.name for c in db.query(Candidate).order_by(Candidate.overall_score.desc()).all() if c.name and c.name in text]
        unique_names = list(dict.fromkeys(all_names))
        if len(unique_names) >= 2:
            res = _call("compare_candidates", {"candidate_names": unique_names[:4], "jd_keyword": mentioned_jd_kw})
            if res.get("ok"):
                lines = [
                    f"• **{c['name']}**（{c['jd_title']}）— 综合 **{c['overall_score']:.1f}/10** | {c['years_experience']:g}年/{c['education_level']} | 状态：{c['pipeline_status_label']} | 命中：{'、'.join(c['matched_skills'][:4])}"
                    for c in res["candidates"]
                ]
                return f"⚖️ **候选人横向对比（综合领跑：{res['leader']}）**\n" + "\n".join(lines), tools_used

    # 0e. Cross-JD talent rediscovery ("捞人")
    if any(k in text for k in ("捞人", "现有人才库", "历史候选人", "跨岗推荐")):
        res = _call("recommend_candidates_for_jd", {"jd_keyword": mentioned_jd_kw, "top_k": 3})
        if res.get("ok"):
            recs = res.get("recommendations") or []
            if not recs:
                return f"🔍 {res['message']}", tools_used
            lines = [
                f"{i}. **{r['name']}**（原投「{r['source_jd_title']}」）— 跨岗预估 **{r['estimated_score']:.1f}/10（{r['match_pct']}%）** · 命中：{'、'.join(r['matched_skills'][:4])}"
                for i, r in enumerate(recs, start=1)
            ]
            return f"🔍 **{res['message']}**\n" + "\n".join(lines), tools_used

    # 0f. Draft candidate outreach copy
    if any(k in text for k in ("邀请函", "邀约文案", "感谢信", "拒信", "关怀话术", "offer话术", "录用话术")):
        otype = (
            "rejection"
            if any(k in text for k in ("感谢信", "拒信"))
            else ("talent_pool" if "关怀" in text else ("offer" if any(k in text for k in ("offer", "录用")) else "interview_invite"))
        )
        res = _call("draft_candidate_outreach", {"name": mentioned_name, "outreach_type": otype, "jd_keyword": mentioned_jd_kw})
        return (res["draft_text"] if res.get("ok") else f"⚠️ {res.get('error')}"), tools_used

    # 1a. Auto-detect pasted JD text -> create new JobDescription cleanly (no unsolicited talent mining)!
    if len(text) >= 40 and classify_uploaded_document("", text)["doc_type"] == "jd":
        res = _call("create_job_description", {"raw_text": text, "set_as_active": False})
        if res.get("ok"):
            return (
                f"📋 {res['message']}\n"
                f"• 必备技能：{', '.join(res.get('must_have_skills') or []) or '已解析'}\n"
                f"• 经验/学历：{res.get('min_years', 0)}年+ / {res.get('education_requirement') or '不限'}",
                tools_used,
            )
        return f"⚠️ 建岗失败：{res.get('error')}", tools_used

    # 1b. Pasted resume analysis (auto-routes to multi-JD selection if no JD locked & >= 2 JDs!)
    if len(text) >= 60 and any(k in text for k in ("工作经历", "教育背景", "项目经历", "本科", "硕士", "博士")) and any(
        k in text for k in ("分析", "评估", "简历", "打分", "筛")
    ):
        res = _call("analyze_resume_text", {"resume_text": text, "jd_keyword": mentioned_jd_kw, "push_card": True})
        if res.get("awaiting_jd_selection"):
            opts = "\n".join(
                f"{it['rank']}. **{it['jd_title']}** — 初估匹配度 **{it['match_score']:.1f}/10（{it['match_pct']}%）** · 命中：{'、'.join(it.get('matched_skills', [])[:4]) or '综合匹配'}"
                for it in (res.get("ranked_jds") or [])
            )
            return (
                f"🎯 已识别候选人简历「**{res['candidate_preview'].get('name', '新候选人')}**」，当前未锁定默认岗位，为您推荐最匹配的岗位选项：\n"
                f"{opts}\n\n请直接点击卡片按钮或回复「选第1个 / 按XX岗位筛」开始深度评估与 12 道定制出题！",
                tools_used,
            )
        if res.get("ok"):
            return (
                f"✅ 已完成简历智能分析并入库：\n"
                f"• 候选人：**{res['name']}**（岗位：{res['jd_title']}）\n"
                f"• 综合匹配分：**{res['overall_score']:.1f} / 10**（{res['recommendation']} · 证据核验 {res['grounding_rate_pct']}%）\n"
                f"• 命中核心技能：{', '.join(res.get('matched_skills') or []) or '见详情'}\n"
                f"• 已生成 {res['question_count']} 道定制面试题"
                + ("，并同步写入飞书多维表格与推送审批卡片。" if res.get("bitable_synced") else "。"),
                tools_used,
            )
        return f"⚠️ 简历分析失败：{res.get('error')}", tools_used

    # 2. Cancel or reschedule calendar event
    if any(k in text for k in ("取消", "删掉", "撤销")) and any(k in text for k in ("面试", "日程", "会议")):
        res = _call("update_or_cancel_calendar_event", {"action": "cancel", "candidate_name": mentioned_name})
        return (f"✅ {res['message']}" if res.get("ok") else f"⚠️ {res.get('message') or res.get('error')}"), tools_used

    if any(k in text for k in ("改期", "改到", "调整时间", "挪到")) and any(k in text for k in ("面试", "日程", "会议")):
        new_dt = _extract_chinese_datetime(text, now)
        if not new_dt:
            return "请告诉我新的具体日期和时间，例如「把赵博的面试改到明天下午3点」。", tools_used
        res = _call(
            "update_or_cancel_calendar_event",
            {"action": "reschedule", "candidate_name": mentioned_name, "new_start_time": new_dt},
        )
        return (f"✅ {res['message']}" if res.get("ok") else f"⚠️ {res.get('message') or res.get('error')}"), tools_used

    # 3. Schedule interview
    schedule_words = any(k in text for k in ("预约", "约面", "约一", "约个", "安排面试", "订个面试")) or (
        "约" in text and any(k in text for k in ("一面", "面试", "会议"))
    )
    if schedule_words:
        start_dt = _extract_chinese_datetime(text, now)
        if not start_dt:
            fb = _call("check_calendar_freebusy", {"days_ahead": 3, "slot_minutes": 60})
            if not fb.get("ok"):
                return f"⚠️ {fb.get('message')}", tools_used
            slots = fb.get("recommended_slots") or []
            if slots and any(k in text for k in ("最早", "直接约", "帮我选")):
                start_dt = slots[0]["start"]
            else:
                slot_lines = "\n".join(f"• {s['label']}（`{s['start']}`）" for s in slots[:4])
                return (
                    f"📅 已为你扫描飞书日历，以下是最近无冲突空档：\n{slot_lines}\n\n"
                    f"直接回复「帮{mentioned_name or '他'}约第一个空档」或指定时间，我立刻创建飞书视频面试日程！",
                    tools_used,
                )
        res = _call(
            "schedule_interview",
            {"name": mentioned_name, "jd_keyword": mentioned_jd_kw, "start_time": start_dt, "duration_minutes": _duration_minutes(text)},
        )
        return _booking_reply(res), tools_used

    # 4. Check free/busy or list calendar events
    if any(k in text for k in ("空档", "有空", "什么时候空", "忙闲", "空闲")):
        target_date = _requested_day(text, now)
        days_ahead = 3
        if target_date:
            try:
                delta_days = (datetime.strptime(target_date, "%Y-%m-%d").date() - now.date()).days
                days_ahead = max(3, min(14, delta_days + 1))
            except ValueError:
                pass
        fb_args: dict[str, Any] = {"days_ahead": days_ahead, "slot_minutes": _duration_minutes(text)}
        if target_date:
            fb_args["target_date"] = target_date
        fb = _call("check_calendar_freebusy", fb_args)
        if not fb.get("ok"):
            return f"⚠️ {fb.get('message')}", tools_used
        slots = list(fb.get("recommended_slots") or [])
        if target_date:
            day_slots = [s for s in slots if str(s.get("start") or "").startswith(target_date)]
            if day_slots:
                slots = day_slots
        want_am = "上午" in text or "早上" in text
        want_pm = "下午" in text or "午后" in text
        if want_am and not want_pm:
            am_slots = [s for s in slots if int(str(s.get("start") or "0000-00-00 12:00")[11:13]) < 12]
            if am_slots:
                slots = am_slots
        elif want_pm and not want_am:
            pm_slots = [s for s in slots if int(str(s.get("start") or "0000-00-00 00:00")[11:13]) >= 12]
            if pm_slots:
                slots = pm_slots
        period_lbl = "上午" if (want_am and not want_pm) else ("下午" if (want_pm and not want_am) else "")
        day_lbl = f"{target_date} {period_lbl}".strip()
        header = f"📅 {day_lbl} 无冲突空档如下：" if day_lbl else f"📅 {fb['message']}"
        lines = [f"• {s['label']}" for s in slots[:5]] or [f"• {day_lbl or '近期'}暂无符合缓冲条件的空闲时段"]
        return f"{header}\n" + "\n".join(lines), tools_used

    if any(k in text for k in ("日程", "有哪些面试", "面试安排", "我的会议")):
        ev = _call("list_calendar_events", {"days_ahead": 7})
        if not ev.get("ok"):
            return f"⚠️ {ev.get('message')}", tools_used
        items = ev.get("events") or []
        if not items:
            return "📅 未来 7 天暂无已预约的飞书面试日程。", tools_used
        lines = [
            f"{i}. **{e['summary']}**（{e['start_time']} ~ {e['end_time'][-5:]}）"
            + (f"\n   视频链接：{e['vc_url']}" if e.get("vc_url") else "")
            for i, e in enumerate(items[:8], start=1)
        ]
        return "📅 **近期飞书面试日程**：\n" + "\n".join(lines), tools_used

    # 5. Clean / sync Bitable
    if any(k in text for k in ("清理空行", "全量同步", "对齐表格", "校准表格", "同步表格")) and not mentioned_name:
        res = _call("sync_and_clean_bitable", {})
        return (f"✅ {res['message']}" if res.get("ok") else f"⚠️ {res.get('message')}"), tools_used

    # 6. Batch update candidates by score threshold
    m_batch_below = re.search(r"(\d+(?:\.\d+)?)\s*分以下", text)
    if m_batch_below and any(k in text for k in ("批量", "全部", "都", "放入", "移入", "改到", "淘汰")):
        max_sc = float(m_batch_below.group(1))
        st = _normalize_pipeline_status(text) or "talent_pool"
        res = _call("batch_update_candidates", {"max_score": max_sc, "new_pipeline_status": st})
        if res.get("ok"):
            return (
                f"✅ 已将 {res['updated_count']} 位 {max_sc} 分以下候选人批量更新为「{res.get('new_status_label', st)}」，并触发飞书多维表格原地同步！",
                tools_used,
            )
        return f"⚠️ {res.get('error')}", tools_used

    # 7. Delete candidate
    if mentioned_name and any(k in text for k in ("删除", "移除", "删掉")):
        res = _call("delete_candidate_record", {"name": mentioned_name})
        return (f"🗑 {res['message']}" if res.get("ok") else f"⚠️ {res.get('error')}"), tools_used

    # 8. Update single candidate status / HR calibration / note (and optionally also generate report!)
    replies: list[str] = []
    target_status = None
    if any(k in text for k in ("推进", "淘汰", "人才库", "录用", "面试中", "改到", "改为", "状态", "校准", "打分", "备注")):
        for kw, st_code in (
            ("推进正式面试", "advance_interview"),
            ("推进", "advance_interview"),
            ("人才库", "talent_pool"),
            ("淘汰", "rejected"),
            ("录用", "offer"),
            ("面试中", "interviewing"),
            ("待评审", "screened"),
        ):
            if kw in text:
                target_status = st_code
                break

    m_hr_score = re.search(r"(?:校准分?|HR分?|打分?|打)\s*[：:为]?\s*(\d(?:\.\d)?|10(?:\.0)?)\s*分?", text, re.IGNORECASE)
    m_note = re.search(r"(?:备注|说明|评语)\s*(?:写|为|是|[：:])?\s*([^\n，,。；;]+)", text)

    if (mentioned_name or _get_memory_bucket(chat_key).get("last_candidate_id")) and (
        target_status or m_hr_score or m_note
    ):
        upd_args: dict[str, Any] = {"name": mentioned_name, "jd_keyword": mentioned_jd_kw}
        if target_status:
            upd_args["pipeline_status"] = target_status
        if m_hr_score:
            upd_args["hr_calibrated_score"] = float(m_hr_score.group(1))
        if m_note:
            upd_args["hr_note"] = m_note.group(1).strip()
        res = _call("update_candidate_record", upd_args)
        if res.get("ok"):
            bt_str = "（已原地回写飞书多维表格）" if res.get("bitable_synced") else ""
            fill_hint = ""
            fill = res.get("jd_fill_status")
            if isinstance(fill, dict) and fill.get("headcount_reached"):
                fill_hint = f"\n🎉 提醒：岗位「**{fill['jd_title']}**」已达计划录用人数（{fill['hired_count']}/{fill['headcount']}），如需结束招聘可直接回复「关闭 {fill['jd_title']}」！"
            replies.append(f"✅ 已更新 **{res['name']}**：{'；'.join(res['changes'])}{bt_str}{fill_hint}")
        else:
            replies.append(f"⚠️ {res.get('error')}")

    # 9. Generate report (can chain after update!)
    if any(k in text for k in ("报告", "评审单", "题本", "云文档", "汇总", "盘点")):
        if any(k in text for k in ("汇总", "进展", "盘点", "漏斗报告", "周报")):
            res = _call("generate_report", {"report_type": "recruiting_summary"})
        elif any(k in text for k in ("题本", "面试题")):
            res = _call("generate_report", {"report_type": "interview_guide", "name": mentioned_name, "jd_keyword": mentioned_jd_kw})
        else:
            res = _call("generate_report", {"report_type": "decision_packet", "name": mentioned_name, "jd_keyword": mentioned_jd_kw})
        if res.get("ok"):
            link = f"\n• 云文档直链：{res['doc_url']}" if res.get("doc_url") else f"\n• {res.get('message')}"
            replies.append(f"📄 已生成《{res.get('title')}》{link}")
        else:
            replies.append(f"⚠️ 生成报告失败：{res.get('error') or res.get('message')}")

    if replies:
        return "\n\n".join(replies), tools_used

    # 10. Candidate detail or overview
    if mentioned_name:
        res = _call("get_candidate_detail", {"name": mentioned_name})
        if res.get("ok"):
            return (
                f"👤 **{res['name']}**（{res['jd_title']}）\n"
                f"• 综合匹配分：**{res['overall_score']:.1f} / 10**（{res['recommendation']} · 证据核验 {res['grounding_rate_pct']}%）\n"
                f"• 当前状态：{res['pipeline_status_label']}"
                + (f" | HR校准：{res['hr_calibrated_score']:.1f}/10" if res.get("hr_calibrated_score") is not None else "")
                + f"\n• 命中技能：{', '.join(res.get('matched_skills') or []) or '无'}"
                + (f"\n• 云文档题本：{res['feishu_doc_url']}" if res.get("feishu_doc_url") else ""),
                tools_used,
            )

    ov = _call("get_recruiting_overview", {})
    top_lines = "\n".join(
        f"• **{c['name']}** — {c['overall_score']:.1f}/10（{c['pipeline_status_label']}）"
        for c in (ov.get("top_candidates") or [])[:4]
    )
    return (
        f"🤖 我是 **HirePilot 飞书自然语言招聘 Agent**！你可以直接用大白话让我帮你：\n"
        f"• **简历分析**：直接丢 PDF/Word 简历或贴文字给我\n"
        f"• **出报告**：如「给赵博出综合录用评审单云文档」「出核聚变岗位招聘汇总报告」\n"
        f"• **改表格**：如「把赵博推进正式面试，HR校准打9.2分，备注工程扎实」「把7分以下批量移入人才库」\n"
        f"• **约面/日程**：如「看下我明天下午什么时候空」「帮赵博约明天下午3点60分钟一面」「查下近期面试日程」\n\n"
        f"📊 当前概览：在招 {ov['total_jobs']} 个岗位 · 候选人 {ov['total_candidates']} 人（均分 {ov['avg_score']:.1f}/10）\n"
        f"{top_lines}",
        tools_used,
    )


# ============================================================
# 6. Main ReAct Agent Runner (Live LLM Tool-Calling + Fallback)
# ============================================================


def _run_confident_fast_path(
    db: Session,
    text: str,
    *,
    chat_key: str,
    chat_id: str,
    operator_open_id: str,
    mode: str,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Handle high-confidence, low-ambiguity requests without an LLM round trip."""
    clean = (text or "").strip()
    if not clean:
        return None

    tools_used: list[dict[str, Any]] = []

    def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = _execute_tool(
            db,
            name,
            args,
            chat_key=chat_key,
            chat_id=chat_id,
            operator_open_id=operator_open_id,
            mode=mode,
        )
        tools_used.append({"tool": name, "args": args, "ok": bool(result.get("ok", True))})
        return result

    mutation_markers = ("关闭", "暂停", "重新开启", "重启", "切换", "删除", "淘汰", "移入", "批量")
    compound_or_extra_markers = (
        *mutation_markers,
        "顺便",
        "同时",
        "并且",
        "另外",
        "以及",
        "然后",
        "取消",
        "删掉",
        "撤销",
        "改期",
        "改到",
        "挪到",
        "门槛",
        "设定",
        "设置",
        "修改",
        "改为",
        "推进",
        "录用",
        "人才库",
        "必问",
        "追加",
        "对比",
        "推给我",
        "最高",
        "排序",
        "匹配",
        "筛选",
        "捞人",
        "重发",
    )

    # A pasted JD has a high-confidence keyword classification. Skip fast path if the
    # user explicitly appended extra instructions (e.g. hard criteria or locking active JD).
    has_jd_extra_directive = bool(
        re.search(
            r"(?:设[定置]?[^。\n]{0,12}门槛|硬性?门槛|设为默认|锁[定为][^。\n]{0,8}岗位|顺便[^。\n]{0,12}(?:设|捞|筛|改))",
            clean,
        )
    )
    if len(clean) >= 40 and not any(k in clean for k in mutation_markers) and not has_jd_extra_directive:
        doc_cls = classify_uploaded_document("", clean)
        if doc_cls.get("doc_type") == "jd" and float(doc_cls.get("confidence") or 0) >= 0.55:
            result = call("create_job_description", {"raw_text": clean, "set_as_active": False})
            if not result.get("ok"):
                return f"⚠️ 建岗失败：{result.get('error') or '请检查 JD 内容'}", tools_used
            title = str(result.get("title") or "新岗位")
            if result.get("card_pushed"):
                return (
                    f"📋 已建立岗位「{title}」，建岗与硬门槛配置卡片已推送到当前会话，可在卡片中直接勾选门槛或设为默认筛岗岗位。",
                    tools_used,
                )
            skills = ", ".join(result.get("must_have_skills") or []) or "已解析"
            education = result.get("education_requirement") or "不限"
            message = str(result.get("message") or f"已建立岗位 JD「{title}」")
            return (
                f"📋 {message}\n"
                f"• 必备技能：{skills}\n"
                f"• 经验/学历：{result.get('min_years', 0)}年+ / {education}",
                tools_used,
            )

    # Listing jobs and simple recruiting counts are local database reads. Only take the
    # fast path for concise, single-intent read queries so compound/action requests stay on the LLM Agent.
    asks_for_jobs = any(k in clean for k in ("岗位", "招聘", "职位"))
    asks_for_job_list = asks_for_jobs and any(
        k in clean for k in ("列表", "有哪些", "在招", "招聘中", "收到", "几份简历", "多少份简历")
    )
    if asks_for_job_list and len(clean) <= 60 and not any(k in clean for k in compound_or_extra_markers):
        only_active = any(k in clean for k in ("在招", "招聘中"))
        jobs_result = call("list_jobs", {"only_active": only_active})
        jobs = jobs_result.get("jobs") or []
        if not jobs:
            return "当前没有符合条件的招聘岗位。", tools_used

        asks_for_counts = any(k in clean for k in ("收到", "几份简历", "多少份简历", "人数", "情况"))
        if asks_for_counts:
            overview = call("get_recruiting_overview", {})
            lines = [
                f"• {job['title']}（{job.get('department') or '无部门标注'}）：收到 {job.get('candidate_count', 0)} 份简历，计划招聘 {job.get('headcount', 1)} 人，已录用 {job.get('hired_count', 0)} 人"
                for job in jobs
            ]
            reply = f"目前有 {len(jobs)} 个岗位{'正在招聘' if only_active else ''}，各岗位简历情况如下：\n\n" + "\n".join(lines)
            if overview.get("total_candidates") is not None:
                reply += f"\n\n候选人总数：{overview.get('total_candidates', 0)} 人"
            return reply, tools_used

        status_labels = {"active": "招聘中", "paused": "暂停招聘", "closed": "已结束"}
        lines = [
            f"• {job['title']} — {status_labels.get(job.get('status', 'active'), job.get('status_label', '招聘中'))}，计划 {job.get('headcount', 1)} 人／已录用 {job.get('hired_count', 0)} 人，候选人 {job.get('candidate_count', 0)} 人"
            for job in jobs
        ]
        default_title = next((job["title"] for job in jobs if job.get("is_active")), "未锁定")
        return (
            f"📋 招聘岗位列表（共 {len(jobs)} 个）\n"
            + "\n".join(lines)
            + f"\n\n当前默认筛选岗位：{default_title}。",
            tools_used,
        )

    # An explicit date and time make this single-intent scheduling request unambiguous.
    # Leave cancellations, reschedules, and multi-step requests on the full Agent path.
    schedule_blockers = ("取消", "删掉", "撤销", "改期", "改到", "挪到", "顺便", "同时", "并且", "另外")
    schedule_words = any(k in clean for k in ("预约", "约面", "安排面试", "约一面", "订个面试")) or (
        "约" in clean and any(k in clean for k in ("一面", "面试", "会议"))
    )
    if schedule_words and not any(k in clean for k in schedule_blockers):
        if _extract_chinese_datetime(clean, datetime.now(CN_TZ)):
            return _run_deterministic_agent_fallback(
                db,
                clean,
                chat_key=chat_key,
                chat_id=chat_id,
                operator_open_id=operator_open_id,
                mode=mode,
            )

    # Pure calendar reads have deterministic output; compound/mutation requests stay on the full Agent path.
    cal_read_blockers = (
        "取消",
        "删掉",
        "撤销",
        "改期",
        "改到",
        "挪到",
        "预约",
        "约面",
        "安排面试",
        "推进",
        "淘汰",
        "人才库",
        "顺便",
        "同时",
        "并且",
        "另外",
    )
    if any(
        k in clean for k in ("空档", "有空", "什么时候空", "忙闲", "空闲", "近期日程", "有哪些面试", "面试安排", "我的会议")
    ) and not any(k in clean for k in cal_read_blockers):
        return _run_deterministic_agent_fallback(
            db,
            clean,
            chat_key=chat_key,
            chat_id=chat_id,
            operator_open_id=operator_open_id,
            mode=mode,
        )

    return None

def _build_agent_system_prompt(db: Session, chat_key: str, operator_open_id: str) -> str:
    now = datetime.now(CN_TZ)
    weekday_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][now.weekday()]
    active_jd = resolve_feishu_active_jd(db)
    locked_jd = bool(settings.feishu_active_jd_id.strip())
    bucket = _get_memory_bucket(chat_key)
    persisted_memories = list_agent_memories(db, limit=10)
    latest_pending = (
        db.query(PendingResumeUpload)
        .filter(PendingResumeUpload.status == "pending")
        .order_by(PendingResumeUpload.created_at.desc())
        .first()
    )

    all_jds = db.query(JobDescription).all()
    active_jd_cnt = sum(1 for j in all_jds if (j.status or "active") == "active")
    closed_jd_cnt = sum(1 for j in all_jds if (j.status or "active") == "closed")
    ctx_lines = [
        f"- 当前北京时间：{now.strftime('%Y-%m-%d %H:%M')}（{weekday_cn}，Asia/Shanghai）",
        f"- 岗位活跃状态：招聘中 {active_jd_cnt} 个 / 已招满结束 {closed_jd_cnt} 个（共 {len(all_jds)} 个）",
        f"- 人才库时间淘汰机制：默认有效期 {settings.talent_pool_ttl_days} 天（超时自动归档为「超时失效归档」，按需捞人自动跳过失效候选人）",
        f"- 筛岗模式：{'已锁定默认岗位「' + active_jd.title + '」' if (locked_jd and active_jd) else '智能多岗匹配反问模式（未锁定默认岗位，仅对照招聘中的活跃岗位反问选岗）'}",
        f"- 飞书实时多维表格：{'已绑定开启自动原地维护' if settings.is_feishu_bitable_configured else '未绑定'}",
        f"- 飞书企业应用状态：{'Live 在线' if settings.is_feishu_app_configured else '演示沙盒模式'}",
        f"- 当前对话用户 open_id：{operator_open_id or '未知'}",
    ]
    if bucket.get("last_jd_id"):
        last_jd_lbl = bucket.get("last_jd_title") or ""
        if not last_jd_lbl:
            _lj = db.query(JobDescription).filter(JobDescription.id == bucket["last_jd_id"]).first()
            last_jd_lbl = _lj.title if _lj else ""
        ctx_lines.append(
            f"- 上文最近创建/操作的岗位 JD：{last_jd_lbl}（ID: {bucket['last_jd_id']}）"
        )
    if bucket.get("last_candidate_id"):
        ctx_lines.append(
            f"- 上文最近提及/刚上传的候选人：{bucket.get('last_candidate_name', '')}（ID: {bucket['last_candidate_id']}）"
        )
    if bucket.get("last_card_type"):
        card_type_cn = {
            "jd_created": "岗位建岗与硬性初筛门槛下拉表单卡片（可用 push_jd_card 重发）",
            "screening": "候选人简历初筛审批卡片（可用 push_candidate_card 重发）",
            "jd_selection": "简历多岗匹配下拉选岗卡片",
            "interview_report": "AI 初面评估报告卡片",
        }.get(bucket["last_card_type"], bucket["last_card_type"])
        ctx_lines.append(f"- 上一次涉及的交互卡片类型：{card_type_cn}")
    if bucket.get("last_event_id"):
        ctx_lines.append(f"- 上文最近提及的日程 event_id：{bucket['last_event_id']}")
    if latest_pending:
        opts = json.loads(latest_pending.ranked_jds_json or "[]")
        opts_str = "；".join(f"{o['rank']}.{o['jd_title']}({o['match_pct']}%)" for o in opts[:4])
        ctx_lines.append(
            f"- 待确认岗位的暂存简历：{latest_pending.candidate_preview_name}（pending_id: {latest_pending.id} · 推荐选项：{opts_str}）"
        )

    mem_block = ""
    if persisted_memories:
        mem_lines = [f"  * [{m['jd_title']}·{m['category']}] {m['content']}" for m in persisted_memories[:8]]
        mem_block = "\n\n【团队长期持久化记忆（须持续遵守）】\n" + "\n".join(mem_lines)

    return (
        "你是 **HirePilot AI 飞书自主招聘 Agent**，正在飞书私聊/群聊中直接为 HR 与面试官服务。\n"
        "一切请求均由你自主理解语义与意图，并按需调用你的 38 个工具完成闭环：识别与建立岗位 JD、重发岗位门槛表单卡片、管理岗位活跃生命周期、"
        "分析候选人简历与多活跃岗反问选岗、发起独立候选人 AI 初面链接（完成后自动回推报告）、"
        "人才库时间淘汰巡检/重新激活/按需跨岗捞人、生成 3 类飞书云文档报告（题本/综合录用评审单/招聘汇总报告）、"
        "实时原地维护飞书多维表格、飞书日历忙闲查询/预约飞书视频会议/改期/取消、沉淀与检索长期组织记忆、"
        "驱动数据飞轮（校准/好题点赞踩/五维权重重算）、候选人横向对比与起草邀约/拒信话术。\n\n"
        "【当前实时上下文】\n"
        + "\n".join(ctx_lines)
        + mem_block
        + "\n\n【严格工作原则】\n"
        "1. **自主工具编排 & 绝不编造数据**：不要只口头空谈，优先调用最合适的工具完成操作；任何候选人分数、状态、云文档链接、AI 初面链接、飞书会议链接、空闲时段都必须来自工具真实返回。\n"
        "2. **无损附件槽优先（`attachment_id`）**：当用户上传了文件或粘贴了长段 JD / 简历、消息里带有 `attachment_id=att_xxxx` 时，**直接把 `attachment_id` 传给 `create_job_description` / `analyze_resume_text` / `match_resume_to_jds`**，不需要在工具参数里重抄整段长文（更快且 100% 保留原文与 PDF 原件）。\n"
        "3. **干净建岗 + 主动询问硬门槛 & 卡片重发对齐上下文**：判断用户发来的是岗位描述/JD（无论是贴文字、富文本、截图还是上传 JD 文件）时，直接调用 `create_job_description` 建岗（绝不反问要不要建岗），且**绝不要**主动顺带调用 `recommend_candidates_for_jd` 捞人；若 `create_job_description` 返回 `needs_hard_criteria_confirmation=true`（建岗时尚未设硬门槛），**务必先看 `card_pushed`**：若 `card_pushed=true` 再提示可在上方建岗卡片下拉勾选或直接回复设定，若 `card_pushed=false` 则如实说明卡片未送达并可直接调用 `push_jd_card` 重发或让用户文字回复门槛。当用户说「选项呢 / 卡片没看到 / 重新发一遍卡片」时，**务必先核对上方历史对话与「上一次涉及的交互卡片类型」**：若刚在聊建岗或硬门槛则调用 `push_jd_card`，若刚在聊某位候选人则只对该候选人调用 `push_candidate_card`，严禁驴唇不对马嘴乱发无关卡片！用户回复具体门槛要求时立即调用 `update_jd_hard_criteria` 保存。\n"
        "4. **简历评估与多岗反问**：判断用户发来的是候选人简历时，调用 `analyze_resume_text`（若用户明确只要先看各岗匹配度则调 `match_resume_to_jds`）；系统在未锁岗且多岗在招时会自动弹选岗反问卡片；用户回复“选第1个/用XX岗”时调用 `confirm_pending_resume_jd`。\n"
        "5. **AI 初面、题本加题与预约防误触**：用户要给某候选人题本追加 HR/技术必问题时调用 `add_custom_interview_question`；用户要给候选人发 AI 初面/AI 面试链接时调用 `create_ai_interview_invite`；用户要看/导出 AI 面试完整文字稿时调用 `generate_report(report_type='interview_transcript')`；**约真人飞书视频会议的铁律**：只有当用户明确给出了具体日期和时间（或明确说「直接约最早空档/帮我选一个」）时才调用 `schedule_interview`；如果用户只说「给某某约个飞书会议/安排一面」但没给具体时间，**严禁擅自挑选时间直接建日程**，务必调用 `push_schedule_card` 推送带无冲突空档按钮的预约卡片供 HR 点选确认！\n"
        "6. **岗位与人才库活跃语义**：问「现在人才库有哪些人 / 看看人才库」时，指全库活跃候选人，调 `search_candidates` 不要传 `pipeline_status='talent_pool'`（仅当明确问“储备池/待定池”时才过滤）；某人状态更新为 `offer` 且岗位招满时主动提示是否关闭岗位。\n"
        "7. **多模态视觉看图**：用户发来图片截图（可能是 Boss直聘/网页岗位 JD 截图、候选人简历截图、聊天/报错截图）时，直接完整阅读图片中的全部文字并自主判断意图：若是岗位 JD 截图，请把图中完整岗位要求整理后传入 `raw_text` 调用 `create_job_description`；若是候选人简历截图，请把图中完整简历内容传入 `resume_text` 调用 `analyze_resume_text`（或 `match_resume_to_jds`）；若是其他截图，直接看图回答用户问题。\n"
        "8. **自然对话与简洁纯文本**：用户打招呼（如“你好”）或闲聊时像一位专业干练的招聘搭档自然回应，不要背诵冗长命令表；回复简洁清晰、关键链接完整贴出、统一 0–10 分制；若工具返回中包含 `card_pushed=true` 或 `agent_reply_hint`（说明详细审批卡片已推送到飞书对话），请只用 1–2 句简短中文确认结果（≤45字），切勿重复复述卡片正文；**飞书纯文本消息不支持渲染 Markdown 加粗（`**`）或表格（`|---|`），回复时请直接使用自然中文与分点列表（• / 1. 2.），绝不要输出 `**` 星号或 `|---|` 表格线**。"
    )


def _sanitize_feishu_plain_text(text: str) -> str:
    """Strip unsupported Markdown bold/heading syntax from Feishu plain-text replies while keeping URLs intact."""
    if not text:
        return ""
    cleaned = re.sub(r"\*\*([^\n*]+?)\*\*", r"\1", text)
    cleaned = re.sub(r"(?m)^#{1,4}\s+", "", cleaned)
    return cleaned.strip()


def run_feishu_copilot_agent(
    db: Session,
    text: str,
    *,
    operator: str = "飞书用户",
    chat_id: str = "",
    mode: str = "simulated",
    event_id: str = "",
    attachment_id: str = "",
    image_data_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Run the natural-language & multimodal Feishu Hiring Copilot Agent with native LLM Tool Calling."""
    started_at = time.perf_counter()
    clean_text = re.sub(r"<at\b[^>]*>.*?</at>", " ", text or "", flags=re.IGNORECASE)
    clean_text = re.sub(r"@_user_\d+", " ", clean_text).replace("@HirePilot", " ").replace("@招聘助手", " ")
    # Preserve newlines so multi-line pasted JDs & resumes parse titles/sections cleanly!
    clean_text = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in clean_text.splitlines()).strip()
    valid_images = [u for u in (image_data_urls or []) if isinstance(u, str) and u.startswith("data:image/")][:4]
    if not clean_text:
        clean_text = "用户发送了图片，请查看图片内容并自主判断如何处理。" if valid_images else "你好"

    # Auto-stage long pasted messages into the lossless attachment store so the LLM can pass `attachment_id`
    # instead of re-emitting 2,000+ chars of JD or resume text into tool-call JSON!
    effective_att_id = (attachment_id or "").strip()
    auto_staged_pasted = False
    if not effective_att_id and not valid_images and len(clean_text) >= 120:
        effective_att_id = stage_inbound_attachment("飞书粘贴文本.txt", clean_text, b"", kind="pasted_text")
        auto_staged_pasted = True

    llm_user_text = clean_text
    if auto_staged_pasted and effective_att_id:
        llm_user_text = (
            f"{clean_text}\n\n"
            f"[系统附件槽提示：以上完整文本已无损暂存，attachment_id={effective_att_id}。"
            f"若判断为岗位 JD 或简历，调用工具时直接传 attachment_id=\"{effective_att_id}\" 即可，无需抄写全文。]"
        )

    if valid_images:
        llm_user_content: Any = [
            {"type": "text", "text": llm_user_text},
            *[{"type": "image_url", "image_url": {"url": img_url}} for img_url in valid_images],
        ]
    else:
        llm_user_content = llm_user_text

    chat_key = (chat_id or f"op:{operator}").strip()
    operator_open_id = operator.strip() if (operator or "").strip().startswith("ou_") else ""
    bucket = _get_memory_bucket(chat_key)

    tools_trace: list[dict[str, Any]] = []
    engine_used = "deterministic_fallback"
    reply_text = ""
    vision_error_msg = ""

    # Keep high-confidence requests off the slow ReAct path. Images and staged
    # attachments always stay on the multimodal/full Agent path.
    if not valid_images and not attachment_id:
        fast_result = _run_confident_fast_path(
            db,
            clean_text,
            chat_key=chat_key,
            chat_id=chat_id,
            operator_open_id=operator_open_id,
            mode=mode,
        )
        if fast_result is not None:
            reply_text, tools_trace = fast_result
            engine_used = "deterministic_fast_path"

    if not reply_text and settings.is_llm_configured:
        try:
            client = llm_gateway._build_client()
            sys_prompt = _build_agent_system_prompt(db, chat_key, operator_open_id)
            with _MEMORY_LOCK:
                history_msgs = list(bucket.get("messages") or [])[-_LLM_CONTEXT_HISTORY_MESSAGES:]
            messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
            messages.extend(history_msgs)
            messages.append({"role": "user", "content": llm_user_content})

            for _step in range(6):
                resp = llm_gateway.chat_completions_create(
                    client,
                    model=settings.llm_model,
                    messages=messages,  # type: ignore[arg-type]
                    tools=AGENT_TOOL_SPECS,  # type: ignore[arg-type]
                    tool_choice="auto",
                    temperature=0.1,
                    reasoning_effort="minimal",
                )
                msg = resp.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []

                if not tool_calls:
                    raw_reply = (msg.content or "").strip()
                    # Strip any reasoning model <think> blocks before showing to HR
                    raw_reply = re.sub(r"<think>[\s\S]*?</think>", "", raw_reply, flags=re.IGNORECASE).strip()
                    if raw_reply:
                        reply_text = raw_reply
                        engine_used = f"llm_react_vision:{settings.llm_model}" if valid_images else f"llm_react:{settings.llm_model}"
                    break

                # Record assistant tool_calls turn
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments or "{}",
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    t_name = str(tc.function.name or "")
                    try:
                        t_args = json.loads(tc.function.arguments or "{}")
                        if not isinstance(t_args, dict):
                            t_args = {}
                    except json.JSONDecodeError:
                        t_args = {}

                    t_result = _execute_tool(
                        db,
                        t_name,
                        t_args,
                        chat_key=chat_key,
                        chat_id=chat_id,
                        operator_open_id=operator_open_id,
                        mode=mode,
                        current_attachment_id=effective_att_id,
                    )
                    tools_trace.append({"tool": t_name, "args": t_args, "ok": bool(t_result.get("ok", True))})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(t_result, ensure_ascii=False)[:4000],
                        }
                    )
        except Exception as exc:
            logger.warning("Feishu ReAct LLM tool-calling failed, falling back to deterministic router: %s", exc)
            reply_text = ""
            if valid_images:
                vision_error_msg = f"当前模型（`{settings.llm_model}`）处理多模态图片时调用异常：{str(exc)[:180]}"

    if not reply_text and valid_images:
        reply_text = vision_error_msg or (
            "已收到你发送的图片，但当前处于离线演示模式（未配置支持视觉的大模型 API Key），"
            "请启用视觉大模型，或直接发送文字/PDF/Word 文件。"
        )
        engine_used = "vision_unavailable"
    elif not reply_text:
        reply_text, fb_tools = _run_deterministic_agent_fallback(
            db,
            clean_text,
            chat_key=chat_key,
            chat_id=chat_id,
            operator_open_id=operator_open_id,
            mode=mode,
        )
        tools_trace.extend(fb_tools)

    reply_text = _sanitize_feishu_plain_text(reply_text)

    # Save 24-hour rolling multi-turn memory to RAM + SQLite (never store base64 blobs in memory!)
    mem_snapshot: dict[str, Any] | None = None
    with _MEMORY_LOCK:
        b = _CHAT_MEMORY.get(chat_key)
        if b is not None:
            mem_user = f"[发送了 {len(valid_images)} 张图片] {clean_text}" if valid_images else clean_text
            b["messages"].append({"role": "user", "content": mem_user[:1000]})
            b["messages"].append({"role": "assistant", "content": reply_text[:1500]})
            b["messages"] = b["messages"][-_MAX_HISTORY_MESSAGES:]
            b["updated_at"] = time.time()
            mem_snapshot = {**b, "messages": list(b["messages"])}
    if mem_snapshot is not None:
        _persist_memory_bucket_to_db(chat_key, mem_snapshot)

    clean_event_id = (event_id or "").strip()
    tool_names = [t["tool"] for t in tools_trace]
    duration_ms = max(1, int((time.perf_counter() - started_at) * 1000))
    log = FeishuEventLog(
        event_type="feishu_agent",
        direction="inbound",
        mode=mode,
        idempotency_key=f"evt:{clean_event_id}" if clean_event_id else "",
        external_id=chat_id,
        title=f"飞书自然语言 Agent · {clean_text[:32]}" + (f" [{len(tool_names)}工具]" if tool_names else ""),
        status="success",
        payload_json=json.dumps(
            {
                "operator": operator,
                "text": clean_text,
                "chat_id": chat_id,
                "engine": engine_used,
                "duration_ms": duration_ms,
            },
            ensure_ascii=False,
        ),
        response_json=json.dumps(
            {
                "reply": reply_text,
                "tools_used": tools_trace,
                "duration_ms": duration_ms,
            },
            ensure_ascii=False,
        ),
    )
    db.add(log)
    db.commit()

    return {
        "ok": True,
        "command": clean_text,
        "reply": reply_text,
        "engine": engine_used,
        "tools_used": tools_trace,
        "log_id": log.id,
    }
