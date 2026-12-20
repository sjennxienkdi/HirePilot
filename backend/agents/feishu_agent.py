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
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.screening_graph import run_screening_pipeline
from backend.core.config import persist_env_values, settings
from backend.core.talent_index import talent_index
from backend.harness.llm_gateway import llm_gateway
from backend.models.orm import Candidate, FeishuEventLog, HiringFeedback, InterviewSession, JobDescription
from backend.services.feishu import (
    CN_TZ,
    PIPELINE_STATUS_LABELS,
    build_decision_packet_markdown,
    build_recruiting_summary_markdown,
    build_screening_card,
    create_custom_feishu_doc_via_openapi,
    create_feishu_doc_via_openapi,
    create_feishu_interview_event,
    delete_bitable_records,
    delete_feishu_calendar_event,
    list_feishu_calendar_events,
    push_interactive_card,
    query_feishu_freebusy,
    resolve_feishu_active_jd,
    schedule_live_bitable_delete,
    schedule_live_bitable_upsert,
    sync_all_candidates_to_bitable,
    sync_candidate_to_bitable,
    update_feishu_calendar_event,
)
from backend.services.flywheel import build_calibration_memory_xml, record_candidate_calibration

logger = logging.getLogger("hirepilot.feishu_agent")

# ============================================================
# 1. Per-Chat Multi-Turn Memory Store (TTL 4h, Thread-Safe)
# ============================================================

_MEMORY_LOCK = threading.Lock()
_CHAT_MEMORY: dict[str, dict[str, Any]] = {}
_MEMORY_TTL_SECONDS = 4 * 3600
_MAX_HISTORY_MESSAGES = 12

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


def _get_memory_bucket(chat_key: str) -> dict[str, Any]:
    now = time.time()
    with _MEMORY_LOCK:
        # Opportunistic expiry cleanup
        expired = [k for k, v in _CHAT_MEMORY.items() if now - float(v.get("updated_at", 0)) > _MEMORY_TTL_SECONDS]
        for k in expired:
            _CHAT_MEMORY.pop(k, None)
        bucket = _CHAT_MEMORY.get(chat_key)
        if not bucket:
            bucket = {
                "messages": [],
                "last_candidate_id": "",
                "last_candidate_name": "",
                "last_jd_id": "",
                "last_event_id": "",
                "updated_at": now,
            }
            _CHAT_MEMORY[chat_key] = bucket
        bucket["updated_at"] = now
        return bucket


def remember_chat_context(
    chat_key: str,
    *,
    candidate_id: str = "",
    candidate_name: str = "",
    jd_id: str = "",
    event_id: str = "",
    system_note: str = "",
) -> None:
    """Record contextual entity references (e.g., right after a PDF resume drop in DM)."""
    if not chat_key.strip():
        return
    bucket = _get_memory_bucket(chat_key.strip())
    with _MEMORY_LOCK:
        if candidate_id:
            bucket["last_candidate_id"] = candidate_id
        if candidate_name:
            bucket["last_candidate_name"] = candidate_name
        if jd_id:
            bucket["last_jd_id"] = jd_id
        if event_id:
            bucket["last_event_id"] = event_id
        if system_note:
            bucket["messages"].append({"role": "assistant", "content": system_note})
            bucket["messages"] = bucket["messages"][-_MAX_HISTORY_MESSAGES:]
        bucket["updated_at"] = time.time()


def clear_chat_memory(chat_key: str = "") -> None:
    """Clear conversation memory for a specific chat (or all chats if omitted)."""
    with _MEMORY_LOCK:
        if chat_key:
            _CHAT_MEMORY.pop(chat_key, None)
        else:
            _CHAT_MEMORY.clear()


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
        for j in db.query(JobDescription).order_by(JobDescription.created_at.desc()).all():
            if kw in j.title.lower() or kw in (j.department or "").lower():
                return j
    return resolve_feishu_active_jd(db)


# ============================================================
# 3. OpenAI Function-Calling Tool Specifications (17 Tools)
# ============================================================

AGENT_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_recruiting_overview",
            "description": "获取当前 HirePilot 招聘漏斗总览：在招岗位数、总候选人数、平均分、各流程状态分布、当前默认筛岗 JD 和飞书多维表格直链。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_jobs",
            "description": "列出所有在招岗位 JD（含 ID、岗位名、部门、候选人数及是否为当前默认筛岗）。",
            "parameters": {"type": "object", "properties": {}},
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
            "description": "结构化搜索或筛选候选人名单。支持自然语言条件（如 '8分以上 核聚变 LangGraph'）、按姓名/岗位/状态/分数区间查询。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "自然语言检索词或技能关键词（可选）"},
                    "name": {"type": "string", "description": "候选人姓名关键词（可选）"},
                    "jd_keyword": {"type": "string", "description": "岗位关键词过滤（可选）"},
                    "pipeline_status": {"type": "string", "description": "状态过滤：screened/advance_interview/interviewing/talent_pool/rejected/offer 或中文状态名"},
                    "min_score": {"type": "number", "description": "最低匹配分（0-10）"},
                    "max_score": {"type": "number", "description": "最高匹配分（0-10）"},
                    "limit": {"type": "integer", "description": "最多返回条数，默认 10"},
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
            "description": "当用户在聊天中直接粘贴了一段简历正文时，对照指定或当前默认 JD 执行完整 LangGraph 结构化解析、0-10 证据打分与 12 道定制出题，入库并自动同步多维表格，可选推送审批卡片。",
            "parameters": {
                "type": "object",
                "properties": {
                    "resume_text": {"type": "string", "description": "用户提供的完整简历文本"},
                    "jd_keyword": {"type": "string", "description": "目标岗位关键词（可选，默认使用当前活跃 JD）"},
                    "push_card": {"type": "boolean", "description": "是否同时向当前会话推送 Card JSON 2.0 审批卡片，默认 true"},
                },
                "required": ["resume_text"],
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
            "description": "执行飞书多维表格全量原地校准同步：补齐 19 列 ATS 字段、清理默认空白行和重复行、并同步所有候选人最新状态。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "生成真实飞书云文档报告（自动开放组织内可编辑权限并返回直链）。支持三种报告：interview_guide(候选人面试官题本)、decision_packet(候选人综合录用评审单)、recruiting_summary(岗位/全局招聘进展汇总报告)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "report_type": {
                        "type": "string",
                        "enum": ["interview_guide", "decision_packet", "recruiting_summary"],
                        "description": "报告类型",
                    },
                    "name": {"type": "string", "description": "候选人姓名（当 report_type 为 interview_guide 或 decision_packet 时使用）"},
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
            "description": "向当前飞书私聊或招聘群推送候选人的交互式审批卡片（Card JSON 2.0，可直接点击推进/淘汰/生成题本）。",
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
            "name": "schedule_interview",
            "description": "在真实飞书日历为候选人预约正式面试日程（自带飞书视频会议 VC 链接 + 自动附带面试题本云文档 + 邀请当前 HR 为参会人直达其飞书日历 + 自动推进多维表格状态）。",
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
) -> dict[str, Any]:
    bucket = _get_memory_bucket(chat_key)
    fallback_cid = str(bucket.get("last_candidate_id") or "")

    if tool_name == "get_recruiting_overview":
        cands = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
        jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
        sessions = db.query(InterviewSession).all()
        active_jd = resolve_feishu_active_jd(db)
        dist = {
            PIPELINE_STATUS_LABELS[k]: sum(1 for c in cands if c.pipeline_status == k)
            for k in ("screened", "advance_interview", "interviewing", "offer", "talent_pool", "rejected")
            if any(c.pipeline_status == k for c in cands)
        }
        bt_url = (
            f"https://feishu.cn/base/{settings.feishu_bitable_app_token.strip()}?table={settings.feishu_bitable_table_id.strip()}"
            if settings.is_feishu_bitable_configured
            else ""
        )
        return {
            "ok": True,
            "total_jobs": len(jds),
            "total_candidates": len(cands),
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
                }
                for c in cands[:5]
            ],
            "bitable_url": bt_url,
        }

    if tool_name == "list_jobs":
        jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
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
                    "candidate_count": sum(1 for c in cands if c.jd_id == j.id),
                    "is_active": bool(active_jd and active_jd.id == j.id),
                }
                for j in jds
            ],
        }

    if tool_name == "switch_active_job":
        jd = _resolve_jd_by_keyword(db, str(args.get("jd_keyword") or ""), str(args.get("jd_id") or ""))
        if not jd:
            return {"ok": False, "error": "未找到匹配的岗位 JD，请先查看在招岗位列表。"}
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
        limit = max(1, min(30, int(args.get("limit") or 10)))

        jds_map = {j.id: j.title for j in db.query(JobDescription).all()}
        if query_str and not name_kw and not status_filter and min_score is None and max_score is None:
            res = talent_index.search_candidates(db, query=query_str, top_k=limit)
            hits = res.get("results") or []
            if jd_kw:
                hits = [h for h in hits if jd_kw in str(h.get("jd_title") or "").lower()]
            if len(hits) == 1:
                remember_chat_context(chat_key, candidate_id=hits[0]["candidate_id"], candidate_name=hits[0]["name"])
            return {
                "ok": True,
                "total": len(hits),
                "parsed_filters": [f.get("label") for f in (res.get("parsed_filters") or [])],
                "candidates": [
                    {
                        "candidate_id": h["candidate_id"],
                        "name": h["name"],
                        "jd_title": h.get("jd_title", ""),
                        "overall_score": round(float(h.get("overall_score", 0.0)), 1),
                        "recommendation": h.get("recommendation", ""),
                        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(h.get("pipeline_status", ""), h.get("pipeline_status", "")),
                    }
                    for h in hits[:limit]
                ],
            }

        rows = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
        matched: list[Candidate] = []
        for c in rows:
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
        raw_text = str(args.get("resume_text") or "").strip()
        if len(raw_text) < 20:
            return {"ok": False, "error": "简历正文过短（少于 20 字），请提供更完整的简历文本或直接上传 PDF/DOCX 文件。"}
        jd = _resolve_jd_by_keyword(db, str(args.get("jd_keyword") or ""))
        if not jd:
            return {"ok": False, "error": "当前系统暂无岗位 JD，请先创建岗位后再分析简历。"}

        cid = f"cand_{uuid.uuid4().hex[:10]}"
        parsed_jd = json.loads(jd.parsed_json or "{}")
        cal_mem, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)
        result = run_screening_pipeline(
            candidate_id=cid,
            jd_id=jd.id,
            filename="飞书私聊粘贴简历.txt",
            raw_jd_text=jd.raw_text,
            parsed_jd=parsed_jd,
            raw_resume_text=raw_text,
            calibration_memory=cal_mem,
            custom_weights=custom_weights,
            flywheel_meta=flywheel_meta,
            generate_questions_mode="all",
        )
        parsed_res = result["parsed_resume"]
        evaluation = result["evaluation"]
        questions = result["questions"]
        cand = Candidate(
            id=cid,
            jd_id=jd.id,
            name=parsed_res.get("name") or "飞书粘贴候选人",
            email=parsed_res.get("email", ""),
            phone=parsed_res.get("phone", ""),
            location=parsed_res.get("location", ""),
            years_experience=float(parsed_res.get("years_experience", 0.0)),
            education_level=parsed_res.get("education_level", ""),
            source_filename="飞书私聊粘贴简历.txt",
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
        )
        db.add(cand)
        db.commit()
        db.refresh(cand)
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=jd.id)

        bt_synced = False
        if settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            bt_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书Agent简历分析入库")
            bt_synced = bt_log.status == "success"

        card_pushed = False
        if args.get("push_card", True):
            card = build_screening_card(cand, jd, evaluation, len(questions))
            push_interactive_card(
                db,
                event_type="screening_card",
                title=f"飞书 Agent 初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）",
                candidate_id=cand.id,
                payload=card,
                chat_id=chat_id,
            )
            card_pushed = True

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
            "bitable_synced": bt_synced,
            "card_pushed": card_pushed,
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

        db.commit()
        db.refresh(cand)
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=cand.jd_id)

        bitable_synced = False
        bitable_record_id = cand.feishu_record_id or ""
        if jd and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            bt_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书Agent自然语言修改")
            bitable_synced = bt_log.status == "success"
            bitable_record_id = cand.feishu_record_id or ""

        return {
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

        for c in targets:
            c.pipeline_status = new_status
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
        remember_chat_context(chat_key, candidate_id=cand.id, candidate_name=cand.name, jd_id=jd.id)
        return {
            "ok": log.status == "success",
            "mode": log.mode,
            "candidate_name": cand.name,
            "message_id": log.external_id,
            "message": f"已将「{cand.name}」的交互式审批卡片推送至当前会话。",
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

        if not event_id:
            ev_list = list_feishu_calendar_events(db, days_ahead=14)
            if not ev_list.get("ok"):
                return ev_list
            events = ev_list.get("events") or []
            if cand_name:
                matched_ev = [e for e in events if cand_name.lower() in str(e.get("summary") or "").lower()]
                if not matched_ev:
                    return {"ok": False, "error": f"未来 14 天内未找到与「{cand_name}」相关的飞书面试日程。"}
                event_id = str(matched_ev[0].get("event_id") or "")
            elif bucket.get("last_event_id"):
                event_id = str(bucket["last_event_id"])
            else:
                return {"ok": False, "error": "请提供需要修改/取消的候选人姓名或日程 event_id。"}

        if action == "cancel":
            return delete_feishu_calendar_event(db, event_id=event_id, reason=str(args.get("reason") or ""))
        return update_feishu_calendar_event(
            db,
            event_id=event_id,
            start_str=str(args.get("new_start_time") or ""),
            end_str=str(args.get("new_end_time") or ""),
            duration_minutes=int(args.get("duration_minutes") or 60),
            summary=str(args.get("new_summary") or ""),
            description=str(args.get("reason") or ""),
        )

    return {"ok": False, "error": f"未知工具：{tool_name}"}


# ============================================================
# 5. Deterministic Natural-Language Fallback (Demo / No-Tools Mode)
# ============================================================

def _extract_chinese_datetime(text: str, now: datetime) -> str:
    """Extract common Chinese relative/absolute date-time expressions into `YYYY-MM-DD HH:MM`."""
    m_abs = re.search(r"(20\d{2}[-/]\d{1,2}[-/]\d{1,2})\s*(\d{1,2})[:点时](\d{2})?", text)
    if m_abs:
        d_part = m_abs.group(1).replace("/", "-")
        hh = int(m_abs.group(2))
        mm = int(m_abs.group(3) or 0)
        return f"{d_part} {hh:02d}:{mm:02d}"

    day_offset = 1
    if "今天" in text or "今日" in text:
        day_offset = 0
    elif "后天" in text:
        day_offset = 2
    elif "大后天" in text:
        day_offset = 3
    elif "明天" in text or "明日" in text:
        day_offset = 1
    else:
        return ""

    target_day = now + timedelta(days=day_offset)
    m_time = re.search(r"(上午|下午|晚上)?\s*(\d{1,2})\s*(?:点|:|时)\s*(半|\d{1,2})?", text)
    if m_time:
        period = m_time.group(1) or ""
        hh = int(m_time.group(2))
        mm_raw = m_time.group(3) or "0"
        mm = 30 if mm_raw == "半" else int(mm_raw)
        if period in ("下午", "晚上") and hh < 12:
            hh += 12
        return f"{target_day.strftime('%Y-%m-%d')} {hh:02d}:{mm:02d}"
    if "下午" in text:
        return f"{target_day.strftime('%Y-%m-%d')} 15:00"
    if "上午" in text:
        return f"{target_day.strftime('%Y-%m-%d')} 10:00"
    return f"{target_day.strftime('%Y-%m-%d')} 14:30"


def _find_mentioned_candidate_name(db: Session, text: str) -> str:
    for c in db.query(Candidate).order_by(Candidate.overall_score.desc()).all():
        if c.name and c.name in text:
            return c.name
    return ""


def _find_mentioned_jd_keyword(db: Session, text: str) -> str:
    low = text.lower()
    for j in db.query(JobDescription).order_by(JobDescription.created_at.desc()).all():
        for token in (j.title, j.department):
            clean = (token or "").strip()
            if clean and clean.lower() in low:
                return clean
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

    # 1. Pasted resume analysis
    if len(text) >= 60 and any(k in text for k in ("工作经历", "教育背景", "项目经历", "本科", "硕士", "博士")) and any(
        k in text for k in ("分析", "评估", "简历", "打分", "筛")
    ):
        res = _call("analyze_resume_text", {"resume_text": text, "push_card": True})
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
    if any(k in text for k in ("预约", "约面", "约一", "约个", "安排面试", "订个面试")):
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
            {"name": mentioned_name, "jd_keyword": mentioned_jd_kw, "start_time": start_dt, "duration_minutes": 60},
        )
        if res.get("ok"):
            extra = f"\n• 飞书视频会议：{res['vc_url']}" if res.get("vc_url") else ""
            doc_line = f"\n• 面试题本云文档：{res['doc_url']}" if res.get("doc_url") else ""
            return f"📅 {res['message']}{extra}{doc_line}", tools_used
        return f"⚠️ {res.get('message') or res.get('error')}", tools_used

    # 4. Check free/busy or list calendar events
    if any(k in text for k in ("空档", "有空", "什么时候空", "忙闲", "空闲")):
        fb = _call("check_calendar_freebusy", {"days_ahead": 3, "slot_minutes": 60})
        if not fb.get("ok"):
            return f"⚠️ {fb.get('message')}", tools_used
        slots = fb.get("recommended_slots") or []
        lines = [f"• {s['label']}" for s in slots[:5]] or ["• 近期暂无符合 60 分钟缓冲条件的空闲时段"]
        return f"📅 {fb['message']}\n" + "\n".join(lines), tools_used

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
            replies.append(f"✅ 已更新 **{res['name']}**：{'；'.join(res['changes'])}{bt_str}")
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

def _build_agent_system_prompt(db: Session, chat_key: str, operator_open_id: str) -> str:
    now = datetime.now(CN_TZ)
    weekday_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][now.weekday()]
    active_jd = resolve_feishu_active_jd(db)
    bucket = _get_memory_bucket(chat_key)
    ctx_lines = [
        f"- 当前北京时间：{now.strftime('%Y-%m-%d %H:%M')}（{weekday_cn}，Asia/Shanghai）",
        f"- 当前默认筛岗 JD：{active_jd.title if active_jd else '未设置'}（ID: {active_jd.id if active_jd else ''}）",
        f"- 飞书实时多维表格：{'已绑定开启自动原地维护' if settings.is_feishu_bitable_configured else '未绑定'}",
        f"- 飞书企业应用状态：{'Live 在线' if settings.is_feishu_app_configured else '演示沙盒模式'}",
        f"- 当前对话用户 open_id：{operator_open_id or '未知'}",
    ]
    if bucket.get("last_candidate_id"):
        ctx_lines.append(
            f"- 上文最近提及/刚上传的候选人：{bucket.get('last_candidate_name', '')}（ID: {bucket['last_candidate_id']}）"
        )
    if bucket.get("last_event_id"):
        ctx_lines.append(f"- 上文最近提及的日程 event_id：{bucket['last_event_id']}")

    return (
        "你是 **HirePilot AI 飞书智能招聘助手 Agent**，正在飞书私聊/群聊中直接为 HR 与面试官服务。\n"
        "你可以调用提供的工具完成：简历分析、生成飞书云文档报告（题本/综合录用评审单/招聘汇总报告）、"
        "查询/修改/批量更新/删除候选人并原地同步飞书多维表格、推送交互审批卡片、以及飞书日历忙闲查询/约面/改期/取消日程。\n\n"
        "【当前实时上下文】\n"
        + "\n".join(ctx_lines)
        + "\n\n【严格工作原则】\n"
        "1. **绝不编造数据**：任何候选人分数、状态、云文档链接、视频会议链接、空闲时段都必须通过调用工具获取真实结果。\n"
        "2. **多步自主编排**：如果用户一句话包含多个动作（例如「把赵博推进正式面试，打9.2分，再出个评审报告，顺便看我明天什么时候空」），请依次调用所有对应工具把事情一步办妥。\n"
        "3. **时间精确换算**：预约/改期日程时，务必依据上面的「当前北京时间」把“明天下午3点”“后天上午10点”等相对时间准确换算成 `YYYY-MM-DD HH:MM` 格式再传入工具。\n"
        "4. **约面策略**：若用户明确说了具体时间，直接调用 `schedule_interview`；若用户没说具体时间（如“帮他约一场一面”或“找个明天最早的空档”），先调用 `check_calendar_freebusy` 查看真实无冲突空档——如果用户说了“直接约最早空档”则立即接着调用 `schedule_interview`，否则列出 3 个推荐空档请用户确认。\n"
        "5. **权限提示诚实透明**：如果日历工具返回 `permission_missing=true`，如实告知用户需在飞书开放平台勾选 `calendar:calendar` 权限并发布版本，不要伪造日程成功。\n"
        "6. **回复风格**：简洁清晰、面向飞书聊天阅读，关键链接（飞书云文档/多维表格/视频会议）直接完整贴出方便点击，使用统一 0–10 分制。"
    )


def run_feishu_copilot_agent(
    db: Session,
    text: str,
    *,
    operator: str = "飞书用户",
    chat_id: str = "",
    mode: str = "simulated",
    event_id: str = "",
) -> dict[str, Any]:
    """Run the natural-language Feishu Hiring Copilot Agent with native LLM Tool Calling + fallback."""
    clean_text = re.sub(r"<at\b[^>]*>.*?</at>", " ", text or "", flags=re.IGNORECASE)
    clean_text = re.sub(r"@_user_\d+", " ", clean_text).replace("@HirePilot", " ").replace("@招聘助手", " ")
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        clean_text = "你好"

    chat_key = (chat_id or f"op:{operator}").strip()
    operator_open_id = operator.strip() if (operator or "").strip().startswith("ou_") else ""
    bucket = _get_memory_bucket(chat_key)

    tools_trace: list[dict[str, Any]] = []
    engine_used = "deterministic_fallback"
    reply_text = ""

    if settings.is_llm_configured:
        try:
            client = llm_gateway._build_client()
            sys_prompt = _build_agent_system_prompt(db, chat_key, operator_open_id)
            with _MEMORY_LOCK:
                history_msgs = list(bucket.get("messages") or [])[-8:]
            messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
            messages.extend(history_msgs)
            messages.append({"role": "user", "content": clean_text})

            for _step in range(6):
                resp = client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,  # type: ignore[arg-type]
                    tools=AGENT_TOOL_SPECS,  # type: ignore[arg-type]
                    tool_choice="auto",
                    temperature=0.1,
                )
                msg = resp.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None) or []

                if not tool_calls:
                    raw_reply = (msg.content or "").strip()
                    # Strip any reasoning model <think> blocks before showing to HR
                    raw_reply = re.sub(r"<think>[\s\S]*?</think>", "", raw_reply, flags=re.IGNORECASE).strip()
                    if raw_reply:
                        reply_text = raw_reply
                        engine_used = f"llm_react:{settings.llm_model}"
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

    if not reply_text:
        reply_text, fb_tools = _run_deterministic_agent_fallback(
            db,
            clean_text,
            chat_key=chat_key,
            chat_id=chat_id,
            operator_open_id=operator_open_id,
            mode=mode,
        )
        tools_trace.extend(fb_tools)

    # Save rolling multi-turn memory for follow-up questions
    with _MEMORY_LOCK:
        b = _CHAT_MEMORY.get(chat_key)
        if b is not None:
            b["messages"].append({"role": "user", "content": clean_text[:800]})
            b["messages"].append({"role": "assistant", "content": reply_text[:1200]})
            b["messages"] = b["messages"][-_MAX_HISTORY_MESSAGES:]
            b["updated_at"] = time.time()

    clean_event_id = (event_id or "").strip()
    tool_names = [t["tool"] for t in tools_trace]
    log = FeishuEventLog(
        event_type="feishu_agent",
        direction="inbound",
        mode=mode,
        idempotency_key=f"evt:{clean_event_id}" if clean_event_id else "",
        external_id=chat_id,
        title=f"飞书自然语言 Agent · {clean_text[:32]}" + (f" [{len(tool_names)}工具]" if tool_names else ""),
        status="success",
        payload_json=json.dumps(
            {"operator": operator, "text": clean_text, "chat_id": chat_id, "engine": engine_used},
            ensure_ascii=False,
        ),
        response_json=json.dumps(
            {"reply": reply_text, "tools_used": tools_trace},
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
