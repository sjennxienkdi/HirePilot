"""Feishu (Lark) Deep Enterprise Integration Service — Mainline Edition.

Implements the complete real-world Feishu Enterprise App + Open API v3 recruiting workflow:
1. Authentic Feishu Card JSON 2.0 (`schema: "2.0"`) Interactive Approval Cards:
   - Sent via Enterprise Custom App Bot (`POST /open-apis/im/v1/messages`) so buttons trigger REAL
     interactive callbacks (`card.action.trigger`) over WebSocket Long Connection or Webhook.
   - Falls back gracefully to Custom Bot Webhook (`FEISHU_WEBHOOK_URL`) or Interactive Sandbox.
   - Returns instant inline Card 2.0 updates (`card.type = "raw"`) + `toast` on button clicks so
     all group members immediately see approval status, operator stamp, and Cloud Doc links.
2. Direct IM Bot Operations:
   - List joined Feishu group chats (`GET /open-apis/im/v1/chats`) for one-click group selection.
   - Real message reply (`POST /open-apis/im/v1/messages/{message_id}/reply`), card patch, and
     chat file download (`GET /open-apis/im/v1/messages/{message_id}/resources/{file_key}`).
3. Feishu Cloud Doc (Docx v1) Open API Workbook Creation:
   - Creates formatted interview workbooks directly via `docx/v1/documents` + Markdown block
     conversion (`blocks/convert` + `descendant` / plain-block fallback), sets org-wide sharing
     (`drive/v1/permissions/{token}/public`), and persists `feishu_doc_url` on `Candidate`.
4. Feishu Bitable (多维表格) Auto-Bootstrap & Live Sync:
   - One-click schema verification / auto-creation of a brand-new Bitable app with all 14 standard
     recruiting columns (zero `FieldNameNotFound` errors), plus real-time upsert on approvals.
5. ChatOps Bot Engine (`@HirePilot`):
   - Supports `/统计`, `/高分候选人`, `/岗位列表`, `/切换岗位`, `/搜人 <NL2Filter>`, `/题本`, `/推进`, `/淘汰`,
     with multi-JD disambiguation, `<at>` tag sanitization, and `event_id` deduplication.
"""

from __future__ import annotations

import atexit
import base64
from copy import deepcopy
import hashlib
import hmac
import json
import logging
import mimetypes
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import httpx
from sqlalchemy.orm import Session

from backend.core.config import persist_env_values, settings
from backend.models.orm import Candidate, FeishuEventLog, InterviewSession, JobDescription, PendingResumeUpload


CN_TZ = timezone(timedelta(hours=8))

PIPELINE_STATUS_LABELS = {
    "screened": "待评审",
    "advance_interview": "已推进正式面试",
    "interviewing": "AI/人工面试中",
    "talent_pool": "已放入人才库",
    "expired": "超时失效归档",
    "rejected": "已淘汰归档",
    "offer": "建议录用 / 终面通过",
}

# Standard 21-column live-maintained ATS schema for Feishu Bitable auto-bootstrap & field verification
# Feishu field types: 1 = Text, 2 = Number, 17 = Attachment
STANDARD_BITABLE_FIELDS: list[tuple[str, int]] = [
    ("候选人姓名", 1),
    ("应聘岗位", 1),
    ("当前流程状态", 1),
    ("工作年限", 2),
    ("最高学历", 1),
    ("简历匹配分(0-10)", 2),
    ("简历匹配分展示", 1),
    ("证据核验率", 1),
    ("AI初筛建议", 1),
    ("活跃状态", 1),
    ("核心命中技能", 1),
    ("核心风险提示", 1),
    ("AI模拟面试分(0-10)", 1),
    ("面试题本云文档", 1),
    ("面试文字稿云文档", 1),
    ("联系方式", 1),
    ("候选人ID", 1),
    ("HR校准分(0-10)", 1),
    ("HR复核结论", 1),
    ("HR备注", 1),
    ("最近更新时间", 1),
    ("简历附件", 17),
]

_DEFAULT_FEISHU_PLACEHOLDER_FIELDS = {"单选", "日期", "附件", "多行文本"}

_TOKEN_LOCK = threading.Lock()
_TOKEN_CACHE: dict[str, Any] = {"cache_key": "", "token": "", "expires_at": 0.0}
_VERIFIED_BITABLES: set[tuple[str, str, int]] = set()
_BITABLE_SYNC_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="feishu-bitable-sync")
_CALENDAR_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="feishu-calendar")
_BOOKING_DOC_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="feishu-booking-doc")
_FREEBUSY_CACHE_LOCK = threading.Lock()
_FREEBUSY_CACHE: dict[tuple[str, int, int, int, str], tuple[float, dict[str, Any]]] = {}
_FREEBUSY_CACHE_TTL_SECONDS = 30.0
_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[tuple[type, float], httpx.Client] = {}
_CLIENT_STACK = ExitStack()
atexit.register(_CLIENT_STACK.close)
_AT_TAG_RE = re.compile(r"<at\b[^>]*>.*?</at>", re.IGNORECASE)
_PLACEHOLDER_AT_RE = re.compile(r"@_user_\d+")


def _now_cn_str() -> str:
    return datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M")


def _sign_webhook(timestamp: str, secret: str) -> str:
    """Official Feishu Custom Bot Webhook HMAC-SHA256 signature."""
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _header_template_for_score(score: float) -> str:
    if score >= 8.2:
        return "green"
    if score >= 6.8:
        return "blue"
    if score >= 5.5:
        return "orange"
    return "red"


@contextmanager
def _feishu_client(timeout: float) -> Iterator[httpx.Client]:
    """Share thread-safe connection pools across Feishu requests. Auth stays per request."""
    key = (httpx.Client, timeout)
    with _CLIENT_LOCK:
        if key not in _CLIENTS:
            client = httpx.Client(timeout=timeout, trust_env=False, limits=httpx.Limits(keepalive_expiry=30))
            _CLIENTS[key] = _CLIENT_STACK.enter_context(client)
        client = _CLIENTS[key]
    yield client


def _invalidate_freebusy_cache() -> None:
    with _FREEBUSY_CACHE_LOCK:
        _FREEBUSY_CACHE.clear()


def _get_tenant_access_token(force_refresh: bool = False) -> str:
    """Fetch & cache Feishu Open API `tenant_access_token`."""
    app_id = settings.feishu_app_id.strip()
    app_secret = settings.feishu_app_secret.strip()
    if not app_id or not app_secret:
        raise RuntimeError("未配置 FEISHU_APP_ID 或 FEISHU_APP_SECRET")

    cache_key = f"{app_id}:{hashlib.sha256(app_secret.encode('utf-8')).hexdigest()[:12]}"
    now = time.time()
    with _TOKEN_LOCK:
        if (
            not force_refresh
            and _TOKEN_CACHE["cache_key"] == cache_key
            and _TOKEN_CACHE["token"]
            and now < float(_TOKEN_CACHE["expires_at"])
        ):
            return str(_TOKEN_CACHE["token"])

    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    with _feishu_client(timeout=10.0) as client:
        r = client.post(url, json={"app_id": app_id, "app_secret": app_secret})
        data = r.json()
        if data.get("code") == 0 and data.get("tenant_access_token"):
            token = str(data["tenant_access_token"])
            expire = int(data.get("expire", 7200))
            with _TOKEN_LOCK:
                _TOKEN_CACHE["cache_key"] = cache_key
                _TOKEN_CACHE["token"] = token
                _TOKEN_CACHE["expires_at"] = now + max(60, expire - 180)
            return token
        raise RuntimeError(f"获取飞书 tenant_access_token 失败: {data}")


def _feishu_headers() -> dict[str, str]:
    token = _get_tenant_access_token()
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }


def _strip_mentions(text: str) -> str:
    """Clean Feishu XML `<at>` mentions, `@_user_1` placeholders, and bot aliases."""
    cleaned = _AT_TAG_RE.sub(" ", text or "")
    cleaned = _PLACEHOLDER_AT_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("@HirePilot", " ").replace("@招聘助手", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


# ============================================================
# 1. Markdown Interview Workbook Compiler (Shared by Open API & CLI)
# ============================================================

def _clip_card_text(text: str, max_len: int = 105) -> str:
    """Keep card bullets scannable on both Feishu Desktop & Mobile without turning into walls of text."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip("，、；：,. ") + "…"


def _format_operator_display(operator: str) -> str:
    """Avoid displaying raw Feishu open_id strings like `ou_f76f...` in user-facing approval notes."""
    clean = (operator or "").strip()
    if not clean or re.match(r"^(ou|on|oc|cli)_[a-zA-Z0-9_-]{8,}$", clean):
        return "HR 招聘负责人"
    return clean


def _extract_candidate_profile_lines(candidate: Candidate) -> list[str]:
    """Build crisp, scannable candidate basic-info summary lines from parsed resume JSON."""
    try:
        parsed = json.loads(candidate.parsed_json or "{}")
    except Exception:
        parsed = {}

    edu_items = parsed.get("education") or []
    top_edu = edu_items[0] if isinstance(edu_items, list) and edu_items else {}
    school = str(top_edu.get("school") or "").strip()
    major = str(top_edu.get("major") or "").strip()
    degree = str(top_edu.get("degree") or candidate.education_level or "").strip()
    edu_label = degree or "学历未注明"
    if school:
        edu_label += f"（{school}" + (f" · {major}" if major else "") + "）"

    years_str = f"{candidate.years_experience:g} 年经验" if candidate.years_experience else "年限未注明"
    loc_str = (candidate.location or "").strip() or "城市未注明"

    lines = [f"**基础概况**：{years_str} ｜ {edu_label} ｜ {loc_str}"]

    work_items = parsed.get("work_experience") or []
    if isinstance(work_items, list) and work_items:
        latest_w = work_items[0]
        comp = str(latest_w.get("company") or "").strip()
        role = str(latest_w.get("role") or "").strip()
        dur = str(latest_w.get("duration") or "").strip()
        if comp or role:
            work_parts = [p for p in (comp, role) if p]
            work_str = " · ".join(work_parts) + (f"（{dur}）" if dur else "")
            lines.append(f"**最近履历**：{work_str}")

    proj_items = parsed.get("projects") or []
    if isinstance(proj_items, list) and proj_items:
        proj_names = [str(p.get("name") or "").strip() for p in proj_items[:2] if isinstance(p, dict) and p.get("name")]
        if proj_names:
            lines.append(f"**代表项目**：{'、'.join(proj_names)}")

    contact_parts = []
    if (candidate.phone or "").strip():
        contact_parts.append(f"📞 {candidate.phone.strip()}")
    if (candidate.email or "").strip():
        contact_parts.append(f"✉️ {candidate.email.strip()}")
    if contact_parts:
        lines.append(f"**联系方式**：{' ｜ '.join(contact_parts)}")

    bio = str(parsed.get("summary") or "").strip()
    if bio:
        lines.append(f"**一句话画像**：{_clip_card_text(bio, 86)}")

    return lines


def _question_stage_bucket(q: dict[str, Any], idx: int, total: int) -> tuple[str, str]:
    """Map each question in the tailored set cleanly into our 5-stage first-round interview guide."""
    from backend.services.workbook import WORKBOOK_STAGE_SECTION_TITLES, classify_workbook_question_stage

    stage_key = classify_workbook_question_stage(q, idx, total)
    stage_map = {
        "intro": ("stage1", WORKBOOK_STAGE_SECTION_TITLES["intro"]),
        "project_intro": ("stage2", WORKBOOK_STAGE_SECTION_TITLES["project_intro"]),
        "project_probe": ("stage3", WORKBOOK_STAGE_SECTION_TITLES["project_probe"]),
        "jd_skill": ("stage4", WORKBOOK_STAGE_SECTION_TITLES["jd_skill"]),
        "closing_fit": ("stage5", WORKBOOK_STAGE_SECTION_TITLES["closing_fit"]),
    }
    return stage_map.get(stage_key, ("stage4", WORKBOOK_STAGE_SECTION_TITLES["jd_skill"]))


def _md_table_cell(text: str, max_len: int = 68) -> str:
    """Sanitize and clip text for crisp, single-screen Feishu Markdown tables."""
    clean = _clip_card_text(text, max_len).replace("|", "／").replace("\n", " ")
    return clean or "-"


def _extract_concise_interview_focus(rationale: str) -> str:
    """Extract a crisp 1-sentence positioning/interview-focus takeaway without dumping a 600-char wall of text."""
    text = re.sub(r"^【Harness 确定性校准】[^。]*。", "", (rationale or "").strip()).strip()
    if not text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])", text) if s.strip()]
    if not sentences:
        return _clip_card_text(text, 110)
    # Prefer a positioning sentence + a suggestion sentence if available
    pos_s = sentences[0]
    adv_s = next((s for s in sentences[1:] if any(k in s for k in ("建议面试", "重点考察", "重点核验", "面试需", "复试"))), "")
    if adv_s:
        return _clip_card_text(f"{pos_s} {adv_s}", 135)
    return _clip_card_text(pos_s, 110)


def build_interview_guide_markdown(candidate: Candidate, jd: JobDescription) -> str:
    """Compile a scannable 5-stage first-round screening interview workbook on unified 0–10 scale for Feishu Cloud Docs."""
    eval_data = json.loads(candidate.evaluation_json or "{}")
    questions = json.loads(candidate.questions_json or "[]")
    grounding_pct = int(round(candidate.grounding_rate * 100))
    profile_lines = _extract_candidate_profile_lines(candidate)
    resume_url = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    resume_fname = (candidate.source_filename or f"{candidate.name}_简历原件").strip()

    matched_skills = " / ".join((eval_data.get("matched_skills") or [])[:8]) or "暂无"
    missing_skills = " / ".join((eval_data.get("missing_skills") or [])[:5]) or "无明显核心缺口"
    strengths = eval_data.get("strengths") or []
    red_flags = eval_data.get("red_flags") or []
    concise_takeaway = _extract_concise_interview_focus(str(eval_data.get("detailed_rationale") or ""))
    sem_sim = int(round(float(eval_data.get("semantic_similarity", candidate.semantic_similarity or 0))))

    lines = [
        f"# 五段式初面面试官题本 · {candidate.name}",
        "",
        f"> **应聘岗位**：{jd.title}（{jd.department}）",
        f"> **AI 初筛结论**：**{candidate.overall_score:.1f} / 10（{candidate.recommendation}）** ｜ 结构化契合 {sem_sim}% ｜ 原文核验率 {grounding_pct}%",
        *[f"> {pl}" for pl in profile_lines],
    ]
    if resume_url:
        lines.append(f"> **📎 简历原件**：[{resume_fname}（点击直接在飞书预览）]({resume_url})")

    lines.extend(["", "## 一、AI 初筛核心速览（30 秒掌握候选人）", ""])
    if concise_takeaway:
        lines.append(f"> **🎯 一句话定位**：{concise_takeaway}")
        lines.append("")

    lines.append(f"- **✅ 命中核心技能**：{matched_skills}")
    lines.append(f"- **🔎 建议初面核验**：{missing_skills}")

    if strengths:
        lines.extend(["", "### ✨ 核心亮点"])
        for st in strengths[:3]:
            lines.append(f"- {_clip_card_text(str(st), 88)}")

    if red_flags:
        lines.extend(["", "### ⚠️ 重点关注与初面核验清单"])
        for rf in red_flags[:3]:
            lines.append(
                f"- **[{str(rf.get('severity', 'medium')).upper()}] {rf.get('category', '')}**："
                f"{_clip_card_text(str(rf.get('description', '')), 96)}"
            )

    dims = eval_data.get("dimensions") or []
    if dims:
        lines.extend(
            [
                "",
                "### 📊 简历五维匹配表（0–10 分制 · 原文溯源）",
                "",
                "| 评估维度 | 得分（权重） | 核验 | 核心依据简评 | 简历原文摘录 |",
                "| :--- | :---: | :---: | :--- | :--- |",
            ]
        )
        for dim in dims:
            badge = "✓已核验" if dim.get("verification_status") == "verified" else "≈部分"
            weight_pct = int(round(float(dim.get("weight", 0)) * 100))
            quote_raw = str(dim.get("evidence_quote") or "").strip()
            quote_cell = f"「{_md_table_cell(quote_raw, 42)}」" if quote_raw else "-"
            lines.append(
                f"| **{dim.get('dimension', '')}** | **{float(dim.get('score', 0)):.1f}** ({weight_pct}%) | {badge} "
                f"| {_md_table_cell(str(dim.get('reasoning') or ''), 64)} | {quote_cell} |"
            )

    lines.extend(
        [
            "",
            f"## 二、五段式初面实施指南与定制题库（共 {len(questions)} 题）",
            "",
            "> **初面定位提醒**：本轮核心任务是**友好初筛摸底（绝不做压力测试）**。请按「问题回应质量、个人沟通表达、项目经历真实性、JD 核心技术了解度、协作与初面契合度」客观判断，不死抠 STAR 模板或偏难源码题；遇到候选人不熟悉的技能点礼貌接住即可。",
            "",
            "| 阶段 | 建议题量 | 考察重点 |",
            "| :--- | :---: | :--- |",
            "| 阶段一 · 破冰开场 | 1 题 | 自我介绍、整体背景与沟通流畅度 |",
            "| 阶段二 · 最近项目概述 | 1 题 | 最近核心项目背景、目标与个人角色 |",
            "| 阶段三 · 项目递进追问 | 4 题 | 业务细节 → 技术方案 → 核心实现 → 难点优化复盘 |",
            "| 阶段四 · JD 必备技能问答 | 4–5 题 | 按技能大类去重温和试探是否了解原理与常见用途 |",
            "| 阶段五 · 协作与求职意向 | 1 题 | 团队沟通协作风格、求职动机与岗位期待 |",
            "",
        ]
    )

    stage_order = ["stage1", "stage2", "stage3", "stage4", "stage5"]
    stage_titles: dict[str, str] = {}
    grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in stage_order}
    total_q = len(questions)
    for idx, q in enumerate(questions, start=1):
        key, title = _question_stage_bucket(q, idx, total_q)
        stage_titles[key] = title
        grouped[key].append(q)

    custom_qs = [q for q in questions if isinstance(q, dict) and q.get("source") == "custom"]
    if custom_qs:
        lines.extend(
            [
                f"> **★ HR / 技术面试官特别补充必问题（共 {len(custom_qs)} 题，AI 初面时将 100% 优先必问）**：",
                *[
                    f"> - **Q{cq.get('id')} [{cq.get('added_by') or '技术面试官'}必问]**：{cq.get('question')}"
                    for cq in custom_qs
                ],
                "",
            ]
        )

    for skey in stage_order:
        bucket = grouped.get(skey) or []
        if not bucket:
            continue
        lines.extend([f"### {stage_titles[skey]}", ""])
        for q in bucket:
            is_custom = bool(q.get("source") == "custom")
            custom_badge = f"★ {q.get('added_by') or '技术面试官'}必问 · " if is_custom else ""
            lines.extend(
                [
                    f"#### Q{q.get('id')}. [{custom_badge}{q.get('category')} · {q.get('difficulty')}] {q.get('question')}",
                    f"- **核心考察点**：{q.get('competency_focus')}",
                    f"- **简历/JD 锚点**：{q.get('resume_anchor', '')}",
                    f"- **理想回应要点**：{q.get('expected_good_answer')}",
                    f"- **初面评分参考**：{q.get('scoring_rubric')}",
                    f"- **顺势追问方向**：{q.get('follow_up_hint', '')}",
                    "- **面试官现场记录**：_（记录候选人回应要点与初步印象）_",
                    "",
                ]
            )

    lines.extend(
        [
            "## 三、初面五维评分表（0–10 分制 · 推荐对齐 AI 初面维度）",
            "",
            "| 初面评估维度 | 评分（0–10） | 核心观察要点 |",
            "| :--- | :---: | :--- |",
            "| 1. 问题回应质量 | `___ / 10` | 是否正面、切题回应问题，逻辑是否自洽 |",
            "| 2. 个人沟通表达 | `___ / 10` | 表达清晰度、交流顺畅度与态度真诚度 |",
            "| 3. 项目经历真实性 | `___ / 10` | 业务分工、技术实现与踩坑复盘是否经得起核对 |",
            "| 4. JD核心技术了解度 | `___ / 10` | 对岗位核心必备技能的理解深度与可迁移潜力 |",
            "| 5. 协作与初面契合度 | `___ / 10` | 团队配合习惯、求职动机与岗位方向匹配度 |",
            "",
            "- **初面最终结论**：[ ] 推荐推进复试  [ ] 待讨论/加面  [ ] 暂不推进",
            "- **交接给二面/技术面试官的重点核验事项**：_（填写需深入考察的 1–2 个方向）_",
        ]
    )

    return "\n".join(lines)


def build_interview_transcript_markdown(
    session: InterviewSession,
    candidate: Candidate,
    jd: JobDescription | None,
) -> str:
    """Compile a complete verbatim AI Interview Transcript + 5-Dimension Evaluation Markdown document."""
    transcript: list[dict[str, Any]] = json.loads(session.transcript_json or "[]")
    state: dict[str, Any] = json.loads(session.state_json or "{}")
    report: dict[str, Any] = json.loads(session.report_json or "{}") if session.report_json else {}
    turn_analyses: list[dict[str, Any]] = state.get("turn_analyses") or []

    jd_title = jd.title if jd else session.jd_id
    jd_dept = f"（{jd.department}）" if (jd and (jd.department or "").strip()) else ""
    has_complete = report.get("coverage_status") == "complete"
    score_str = f"**{session.overall_score:.1f} / 10**" if (report and has_complete) else "证据不足 / 进行中"
    rec_str = report.get("hiring_recommendation") or session.recommendation or "待评定"
    resume_url = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    doc_url = (candidate.feishu_doc_url or "").strip()
    completed_str = (
        session.completed_at.astimezone(CN_TZ).strftime("%Y-%m-%d %H:%M")
        if session.completed_at
        else _now_cn_str()
    )

    lines = [
        f"# AI 初面完整面试文字稿与评估报告 · {candidate.name}",
        "",
        f"> **应聘岗位**：{jd_title}{jd_dept}",
        f"> **AI 面试官**：{session.persona_name} ｜ **完成轮次**：{session.current_turn} / {session.max_turns} 轮 ｜ **完成时间**：{completed_str}",
        f"> **AI 初面结论**：{score_str}（{rec_str}） ｜ **会话 ID**：`{session.id}`",
    ]
    if resume_url.startswith(("http://", "https://")):
        lines.append(f"> **📎 简历原件**：[{candidate.source_filename or '点击预览简历原件'}]({resume_url})")
    if doc_url.startswith(("http://", "https://")):
        lines.append(f"> **📄 五段式初面题本**：[点击打开定制面试题本]({doc_url})")

    # Section 1: 5-Dim Evaluation Summary
    if report:
        lines.extend(["", "## 一、AI 初面五维评估速览", ""])
        if report.get("executive_summary"):
            lines.append(f"> **🎯 核心总结**：{report['executive_summary']}")
            lines.append("")
        dims = report.get("dimensions") or []
        if dims:
            lines.extend(
                [
                    "| 初面评估维度 | 得分（0–10） | 对话证据轮次 | 评估评语 |",
                    "| :--- | :---: | :---: | :--- |",
                ]
            )
            for d in dims:
                sc_cell = f"**{float(d.get('score', 0)):.1f}**" if has_complete else "待补充"
                lines.append(
                    f"| **{d.get('dimension', '')}** | {sc_cell} | {_md_table_cell(str(d.get('turn_reference') or '-'), 24)} "
                    f"| {_md_table_cell(str(d.get('comment') or ''), 85)} |"
                )
            lines.append("")
        if report.get("highlights"):
            lines.append("### ✨ 对话亮点")
            for h in report["highlights"]:
                lines.append(f"- {h}")
            lines.append("")
        if report.get("potential_risks"):
            lines.append("### ⚠️ 潜在风险与待核实点")
            for r in report["potential_risks"]:
                lines.append(f"- {r}")
            lines.append("")
        if report.get("next_round_suggestions"):
            lines.append("### 🧭 下一轮复试定向考察建议")
            for idx, s in enumerate(report["next_round_suggestions"], start=1):
                lines.append(f"{idx}. {s}")

    # Build chronological Q&A turn pairs from transcript
    interviewer_by_turn: dict[int, dict[str, Any]] = {}
    candidate_by_turn: dict[int, dict[str, Any]] = {}
    for msg in transcript:
        t = int(msg.get("turn", 0))
        if msg.get("role") == "interviewer":
            interviewer_by_turn[t] = msg
        elif msg.get("role") == "candidate":
            candidate_by_turn[t] = msg

    max_candidate_turn = max(candidate_by_turn.keys(), default=0)

    # Section 2: Workbook Execution Coverage Audit
    wb_rows: list[str] = []
    for k in range(1, max_candidate_turn + 1):
        ask_msg = interviewer_by_turn.get(k - 1) or {}
        wb_id = ask_msg.get("workbook_question_id")
        if wb_id is not None:
            wb_src = str(ask_msg.get("workbook_question_source") or "ai")
            wb_author = str(ask_msg.get("workbook_question_added_by") or "")
            src_label = f"★ {wb_author or '技术面试官'}必问" if wb_src == "custom" else "AI 定制题本"
            stage_lbl = _md_table_cell(str(ask_msg.get("strategy_label") or f"第{k}轮"), 30)
            wb_txt = _md_table_cell(str(ask_msg.get("workbook_question_text") or ask_msg.get("content") or ""), 66)
            wb_rows.append(f"| 第 {k} 轮 | Q{wb_id} | {src_label} | {stage_lbl} | {wb_txt} |")

    if wb_rows:
        lines.extend(
            [
                "",
                "## 二、定制题本执行与必问题覆盖记录",
                "",
                "| 对话轮次 | 题本编号 | 题目来源 | 所属阶段 | 题本原题摘要 |",
                "| :---: | :---: | :---: | :--- | :--- |",
                *wb_rows,
            ]
        )

    # Section 3: Full Verbatim Transcript
    sec_num = "三" if wb_rows else "二"
    lines.extend(["", f"## {sec_num}、完整面试逐字文字稿（共 {max_candidate_turn} 轮问答）", ""])
    if max_candidate_turn == 0:
        opening = interviewer_by_turn.get(0)
        if opening:
            lines.append(f"**🎙️ 面试官（{session.persona_name}）**：{opening.get('content', '')}")
        lines.append("")
        lines.append("_（候选人尚未提交回答）_")
    else:
        for k in range(1, max_candidate_turn + 1):
            ask_msg = interviewer_by_turn.get(k - 1) or {}
            ans_msg = candidate_by_turn.get(k) or {}
            next_ai = interviewer_by_turn.get(k) or {}
            snap = next_ai.get("analysis_snapshot") or (turn_analyses[k - 1] if k - 1 < len(turn_analyses) else None)

            stage_lbl = str(ask_msg.get("strategy_label") or f"第 {k} 轮交流").strip()
            wb_id = ask_msg.get("workbook_question_id")
            wb_src = str(ask_msg.get("workbook_question_source") or "")
            wb_author = str(ask_msg.get("workbook_question_added_by") or "")
            wb_badge = ""
            if ask_msg.get("strategy_used") == "clarify_anomaly":
                atype_cn = {
                    "resume_conflict": "简历冲突核实",
                    "self_contradiction": "前后矛盾核实",
                    "factual_error": "明显事实错误核实",
                }.get(str(ask_msg.get("anomaly_type") or ""), "异常核实")
                wb_badge = f" ｜ 🔎 {atype_cn}"
            elif wb_id is not None:
                wb_badge = (
                    f" ｜ ★ {wb_author or '技术面试官'}必问 Q{wb_id}"
                    if wb_src == "custom"
                    else f" ｜ 依据题本 Q{wb_id}"
                )

            lines.append(f"### 第 {k} 轮 · {stage_lbl}{wb_badge}")
            lines.append("")
            if ask_msg.get("strategy_used") == "clarify_anomaly" and ask_msg.get("anomaly_evidence"):
                lines.append(f"> **🔎 触发核实依据**：{str(ask_msg['anomaly_evidence']).strip()}")
                lines.append("")
            if ask_msg.get("content"):
                lines.append(f"**🎙️ 面试官（{session.persona_name}）**：{str(ask_msg['content']).strip()}")
                lines.append("")
            if ans_msg.get("content"):
                lines.append(f"**💬 候选人（{candidate.name}）**：{str(ans_msg['content']).strip()}")
                lines.append("")
            if isinstance(snap, dict) and snap:
                rel = snap.get("relevance_score", snap.get("star_completeness", "-"))
                cla = snap.get("clarity_score", "-")
                dep = snap.get("depth_score", "-")
                takeaway = str(snap.get("key_takeaway") or "").strip()
                note_tail = f" · {takeaway}" if takeaway else ""
                lines.append(f"> **📊 AI 当轮记录**：回应质量 {rel}/10 ｜ 沟通表达 {cla}/10 ｜ 内容扎实 {dep}/10{note_tail}")
                lines.append("")

        closing_msg = interviewer_by_turn.get(max_candidate_turn)
        if closing_msg and closing_msg.get("strategy_used") == "wrap_up" and closing_msg.get("content"):
            lines.append("### 面试收尾致谢")
            lines.append("")
            lines.append(f"**🎙️ 面试官（{session.persona_name}）**：{str(closing_msg['content']).strip()}")
            lines.append("")

    # Section 4: AI-Generated 2nd-Round Human Interview Questions tailored to Round-1 AI Interview outcomes
    r2_questions: list[dict[str, Any]] = state.get("second_round_questions") or []
    if r2_questions:
        r2_sec_num = "四" if wb_rows else "三"
        lines.extend(
            [
                "",
                f"## {r2_sec_num}、基于本轮 AI 初面表现生成的《真人复试建议面试题（共 {len(r2_questions)} 题）》",
                "",
                "> 以下题目由 AI 结合候选人本轮 AI 初面的真实对话表现、暴露短板、异常核实点与企业真题库 RAG 定向生成，已避开一轮已问透的基础题，供下一轮真人技术/业务复试官直接使用。",
                "",
            ]
        )
        for q in r2_questions:
            lines.extend(
                [
                    f"### 复试 Q{q.get('id')}. [{q.get('category', '技术深挖')} · {q.get('difficulty', '进阶')}] {q.get('question', '')}",
                    f"- **一轮 AI 面依据**：{q.get('resume_anchor', '')}",
                    f"- **核心考察点**：{q.get('competency_focus', '')}",
                    f"- **高分回答要点**：{q.get('expected_good_answer', '')}",
                    f"- **复试评分标准**：{q.get('scoring_rubric', '')}",
                    f"- **顺势追问方向**：{q.get('follow_up_hint', '')}",
                    "",
                ]
            )

    return "\n".join(lines)


def build_decision_packet_markdown(
    db: Session,
    candidate: Candidate,
    jd: JobDescription | None,
) -> str:
    """Compile a one-page comprehensive Hiring Decision Packet combining screening, HR calibration & AI interview."""
    eval_data = json.loads(candidate.evaluation_json or "{}")
    parsed = json.loads(candidate.parsed_json or "{}")
    questions = json.loads(candidate.questions_json or "[]")
    latest_session = (
        db.query(InterviewSession)
        .filter(InterviewSession.candidate_id == candidate.id, InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .first()
    )

    lines = [
        f"# 候选人综合录用评审单 · {candidate.name}",
        "",
        f"> **应聘岗位**：{jd.title if jd else candidate.jd_id}（{jd.department if jd else ''}）",
        f"> **当前流程状态**：{PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)} | **来源文件**：{candidate.source_filename or '-'}",
        f"> **基础信息**：{candidate.education_level or '学历待核实'} · {candidate.years_experience:g} 年经验 · {candidate.location or '城市待核实'} · 邮箱：{candidate.email or '-'} · 电话：{candidate.phone or '-'}",
        *(
            [f"> **📎 简历原件**：[{candidate.source_filename or '点击预览简历原件'}]({getattr(candidate, 'feishu_resume_url', '')})"]
            if (getattr(candidate, "feishu_resume_url", "") or "").startswith(("http://", "https://"))
            else []
        ),
        "",
        "## 一、AI 简历初筛核心速览（0–10 分制）",
        f"- **综合匹配分**：**{candidate.overall_score:.1f} / 10**（推荐结论：{candidate.recommendation} · 原文引文核验率：{int(round(candidate.grounding_rate * 100))}%）",
        f"- **命中核心技能**：{' / '.join((eval_data.get('matched_skills') or [])[:8]) or '无'}",
        f"- **建议核验项**：{' / '.join((eval_data.get('missing_skills') or [])[:5]) or '无明显硬性缺口'}",
        f"- **一句话定位**：{_extract_concise_interview_focus(str(eval_data.get('detailed_rationale') or ''))}",
        "",
        "### 📊 简历五维匹配表",
        "",
        "| 评估维度 | 得分（权重） | 核验 | 核心依据简评 | 简历原文摘录 |",
        "| :--- | :---: | :---: | :--- | :--- |",
    ]
    for dim in eval_data.get("dimensions", []):
        v_map = {"verified": "✓已核验", "partial": "≈部分", "unverified": "待复核"}
        quote_raw = str(dim.get("evidence_quote") or "").strip()
        quote_cell = f"「{_md_table_cell(quote_raw, 42)}」" if quote_raw else "-"
        lines.append(
            f"| **{dim.get('dimension', '')}** | **{float(dim.get('score', 0)):.1f}** ({int(round(float(dim.get('weight', 0)) * 100))}%) "
            f"| {v_map.get(dim.get('verification_status', ''), '待核验')} "
            f"| {_md_table_cell(str(dim.get('reasoning') or ''), 64)} | {quote_cell} |"
        )

    red_flags = eval_data.get("red_flags", [])
    if red_flags:
        lines.extend(["", "### ⚠️ 重点关注与风险核验"])
        for rf in red_flags[:3]:
            lines.append(
                f"- **[{str(rf.get('severity', 'medium')).upper()}] {rf.get('category', '')}**："
                f"{_clip_card_text(str(rf.get('description', '')), 96)}"
            )

    if candidate.hr_calibrated_score is not None or candidate.hr_note or candidate.hr_decision:
        lines.extend(
            [
                "",
                "## 二、HR 人工校准与团队复核意见",
                f"- **HR 校准分**：{f'{candidate.hr_calibrated_score:.1f} / 10' if candidate.hr_calibrated_score is not None else '未单独打分'} | **复核结论**：{candidate.hr_decision or '-'}",
                f"- **偏好/复核说明**：{candidate.hr_note or '无'}",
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

    return "\n".join(lines)


def build_recruiting_summary_markdown(
    db: Session,
    *,
    jd: JobDescription | None = None,
) -> str:
    """Compile an executive Recruiting Pipeline & Talent Summary Report (for a JD or org-wide)."""
    q = db.query(Candidate)
    if jd is not None:
        q = q.filter(Candidate.jd_id == jd.id)
    candidates = q.order_by(Candidate.overall_score.desc()).all()
    jds_map = {j.id: j for j in db.query(JobDescription).all()}
    sessions = (
        db.query(InterviewSession)
        .filter(InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .all()
    )
    sess_by_cand: dict[str, InterviewSession] = {}
    for s in sessions:
        sess_by_cand.setdefault(s.candidate_id, s)

    scope_title = f"岗位「{jd.title}」" if jd else "全部在招岗位"
    total = len(candidates)
    avg_score = round(sum(c.overall_score for c in candidates) / max(1, total), 1)
    high_cnt = sum(1 for c in candidates if c.overall_score >= 8.0)
    adv_cnt = sum(1 for c in candidates if c.pipeline_status in ("advance_interview", "interviewing", "offer"))
    calibrated_cnt = sum(1 for c in candidates if c.hr_calibrated_score is not None)

    lines = [
        f"# HirePilot AI 招聘进展与人才盘点报告 · {scope_title}",
        "",
        f"> **生成时间**：{_now_cn_str()} (Asia/Shanghai) | **盘点范围**：{scope_title}",
        f"> **核心漏斗指标**：累计候选人 **{total}** 人 · 平均匹配分 **{avg_score:.1f} / 10** · 8分以上高潜 **{high_cnt}** 人 · 已推进/面试中/录用 **{adv_cnt}** 人 · HR已校准 **{calibrated_cnt}** 人",
        "",
        "## 一、当前流程状态分布",
    ]
    for status_key in ("screened", "advance_interview", "interviewing", "offer", "talent_pool", "rejected"):
        cnt = sum(1 for c in candidates if c.pipeline_status == status_key)
        if cnt:
            lines.append(f"- **{PIPELINE_STATUS_LABELS[status_key]}**：{cnt} 人")

    lines.extend(["", "## 二、重点候选人榜单（按 0–10 匹配分排序）"])
    if not candidates:
        lines.append("- 当前暂无候选人记录。")
    else:
        for idx, c in enumerate(candidates[:15], start=1):
            jd_name = jds_map[c.jd_id].title if c.jd_id in jds_map else ""
            status_lbl = PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status)
            hr_part = f" | HR校准：{c.hr_calibrated_score:.1f}/10（{c.hr_decision or '已复核'}）" if c.hr_calibrated_score is not None else ""
            sess = sess_by_cand.get(c.id)
            int_part = f" | 模拟面试：{sess.overall_score:.1f}/10" if sess else ""
            doc_part = f" | 题本：{c.feishu_doc_url}" if c.feishu_doc_url else ""
            lines.append(
                f"- **{idx}. {c.name}**（{jd_name}）— **{c.overall_score:.1f} / 10** · {c.recommendation} · 状态：{status_lbl}{hr_part}{int_part}{doc_part}"
            )
            if c.hr_note:
                lines.append(f"  - HR 备注：{c.hr_note}")

    lines.extend(["", "## 三、后续推进建议"])
    pending_top = [c for c in candidates if c.pipeline_status == "screened" and c.overall_score >= 7.5]
    if pending_top:
        names = "、".join(f"{c.name}（{c.overall_score:.1f}/10）" for c in pending_top[:5])
        lines.append(f"- **优先约面清单**：以下高匹配候选人仍处于「待评审」，建议优先推进正式面试：{names}")
    adv_no_doc = [c for c in candidates if c.pipeline_status in ("advance_interview", "interviewing") and not c.feishu_doc_url]
    if adv_no_doc:
        names = "、".join(c.name for c in adv_no_doc[:5])
        lines.append(f"- **待补齐面试题本**：已推进面试但尚未生成飞书云文档题本的候选人：{names}")
    if settings.is_feishu_bitable_configured:
        bt_url = f"https://feishu.cn/base/{settings.feishu_bitable_app_token.strip()}?table={settings.feishu_bitable_table_id.strip()}"
        lines.append(f"- **飞书多维表格实时看板**：{bt_url}")

    return "\n".join(lines)


# ============================================================
# 2. Feishu Card JSON 2.0 Builders (Real Callback + Inline Update)
# ============================================================

def build_jd_selection_card(
    pending: PendingResumeUpload,
    ranked_jds: list[dict[str, Any]],
    candidate_preview: dict[str, Any] | None = None,
    *,
    operator_note: str = "",
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 asking HR to choose the target JD with pre-computed match scores & %."""
    preview = candidate_preview or {}
    cand_name = pending.candidate_preview_name or str(preview.get("name") or "新简历候选人")
    exp_yr = preview.get("years_experience")
    edu = str(preview.get("education_level") or "")
    skills = list(preview.get("skills") or [])[:6]
    meta_parts = []
    if edu:
        meta_parts.append(edu)
    if exp_yr:
        meta_parts.append(f"{float(exp_yr):g} 年经验")
    if skills:
        meta_parts.append("技能：" + " / ".join(skills))
    meta_line = " · ".join(meta_parts) or f"来源文件：{pending.filename}"

    rank_lines: list[str] = []
    for item in ranked_jds[:4]:
        dept = str(item.get("department") or "").strip()
        dept_part = f"（{dept}）" if dept else ""
        raw_skills = [str(s).strip() for s in (item.get("matched_skills") or []) if str(s).strip()]
        clipped_skills = [_clip_card_text(s, 22) for s in raw_skills[:4]]
        matched_s = "、".join(clipped_skills) or "综合语义匹配"
        rank_lines.append(
            f"**{item['rank']}. {item['jd_title']}**{dept_part}\n"
            f"   初估匹配度：**{float(item['match_score']):.1f} / 10（{int(item['match_pct'])}%）** · 命中：{matched_s}"
        )

    is_done = bool(operator_note)
    select_options: list[dict[str, Any]] = []
    for item in ranked_jds[:10]:
        title_str = _clip_card_text(str(item["jd_title"]), 26)
        opt_label = f"{item['rank']}. {title_str}（{float(item['match_score']):.1f}/10 · {int(item['match_pct'])}%）"
        select_options.append(
            {
                "text": {"tag": "plain_text", "content": opt_label},
                "value": str(item["jd_id"]),
            }
        )

    elements: list[dict[str, Any]] = [
        {"tag": "markdown", "content": f"**候选人初探**：**{cand_name}**（{meta_line}）"},
        {"tag": "hr"},
        {
            "tag": "markdown",
            "content": "**当前未锁定默认投递岗位，AI 已快速为您匹配出最契合的候选岗位（0–10 分制）：**\n"
            + ("\n".join(rank_lines) if rank_lines else "暂无匹配岗位"),
        },
        {"tag": "hr"},
    ]

    if operator_note:
        elements.append({"tag": "markdown", "content": operator_note})

    if select_options and not is_done:
        elements.append(
            {
                "tag": "form",
                "name": "jd_selection_form",
                "direction": "vertical",
                "elements": [
                    {
                        "tag": "select_static",
                        "name": "jd_id",
                        "required": True,
                        "width": "fill",
                        "initial_option": select_options[0]["value"],
                        "placeholder": {"tag": "plain_text", "content": "请选择要投递评估的岗位"},
                        "options": select_options,
                    },
                    {
                        "tag": "button",
                        "name": "submit_select_jd_btn",
                        "text": {"tag": "plain_text", "content": "🎯 确认岗位并启动深度评估"},
                        "type": "primary",
                        "width": "fill",
                        "form_action_type": "submit",
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": {
                                    "action": "select_pending_jd",
                                    "pending_id": pending.id,
                                    "mode": "form",
                                },
                            }
                        ],
                    },
                ],
            }
        )

    elements.append(
        {
            "tag": "markdown",
            "content": (
                f"<font color='grey'>💡 可在上方下拉框选择目标岗位并确认，或回复「选第1个 / 按XX岗位筛」启动深度评估与原文证据核验；"
                f"若要投递新岗位，直接发 JD 给我即可新建。· 暂存编号：{pending.id}</font>"
            ),
        }
    )

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {"wide_screen_mode": True, "update_multi": True},
            "header": {
                "template": "green" if is_done else "blue",
                "title": {"tag": "plain_text", "content": f"🎯 请确认简历投递岗位 · {cand_name}"},
                "subtitle": {
                    "tag": "plain_text",
                    "content": f"来源文件：{pending.filename} | 共匹配到 {len(ranked_jds)} 个在招岗位（按匹配度排序）",
                },
            },
            "body": {"elements": elements},
        },
    }


def build_jd_created_card(
    jd: JobDescription,
    parsed_jd: dict[str, Any],
    top_talent: list[dict[str, Any]] | None = None,
    *,
    is_active: bool = False,
    operator_note: str = "",
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 confirming auto-created JD with per-criterion hard-filter form."""
    from backend.services.hard_filter import (
        format_hard_criteria_summary,
        has_active_hard_criteria,
        normalize_hard_criteria,
    )
    from backend.services.lifecycle import JD_STATUS_LABELS

    must_skills = " / ".join((parsed_jd.get("must_have_skills") or [])[:8]) or "已结构化解析"
    nice_skills = " / ".join((parsed_jd.get("nice_to_have_skills") or [])[:5]) or "无"
    min_yr = parsed_jd.get("min_years", parsed_jd.get("min_years_experience", 0))
    edu = parsed_jd.get("education_requirement") or "不限"
    jd_status_label = JD_STATUS_LABELS.get(jd.status or "active", "招聘中")
    hc = max(1, int(jd.headcount or 1))
    dept_clean = (jd.department or "").strip()
    dept_md = f"**所属部门**：{dept_clean} | " if dept_clean else ""
    dept_sub = f"部门：{dept_clean} | " if dept_clean else ""

    cur_hc = normalize_hard_criteria(getattr(jd, "hard_criteria_json", "{}"))
    hc_summary = format_hard_criteria_summary(cur_hc)
    has_hc = has_active_hard_criteria(cur_hc)
    hc_line = f"✅ {hc_summary}" if has_hc else "暂未设定（可在下方按条件逐项选择并保存，或直接私聊告诉我）"

    def _opt_num_str(val: float | None, allowed: tuple[str, ...]) -> str:
        if val is None:
            return "any"
        s = f"{val:g}"
        return s if s in allowed else "any"

    init_years = _opt_num_str(cur_hc.get("min_years"), ("1", "2", "3", "5", "8"))
    init_edu = str(cur_hc.get("min_education") or "any")
    init_school = str(cur_hc.get("school_tier") or "any")
    init_score = _opt_num_str(cur_hc.get("min_score"), ("6", "6.5", "7", "7.5", "8"))
    init_skills = ", ".join(cur_hc.get("required_skills") or [])
    init_loc = str(cur_hc.get("location") or "")

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": (
                f"**岗位名称**：{jd.title}\n"
                f"{dept_md}**招聘状态**：{jd_status_label}（计划招 {hc} 人）\n"
                f"**JD 经验/学历**：{min_yr} 年+ · {edu}\n"
                f"**当前硬性门槛**：{hc_line}\n"
                f"**必备技能**：{must_skills}\n"
                f"**加分项**：{nice_skills}"
            ),
        },
    ]

    if top_talent:
        t_lines = [
            f"• **{t['name']}**（原投「{t['source_jd_title']}」）— 跨岗预估 **{t['estimated_score']:.1f}/10（{t['match_pct']}%）** · 命中：{'、'.join(t['matched_skills'][:4]) or '核心技能'}"
            for t in top_talent[:3]
        ]
        elements.extend(
            [
                {"tag": "hr"},
                {
                    "tag": "markdown",
                    "content": "**🔍 活跃人才库跨岗推荐（Top 3）**\n" + "\n".join(t_lines),
                },
            ]
        )

    elements.append({"tag": "hr"})
    if operator_note:
        elements.append({"tag": "markdown", "content": operator_note})

    elements.append(
        {
            "tag": "markdown",
            "content": "**🎯 设定本岗位硬性初筛门槛**（按需逐项选择，后续随时可修改）：",
        }
    )
    elements.append(
        {
            "tag": "form",
            "name": "jd_hard_criteria_form",
            "direction": "vertical",
            "elements": [
                {
                    "tag": "column_set",
                    "flex_mode": "bisect",
                    "horizontal_spacing": "small",
                    "columns": [
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "select_static",
                                    "name": "min_years",
                                    "width": "fill",
                                    "initial_option": init_years,
                                    "placeholder": {"tag": "plain_text", "content": "选择最低工作年限"},
                                    "options": [
                                        {"text": {"tag": "plain_text", "content": "年限：不限"}, "value": "any"},
                                        {"text": {"tag": "plain_text", "content": "年限：≥ 1 年"}, "value": "1"},
                                        {"text": {"tag": "plain_text", "content": "年限：≥ 2 年"}, "value": "2"},
                                        {"text": {"tag": "plain_text", "content": "年限：≥ 3 年"}, "value": "3"},
                                        {"text": {"tag": "plain_text", "content": "年限：≥ 5 年"}, "value": "5"},
                                        {"text": {"tag": "plain_text", "content": "年限：≥ 8 年"}, "value": "8"},
                                    ],
                                }
                            ],
                        },
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "select_static",
                                    "name": "min_education",
                                    "width": "fill",
                                    "initial_option": init_edu,
                                    "placeholder": {"tag": "plain_text", "content": "选择最低学历"},
                                    "options": [
                                        {"text": {"tag": "plain_text", "content": "学历：不限"}, "value": "any"},
                                        {"text": {"tag": "plain_text", "content": "学历：大专及以上"}, "value": "college"},
                                        {"text": {"tag": "plain_text", "content": "学历：本科及以上"}, "value": "bachelor"},
                                        {"text": {"tag": "plain_text", "content": "学历：硕士及以上"}, "value": "master"},
                                        {"text": {"tag": "plain_text", "content": "学历：仅博士"}, "value": "phd"},
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "tag": "column_set",
                    "flex_mode": "bisect",
                    "horizontal_spacing": "small",
                    "columns": [
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "select_static",
                                    "name": "school_tier",
                                    "width": "fill",
                                    "initial_option": init_school,
                                    "placeholder": {"tag": "plain_text", "content": "选择院校层次"},
                                    "options": [
                                        {"text": {"tag": "plain_text", "content": "院校：不限"}, "value": "any"},
                                        {"text": {"tag": "plain_text", "content": "院校：仅 985"}, "value": "985"},
                                        {"text": {"tag": "plain_text", "content": "院校：985 / 211"}, "value": "211"},
                                        {"text": {"tag": "plain_text", "content": "院校：985/211/海外名校"}, "value": "top_global"},
                                    ],
                                }
                            ],
                        },
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "select_static",
                                    "name": "min_score",
                                    "width": "fill",
                                    "initial_option": init_score,
                                    "placeholder": {"tag": "plain_text", "content": "选择最低 AI 匹配分"},
                                    "options": [
                                        {"text": {"tag": "plain_text", "content": "匹配分：不限"}, "value": "any"},
                                        {"text": {"tag": "plain_text", "content": "匹配分：≥ 6.0 / 10"}, "value": "6"},
                                        {"text": {"tag": "plain_text", "content": "匹配分：≥ 6.5 / 10"}, "value": "6.5"},
                                        {"text": {"tag": "plain_text", "content": "匹配分：≥ 7.0 / 10"}, "value": "7"},
                                        {"text": {"tag": "plain_text", "content": "匹配分：≥ 7.5 / 10"}, "value": "7.5"},
                                        {"text": {"tag": "plain_text", "content": "匹配分：≥ 8.0 / 10"}, "value": "8"},
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "tag": "column_set",
                    "flex_mode": "bisect",
                    "horizontal_spacing": "small",
                    "columns": [
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "input",
                                    "name": "required_skills",
                                    "required": False,
                                    "width": "fill",
                                    "input_type": "text",
                                    "default_value": init_skills,
                                    "placeholder": {"tag": "plain_text", "content": "必备技能（选填，如 Python, MCP）"},
                                }
                            ],
                        },
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "input",
                                    "name": "location",
                                    "required": False,
                                    "width": "fill",
                                    "input_type": "text",
                                    "default_value": init_loc,
                                    "placeholder": {"tag": "plain_text", "content": "工作城市（选填，如 成都 / 杭州）"},
                                }
                            ],
                        },
                    ],
                },
                {
                    "tag": "button",
                    "name": "submit_jd_hard_criteria_btn",
                    "text": {"tag": "plain_text", "content": "💾 保存本岗硬性初筛门槛"},
                    "type": "primary",
                    "width": "fill",
                    "form_action_type": "submit",
                    "behaviors": [
                        {
                            "type": "callback",
                            "value": {
                                "action": "set_jd_hard_criteria",
                                "jd_id": jd.id,
                                "mode": "form",
                            },
                        }
                    ],
                },
            ],
        }
    )
    elements.append(
        _wrap_buttons_row(
            [
                _make_callback_button(
                    "✅ 已设为默认筛岗 JD" if is_active else "📌 设为默认筛岗岗位",
                    btn_type="default",
                    disabled=is_active or ((jd.status or "active") != "active"),
                    value={"action": "set_active_jd", "jd_id": jd.id, "jd_title": jd.title},
                ),
                _make_callback_button(
                    "🔓 清空硬性门槛",
                    btn_type="default",
                    disabled=not has_hc,
                    value={"action": "set_jd_hard_criteria", "jd_id": jd.id, "clear": True},
                ),
            ]
        )
    )
    elements.append(
        {
            "tag": "markdown",
            "content": (
                f"<font color='grey'>由 HirePilot AI 自动识别建岗 · JD ID: {jd.id}"
                f"（也可直接私聊回复修改门槛、按需回复「从人才库捞人」或「关闭这个岗位」）</font>"
            ),
        }
    )

    subtitle_text = (
        f"{dept_sub}状态：{jd_status_label} · 计划招 {hc} 人"
        if not top_talent
        else f"{dept_sub}状态：{jd_status_label} · 活跃人才库推荐 {len(top_talent)} 人"
    )
    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {"wide_screen_mode": True, "update_multi": True},
            "header": {
                "template": "green",
                "title": {"tag": "plain_text", "content": f"📋 已识别并建立新岗位 JD · {jd.title}"},
                "subtitle": {
                    "tag": "plain_text",
                    "content": subtitle_text,
                },
            },
            "body": {"elements": elements},
        },
    }


def classify_uploaded_document(filename: str, text: str) -> dict[str, Any]:
    """Classify an uploaded file or pasted document as either a Job Description (`jd`) or a Resume (`resume`)."""
    fn_low = (filename or "").lower()
    raw = (text or "").strip()
    signals: list[str] = []
    jd_score = 0
    resume_score = 0

    if any(k in fn_low for k in ("jd", "岗位", "职位", "招聘", "需求", "job_desc", "jobdescription")):
        jd_score += 4
        signals.append("filename:jd")
    if any(k in fn_low for k in ("简历", "resume", "cv", "履历")):
        resume_score += 4
        signals.append("filename:resume")

    jd_markers = (
        "岗位职责",
        "任职要求",
        "工作职责",
        "职位描述",
        "岗位描述",
        "招聘岗位",
        "岗位要求",
        "任职资格",
        "职位要求",
        "岗位名称",
        "你将负责",
        "我们希望你具备",
        "你需要具备",
        "期望你具备",
        "薪资待遇",
        "招聘公司",
        "招聘人",
        "岗位标签",
        "工作城市",
        "工作地址",
        "经验与学历",
        "职位亮点",
        "Responsibilities",
        "Requirements",
        "Qualifications",
    )
    resume_markers = ("个人简历", "教育背景", "教育经历", "工作经历", "实习经历", "项目经历", "求职意向", "自我评价", "在校经历", "获奖经历")

    for m in jd_markers:
        if m in raw:
            jd_score += 2
            signals.append(f"jd:{m}")
    for m in resume_markers:
        if m in raw:
            resume_score += 2
            signals.append(f"resume:{m}")

    if "加分项" in raw and ("岗位" in raw or "负责" in raw or "熟悉" in raw or "具备" in raw or "用过" in raw):
        jd_score += 2
        signals.append("jd:加分项")
    if re.search(r"(?<!\d)1[3-9]\d{9}(?!\d)", raw):
        resume_score += 2
        signals.append("resume:phone")
    if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw):
        resume_score += 1
        signals.append("resume:email")
    if re.search(r"20\d{2}[./-]\d{1,2}\s*[-~至—]\s*(?:20\d{2}|至今)", raw):
        resume_score += 2
        signals.append("resume:timeline")

    doc_type = "jd" if jd_score > resume_score and jd_score >= 3 else "resume"
    total = max(1, jd_score + resume_score)
    confidence = round(max(jd_score, resume_score) / total, 2)
    return {
        "doc_type": doc_type,
        "confidence": confidence,
        "jd_score": jd_score,
        "resume_score": resume_score,
        "signals": signals[:8],
    }


def rank_jds_for_resume(
    db: Session,
    resume_text: str,
    filename: str = "",
    *,
    top_k: int = 4,
) -> dict[str, Any]:
    """Fast (<100ms) deterministic multi-JD pre-matching engine returning Top-K JDs with 0–10 score & %."""
    from backend.agents.local_intelligence import demo_match_and_score, demo_parse_resume
    from backend.harness.grounding import calibrate_evaluation
    from backend.models.schemas import ParsedJD
    from backend.services.flywheel import get_jd_active_weights

    parsed_resume = demo_parse_resume(resume_text, filename)
    all_jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    jds = [j for j in all_jds if (j.status or "active") == "active"]
    ranked: list[dict[str, Any]] = []
    for jd in jds:
        try:
            p_jd = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
        except Exception:
            p_jd = ParsedJD(title=jd.title, department=jd.department)
        raw_ev = demo_match_and_score(
            p_jd,
            parsed_resume,
            resume_text,
            rag_chunks=[],
            raw_jd_text=jd.raw_text,
        )
        active_w, has_custom = get_jd_active_weights(jd)
        cal, _cal_meta = calibrate_evaluation(
            raw_ev,
            resume_text,
            semantic_similarity=0.75,
            custom_weights=active_w if has_custom else None,
        )
        score = round(float(cal.overall_score), 1)
        ranked.append(
            {
                "jd_id": jd.id,
                "jd_title": jd.title,
                "department": jd.department,
                "match_score": score,
                "match_pct": int(round(max(0.0, min(100.0, score * 10.0)))),
                "recommendation": cal.recommendation,
                "matched_skills": list(cal.matched_skills or [])[:6],
                "missing_skills": list(cal.missing_skills or [])[:4],
            }
        )

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return {
        "candidate_preview": {
            "name": parsed_resume.name,
            "years_experience": parsed_resume.years_experience,
            "education_level": parsed_resume.education_level,
            "skills": list(parsed_resume.skills or [])[:8],
        },
        "ranked_jds": ranked[: max(1, top_k)],
        "total_jds_evaluated": len(ranked),
    }


def recommend_existing_candidates_for_jd(
    db: Session,
    jd: JobDescription,
    *,
    top_k: int = 3,
    min_score: float = 6.0,
) -> list[dict[str, Any]]:
    """On-demand cross-JD talent rediscovery: score active non-expired candidates from other JDs against a target JD."""
    from backend.agents.local_intelligence import demo_match_and_score, demo_parse_resume
    from backend.harness.grounding import calibrate_evaluation
    from backend.models.schemas import ParsedJD, ParsedResume
    from backend.services.flywheel import get_jd_active_weights
    from backend.services.lifecycle import compute_candidate_activity

    try:
        p_jd = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
    except Exception:
        p_jd = ParsedJD(title=jd.title, department=jd.department)
    active_w, has_custom = get_jd_active_weights(jd)
    jds_map = {j.id: j.title for j in db.query(JobDescription).all()}

    existing_in_target = {
        c.name.strip() for c in db.query(Candidate).filter(Candidate.jd_id == jd.id).all() if c.name
    }
    seen_people: set[str] = set()
    recs: list[dict[str, Any]] = []

    for cand in db.query(Candidate).filter(Candidate.jd_id != jd.id).order_by(Candidate.overall_score.desc()).all():
        # Strictly exclude expired, rejected, already-hired, or time-decayed inactive candidates!
        if (cand.pipeline_status or "screened") in ("rejected", "expired", "offer"):
            continue
        act = compute_candidate_activity(cand)
        if not act["is_active_talent"]:
            continue
        person_key = (cand.email or cand.phone or cand.name or cand.id).strip().lower()
        if cand.name.strip() in existing_in_target or person_key in seen_people:
            continue
        seen_people.add(person_key)
        try:
            p_res = ParsedResume.model_validate(json.loads(cand.parsed_json or "{}"))
        except Exception:
            p_res = demo_parse_resume(cand.raw_text, cand.source_filename)
        raw_ev = demo_match_and_score(p_jd, p_res, cand.raw_text, rag_chunks=[], raw_jd_text=jd.raw_text)
        cal, _cal_meta = calibrate_evaluation(
            raw_ev,
            cand.raw_text,
            semantic_similarity=0.75,
            custom_weights=active_w if has_custom else None,
        )
        est = round(float(cal.overall_score), 1)
        if est >= min_score:
            recs.append(
                {
                    "candidate_id": cand.id,
                    "name": cand.name,
                    "source_jd_title": jds_map.get(cand.jd_id, ""),
                    "current_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
                    "activity_label": act["activity_label"],
                    "remaining_days": act["remaining_days"],
                    "estimated_score": est,
                    "match_pct": int(round(max(0.0, min(100.0, est * 10.0)))),
                    "matched_skills": list(cal.matched_skills or [])[:6],
                }
            )

    recs.sort(key=lambda x: x["estimated_score"], reverse=True)
    return recs[: max(1, top_k)]


def _make_callback_button(
    text: str,
    *,
    btn_type: str,
    value: dict[str, Any],
    disabled: bool = False,
    width: str = "fill",
) -> dict[str, Any]:
    btn: dict[str, Any] = {
        "tag": "button",
        "text": {"tag": "plain_text", "content": text},
        "type": btn_type,
        "width": width,
        "behaviors": [{"type": "callback", "value": value}],
    }
    if disabled:
        btn["disabled"] = True
    return btn


def _make_url_button(
    text: str,
    url: str,
    *,
    btn_type: str = "default",
    width: str = "fill",
) -> dict[str, Any]:
    return {
        "tag": "button",
        "text": {"tag": "plain_text", "content": text},
        "type": btn_type,
        "width": width,
        "behaviors": [{"type": "open_url", "default_url": url}],
    }


def _button_display_units(btn: dict[str, Any]) -> float:
    """Estimate visual width units of a button label (CJK ≈ 2, emoji ≈ 2.4, ASCII ≈ 1)."""
    text = str((btn.get("text") or {}).get("content") or "")
    units = 0.0
    for ch in text:
        code = ord(ch)
        if code >= 0x1F000 or 0x2600 <= code <= 0x27BF:
            units += 2.4
        elif code > 0x2E7F:
            units += 2.0
        else:
            units += 1.0
    return units


def _wrap_buttons_row(buttons: list[dict[str, Any]]) -> dict[str, Any]:
    """Place 1–3 Card JSON 2.0 buttons cleanly in an evenly weighted full-width column_set."""
    count = len(buttons)
    if count <= 1:
        flex_mode = "none"
    elif count == 2:
        flex_mode = "bisect"
    elif count == 3:
        flex_mode = "trisect"
    else:
        flex_mode = "flow"

    columns: list[dict[str, Any]] = []
    for btn in buttons:
        btn_copy = dict(btn)
        btn_copy.setdefault("width", "fill")
        columns.append(
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [btn_copy],
            }
        )
    return {
        "tag": "column_set",
        "flex_mode": flex_mode,
        "horizontal_spacing": "small",
        "columns": columns,
    }


def _wrap_buttons_rows(
    buttons: list[dict[str, Any]],
    *,
    max_per_row: int = 2,
) -> list[dict[str, Any]]:
    """Arrange buttons into clean 1–3 column rows so button text never truncates in Feishu."""
    if not buttons:
        return []
    # Only allow 3 buttons in a single row when explicitly requested AND every label is concise (~<= 7.5 CJK chars).
    if (
        len(buttons) == 3
        and max_per_row >= 3
        and max(_button_display_units(b) for b in buttons) <= 18.0
    ):
        return [_wrap_buttons_row(buttons)]

    per_row = max(1, min(max_per_row, 2))
    if len(buttons) <= per_row:
        return [_wrap_buttons_row(buttons)]

    return [_wrap_buttons_row(buttons[i : i + per_row]) for i in range(0, len(buttons), per_row)]


def extract_card_callback_buttons(card: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all callback button payloads from either Card JSON 2.0 or legacy 1.0 cards."""
    found: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("tag") == "button":
                behaviors = node.get("behaviors") or []
                for beh in behaviors:
                    if isinstance(beh, dict) and beh.get("type") == "callback":
                        found.append(
                            {
                                "text": (node.get("text") or {}).get("content", ""),
                                "type": node.get("type", "default"),
                                "disabled": bool(node.get("disabled", False)),
                                "value": beh.get("value") or {},
                            }
                        )
                        return
                if node.get("value"):
                    found.append(
                        {
                            "text": (node.get("text") or {}).get("content", ""),
                            "type": node.get("type", "default"),
                            "disabled": bool(node.get("disabled", False)),
                            "value": node.get("value") or {},
                        }
                    )
                    return
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(card)
    return found


def build_screening_card(
    candidate: Candidate,
    jd: JobDescription,
    evaluation: dict[str, Any],
    question_count: int,
    *,
    operator_note: str = "",
    questions_pending: bool = False,
    doc_generating: bool = False,
) -> dict[str, Any]:
    """Build executive-grade Feishu Card JSON 2.0 for Scenario 1 screening approval.

    Layout:
      1. Candidate Basic Profile (years, education/school, location, latest role, key projects, contact)
      2. Core KPI Grid (0-10 score, recommendation, grounding rate, 5-stage workbook count) + 5-dim bar
      3. Skills, concise highlights & risk focus
      4. Direct clickable original resume Cloud Drive link & Cloud Doc link
      5. Two clean action button rows (Approval row + Resume/Doc row)
    """
    score = float(evaluation.get("overall_score", candidate.overall_score))
    rec = evaluation.get("recommendation", candidate.recommendation)
    grounding_pct = int(round(float(evaluation.get("grounding_rate", candidate.grounding_rate)) * 100))
    matched = " / ".join(evaluation.get("matched_skills", [])[:6]) or "暂无"
    missing = " / ".join(evaluation.get("missing_skills", [])[:4]) or "无明显核心缺口"
    strengths = "\n".join(f"• {_clip_card_text(str(s), 92)}" for s in evaluation.get("strengths", [])[:3]) or "• 详见简历详情"
    red_flags = evaluation.get("red_flags", [])
    risk_md = (
        "\n".join(
            f"• **[{str(r.get('severity', 'medium')).upper()}] {r.get('category', '')}**：{_clip_card_text(str(r.get('description', '')), 95)}"
            for r in red_flags[:2]
        )
        if red_flags
        else "• 未检测到高危风险项"
    )
    dim_short_map = {
        "核心技能匹配": "核心技能",
        "项目深度与含金量": "项目深度",
        "工作经验契合度": "经验契合",
        "教育与基础素质": "基础素质",
        "加分项与成长潜力": "成长潜力",
    }
    dims_summary = " ｜ ".join(
        f"{dim_short_map.get(str(d.get('dimension', '')), str(d.get('dimension', ''))[:4])} **{float(d.get('score', 0)):.1f}**"
        for d in (evaluation.get("dimensions") or [])[:5]
    )
    profile_md = "\n".join(_extract_candidate_profile_lines(candidate))
    status_label = PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)
    doc_url = (candidate.feishu_doc_url or "").strip()
    resume_url = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    resume_fname = (candidate.source_filename or f"{candidate.name}_简历原件").strip()

    decision_buttons: list[dict[str, Any]] = [
        _make_callback_button(
            "✅ 已推进正式面试" if candidate.pipeline_status == "advance_interview" else "✅ 推进正式面试",
            btn_type="primary",
            value={
                "action": "advance_interview",
                "candidate_id": candidate.id,
                "candidate_name": candidate.name,
                "decision_stage": "screening",
            },
            disabled=candidate.pipeline_status == "advance_interview",
        ),
        _make_callback_button(
            "🗂 已入人才库" if candidate.pipeline_status == "talent_pool" else "🗂 放入人才库",
            btn_type="default",
            value={
                "action": "talent_pool",
                "candidate_id": candidate.id,
                "candidate_name": candidate.name,
                "decision_stage": "screening",
            },
            disabled=candidate.pipeline_status == "talent_pool",
        ),
        _make_callback_button(
            "❌ 已淘汰" if candidate.pipeline_status == "rejected" else "❌ 暂不合适",
            btn_type="danger",
            value={
                "action": "rejected",
                "candidate_id": candidate.id,
                "candidate_name": candidate.name,
                "decision_stage": "screening",
            },
            disabled=candidate.pipeline_status == "rejected",
        ),
    ]

    interview_buttons: list[dict[str, Any]] = [
        _make_callback_button(
            "🤖 发起 AI 初面",
            btn_type="default",
            value={
                "action": "create_ai_invite",
                "candidate_id": candidate.id,
                "candidate_name": candidate.name,
                "decision_stage": "screening",
            },
        )
    ]
    if candidate.pipeline_status == "advance_interview":
        interview_buttons.append(
            _make_callback_button(
                "📅 预约飞书会议",
                btn_type="default",
                value={
                    "action": "open_schedule_card",
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.name,
                    "decision_stage": "screening",
                },
            )
        )

    doc_buttons: list[dict[str, Any]] = []
    if resume_url.startswith(("http://", "https://")):
        doc_buttons.append(_make_url_button("📎 查看简历原件", resume_url, btn_type="default"))
    if doc_url:
        doc_buttons.append(_make_url_button("📄 打开真人面试题本", doc_url, btn_type="default"))
    elif doc_generating:
        doc_buttons.append(
            _make_callback_button(
                "⏳ 正在生成 12 题云文档...",
                btn_type="default",
                value={
                    "action": "generate_doc",
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.name,
                    "decision_stage": "screening",
                },
                disabled=True,
            )
        )
    else:
        doc_buttons.append(
            _make_callback_button(
                "📝 AI 生成真人面试题本（12题）",
                btn_type="default",
                value={
                    "action": "generate_doc",
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.name,
                    "decision_stage": "screening",
                },
            )
        )

    attachments_lines: list[str] = []
    if resume_url.startswith(("http://", "https://")):
        attachments_lines.append(f"📎 **简历原件**：[{resume_fname}（点击直接预览）]({resume_url})")
    elif candidate.source_filename:
        attachments_lines.append(f"📎 **简历文件**：{resume_fname}（已存档于本地及多维表格附件列）")
    if doc_url:
        attachments_lines.append(f"📄 **真人直面题本**：[点击打开飞书云文档]({doc_url})")

    workbook_kpi_text = (
        "⏳ 正在生成 12 题飞书云文档（完成后自动刷新）"
        if doc_generating and not doc_url
        else (
            "⏳ 后台生成中（12题 · 完成后自动刷新）"
            if questions_pending and question_count == 0
            else (
                "按需生成（跳过 AI 面时点下方生成）"
                if question_count == 0
                else f"已生成 {question_count} 题（含初面评分标准）"
            )
        )
    )
    eff_operator_note = operator_note or (
        "⏳ **正在按需生成 12 道真人面试题本与飞书云文档**，完成后本卡片将自动更新为直达链接（通常需 10–25 秒）。"
        if doc_generating and not doc_url
        else (
            "⚡ **已极速返回初筛评估结论** · 12 道五段式定制题本与多维表格正在后台生成，完成后本卡片将自动刷新（现在即可直接推进/淘汰）。"
            if questions_pending and question_count == 0
            else ""
        )
    )

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": f"**👤 候选人基础档案**\n{profile_md}",
        },
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "background_style": "grey",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": f"**AI 匹配度评分**\n**{score:.1f} / 10**\n\n**原文证据核验率**\n{grounding_pct}% (Harness Audited)",
                        }
                    ],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": f"**推进结论**\n{rec}\n\n**真人直面题本**\n{workbook_kpi_text}",
                        }
                    ],
                },
            ],
        },
    ]
    if dims_summary:
        elements.append({"tag": "markdown", "content": f"📊 **五维得分**：{dims_summary}"})
    try:
        from backend.services.hard_filter import evaluate_candidate_against_jd_criteria

        hc_eval = evaluate_candidate_against_jd_criteria(candidate, jd)
        if hc_eval.get("has_criteria"):
            if hc_eval["passed"]:
                elements.append(
                    {
                        "tag": "markdown",
                        "content": f"🛡️ **本岗硬性门槛核验**：✅ 全部通过（{hc_eval['summary']}）",
                    }
                )
            else:
                elements.append(
                    {
                        "tag": "markdown",
                        "content": f"🛡️ **本岗硬性门槛核验**：⚠️ **未达标** — {'；'.join(hc_eval['failed_reasons'][:3])}",
                    }
                )
    except Exception:
        pass

    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "markdown",
                "content": (
                    f"**✅ 命中核心技能**：{matched}\n"
                    f"**🔎 建议初面核验**：{missing}\n\n"
                    f"**✨ 核心亮点**\n{strengths}\n\n"
                    f"**⚠️ 重点关注**\n{risk_md}"
                    + ("\n\n" + "\n".join(attachments_lines) if attachments_lines else "")
                ),
            },
        ]
    )

    if eff_operator_note:
        elements.extend(
            [
                {"tag": "hr"},
                {"tag": "markdown", "content": eff_operator_note},
            ]
        )

    elements.append({"tag": "hr"})
    elements.extend(_wrap_buttons_rows(decision_buttons, max_per_row=3))
    if len(interview_buttons) + len(doc_buttons) <= 2:
        elements.extend(_wrap_buttons_rows(interview_buttons + doc_buttons, max_per_row=2))
    else:
        elements.extend(_wrap_buttons_rows(interview_buttons, max_per_row=2))
        elements.extend(_wrap_buttons_rows(doc_buttons, max_per_row=2))
    elements.append(
        {
            "tag": "markdown",
            "content": f"<font color='grey'>由 HirePilot AI 智能招聘助手推送（Card JSON 2.0） · 候选人ID: {candidate.id}</font>",
        }
    )

    card = {
        "schema": "2.0",
        "config": {"update_multi": True, "wide_screen_mode": True},
        "header": {
            "template": _header_template_for_score(score),
            "title": {
                "tag": "plain_text",
                "content": f"📋 简历初筛审批卡片 · {candidate.name}（{score:.1f} / 10）",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"应聘岗位：{jd.title} ｜ 当前状态：{status_label}",
            },
        },
        "body": {"elements": elements},
    }
    return {"msg_type": "interactive", "card": card}


def build_interview_report_card(
    session: InterviewSession,
    candidate: Candidate,
    jd: JobDescription,
    report: dict[str, Any],
    *,
    operator_note: str = "",
) -> dict[str, Any]:
    """Build authentic Feishu Card JSON 2.0 for Scenario 2 post-interview report."""
    has_complete_evidence = report.get("coverage_status") == "complete"
    score = float(report.get("overall_score", session.overall_score)) if has_complete_evidence else None
    rec = report.get("hiring_recommendation", session.recommendation) if has_complete_evidence else "建议加面复核"
    dims_md = (
        "  |  ".join(f"{d.get('dimension')}: **{d.get('score')}**" for d in report.get("dimensions", []))
        if has_complete_evidence
        else "证据不足，尚未评分"
    )
    highlights_md = (
        "\n".join(f"• {h}" for h in report.get("highlights", [])[:2])
        if has_complete_evidence
        else "• 完成后续面试后再整理"
    )
    risks_md = "\n".join(f"• {r}" for r in report.get("potential_risks", [])[:2]) or "• 无显著风险"
    next_md = "\n".join(f"• {n}" for n in report.get("next_round_suggestions", [])[:2]) or "• 按需安排下一轮面试"
    status_label = PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)

    review_btn = _make_callback_button(
        "📅 推进复试/约面" if has_complete_evidence else "📅 安排加面复核",
        btn_type="default",
        value={
            "action": "advance_interview",
            "candidate_id": candidate.id,
            "candidate_name": candidate.name,
            "session_id": session.id,
            "decision_stage": "interview",
        },
    )
    if has_complete_evidence:
        decision_buttons = [
            _make_callback_button(
                "🏆 已推进终面" if candidate.pipeline_status == "offer" else "🏆 推进终面/录用",
                btn_type="primary",
                value={
                    "action": "offer",
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.name,
                    "session_id": session.id,
                    "decision_stage": "interview",
                },
                disabled=candidate.pipeline_status == "offer",
            ),
            review_btn,
            _make_callback_button(
                "❌ 已淘汰归档" if candidate.pipeline_status == "rejected" else "❌ 淘汰归档",
                btn_type="danger",
                value={
                    "action": "rejected",
                    "candidate_id": candidate.id,
                    "candidate_name": candidate.name,
                    "session_id": session.id,
                    "decision_stage": "interview",
                },
                disabled=candidate.pipeline_status == "rejected",
            ),
        ]
    else:
        decision_buttons = [review_btn]

    resource_buttons: list[dict[str, Any]] = []
    transcript_doc_url = (getattr(session, "transcript_doc_url", "") or "").strip()
    if transcript_doc_url.startswith(("http://", "https://")):
        resource_buttons.append(_make_url_button("📝 打开完整面试文字稿", transcript_doc_url, btn_type="default"))
    if getattr(candidate, "feishu_resume_url", "") and str(candidate.feishu_resume_url).startswith(("http://", "https://")):
        resource_buttons.append(_make_url_button("📎 查看简历原件", candidate.feishu_resume_url, btn_type="default"))
    if candidate.feishu_doc_url:
        resource_buttons.append(_make_url_button("📄 打开题本云文档", candidate.feishu_doc_url, btn_type="default"))

    doc_links_lines: list[str] = []
    if transcript_doc_url.startswith(("http://", "https://")):
        doc_links_lines.append(f"📝 **完整面试文字稿**：[点击打开飞书云文档逐字稿]({transcript_doc_url})")
    if candidate.feishu_doc_url and str(candidate.feishu_doc_url).startswith(("http://", "https://")):
        doc_links_lines.append(f"📄 **五段式面试题本**：[点击打开飞书云文档题本]({candidate.feishu_doc_url})")
    if getattr(candidate, "feishu_resume_url", "") and str(candidate.feishu_resume_url).startswith(("http://", "https://")):
        doc_links_lines.append(f"📎 **简历原件**：[{candidate.source_filename or '点击预览简历原件'}]({candidate.feishu_resume_url})")
    doc_links_block = ("\n\n" + "\n".join(doc_links_lines)) if doc_links_lines else ""

    r2_qs = (json.loads(getattr(session, "state_json", None) or "{}") or {}).get("second_round_questions") or []
    r2_line = (
        f"\n\n**🎯 真人复试 AI 建议题库**：已基于一轮 AI 初面表现定向生成 **{len(r2_qs)} 道复试深挖题**（避开初面已问内容，见完整文字稿云文档 / Web 面试报告）"
        if r2_qs
        else ""
    )

    elements: list[dict[str, Any]] = [
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "background_style": "grey",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": (
                                f"**面试综合分**\n**{score:.1f} / 10**"
                                if score is not None
                                else "**面试综合分**\n证据不足，暂不评分"
                            ),
                        }
                    ],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": f"**评审结论**\n{rec}\n\n**当前流程状态**\n{status_label}",
                        }
                    ],
                },
            ],
        },
        {
            "tag": "markdown",
            "content": (
                f"**五维表现**：{dims_md}\n\n"
                f"**核心总结**：{report.get('executive_summary', '')}\n\n"
                f"**对话亮点**\n{highlights_md}\n\n"
                f"**潜在风险**\n{risks_md}\n\n"
                f"**下一轮考察建议**\n{next_md}"
                f"{r2_line}"
                f"{doc_links_block}"
            ),
        },
    ]

    if operator_note:
        elements.extend([{"tag": "hr"}, {"tag": "markdown", "content": operator_note}])

    elements.append({"tag": "hr"})
    if len(decision_buttons) == 1 and len(resource_buttons) <= 1:
        elements.extend(_wrap_buttons_rows(decision_buttons + resource_buttons, max_per_row=2))
    else:
        elements.extend(_wrap_buttons_rows(decision_buttons, max_per_row=3))
        if resource_buttons:
            elements.extend(_wrap_buttons_rows(resource_buttons, max_per_row=2))
    elements.append(
        {
            "tag": "markdown",
            "content": f"<font color='grey'>由 HirePilot AI 模拟面试官推送（Card JSON 2.0） · 会话ID: {session.id}</font>",
        }
    )

    card = {
        "schema": "2.0",
        "config": {"update_multi": True, "wide_screen_mode": True},
        "header": {
            "template": _header_template_for_score(score if score is not None else 5.0),
            "title": {
                "tag": "plain_text",
                "content": (
                    f"🎙️ AI 模拟面试评估报告 · {candidate.name}（{score:.1f} / 10）"
                    if score is not None
                    else f"🎙️ AI 模拟面试初步记录 · {candidate.name}（待补充证据）"
                ),
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"岗位：{jd.title} | 面试官：{session.persona_name} | 轮次：{session.current_turn}轮 | 当前状态：{status_label}",
            },
        },
        "body": {"elements": elements},
    }
    return {"msg_type": "interactive", "card": card}


def _format_vc_meeting_no(vc_url: str) -> str:
    """Format 9-digit Feishu VC meeting code like `141 160 024` from `https://vc.feishu.cn/j/141160024`."""
    m = re.search(r"/j/(\d{6,12})", (vc_url or "").strip())
    if not m:
        return ""
    digits = m.group(1)
    if len(digits) == 9:
        return f"{digits[:3]} {digits[3:6]} {digits[6:]}"
    return digits


def _parse_card_picker_datetime(raw_value: str) -> datetime | None:
    """Parse Feishu Card 2.0 `picker_datetime` strings such as `2026-12-22 14:00` or `2026-12-22 14:00 +0800`."""
    raw = (raw_value or "").strip()
    if not raw:
        return None
    # Strip trailing timezone offset like "+0800" or "+08:00" and normalize into CN_TZ
    cleaned = re.sub(r"\s*[+-]\d{2}:?\d{2}\s*$", "", raw).strip()
    cleaned = cleaned.replace("T", " ").replace("/", "-")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=CN_TZ)
        except ValueError:
            continue
    return None


def _friendly_slot_label(start_str: str, end_str: str) -> str:
    """Render compact Chinese slot label for quick-pick card buttons, e.g. `明天 14:00-15:00`."""
    dt_s = _parse_card_picker_datetime(start_str)
    dt_e = _parse_card_picker_datetime(end_str)
    if not dt_s or not dt_e:
        return f"{start_str} ~ {end_str}"
    now = datetime.now(CN_TZ)
    delta_days = (dt_s.date() - now.date()).days
    wk = "一二三四五六日"[dt_s.weekday()]
    if delta_days == 0:
        day_lbl = "今天"
    elif delta_days == 1:
        day_lbl = f"明天(周{wk})"
    elif delta_days == 2:
        day_lbl = f"后天(周{wk})"
    else:
        day_lbl = f"{dt_s.strftime('%m/%d')}(周{wk})"
    return f"{day_lbl} {dt_s.strftime('%H:%M')}-{dt_e.strftime('%H:%M')}"


def _compute_quick_interview_slots(
    db: Session,
    *,
    user_open_id: str = "",
    duration_minutes: int = 60,
    max_slots: int = 4,
    target_date: str = "",
) -> list[dict[str, str]]:
    """Compute up to `max_slots` conflict-free upcoming interview slots for the interactive scheduling card."""
    slots: list[dict[str, str]] = []
    try:
        fb = query_feishu_freebusy(
            db,
            user_open_id=user_open_id,
            days_ahead=4,
            slot_minutes=duration_minutes,
            target_date=target_date,
        )
        for item in (fb.get("recommended_slots") or [])[:max_slots]:
            s_str = str(item.get("start") or "").strip()
            e_str = str(item.get("end") or "").strip()
            if s_str and e_str:
                slots.append(
                    {
                        "start": s_str,
                        "end": e_str,
                        "label": _friendly_slot_label(s_str, e_str),
                    }
                )
    except Exception:
        pass

    if not settings.is_feishu_app_configured and len(slots) < max_slots:
        now = datetime.now(CN_TZ)
        seen_starts = {s["start"] for s in slots}
        candidate_hours = (10, 14, 16)
        for day_offset in range(1, 7):
            day = now + timedelta(days=day_offset)
            for hr in candidate_hours:
                dt_s = day.replace(hour=hr, minute=0, second=0, microsecond=0)
                if dt_s <= now + timedelta(minutes=30):
                    continue
                dt_e = dt_s + timedelta(minutes=duration_minutes)
                s_str = dt_s.strftime("%Y-%m-%d %H:%M")
                e_str = dt_e.strftime("%Y-%m-%d %H:%M")
                if s_str in seen_starts:
                    continue
                seen_starts.add(s_str)
                slots.append({"start": s_str, "end": e_str, "label": _friendly_slot_label(s_str, e_str)})
                if len(slots) >= max_slots:
                    break
            if len(slots) >= max_slots:
                break
    return slots[:max_slots]


def build_interview_schedule_card(
    candidate: Candidate,
    jd: JobDescription,
    slots: list[dict[str, str]],
    *,
    booking_state: str = "",
    error_note: str = "",
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 allowing HR to pick a recommended slot OR custom date/time to auto-book Feishu VC."""
    resume_url = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    doc_url = (candidate.feishu_doc_url or "").strip()
    ref_parts: list[str] = []
    if resume_url.startswith(("http://", "https://")):
        ref_parts.append(f"[📎 查看简历原件]({resume_url})")
    if doc_url:
        ref_parts.append(f"[📄 打开五段式题本]({doc_url})")
    ref_line = f"\n**面试资料**：{' ｜ '.join(ref_parts)}" if ref_parts else ""

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": (
                f"已将 **{candidate.name}** 推进至「**已推进正式面试**」。确定面试时间后，系统将自动创建飞书日程并生成 **飞书视频会议链接**（附简历与题本）。"
                f"{ref_line}"
            ),
        }
    ]

    if booking_state:
        elements.extend(
            [
                {"tag": "hr"},
                {"tag": "markdown", "content": booking_state},
                {
                    "tag": "markdown",
                    "content": f"<font color='grey'>正在调用飞书日历与视频会议接口，会议链接马上回写到本卡片… · 候选人ID: {candidate.id}</font>",
                },
            ]
        )
    else:
        if error_note:
            elements.extend(
                [
                    {"tag": "hr"},
                    {"tag": "markdown", "content": f"⚠️ **预约未完成**：{error_note}\n请换一个时间段或调整下方自定义时间重试。"},
                ]
            )

        if slots:
            elements.extend(
                [
                    {"tag": "hr"},
                    {"tag": "markdown", "content": "**⚡ 推荐空闲时段（一键点击直接预定飞书会议）**"},
                ]
            )
            slot_buttons = [
                _make_callback_button(
                    f"🕒 {s['label']}",
                    btn_type="default",
                    value={
                        "action": "book_interview_meeting",
                        "candidate_id": candidate.id,
                        "candidate_name": candidate.name,
                        "start_time": s["start"],
                        "end_time": s["end"],
                        "mode": "quick_slot",
                    },
                )
                for s in slots[:4]
            ]
            # Render neatly in 2 rows of 2 buttons for desktop & mobile readability
            for i in range(0, len(slot_buttons), 2):
                elements.append(_wrap_buttons_row(slot_buttons[i : i + 2]))

        default_dt = slots[0]["start"] if slots else (datetime.now(CN_TZ) + timedelta(days=1)).replace(hour=14, minute=0).strftime("%Y-%m-%d %H:%M")
        elements.extend(
            [
                {"tag": "hr"},
                {"tag": "markdown", "content": "**🗓 自定义面试时间（选择任意日期、时间与时长）**"},
                {
                    "tag": "form",
                    "name": "interview_schedule_form",
                    "direction": "vertical",
                    "elements": [
                        {
                            "tag": "picker_datetime",
                            "name": "start_datetime",
                            "required": True,
                            "initial_datetime": default_dt,
                            "placeholder": {"tag": "plain_text", "content": "选择面试开始日期与时间"},
                        },
                        {
                            "tag": "select_static",
                            "name": "duration_minutes",
                            "initial_option": "60",
                            "placeholder": {"tag": "plain_text", "content": "选择面试时长"},
                            "options": [
                                {"text": {"tag": "plain_text", "content": "45 分钟"}, "value": "45"},
                                {"text": {"tag": "plain_text", "content": "60 分钟（推荐）"}, "value": "60"},
                                {"text": {"tag": "plain_text", "content": "90 分钟"}, "value": "90"},
                            ],
                        },
                        {
                            "tag": "button",
                            "name": "submit_schedule_btn",
                            "text": {"tag": "plain_text", "content": "🎥 确认时间并预定飞书会议"},
                            "type": "primary",
                            "width": "fill",
                            "form_action_type": "submit",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": "book_interview_meeting",
                                        "candidate_id": candidate.id,
                                        "candidate_name": candidate.name,
                                        "mode": "form",
                                    },
                                }
                            ],
                        },
                    ],
                },
                {
                    "tag": "markdown",
                    "content": f"<font color='grey'>也可直接私聊回复「帮我约明天下午3点和 {candidate.name} 面试」由 AI 助手代约 · 候选人ID: {candidate.id}</font>",
                },
            ]
        )

    card = {
        "schema": "2.0",
        "config": {"update_multi": True, "wide_screen_mode": True},
        "header": {
            "template": "blue",
            "title": {
                "tag": "plain_text",
                "content": f"📅 预约飞书面试会议 · {candidate.name}",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"应聘岗位：{jd.title} ｜ AI 初筛 {candidate.overall_score:.1f} / 10",
            },
        },
        "body": {"elements": elements},
    }
    return {"msg_type": "interactive", "card": card}


def build_interview_booked_card(
    candidate: Candidate,
    jd: JobDescription,
    booking: dict[str, Any],
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 confirmation card displaying the generated Feishu VC meeting URL & copyable invite."""
    start_time = str(booking.get("start_time") or "")
    end_time = str(booking.get("end_time") or "")
    vc_url = str(booking.get("vc_url") or "").strip()
    app_link = str(booking.get("app_link") or "").strip()
    doc_url = str(booking.get("doc_url") or candidate.feishu_doc_url or "").strip()
    resume_url = str(booking.get("resume_url") or getattr(candidate, "feishu_resume_url", "") or "").strip()
    meeting_no = _format_vc_meeting_no(vc_url)
    invited_ok = bool(booking.get("invited_ok"))
    status_label = PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)

    vc_md = (
        f"[点击进入飞书会议]({vc_url})" + (f"\n会议号：`{meeting_no}`" if meeting_no else "")
        if vc_url
        else "演示模式（接入真实飞书应用后自动生成会议链接）"
    )
    invite_lines = [
        f"【面试邀请】{candidate.name} 您好！诚邀您参加「{jd.title}」线上面试。",
        f"• 面试时间：{start_time} ~ {end_time}（北京时间）",
        "• 面试方式：飞书视频会议",
    ]
    if vc_url:
        invite_lines.append(f"• 入会链接：{vc_url}" + (f"（会议号：{meeting_no}）" if meeting_no else ""))
    invite_lines.append("请提前 5 分钟点击链接入会，期待与您交流！")
    invite_text = "\n".join(invite_lines)

    action_row: list[dict[str, Any]] = []
    if vc_url.startswith(("http://", "https://")):
        action_row.append(_make_url_button("🎥 一键进入飞书会议", vc_url, btn_type="primary"))
    if app_link.startswith(("http://", "https://")):
        action_row.append(_make_url_button("📅 查看飞书日程", app_link, btn_type="default"))

    doc_row: list[dict[str, Any]] = []
    if resume_url.startswith(("http://", "https://")):
        doc_row.append(_make_url_button("📎 查看简历原件", resume_url, btn_type="default"))
    if doc_url.startswith(("http://", "https://")):
        doc_btn_label = "📄 打开AI初面文字稿与复试题" if booking.get("doc_is_round2_transcript") else "📄 打开五段式云文档题本"
        doc_row.append(_make_url_button(doc_btn_label, doc_url, btn_type="default"))
    elif booking.get("enrichment_deferred"):
        vc_md += "\n题本正在生成，稍后发送到本会话。"

    elements: list[dict[str, Any]] = [
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "background_style": "grey",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": (
                                f"**面试时间**\n{start_time} ~ {end_time}\n\n"
                                f"**日历同步**\n{'✅ 已发送邀请至你的飞书日历' if invited_ok else '✅ 已写入招聘专用日历'}"
                            ),
                        }
                    ],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": f"**飞书视频会议**\n{vc_md}\n\n**当前流程状态**\n{status_label}",
                        }
                    ],
                },
            ],
        },
        {"tag": "hr"},
        {
            "tag": "markdown",
            "content": (
                (f"**🔗 飞书会议链接**：[{vc_url}]({vc_url})\n\n" if vc_url else "")
                + f"**📋 可直接复制发给候选人的邀请话术**\n```\n{invite_text}\n```"
            ),
        },
    ]

    if action_row or doc_row:
        elements.append({"tag": "hr"})
    if action_row:
        elements.append(_wrap_buttons_row(action_row))
    if doc_row:
        elements.append(_wrap_buttons_row(doc_row))

    elements.append(
        {
            "tag": "markdown",
            "content": f"<font color='grey'>由 HirePilot AI 自动预定飞书视频会议与日程 · 候选人ID: {candidate.id}</font>",
        }
    )

    card = {
        "schema": "2.0",
        "config": {"update_multi": True, "wide_screen_mode": True},
        "header": {
            "template": "green",
            "title": {
                "tag": "plain_text",
                "content": f"🎥 飞书面试会议已预定成功 · {candidate.name}",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"应聘岗位：{jd.title} ｜ {start_time} ~ {end_time}",
            },
        },
        "body": {"elements": elements},
    }
    return {"msg_type": "interactive", "card": card}


def build_ai_interview_invite_card(
    candidate: Candidate,
    jd: JobDescription,
    *,
    session: InterviewSession,
    invite_url: str,
    invitation_text: str,
) -> dict[str, Any]:
    """Build Feishu Card JSON 2.0 delivering an isolated candidate AI First-Round Interview invite link."""
    primary_buttons: list[dict[str, Any]] = []
    if invite_url.startswith(("http://", "https://")):
        primary_buttons.append(_make_url_button("🔗 预览候选人 AI 面试间", invite_url, btn_type="primary"))
    doc_buttons: list[dict[str, Any]] = []
    if getattr(candidate, "feishu_resume_url", "") and str(candidate.feishu_resume_url).startswith(("http://", "https://")):
        doc_buttons.append(_make_url_button("📎 查看简历原件", candidate.feishu_resume_url, btn_type="default"))
    if candidate.feishu_doc_url:
        doc_buttons.append(_make_url_button("📄 打开五段式题本", candidate.feishu_doc_url, btn_type="default"))

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": (
                f"已为 **{candidate.name}** 创建专属 **AI 初面语音面试间**（面试官：{session.persona_name} · 共 {session.max_turns} 轮五段式友好初筛）。\n"
                f"候选人点开下方链接即可独立完成语音/文字初面（**完全隔离 HR 后台与内部评分**）；"
                f"面完提交后，系统将**自动生成 5 维初面评估报告并推送回你的飞书私聊**，同步更新多维表格！"
            ),
        },
        {"tag": "hr"},
        {
            "tag": "markdown",
            "content": (
                f"**🔗 候选人专属链接**：[{invite_url}]({invite_url})\n\n"
                f"**📋 可直接复制发给候选人的 AI 初面邀请话术**\n"
                f"```\n{invitation_text}\n```"
            ),
        },
    ]
    if primary_buttons or doc_buttons:
        elements.append({"tag": "hr"})
    if primary_buttons:
        elements.extend(_wrap_buttons_rows(primary_buttons, max_per_row=1))
    if doc_buttons:
        elements.extend(_wrap_buttons_rows(doc_buttons, max_per_row=2))
    elements.append(
        {
            "tag": "markdown",
            "content": f"<font color='grey'>由 HirePilot AI 生成专属初面链接 · 会话ID: {session.id}</font>",
        }
    )

    card = {
        "schema": "2.0",
        "config": {"update_multi": True, "wide_screen_mode": True},
        "header": {
            "template": "indigo",
            "title": {
                "tag": "plain_text",
                "content": f"🤖 AI 初面邀请已生成 · {candidate.name}",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"应聘岗位：{jd.title} ｜ {session.persona_name} · {session.max_turns} 轮五段式初面",
            },
        },
        "body": {"elements": elements},
    }
    return {"msg_type": "interactive", "card": card}


# ============================================================
# 3. Direct Enterprise App IM, Bot Discovery & File Download APIs
# ============================================================

def list_bot_chats() -> dict[str, Any]:
    """List real Feishu group chats the Enterprise App Bot has joined."""
    if not settings.is_feishu_app_configured:
        return {
            "ok": True,
            "mode": "sandbox",
            "items": [],
            "message": "尚未配置 FEISHU_APP_ID / FEISHU_APP_SECRET，请先在设置页或 .env 填入企业自建应用凭证。",
        }
    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=10.0) as client:
            r = client.get(
                "https://open.feishu.cn/open-apis/im/v1/chats",
                headers=headers,
                params={"page_size": 50},
            )
            data = r.json()
            if data.get("code") != 0:
                return {"ok": False, "mode": "live", "items": [], "message": f"获取群列表失败: {data.get('msg') or data}"}
            raw_items = (data.get("data") or {}).get("items") or []
            chats = [
                {
                    "chat_id": str(item.get("chat_id", "")),
                    "name": str(item.get("name") or "未命名飞书群"),
                    "description": str(item.get("description") or ""),
                    "chat_status": str(item.get("chat_status") or ""),
                }
                for item in raw_items
                if item.get("chat_id")
            ]
            return {
                "ok": True,
                "mode": "live",
                "items": chats,
                "message": f"已拉取机器人所在的 {len(chats)} 个真实飞书群",
            }
    except Exception as exc:
        return {"ok": False, "mode": "live", "items": [], "message": f"获取飞书群列表异常: {exc}"}


def test_feishu_app_connection() -> dict[str, Any]:
    """Verify FEISHU_APP_ID / FEISHU_APP_SECRET, bot activation, and joined chats."""
    if not settings.is_feishu_app_configured:
        return {
            "ok": False,
            "message": "尚未配置 FEISHU_APP_ID 或 FEISHU_APP_SECRET，当前处于飞书交互沙盒模式。",
            "bot_name": "",
            "bot_open_id": "",
            "chats": [],
        }
    started = time.perf_counter()
    try:
        token = _get_tenant_access_token(force_refresh=True)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"}
        bot_name = ""
        bot_open_id = ""
        with _feishu_client(timeout=10.0) as client:
            r_bot = client.get("https://open.feishu.cn/open-apis/bot/v3/info", headers=headers)
            bot_data = r_bot.json()
            if bot_data.get("code") == 0:
                bot_info = bot_data.get("bot") or {}
                bot_name = str(bot_info.get("app_name") or "")
                bot_open_id = str(bot_info.get("open_id") or "")
        chats_res = list_bot_chats()
        chats = chats_res.get("items") or []
        latency = int((time.perf_counter() - started) * 1000)
        return {
            "ok": True,
            "bot_name": bot_name or "飞书企业应用机器人",
            "bot_open_id": bot_open_id,
            "chats": chats,
            "latency_ms": latency,
            "message": (
                f"飞书企业自建应用连接成功！机器人「{bot_name or 'Bot'}」已就绪，"
                f"检测到 {len(chats)} 个已加入群聊（耗时 {latency}ms）。"
            ),
        }
    except Exception as exc:
        return {
            "ok": False,
            "bot_name": "",
            "bot_open_id": "",
            "chats": [],
            "message": f"飞书应用连接失败: {exc}",
        }


def send_im_message(
    receive_id: str,
    *,
    text: str | None = None,
    card: dict[str, Any] | None = None,
    receive_id_type: str = "chat_id",
) -> dict[str, Any]:
    """Send a real text or interactive Card JSON 2.0 message via Enterprise App Bot."""
    if not settings.is_feishu_app_configured:
        return {"ok": False, "error": "未配置飞书企业自建应用凭证"}
    if not receive_id.strip():
        return {"ok": False, "error": "缺少目标会话 receive_id"}

    clean_receive_id = receive_id.strip()
    eff_id_type = receive_id_type
    if eff_id_type == "chat_id" and clean_receive_id.startswith("ou_"):
        eff_id_type = "open_id"

    if card is not None:
        card_body = card.get("card") if "card" in card and "msg_type" in card else card
        body = {
            "receive_id": clean_receive_id,
            "msg_type": "interactive",
            "content": json.dumps(card_body, ensure_ascii=False),
            "uuid": uuid.uuid4().hex,
        }
    else:
        body = {
            "receive_id": clean_receive_id,
            "msg_type": "text",
            "content": json.dumps({"text": text or ""}, ensure_ascii=False),
            "uuid": uuid.uuid4().hex,
        }

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            headers = _feishu_headers()
            with _feishu_client(timeout=20.0) as client:
                r = client.post(
                    f"https://open.feishu.cn/open-apis/im/v1/messages?receive_id_type={eff_id_type}",
                    headers=headers,
                    json=body,
                )
                data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
                ok = r.status_code < 400 and data.get("code") == 0
                msg_id = (data.get("data") or {}).get("message_id", "") if isinstance(data, dict) else ""
                return {"ok": ok, "message_id": str(msg_id or ""), "response": data}
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
        except Exception as exc:
            return {"ok": False, "message_id": "", "response": {"error": str(exc)}}
    return {"ok": False, "message_id": "", "response": {"error": str(last_exc or "timed out")}}


def reply_im_message(
    message_id: str,
    *,
    text: str | None = None,
    card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reply directly to a real Feishu message (`POST /open-apis/im/v1/messages/{message_id}/reply`)."""
    if not settings.is_feishu_app_configured or not message_id.strip():
        return {"ok": False, "message_id": "", "response": {"error": "未配置应用凭证或缺少 message_id"}}

    if card is not None:
        card_body = card.get("card") if "card" in card and "msg_type" in card else card
        body = {
            "msg_type": "interactive",
            "content": json.dumps(card_body, ensure_ascii=False),
            "uuid": uuid.uuid4().hex,
        }
    else:
        body = {
            "msg_type": "text",
            "content": json.dumps({"text": text or ""}, ensure_ascii=False),
            "uuid": uuid.uuid4().hex,
        }

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            headers = _feishu_headers()
            with _feishu_client(timeout=20.0) as client:
                r = client.post(
                    f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id.strip()}/reply",
                    headers=headers,
                    json=body,
                )
                data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
                ok = r.status_code < 400 and data.get("code") == 0
                reply_id = (data.get("data") or {}).get("message_id", "") if isinstance(data, dict) else ""
                return {"ok": ok, "message_id": str(reply_id or ""), "response": data}
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
        except Exception as exc:
            return {"ok": False, "message_id": "", "response": {"error": str(exc)}}
    return {"ok": False, "message_id": "", "response": {"error": str(last_exc or "timed out")}}


def patch_im_card(message_id: str, card: dict[str, Any]) -> dict[str, Any]:
    """Update an already-sent interactive card asynchronously via `PATCH /open-apis/im/v1/messages/{message_id}`."""
    if not settings.is_feishu_app_configured or not message_id.strip():
        return {"ok": False, "response": {"error": "未配置应用凭证或缺少 message_id"}}
    card_body = card.get("card") if "card" in card and "msg_type" in card else card
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            headers = _feishu_headers()
            with _feishu_client(timeout=20.0) as client:
                r = client.patch(
                    f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id.strip()}",
                    headers=headers,
                    json={"content": json.dumps(card_body, ensure_ascii=False)},
                )
                data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
                return {"ok": r.status_code < 400 and data.get("code") == 0, "response": data}
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
        except Exception as exc:
            return {"ok": False, "response": {"error": str(exc)}}
    return {"ok": False, "response": {"error": str(last_exc or "timed out")}}


def download_im_file(message_id: str, file_key: str) -> bytes:
    """Download a PDF/DOCX/TXT resume file dropped into a Feishu group or bot DM."""
    headers = {"Authorization": f"Bearer {_get_tenant_access_token()}"}
    url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id.strip()}/resources/{file_key.strip()}"
    with _feishu_client(timeout=30.0) as client:
        r = client.get(url, headers=headers, params={"type": "file"})
        if r.status_code >= 400:
            raise RuntimeError(f"下载飞书消息文件失败 ({r.status_code}): {r.text[:240]}")
        content_type = r.headers.get("content-type", "")
        if "application/json" in content_type and len(r.content) < 2048:
            try:
                err_json = r.json()
                if err_json.get("code", 0) != 0:
                    raise RuntimeError(f"飞书文件下载接口报错: {err_json}")
            except json.JSONDecodeError:
                pass
        return r.content


def _detect_image_mime(raw_bytes: bytes, header_ct: str = "") -> str:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    ct = (header_ct or "").split(";")[0].strip().lower()
    if ct.startswith("image/"):
        return ct
    return "image/jpeg"


def download_im_image(message_id: str, image_key: str) -> tuple[bytes, str]:
    """Download an image dropped into Feishu chat (`type=image`) and return `(raw_bytes, mime_type)`."""
    headers = {"Authorization": f"Bearer {_get_tenant_access_token()}"}
    url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id.strip()}/resources/{image_key.strip()}"
    with _feishu_client(timeout=30.0) as client:
        r = client.get(url, headers=headers, params={"type": "image"})
        if r.status_code >= 400:
            raise RuntimeError(f"下载飞书图片失败 ({r.status_code}): {r.text[:240]}")
        content_type = r.headers.get("content-type", "")
        if "application/json" in content_type and len(r.content) < 2048:
            try:
                err_json = r.json()
                if err_json.get("code", 0) != 0:
                    raise RuntimeError(f"飞书图片下载接口报错: {err_json}")
            except json.JSONDecodeError:
                pass
        if not r.content:
            raise RuntimeError("下载到的飞书图片内容为空")
        if len(r.content) > 12 * 1024 * 1024:
            raise RuntimeError("图片体积超过 12MB，请压缩后重新发送")
        return r.content, _detect_image_mime(r.content, content_type)


def push_interactive_card(
    db: Session,
    *,
    event_type: str,
    title: str,
    candidate_id: str,
    payload: dict[str, Any],
    session_id: str = "",
    chat_id: str = "",
) -> FeishuEventLog:
    """Push interactive Card JSON 2.0 via Enterprise App Bot (preferred, supports real callbacks),
    Custom Bot Webhook (fallback), or Interactive Sandbox."""
    target_chat = (chat_id or settings.feishu_default_chat_id or "").strip()
    mode = "simulated"
    channel = "sandbox"
    status = "success"
    external_id = ""
    resp_data: dict[str, Any] = {}

    if settings.is_feishu_app_configured and target_chat:
        # Priority 1: Enterprise App Bot (IM v1) -> supports REAL clickable button callbacks!
        mode = "live"
        channel = "app_bot"
        send_res = send_im_message(target_chat, card=payload, receive_id_type="chat_id")
        resp_data = dict(send_res.get("response") or {})
        resp_data["channel"] = "app_bot"
        resp_data["chat_id"] = target_chat
        external_id = str(send_res.get("message_id") or "")
        if not send_res["ok"]:
            status = "failed"
    elif settings.is_feishu_webhook_configured:
        # Priority 2: Custom Bot Webhook (note: Feishu Webhook cards do NOT trigger callbacks)
        mode = "live"
        channel = "webhook"
        outbound = dict(payload)
        if settings.feishu_webhook_secret.strip():
            ts = str(int(time.time()))
            outbound["timestamp"] = ts
            outbound["sign"] = _sign_webhook(ts, settings.feishu_webhook_secret.strip())
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.post(settings.feishu_webhook_url.strip(), json=outbound)
                resp_data = (
                    r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
                )
                resp_data["channel"] = "webhook"
                resp_data["callback_note"] = "自定义群机器人 Webhook 仅支持展示，需使用企业自建应用机器人+群ID才支持按钮真实回调"
                if r.status_code >= 400 or resp_data.get("code", 0) != 0:
                    status = "failed"
        except Exception as exc:
            status = "failed"
            resp_data = {"channel": "webhook", "error": str(exc)}
    else:
        resp_data = {
            "code": 0,
            "channel": "sandbox",
            "msg": "Simulated Feishu Card JSON 2.0 delivered (configure FEISHU_APP_ID/SECRET + FEISHU_DEFAULT_CHAT_ID for live App Bot callbacks)",
            "sandbox_interactive": True,
        }

    log = FeishuEventLog(
        event_type=event_type,
        direction="outbound",
        mode=mode,
        candidate_id=candidate_id,
        session_id=session_id,
        external_id=external_id,
        title=title if channel != "app_bot" else f"{title} [应用机器人]",
        status=status,
        payload_json=json.dumps(payload, ensure_ascii=False),
        response_json=json.dumps(resp_data, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


# ============================================================
# 4. Feishu Cloud Doc (Docx v1) Open API Workbook Creation
# ============================================================

def _strip_table_merge_info(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip read-only `merge_info` from converted table blocks per Feishu Docx API requirement."""
    cleaned: list[dict[str, Any]] = []
    for blk in blocks:
        item = dict(blk)
        if isinstance(item.get("table"), dict):
            tbl = dict(item["table"])
            if isinstance(tbl.get("property"), dict):
                prop = dict(tbl["property"])
                prop.pop("merge_info", None)
                tbl["property"] = prop
            item["table"] = tbl
        cleaned.append(item)
    return cleaned


def _markdown_to_plain_docx_blocks(markdown_text: str) -> list[dict[str, Any]]:
    """Deterministic fallback converter producing valid Feishu Docx heading/bullet/text blocks (cleanly renders Markdown tables)."""
    blocks: list[dict[str, Any]] = []
    table_headers: list[str] = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            table_headers = []
            continue
        plain = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        plain = re.sub(r"_(.+?)_", r"\1", plain)

        # Cleanly degrade Markdown pipe tables into scannable structured bullets (never print raw `| :--- |`!)
        if plain.startswith("|") and plain.endswith("|"):
            cells = [c.strip() for c in plain.strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
                continue
            if not table_headers:
                table_headers = cells
                continue
            if len(cells) >= 2:
                head = cells[0]
                rest_parts = []
                for idx_c, val in enumerate(cells[1:], start=1):
                    if not val or val == "-":
                        continue
                    col_lbl = table_headers[idx_c] if idx_c < len(table_headers) else ""
                    rest_parts.append(f"{col_lbl}：{val}" if col_lbl and idx_c >= 3 else val)
                formatted = f"{head} ｜ " + " ｜ ".join(rest_parts) if rest_parts else head
                blocks.append({"block_type": 12, "bullet": {"elements": [{"text_run": {"content": formatted}}]}})
            continue

        table_headers = []
        if plain.startswith("### "):
            blocks.append({"block_type": 5, "heading3": {"elements": [{"text_run": {"content": plain[4:].strip()}}]}})
        elif plain.startswith("## "):
            blocks.append({"block_type": 4, "heading2": {"elements": [{"text_run": {"content": plain[3:].strip()}}]}})
        elif plain.startswith("# "):
            blocks.append({"block_type": 3, "heading1": {"elements": [{"text_run": {"content": plain[2:].strip()}}]}})
        elif plain.startswith(("- ", "• ", "* ")):
            blocks.append({"block_type": 12, "bullet": {"elements": [{"text_run": {"content": plain[2:].strip()}}]}})
        elif plain.startswith("> "):
            blocks.append({"block_type": 2, "text": {"elements": [{"text_run": {"content": plain[2:].strip()}}]}})
        else:
            blocks.append({"block_type": 2, "text": {"elements": [{"text_run": {"content": plain}}]}})
    return blocks


_DRIVE_ROOT_FOLDER_CACHE: dict[str, str] = {}


def _grant_drive_tenant_permission(
    file_token: str,
    file_type: str = "docx",
    *,
    prefer_readonly: bool = False,
) -> dict[str, Any]:
    """Grant org-wide link sharing so HR/interviewers can open bot-created Docs/Files/Bitables."""
    headers = _feishu_headers()
    url = f"https://open.feishu.cn/open-apis/drive/v1/permissions/{file_token}/public"
    entities = ("tenant_readable", "tenant_editable") if prefer_readonly else ("tenant_editable", "tenant_readable")
    with _feishu_client(timeout=10.0) as client:
        for entity in entities:
            r = client.patch(
                url,
                headers=headers,
                params={"type": file_type},
                json={"external_access_entity": "closed", "link_share_entity": entity},
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code < 400 and data.get("code") == 0:
                return {"ok": True, "link_share_entity": entity}
        return {"ok": False, "detail": "未能自动设置组织链接权限，请在应用权限中勾选 drive:drive / docs:permission"}


def upload_resume_bytes_to_feishu_drive(file_name: str, raw_bytes: bytes) -> str:
    """Stateless upload of raw resume PDF/DOCX bytes to Feishu Cloud Drive (safe for parallel pre-upload)."""
    if not raw_bytes or not settings.is_feishu_app_configured:
        return ""
    clean_name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (file_name or "resume.pdf").strip())[:200] or "resume.pdf"
    mime_type, _ = mimetypes.guess_type(clean_name)
    if clean_name.lower().endswith(".pdf"):
        mime_type = "application/pdf"
    elif clean_name.lower().endswith(".docx"):
        mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    mime_type = mime_type or "application/octet-stream"

    try:
        headers = _feishu_headers()
        auth_only = {"Authorization": headers["Authorization"]} if "Authorization" in headers else {}
        app_key = settings.feishu_app_id.strip()
        with _feishu_client(timeout=25.0) as client:
            root_token = _DRIVE_ROOT_FOLDER_CACHE.get(app_key, "")
            if not root_token:
                r_meta = client.get(
                    "https://open.feishu.cn/open-apis/drive/explorer/v2/root_folder/meta",
                    headers=headers,
                )
                meta_data = r_meta.json() if r_meta.headers.get("content-type", "").startswith("application/json") else {}
                root_token = str((meta_data.get("data") or {}).get("token") or "")
                if root_token:
                    _DRIVE_ROOT_FOLDER_CACHE[app_key] = root_token
            if not root_token:
                return ""

            r_up = client.post(
                "https://open.feishu.cn/open-apis/drive/v1/files/upload_all",
                headers=auth_only,
                data={
                    "file_name": clean_name,
                    "parent_type": "explorer",
                    "parent_node": root_token,
                    "size": str(len(raw_bytes)),
                },
                files={"file": (clean_name, raw_bytes, mime_type)},
            )
            up_data = r_up.json() if r_up.headers.get("content-type", "").startswith("application/json") else {}
            if r_up.status_code >= 400 or up_data.get("code") != 0:
                return ""
            payload = up_data.get("data") or {}
            file_token = str(payload.get("file_token") or "").strip()
            file_url = str(payload.get("url") or "").strip() or (f"https://feishu.cn/file/{file_token}" if file_token else "")
            if not file_token or not file_url:
                return ""

        _grant_drive_tenant_permission(file_token, file_type="file", prefer_readonly=True)
        return file_url
    except Exception:
        return ""


def ensure_candidate_feishu_resume_url(db: Session, candidate: Candidate) -> str:
    """Upload candidate's original resume PDF/DOCX to Feishu Cloud Drive once and return a direct preview URL.

    Opens natively inside Feishu Desktop & Mobile (`https://<tenant>.feishu.cn/file/<file_token>`).
    Never raises so card delivery and doc generation cannot be blocked by transient Drive errors.
    """
    existing = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    if existing.startswith(("http://", "https://")):
        return existing
    if not settings.is_feishu_app_configured:
        return ""

    resolved = _resolve_candidate_resume_bytes(candidate)
    if not resolved:
        return ""
    raw_fname, raw_bytes = resolved
    clean_cand = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (candidate.name or "候选人").strip()) or "候选人"
    file_name = raw_fname if clean_cand in raw_fname else f"{clean_cand}_{raw_fname}"
    file_url = upload_resume_bytes_to_feishu_drive(file_name[:200], raw_bytes)
    if not file_url:
        return ""
    candidate.feishu_resume_url = file_url
    db.commit()
    db.refresh(candidate)
    return file_url


def _pack_docx_markdown_chunks(markdown_content: str, max_chars: int = 3200) -> list[list[str]]:
    """Split markdown on section headings and pack consecutive sections into ~3.2KB batches to cut Docx HTTP round-trips."""
    sections = [s.strip() for s in re.split(r"\n(?=## |### |#### Q)", markdown_content) if s.strip()]
    if not sections:
        return []
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for sec in sections:
        sec_len = len(sec)
        if cur and (cur_len + sec_len + 2) > max_chars:
            groups.append(cur)
            cur = [sec]
            cur_len = sec_len
        else:
            cur.append(sec)
            cur_len += sec_len + (2 if cur_len else 0)
    if cur:
        groups.append(cur)
    return groups


def _insert_docx_markdown_piece(
    client: httpx.Client,
    headers: dict[str, str],
    document_id: str,
    md_piece: str,
) -> tuple[bool, int]:
    """Convert one markdown chunk via `blocks/convert` and insert into Docx root; returns `(ok, written_blocks)`."""
    r_conv = client.post(
        "https://open.feishu.cn/open-apis/docx/v1/documents/blocks/convert",
        headers=headers,
        json={"content_type": "markdown", "content": md_piece},
    )
    conv_data = r_conv.json() if r_conv.headers.get("content-type", "").startswith("application/json") else {}
    first_ids = (conv_data.get("data") or {}).get("first_level_block_ids") or []
    raw_blocks = (conv_data.get("data") or {}).get("blocks") or []
    if r_conv.status_code < 400 and conv_data.get("code") == 0 and first_ids and raw_blocks:
        clean_blocks = _strip_table_merge_info(raw_blocks)
        r_ins = client.post(
            f"https://open.feishu.cn/open-apis/docx/v1/documents/{document_id}/blocks/{document_id}/descendant",
            headers=headers,
            json={"children_id": first_ids, "descendants": clean_blocks, "index": -1},
        )
        ins_data = r_ins.json() if r_ins.headers.get("content-type", "").startswith("application/json") else {}
        if r_ins.status_code < 400 and ins_data.get("code") == 0:
            return True, len(first_ids)
    return False, 0


def create_custom_feishu_doc_via_openapi(
    db: Session,
    *,
    title: str,
    markdown_content: str,
    candidate: Candidate | None = None,
    jd: JobDescription | None = None,
    doc_kind: str = "report",
    save_as_candidate_doc: bool = False,
    folder_token: str = "",
    sync_bitable: bool = False,
    notify_chat: bool = False,
    chat_id: str = "",
) -> dict[str, Any]:
    """Create any formatted Feishu Cloud Doc (interview guide, decision packet, or pipeline summary) via `docx/v1`."""
    cand_id = candidate.id if candidate else ""
    label_name = candidate.name if candidate else (jd.title if jd else "全局招聘")

    if not settings.is_feishu_app_configured:
        log = FeishuEventLog(
            event_type="feishu_doc",
            direction="outbound",
            mode="simulated",
            candidate_id=cand_id,
            title=f"飞书云文档预览({doc_kind}) · {label_name} [沙盒模式]",
            status="dry_run",
            payload_json=json.dumps({"title": title, "doc_kind": doc_kind, "chars": len(markdown_content)}, ensure_ascii=False),
            response_json=json.dumps({"preview_only": True}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "simulated",
            "executed_live": False,
            "doc_kind": doc_kind,
            "title": title,
            "doc_url": (candidate.feishu_doc_url or None) if (candidate and save_as_candidate_doc) else None,
            "doc_token": (candidate.feishu_doc_token or None) if (candidate and save_as_candidate_doc) else None,
            "markdown_preview": markdown_content,
            "permission_status": "sandbox",
            "message": "未配置 FEISHU_APP_ID / FEISHU_APP_SECRET，已生成云文档 Markdown 预览（未创建真实云文档）",
            "log_id": log.id,
        }

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=20.0) as client:
            create_body: dict[str, Any] = {"title": title}
            if folder_token.strip():
                create_body["folder_token"] = folder_token.strip()
            r_doc = client.post(
                "https://open.feishu.cn/open-apis/docx/v1/documents",
                headers=headers,
                json=create_body,
            )
            doc_resp = r_doc.json()
            if r_doc.status_code >= 400 or doc_resp.get("code") != 0:
                raise RuntimeError(f"创建云文档失败: {doc_resp}")
            document_id = str((doc_resp.get("data") or {}).get("document", {}).get("document_id") or "")
            if not document_id:
                raise RuntimeError(f"飞书未返回 document_id: {doc_resp}")

            chunk_groups = _pack_docx_markdown_chunks(markdown_content, max_chars=3200)
            written_blocks = 0
            for group in chunk_groups:
                packed_md = "\n\n".join(group)
                ok_chunk, added = _insert_docx_markdown_piece(client, headers, document_id, packed_md)
                if ok_chunk:
                    written_blocks += added
                    continue
                # Fallback per section if a batched convert/descendant hit Feishu table/block limits
                for sec in group:
                    ok_sec = False
                    if len(group) > 1:
                        ok_sec, sec_added = _insert_docx_markdown_piece(client, headers, document_id, sec)
                        if ok_sec:
                            written_blocks += sec_added
                    if not ok_sec:
                        plain_blocks = _markdown_to_plain_docx_blocks(sec)
                        for i in range(0, len(plain_blocks), 40):
                            batch = plain_blocks[i : i + 40]
                            r_fb = client.post(
                                f"https://open.feishu.cn/open-apis/docx/v1/documents/{document_id}/blocks/{document_id}/children",
                                headers=headers,
                                json={"children": batch, "index": -1},
                            )
                            fb_data = r_fb.json() if r_fb.headers.get("content-type", "").startswith("application/json") else {}
                            if r_fb.status_code < 400 and fb_data.get("code") == 0:
                                written_blocks += len(batch)

        perm_res = _grant_drive_tenant_permission(document_id, file_type="docx")
        doc_url = f"https://feishu.cn/docx/{document_id}"

        if candidate is not None and save_as_candidate_doc:
            candidate.feishu_doc_url = doc_url
            candidate.feishu_doc_token = document_id

        log = FeishuEventLog(
            event_type="feishu_doc",
            direction="outbound",
            mode="live",
            candidate_id=cand_id,
            external_id=document_id,
            title=f"创建飞书云文档成功({doc_kind}) · {label_name}",
            status="success",
            payload_json=json.dumps({"title": title, "doc_kind": doc_kind, "written_blocks": written_blocks}, ensure_ascii=False),
            response_json=json.dumps(
                {"doc_url": doc_url, "doc_token": document_id, "permission": perm_res},
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()
        if candidate is not None:
            db.refresh(candidate)

        if sync_bitable and candidate is not None and jd is not None and settings.is_feishu_bitable_configured:
            sync_candidate_to_bitable(db, candidate, jd, reason="生成云文档题本")

        target_chat = (chat_id or settings.feishu_default_chat_id or "").strip()
        if notify_chat and target_chat:
            send_im_message(
                target_chat,
                text=(
                    f"📄【HirePilot 飞书云文档已生成】\n"
                    f"• 文档标题：{title}\n"
                    f"• 飞书云文档链接：{doc_url}"
                ),
            )

        return {
            "ok": True,
            "mode": "live",
            "executed_live": True,
            "doc_kind": doc_kind,
            "title": title,
            "doc_url": doc_url,
            "doc_token": document_id,
            "written_blocks": written_blocks,
            "permission_status": perm_res.get("link_share_entity") or "default",
            "markdown_preview": markdown_content,
            "message": f"飞书云文档创建成功（写入 {written_blocks} 个排版块）：{doc_url}",
            "log_id": log.id,
        }
    except Exception as exc:
        log = FeishuEventLog(
            event_type="feishu_doc",
            direction="outbound",
            mode="live",
            candidate_id=cand_id,
            title=f"创建飞书云文档失败({doc_kind}) · {label_name}",
            status="failed",
            payload_json=json.dumps({"title": title, "doc_kind": doc_kind}, ensure_ascii=False),
            response_json=json.dumps({"error": str(exc)}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "executed_live": False,
            "doc_kind": doc_kind,
            "title": title,
            "doc_url": None,
            "doc_token": None,
            "markdown_preview": markdown_content,
            "message": f"创建飞书云文档失败: {exc}",
            "log_id": log.id,
        }


def create_feishu_doc_via_openapi(
    db: Session,
    *,
    candidate: Candidate,
    jd: JobDescription,
    folder_token: str = "",
    sync_bitable: bool = True,
    notify_chat: bool = False,
    chat_id: str = "",
) -> dict[str, Any]:
    """Create a real Feishu Cloud Doc 5-stage interview workbook directly via Open API (`docx/v1`)."""
    try:
        from backend.services.feishu_ws import ensure_candidate_questions_ready

        ensure_candidate_questions_ready(db, candidate.id)
        db.refresh(candidate)
    except Exception:
        pass
    ensure_candidate_feishu_resume_url(db, candidate)
    title = f"五段式初面题本 · {candidate.name}（{jd.title} · {candidate.overall_score:.1f}/10）"
    markdown_content = build_interview_guide_markdown(candidate, jd)
    return create_custom_feishu_doc_via_openapi(
        db,
        title=title,
        markdown_content=markdown_content,
        candidate=candidate,
        jd=jd,
        doc_kind="interview_guide",
        save_as_candidate_doc=True,
        folder_token=folder_token,
        sync_bitable=sync_bitable,
        notify_chat=notify_chat,
        chat_id=chat_id,
    )


def create_feishu_transcript_doc_via_openapi(
    db: Session,
    *,
    session: InterviewSession,
    candidate: Candidate,
    jd: JobDescription | None,
    folder_token: str = "",
    sync_bitable: bool = True,
    notify_chat: bool = False,
    chat_id: str = "",
) -> dict[str, Any]:
    """Create a dedicated Feishu Cloud Doc containing the full verbatim AI interview transcript & report."""
    ensure_candidate_feishu_resume_url(db, candidate)
    jd_title = jd.title if jd else session.jd_id
    score_tag = f"{session.overall_score:.1f}/10" if session.overall_score else "待复核"
    title = f"AI初面完整文字稿 · {candidate.name}（{jd_title} · {score_tag}）"
    markdown_content = build_interview_transcript_markdown(session, candidate, jd)
    res = create_custom_feishu_doc_via_openapi(
        db,
        title=title,
        markdown_content=markdown_content,
        candidate=candidate,
        jd=jd,
        doc_kind="interview_transcript",
        save_as_candidate_doc=False,
        folder_token=folder_token,
        sync_bitable=False,
        notify_chat=notify_chat,
        chat_id=chat_id,
    )
    if res.get("ok") and res.get("doc_url"):
        session.transcript_doc_url = str(res["doc_url"])
        session.transcript_doc_token = str(res.get("document_id") or "")
        db.commit()
        db.refresh(session)
        if sync_bitable:
            schedule_live_bitable_upsert([candidate.id], reason="生成面试文字稿云文档")
    return res


# ============================================================
# 5. Feishu Bitable Auto-Bootstrap & Live In-Place ATS Maintenance
# ============================================================

def _bitable_text_val(raw: Any) -> str:
    """Normalize Feishu Bitable record field values (plain str, rich-text segments, dict, or number) to str."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, (int, float)):
        return str(raw).strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for seg in raw:
            if isinstance(seg, dict):
                txt = seg.get("text") or seg.get("name") or seg.get("link") or ""
                if txt:
                    parts.append(str(txt))
            elif seg is not None:
                parts.append(str(seg))
        return "".join(parts).strip()
    if isinstance(raw, dict):
        return str(raw.get("text") or raw.get("link") or raw.get("name") or "").strip()
    return str(raw).strip()


def _is_bitable_record_not_found(status_code: int, resp_data: dict[str, Any]) -> bool:
    code = resp_data.get("code")
    msg = str(resp_data.get("msg") or "")
    return status_code == 404 or code in {1254043, 1254040} or "RecordIdNotFound" in msg


def _is_real_bitable_record_id(record_id: str | None) -> bool:
    clean = (record_id or "").strip()
    return bool(clean) and not clean.startswith("sim_")


def _resolve_candidate_resume_bytes(candidate: Candidate) -> tuple[str, bytes] | None:
    """Resolve the candidate's original resume file bytes (PDF/DOCX/TXT) for Feishu Bitable attachment preview."""
    from backend.services.sample_data import SAMPLE_RESUME_DIR

    max_bytes = 20 * 1024 * 1024  # Feishu drive/v1/medias/upload_all limit (20MB)
    upload_root = Path(settings.upload_dir)
    if upload_root.exists():
        for match in sorted(upload_root.glob(f"{candidate.id}__*")):
            if match.is_file():
                try:
                    raw = match.read_bytes()
                    if 0 < len(raw) <= max_bytes:
                        fname = Path(candidate.source_filename or match.name).name
                        return fname[:200], raw
                except Exception:
                    pass

    if candidate.source_filename:
        safe_name = Path(candidate.source_filename).name
        try:
            sample_path = (SAMPLE_RESUME_DIR / safe_name).resolve()
            sample_path.relative_to(SAMPLE_RESUME_DIR.resolve())
            if sample_path.is_file():
                raw = sample_path.read_bytes()
                if 0 < len(raw) <= max_bytes:
                    return safe_name[:200], raw
        except Exception:
            pass

    if (candidate.raw_text or "").strip():
        raw = candidate.raw_text.encode("utf-8")
        if 0 < len(raw) <= max_bytes:
            clean_name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", candidate.name or "候选人").strip() or "候选人"
            return f"{clean_name[:60]}_简历原文.txt", raw
    return None


def _ensure_candidate_bitable_attachment(
    client: httpx.Client,
    headers: dict[str, str],
    app_token: str,
    candidate: Candidate,
) -> tuple[str, bool]:
    """Upload candidate's resume file to Feishu Bitable (`drive/v1/medias/upload_all`) once per Base and cache token.

    Returns `(file_token, uploaded_now)`. Never raises so Bitable record sync cannot be blocked by media upload errors.
    """
    prefix = f"{app_token}:"
    stored = (candidate.feishu_file_token or "").strip()
    if stored.startswith(prefix) and len(stored) > len(prefix):
        return stored[len(prefix) :], False

    resolved = _resolve_candidate_resume_bytes(candidate)
    if not resolved:
        return "", False
    file_name, raw_bytes = resolved
    mime_type, _ = mimetypes.guess_type(file_name)
    if file_name.lower().endswith(".pdf"):
        mime_type = "application/pdf"
    elif file_name.lower().endswith(".docx"):
        mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    mime_type = mime_type or "application/octet-stream"

    auth_only_headers = {"Authorization": headers["Authorization"]} if "Authorization" in headers else {}
    try:
        r = client.post(
            "https://open.feishu.cn/open-apis/drive/v1/medias/upload_all",
            headers=auth_only_headers,
            data={
                "file_name": file_name,
                "parent_type": "bitable_file",
                "parent_node": app_token,
                "size": str(len(raw_bytes)),
            },
            files={"file": (file_name, raw_bytes, mime_type)},
        )
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code < 400 and data.get("code") == 0:
            ft = str((data.get("data") or {}).get("file_token") or "").strip()
            if ft:
                candidate.feishu_file_token = f"{prefix}{ft}"
                return ft, True
    except Exception:
        pass
    return "", False


def _build_bitable_fields(
    db: Session,
    candidate: Candidate,
    jd: JobDescription | None,
    *,
    interview_score: float | None = None,
    interview_coverage_status: str | None = None,
    latest_session: InterviewSession | None = None,
    lookup_session: bool = True,
    attachment_file_token: str = "",
) -> dict[str, Any]:
    """Build the unified 21-column ATS payload for single & batch in-place Bitable maintenance."""
    from backend.services.lifecycle import compute_candidate_activity

    eval_data = json.loads(candidate.evaluation_json or "{}")
    act = compute_candidate_activity(candidate)

    sess = latest_session
    if sess is None and lookup_session and interview_score is None and interview_coverage_status is None:
        sess = (
            db.query(InterviewSession)
            .filter(InterviewSession.candidate_id == candidate.id, InterviewSession.status == "completed")
            .order_by(InterviewSession.completed_at.desc())
            .first()
        )

    if interview_score is not None:
        interview_score_text = f"{interview_score:.1f} / 10"
    elif interview_coverage_status in {"partial", "insufficient"}:
        interview_score_text = "证据不足，待补充"
    elif sess is not None:
        rep = json.loads(sess.report_json or "{}")
        cov = rep.get("coverage_status")
        if cov in {"partial", "insufficient"}:
            interview_score_text = "证据不足，待补充"
        else:
            interview_score_text = f"{sess.overall_score:.1f} / 10"
    elif candidate.pipeline_status == "interviewing":
        interview_score_text = "面试进行中"
    else:
        interview_score_text = "待面试"

    hr_score_text = (
        f"{candidate.hr_calibrated_score:.1f} / 10"
        if candidate.hr_calibrated_score is not None
        else "未校准"
    )
    hr_decision_text = (candidate.hr_decision or "").strip() or "待复核"
    hr_note_text = (candidate.hr_note or "").strip() or "—"

    transcript_doc_text = (
        sess.transcript_doc_url
        if (sess is not None and (getattr(sess, "transcript_doc_url", "") or "").strip())
        else ("待生成" if sess is not None else "待面试")
    )

    row_fields: dict[str, Any] = {
        "候选人姓名": candidate.name,
        "应聘岗位": jd.title if jd else "",
        "工作年限": candidate.years_experience,
        "最高学历": candidate.education_level,
        "简历匹配分(0-10)": round(candidate.overall_score, 1),
        "简历匹配分展示": f"{candidate.overall_score:.1f} / 10",
        "证据核验率": f"{int(round(candidate.grounding_rate * 100))}%",
        "AI初筛建议": candidate.recommendation,
        "当前流程状态": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
        "活跃状态": act["activity_label"],
        "核心命中技能": ", ".join(eval_data.get("matched_skills", [])[:8]),
        "核心风险提示": "；".join(r.get("category", "") for r in eval_data.get("red_flags", [])[:3]) or "无",
        "AI模拟面试分(0-10)": interview_score_text,
        "面试题本云文档": candidate.feishu_doc_url or "待生成",
        "面试文字稿云文档": transcript_doc_text,
        "联系方式": f"{candidate.phone} / {candidate.email}".strip(" /"),
        "候选人ID": candidate.id,
        "HR校准分(0-10)": hr_score_text,
        "HR复核结论": hr_decision_text,
        "HR备注": hr_note_text,
        "最近更新时间": _now_cn_str(),
    }
    if attachment_file_token:
        row_fields["简历附件"] = [{"file_token": attachment_file_token}]
    return row_fields


def _list_bitable_records(
    client: httpx.Client,
    headers: dict[str, str],
    app_token: str,
    table_id: str,
) -> list[dict[str, Any]]:
    """Fetch all existing rows from a Feishu Bitable table (paginated up to 10,000 rows)."""
    base_url = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records"
    records: list[dict[str, Any]] = []
    page_token = ""
    for _ in range(20):
        params: dict[str, Any] = {"page_size": 500}
        if page_token:
            params["page_token"] = page_token
        r = client.get(base_url, headers=headers, params=params)
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code >= 400 or data.get("code") != 0:
            break
        payload = data.get("data") or {}
        items = payload.get("items") or []
        if not isinstance(items, list):
            break
        records.extend(items)
        if not payload.get("has_more") or not payload.get("page_token"):
            break
        page_token = str(payload["page_token"])
    return records


def _delete_bitable_records_with_client(
    client: httpx.Client,
    headers: dict[str, str],
    app_token: str,
    table_id: str,
    record_ids: list[str],
) -> int:
    """Batch-delete records from Feishu Bitable (`records/batch_delete`) in chunks of 100."""
    clean_ids = list(dict.fromkeys(rid.strip() for rid in record_ids if _is_real_bitable_record_id(rid)))
    if not clean_ids:
        return 0
    url = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records/batch_delete"
    deleted = 0
    for i in range(0, len(clean_ids), 100):
        batch = clean_ids[i : i + 100]
        r = client.post(url, headers=headers, json={"records": batch})
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code < 400 and data.get("code") == 0:
            deleted += len(batch)
    return deleted


def delete_bitable_records(record_ids: list[str]) -> dict[str, Any]:
    """Delete specified real Feishu Bitable records (e.g., when candidates/JDs are deleted locally)."""
    clean_ids = list(dict.fromkeys(rid.strip() for rid in record_ids if _is_real_bitable_record_id(rid)))
    if not clean_ids or not settings.is_feishu_bitable_configured:
        return {"ok": True, "deleted_count": 0}
    app_token = settings.feishu_bitable_app_token.strip()
    table_id = settings.feishu_bitable_table_id.strip()
    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=20.0) as client:
            deleted = _delete_bitable_records_with_client(client, headers, app_token, table_id, clean_ids)
        return {"ok": True, "deleted_count": deleted}
    except Exception as exc:
        return {"ok": False, "deleted_count": 0, "error": str(exc)}


def _cleanup_unused_default_bitable_fields(
    client: httpx.Client,
    headers: dict[str, str],
    app_token: str,
    table_id: str,
    remote_records: list[dict[str, Any]],
) -> list[str]:
    """Remove empty Feishu starter placeholder columns (单选/日期/附件) safely when completely unused."""
    removed: list[str] = []
    standard_names = {name for name, _ in STANDARD_BITABLE_FIELDS}
    base = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/fields"
    try:
        r_list = client.get(base, headers=headers, params={"page_size": 100})
        data_list = r_list.json() if r_list.headers.get("content-type", "").startswith("application/json") else {}
        if r_list.status_code >= 400 or data_list.get("code") != 0:
            return removed
        items = (data_list.get("data") or {}).get("items") or []
        for item in items:
            fname = str(item.get("field_name") or "")
            fid = str(item.get("field_id") or "")
            if not fid or item.get("is_primary") or fname in standard_names or fname not in _DEFAULT_FEISHU_PLACEHOLDER_FIELDS:
                continue
            # Never remove a column if ANY record has user data in it
            has_value = any(bool(_bitable_text_val((rec.get("fields") or {}).get(fname))) for rec in remote_records)
            if has_value:
                continue
            r_del = client.delete(f"{base}/{fid}", headers=headers)
            del_data = r_del.json() if r_del.headers.get("content-type", "").startswith("application/json") else {}
            if r_del.status_code < 400 and del_data.get("code") == 0:
                removed.append(fname)
    except Exception:
        pass
    return removed


def _is_blank_bitable_record(rec: dict[str, Any]) -> bool:
    """Return True if a remote Bitable record is an unpopulated blank starter row."""
    f = rec.get("fields") or {}
    return not (
        _bitable_text_val(f.get("候选人姓名"))
        or _bitable_text_val(f.get("候选人ID"))
        or _bitable_text_val(f.get("应聘岗位"))
    )


def ensure_bitable_fields(app_token: str, table_id: str, *, rename_default_primary: bool = False) -> dict[str, Any]:
    """Inspect an existing Bitable table and auto-create any missing standard HirePilot ATS columns."""
    headers = _feishu_headers()
    base = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/fields"
    existing_names: set[str] = set()
    created_fields: list[str] = []

    with _feishu_client(timeout=15.0) as client:
        r_list = client.get(base, headers=headers, params={"page_size": 100})
        data_list = r_list.json()
        if r_list.status_code >= 400 or data_list.get("code") != 0:
            raise RuntimeError(f"读取多维表格字段失败: {data_list}")
        items = (data_list.get("data") or {}).get("items") or []
        for item in items:
            if item.get("field_name"):
                existing_names.add(str(item["field_name"]))

        # Rename blank newly-created table's default primary column ("多行文本"/"文本") to "候选人姓名"
        if rename_default_primary and "候选人姓名" not in existing_names:
            primary_item = next(
                (it for it in items if it.get("is_primary") and it.get("field_id")),
                None,
            )
            if primary_item:
                fid = str(primary_item["field_id"])
                r_ren = client.put(
                    f"{base}/{fid}",
                    headers=headers,
                    json={"field_name": "候选人姓名", "type": 1},
                )
                ren_data = r_ren.json() if r_ren.headers.get("content-type", "").startswith("application/json") else {}
                if r_ren.status_code < 400 and ren_data.get("code") == 0:
                    existing_names.add("候选人姓名")
                    created_fields.append("候选人姓名")

        for field_name, field_type in STANDARD_BITABLE_FIELDS:
            if field_name in existing_names:
                continue
            r_add = client.post(
                base,
                headers=headers,
                json={"field_name": field_name, "type": field_type},
            )
            add_data = r_add.json()
            if r_add.status_code < 400 and add_data.get("code") == 0:
                created_fields.append(field_name)
                existing_names.add(field_name)

    _VERIFIED_BITABLES.add((app_token, table_id, len(STANDARD_BITABLE_FIELDS)))
    return {
        "existing_fields": sorted(existing_names),
        "created_fields": created_fields,
    }


def bootstrap_bitable_table(
    db: Session,
    *,
    app_token: str = "",
    table_id: str = "",
    name: str = "HirePilot AI · 智能招聘候选人中枢",
    folder_token: str = "",
) -> dict[str, Any]:
    """One-click create OR initialize/verify a Feishu Bitable with all 19 live-maintained ATS columns."""
    if not settings.is_feishu_app_configured:
        return {
            "ok": False,
            "mode": "sandbox",
            "message": "请先在「飞书协同中心」或「模型与 Prompt」热填入 FEISHU_APP_ID 和 FEISHU_APP_SECRET 后再初始化真实多维表格。",
        }

    target_app = (app_token or settings.feishu_bitable_app_token or "").strip()
    target_table = (table_id or settings.feishu_bitable_table_id or "").strip()
    created_new_app = False

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=20.0) as client:
            if not target_app:
                body: dict[str, Any] = {"name": name.strip() or "HirePilot AI · 智能招聘候选人中枢"}
                if folder_token.strip():
                    body["folder_token"] = folder_token.strip()
                r_app = client.post(
                    "https://open.feishu.cn/open-apis/bitable/v1/apps",
                    headers=headers,
                    json=body,
                )
                app_data = r_app.json()
                if r_app.status_code >= 400 or app_data.get("code") != 0:
                    raise RuntimeError(f"创建飞书多维表格失败: {app_data}")
                app_obj = (app_data.get("data") or {}).get("app") or {}
                target_app = str(app_obj.get("app_token") or "")
                target_table = str(app_obj.get("default_table_id") or "")
                created_new_app = True
                if target_app:
                    _grant_drive_tenant_permission(target_app, file_type="bitable")

            if target_app and not target_table:
                r_tbl = client.get(
                    f"https://open.feishu.cn/open-apis/bitable/v1/apps/{target_app}/tables",
                    headers=headers,
                    params={"page_size": 20},
                )
                tbl_data = r_tbl.json()
                items = (tbl_data.get("data") or {}).get("items") or []
                if items and items[0].get("table_id"):
                    target_table = str(items[0]["table_id"])

        if not target_app or not target_table:
            raise RuntimeError("未能获取有效的 Bitable app_token 或 table_id")

        field_res = ensure_bitable_fields(target_app, target_table, rename_default_primary=created_new_app)

        # Clean up Feishu's blank starter rows & empty placeholder columns ("单选"/"日期"/"附件")
        cleaned_blank_count = 0
        removed_default_fields: list[str] = []
        try:
            with _feishu_client(timeout=20.0) as client:
                remote_recs = _list_bitable_records(client, headers, target_app, target_table)
                blank_ids = [
                    str(r.get("record_id") or "")
                    for r in remote_recs
                    if r.get("record_id") and _is_blank_bitable_record(r)
                ]
                if blank_ids:
                    cleaned_blank_count = _delete_bitable_records_with_client(
                        client, headers, target_app, target_table, blank_ids
                    )
                removed_default_fields = _cleanup_unused_default_bitable_fields(
                    client, headers, target_app, target_table, remote_recs
                )
        except Exception:
            pass

        # Persist in runtime settings AND local .env so HR never has to edit files manually
        settings.feishu_bitable_app_token = target_app
        settings.feishu_bitable_table_id = target_table
        try:
            persist_env_values(
                {
                    "FEISHU_BITABLE_APP_TOKEN": target_app,
                    "FEISHU_BITABLE_TABLE_ID": target_table,
                }
            )
        except Exception:
            pass
        bitable_url = f"https://feishu.cn/base/{target_app}?table={target_table}"

        # Share newly created Bitable URL directly into bound Feishu chat so HR can open & pin it!
        if created_new_app and settings.feishu_default_chat_id.strip():
            send_im_message(
                settings.feishu_default_chat_id.strip(),
                text=(
                    f"📊【HirePilot 飞书多维表格 ATS 中枢已自动创建】\n"
                    f"• 已初始化全部 {len(STANDARD_BITABLE_FIELDS)} 个标准招聘维护字段（含候选人ID主键、0–10匹配分、HR校准、流程状态、云文档题本与最近更新时间）\n"
                    f"• 每次推进/淘汰/面试/校准/删除都会自动原地回写对应行，不重复插行\n"
                    f"• 点击直接打开编辑（组织内已开启可编辑权限）：{bitable_url}"
                ),
            )

        log = FeishuEventLog(
            event_type="bitable_bootstrap",
            direction="outbound",
            mode="live",
            external_id=target_app,
            title=f"{'新建' if created_new_app else '校验升级'}飞书多维表格 · 新增 {len(field_res['created_fields'])} 列",
            status="success",
            payload_json=json.dumps({"app_token": target_app, "table_id": target_table}, ensure_ascii=False),
            response_json=json.dumps(
                {
                    "bitable_url": bitable_url,
                    "cleaned_blank_count": cleaned_blank_count,
                    "removed_default_fields": removed_default_fields,
                    **field_res,
                },
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()

        clean_note = f"，清理 {cleaned_blank_count} 条空白行" if cleaned_blank_count else ""
        return {
            "ok": True,
            "mode": "live",
            "created_new_app": created_new_app,
            "app_token": target_app,
            "table_id": target_table,
            "bitable_url": bitable_url,
            "created_fields": field_res["created_fields"],
            "existing_fields": field_res["existing_fields"],
            "cleaned_blank_count": cleaned_blank_count,
            "removed_default_fields": removed_default_fields,
            "persisted_to_env": True,
            "message": (
                f"{'已新建并初始化' if created_new_app else '已校验并补齐'}飞书多维表格（新增 {len(field_res['created_fields'])} 个标准列{clean_note}），"
                f"已自动热写入本地 .env 持久化！直达链接：{bitable_url}"
            ),
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "live",
            "message": f"初始化飞书多维表格失败: {exc}",
        }


def sync_candidate_to_bitable(
    db: Session,
    candidate: Candidate,
    jd: JobDescription,
    interview_score: float | None = None,
    interview_coverage_status: str | None = None,
    *,
    reason: str = "",
) -> FeishuEventLog:
    """True in-place Upsert into Feishu Bitable (多维表格) — Active Open JDs Only.

    Only candidates belonging to `active` (招聘中) JDs are maintained in the live Bitable.
    If the candidate's JD is paused/closed, any existing Bitable row is cleanly removed while
    retaining all data locally in SQLite.
    """
    if (jd.status or "active") != "active":
        old_rid = (candidate.feishu_record_id or "").strip()
        deleted_remote = False
        if _is_real_bitable_record_id(old_rid) and settings.is_feishu_bitable_configured:
            del_res = delete_bitable_records([old_rid])
            deleted_remote = bool(del_res.get("ok"))
        if old_rid:
            candidate.feishu_record_id = ""
        log = FeishuEventLog(
            event_type="bitable_sync",
            direction="outbound",
            mode="live" if settings.is_feishu_bitable_configured else "simulated",
            candidate_id=candidate.id,
            external_id="",
            title=f"跳过非在招岗位写入 · {candidate.name}（岗位「{jd.title}」已暂停/关闭）",
            status="success",
            payload_json=json.dumps({"jd_id": jd.id, "jd_status": jd.status}, ensure_ascii=False),
            response_json=json.dumps({"skipped_inactive_jd": True, "deleted_remote": deleted_remote}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        db.refresh(log)
        return log

    fields = _build_bitable_fields(
        db,
        candidate,
        jd,
        interview_score=interview_score,
        interview_coverage_status=interview_coverage_status,
    )
    payload = {"fields": fields}

    bootstrap_err = ""
    if settings.is_feishu_app_configured and not settings.is_feishu_bitable_configured:
        boot = bootstrap_bitable_table(db)
        if not boot.get("ok"):
            bootstrap_err = str(boot.get("message") or "自动新建飞书多维表格失败")

    mode = "live" if (settings.is_feishu_bitable_configured or settings.is_feishu_app_configured) else "simulated"
    status = "success"
    op_kind = "updated"
    resp_data: dict[str, Any] = {}

    if mode == "live":
        if bootstrap_err or not settings.is_feishu_bitable_configured:
            status = "failed"
            resp_data = {"error": bootstrap_err or "未完成飞书多维表格初始化，请检查 bitable:app / drive:drive 权限"}
        else:
            app_token = settings.feishu_bitable_app_token.strip()
            table_id = settings.feishu_bitable_table_id.strip()
            try:
                if (app_token, table_id, len(STANDARD_BITABLE_FIELDS)) not in _VERIFIED_BITABLES:
                    try:
                        ensure_bitable_fields(app_token, table_id)
                    except Exception:
                        pass
                headers = _feishu_headers()
                base_url = (
                    f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
                    f"{app_token}/tables/{table_id}/records"
                )
                with _feishu_client(timeout=25.0) as client:
                    ft, _uploaded_now = _ensure_candidate_bitable_attachment(client, headers, app_token, candidate)
                    if ft:
                        fields["简历附件"] = [{"file_token": ft}]
                        payload = {"fields": fields}

                    target_rec_id = candidate.feishu_record_id.strip() if _is_real_bitable_record_id(candidate.feishu_record_id) else ""

                    # Step A: Try direct in-place PUT if we already hold a real Feishu record_id
                    need_lookup_or_create = not bool(target_rec_id)
                    if target_rec_id:
                        last_exc: Exception | None = None
                        r_put = None
                        for attempt in range(2):
                            try:
                                r_put = client.put(f"{base_url}/{target_rec_id}", headers=headers, json=payload)
                                resp_data = r_put.json()
                                last_exc = None
                                break
                            except (httpx.TimeoutException, httpx.TransportError) as exc:
                                last_exc = exc
                                if attempt == 0:
                                    time.sleep(0.6)
                        if last_exc is not None:
                            raise last_exc
                        if r_put is not None and _is_bitable_record_not_found(r_put.status_code, resp_data):
                            # Row was manually removed in Feishu -> self-heal via remote lookup or recreate
                            candidate.feishu_record_id = ""
                            target_rec_id = ""
                            need_lookup_or_create = True
                        else:
                            op_kind = "updated"
                            rec_id = (resp_data.get("data") or {}).get("record", {}).get("record_id")
                            if rec_id:
                                candidate.feishu_record_id = str(rec_id)
                            elif resp_data.get("code", 0) != 0:
                                status = "failed"

                    # Step B: Look up existing row remotely by 候选人ID / (候选人姓名, 应聘岗位) before ever inserting
                    if need_lookup_or_create:
                        matched_rec_id = ""
                        try:
                            remote_recs = _list_bitable_records(client, headers, app_token, table_id)
                            for rec in remote_recs:
                                rid = str(rec.get("record_id") or "")
                                if not _is_real_bitable_record_id(rid):
                                    continue
                                rf = rec.get("fields") or {}
                                if _bitable_text_val(rf.get("候选人ID")) == candidate.id:
                                    matched_rec_id = rid
                                    break
                            if not matched_rec_id:
                                for rec in remote_recs:
                                    rid = str(rec.get("record_id") or "")
                                    if not _is_real_bitable_record_id(rid):
                                        continue
                                    rf = rec.get("fields") or {}
                                    if (
                                        _bitable_text_val(rf.get("候选人姓名")) == candidate.name
                                        and _bitable_text_val(rf.get("应聘岗位")) == jd.title
                                    ):
                                        matched_rec_id = rid
                                        break
                        except Exception:
                            matched_rec_id = ""

                        last_exc = None
                        for attempt in range(2):
                            try:
                                if matched_rec_id:
                                    op_kind = "updated"
                                    r = client.put(f"{base_url}/{matched_rec_id}", headers=headers, json=payload)
                                else:
                                    op_kind = "created"
                                    r = client.post(base_url, headers=headers, json=payload)
                                resp_data = r.json()
                                last_exc = None
                                break
                            except (httpx.TimeoutException, httpx.TransportError) as exc:
                                last_exc = exc
                                if attempt == 0:
                                    time.sleep(0.6)
                        if last_exc is not None:
                            raise last_exc
                        rec_id = (resp_data.get("data") or {}).get("record", {}).get("record_id") or matched_rec_id
                        if rec_id and resp_data.get("code", 0) == 0:
                            candidate.feishu_record_id = str(rec_id)
                        elif resp_data.get("code", 0) != 0:
                            status = "failed"
            except Exception as exc:
                status = "failed"
                resp_data = {"error": str(exc)}
    else:
        existed = bool(candidate.feishu_record_id)
        sim_rec_id = candidate.feishu_record_id or f"sim_rec_{candidate.id[-6:]}"
        candidate.feishu_record_id = sim_rec_id
        op_kind = "updated" if existed else "created"
        resp_data = {
            "code": 0,
            "action": op_kind,
            "msg": "Simulated Feishu Bitable record synced",
            "data": {"record": {"record_id": sim_rec_id, "fields": fields}},
        }

    status_label = PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)
    verb = "原地更新" if op_kind == "updated" else "新增写入"
    reason_suffix = f" · {reason}" if reason else ""
    log = FeishuEventLog(
        event_type="bitable_sync",
        direction="outbound",
        mode=mode,
        candidate_id=candidate.id,
        external_id=candidate.feishu_record_id or "",
        title=f"{verb}飞书多维表格 · {candidate.name}（{status_label}）{reason_suffix}",
        status=status,
        payload_json=json.dumps(payload, ensure_ascii=False),
        response_json=json.dumps(resp_data, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def sync_all_candidates_to_bitable(
    db: Session,
    *,
    clean_blank_and_duplicates: bool = True,
) -> dict[str, Any]:
    """Reconcile, prune closed/paused JD rows, clean blank/duplicate rows, and in-place upsert ONLY active-JD candidates.

    Guarantees:
    - Live Feishu Bitable displays ONLY currently open (`active` 招聘中) Job Descriptions.
    - Rows belonging to paused/closed JDs are pruned from Bitable while preserved intact in SQLite.
    - Newly inserted rows are clustered by `(应聘岗位, -简历匹配分)` so they stay cleanly organized even before grouping.
    - Empty Feishu starter rows, duplicate rows, and unused placeholder columns (单选/日期/附件) are cleaned automatically.
    """
    all_candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    if not all_candidates:
        return {
            "ok": True,
            "mode": "simulated",
            "synced_count": 0,
            "created_count": 0,
            "updated_count": 0,
            "cleaned_blank_count": 0,
            "deduped_count": 0,
            "pruned_inactive_count": 0,
            "message": "暂无候选人需要同步",
        }

    jds_map = {j.id: j for j in db.query(JobDescription).all()}
    active_jd_ids = {j.id for j in jds_map.values() if (j.status or "active") == "active"}
    active_jd_titles = {j.title for j in jds_map.values() if j.id in active_jd_ids}
    inactive_jd_titles = {j.title for j in jds_map.values() if j.id not in active_jd_ids} - active_jd_titles

    candidates = [c for c in all_candidates if c.jd_id in active_jd_ids]
    inactive_candidates = [c for c in all_candidates if c.jd_id not in active_jd_ids]
    # Cluster rows by Job Description title, then descending match score
    candidates.sort(
        key=lambda c: (jds_map[c.jd_id].title if c.jd_id in jds_map else "", -float(c.overall_score or 0.0))
    )

    completed_sessions: dict[str, InterviewSession] = {}
    for s in (
        db.query(InterviewSession)
        .filter(InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .all()
    ):
        completed_sessions.setdefault(s.candidate_id, s)

    def _build_fields(cand: Candidate, attachment_file_token: str = "") -> dict[str, Any]:
        return _build_bitable_fields(
            db,
            cand,
            jds_map.get(cand.jd_id),
            latest_session=completed_sessions.get(cand.id),
            lookup_session=False,
            attachment_file_token=attachment_file_token,
        )

    # Sandbox fallback when Feishu App is not configured
    if not settings.is_feishu_app_configured and not settings.is_feishu_bitable_configured:
        created_sim = 0
        updated_sim = 0
        pruned_sim = 0
        for ic in inactive_candidates:
            if ic.feishu_record_id:
                ic.feishu_record_id = ""
                pruned_sim += 1
        for cand in candidates:
            if not cand.feishu_record_id:
                cand.feishu_record_id = f"sim_rec_{cand.id[-6:]}"
                created_sim += 1
            else:
                updated_sim += 1
        db.commit()
        prune_note = f" · 撤下非在招岗位 {pruned_sim} 条" if pruned_sim else ""
        return {
            "ok": True,
            "mode": "simulated",
            "synced_count": len(candidates),
            "created_count": created_sim,
            "updated_count": updated_sim,
            "cleaned_blank_count": 0,
            "deduped_count": 0,
            "pruned_inactive_count": pruned_sim,
            "bitable_url": "",
            "message": f"未配置飞书应用凭证，已仅同步在招岗位 {len(candidates)} 条记录至沙盒演示表（新增 {created_sim} · 更新 {updated_sim}{prune_note}）",
        }

    if settings.is_feishu_app_configured and not settings.is_feishu_bitable_configured:
        boot = bootstrap_bitable_table(db)
        if not boot.get("ok"):
            return {
                "ok": False,
                "mode": "live",
                "synced_count": 0,
                "created_count": 0,
                "updated_count": 0,
                "cleaned_blank_count": 0,
                "deduped_count": 0,
                "pruned_inactive_count": 0,
                "message": boot.get("message") or "自动新建飞书多维表格失败",
            }

    app_token = settings.feishu_bitable_app_token.strip()
    table_id = settings.feishu_bitable_table_id.strip()
    bitable_url = f"https://feishu.cn/base/{app_token}?table={table_id}"

    if (app_token, table_id, len(STANDARD_BITABLE_FIELDS)) not in _VERIFIED_BITABLES:
        try:
            ensure_bitable_fields(app_token, table_id)
        except Exception:
            pass

    created_count = 0
    updated_count = 0
    cleaned_blank_count = 0
    deduped_count = 0
    pruned_inactive_count = 0
    uploaded_attachments_count = 0
    removed_default_fields: list[str] = []
    headers = _feishu_headers()
    base_url = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records"

    try:
        with _feishu_client(timeout=30.0) as client:
            remote_recs = _list_bitable_records(client, headers, app_token, table_id)

            if clean_blank_and_duplicates:
                removed_default_fields = _cleanup_unused_default_bitable_fields(
                    client, headers, app_token, table_id, remote_recs
                )

            remote_by_rec_id: dict[str, dict[str, Any]] = {}
            by_cand_id: dict[str, list[str]] = {}
            by_name_jd: dict[tuple[str, str], list[str]] = {}
            blank_rec_ids: list[str] = []

            for rec in remote_recs:
                rid = str(rec.get("record_id") or "")
                if not _is_real_bitable_record_id(rid):
                    continue
                if _is_blank_bitable_record(rec):
                    blank_rec_ids.append(rid)
                    continue
                remote_by_rec_id[rid] = rec
                rf = rec.get("fields") or {}
                cid_val = _bitable_text_val(rf.get("候选人ID"))
                name_val = _bitable_text_val(rf.get("候选人姓名"))
                jd_val = _bitable_text_val(rf.get("应聘岗位"))
                if cid_val:
                    by_cand_id.setdefault(cid_val, []).append(rid)
                if name_val:
                    by_name_jd.setdefault((name_val, jd_val), []).append(rid)

            claimed_rec_ids: set[str] = set()
            to_update: list[Candidate] = []
            to_create: list[Candidate] = []
            local_cand_ids = {c.id for c in candidates}
            inactive_cand_ids = {c.id for c in inactive_candidates}
            local_name_jd_keys: set[tuple[str, str]] = set()

            for cand in candidates:
                jd_title = jds_map[cand.jd_id].title if cand.jd_id in jds_map else ""
                key = (cand.name, jd_title)
                local_name_jd_keys.add(key)

                chosen_rid = ""
                stored_rid = (cand.feishu_record_id or "").strip()
                # Priority 1: stored record_id still alive remotely (or remote list was unavailable/empty in mock)
                if _is_real_bitable_record_id(stored_rid):
                    if not remote_recs or (stored_rid in remote_by_rec_id and stored_rid not in claimed_rec_ids):
                        chosen_rid = stored_rid
                # Priority 2: match by 候选人ID
                if not chosen_rid:
                    for rid in by_cand_id.get(cand.id, []):
                        if rid not in claimed_rec_ids:
                            chosen_rid = rid
                            break
                # Priority 3: match by (候选人姓名, 应聘岗位)
                if not chosen_rid:
                    for rid in by_name_jd.get(key, []):
                        if rid not in claimed_rec_ids:
                            chosen_rid = rid
                            break

                if chosen_rid:
                    claimed_rec_ids.add(chosen_rid)
                    cand.feishu_record_id = chosen_rid
                    to_update.append(cand)
                else:
                    # Stale record_id that no longer exists remotely -> clear so it gets recreated cleanly
                    if _is_real_bitable_record_id(stored_rid) and remote_recs and stored_rid not in remote_by_rec_id:
                        cand.feishu_record_id = ""
                    to_create.append(cand)

            # Identify remote rows belonging to closed/paused JDs and withdraw them from the active Bitable
            inactive_rec_ids: list[str] = []
            for ic in inactive_candidates:
                if _is_real_bitable_record_id(ic.feishu_record_id):
                    if not remote_recs or ic.feishu_record_id in remote_by_rec_id:
                        inactive_rec_ids.append(ic.feishu_record_id)
                ic.feishu_record_id = ""
            if remote_by_rec_id:
                for rid, rec in remote_by_rec_id.items():
                    if rid in claimed_rec_ids or rid in inactive_rec_ids:
                        continue
                    rf = rec.get("fields") or {}
                    cid_val = _bitable_text_val(rf.get("候选人ID"))
                    jd_val = _bitable_text_val(rf.get("应聘岗位"))
                    if (cid_val and cid_val in inactive_cand_ids) or (jd_val and jd_val in inactive_jd_titles):
                        inactive_rec_ids.append(rid)

            # Identify duplicate remote rows belonging to already-matched active candidates
            dup_rec_ids: list[str] = []
            if clean_blank_and_duplicates and remote_by_rec_id:
                inactive_set = set(inactive_rec_ids)
                for rid, rec in remote_by_rec_id.items():
                    if rid in claimed_rec_ids or rid in inactive_set:
                        continue
                    rf = rec.get("fields") or {}
                    cid_val = _bitable_text_val(rf.get("候选人ID"))
                    name_val = _bitable_text_val(rf.get("候选人姓名"))
                    jd_val = _bitable_text_val(rf.get("应聘岗位"))
                    if (cid_val and cid_val in local_cand_ids) or (name_val and (name_val, jd_val) in local_name_jd_keys):
                        dup_rec_ids.append(rid)

            if inactive_rec_ids:
                pruned_inactive_count = _delete_bitable_records_with_client(
                    client, headers, app_token, table_id, inactive_rec_ids
                )
            if clean_blank_and_duplicates:
                if blank_rec_ids:
                    cleaned_blank_count = _delete_bitable_records_with_client(
                        client, headers, app_token, table_id, blank_rec_ids
                    )
                if dup_rec_ids:
                    deduped_count = _delete_bitable_records_with_client(
                        client, headers, app_token, table_id, dup_rec_ids
                    )

            # Ensure every active candidate's original resume PDF/DOCX is uploaded once and cached for the attachment column
            attachment_tokens: dict[str, str] = {}
            for cand in to_update + to_create:
                ft, uploaded_now = _ensure_candidate_bitable_attachment(client, headers, app_token, cand)
                if ft:
                    attachment_tokens[cand.id] = ft
                if uploaded_now:
                    uploaded_attachments_count += 1

            # Batch update existing canonical rows in-place (chunks of 100)
            for i in range(0, len(to_update), 100):
                batch = to_update[i : i + 100]
                body = {
                    "records": [
                        {
                            "record_id": c.feishu_record_id,
                            "fields": _build_fields(c, attachment_tokens.get(c.id, "")),
                        }
                        for c in batch
                    ]
                }
                r = client.post(f"{base_url}/batch_update", headers=headers, json=body)
                data = r.json()
                if r.status_code >= 400 or data.get("code") != 0:
                    raise RuntimeError(f"批量原地更新记录失败: {data}")
                updated_count += len(batch)

            # Batch create ONLY truly new active-JD candidates (chunks of 100)
            for i in range(0, len(to_create), 100):
                batch = to_create[i : i + 100]
                body = {"records": [{"fields": _build_fields(c, attachment_tokens.get(c.id, ""))} for c in batch]}
                r = client.post(f"{base_url}/batch_create", headers=headers, json=body)
                data = r.json()
                if r.status_code >= 400 or data.get("code") != 0:
                    raise RuntimeError(f"批量新增记录失败: {data}")
                returned = (data.get("data") or {}).get("records") or []
                for cand, rec in zip(batch, returned):
                    if rec.get("record_id"):
                        cand.feishu_record_id = str(rec["record_id"])
                        created_count += 1

        extras: list[str] = []
        if uploaded_attachments_count:
            extras.append(f"补传简历附件 {uploaded_attachments_count} 份")
        if pruned_inactive_count:
            extras.append(f"撤下非在招岗位行 {pruned_inactive_count} 条")
        if cleaned_blank_count:
            extras.append(f"清理空白行 {cleaned_blank_count} 条")
        if deduped_count:
            extras.append(f"合并去重 {deduped_count} 条")
        if removed_default_fields:
            extras.append(f"移除空默认列 {len(removed_default_fields)} 个")
        extra_str = f" · {' / '.join(extras)}" if extras else ""

        log = FeishuEventLog(
            event_type="bitable_sync",
            direction="outbound",
            mode="live",
            external_id=app_token,
            title=f"全量原地校准飞书多维表格（仅在招岗位）· 更新 {updated_count} / 新增 {created_count}{extra_str}",
            status="success",
            payload_json=json.dumps({"active_total": len(candidates), "inactive_total": len(inactive_candidates)}, ensure_ascii=False),
            response_json=json.dumps(
                {
                    "created": created_count,
                    "updated": updated_count,
                    "uploaded_attachments_count": uploaded_attachments_count,
                    "pruned_inactive_count": pruned_inactive_count,
                    "cleaned_blank_count": cleaned_blank_count,
                    "deduped_count": deduped_count,
                    "removed_default_fields": removed_default_fields,
                    "bitable_url": bitable_url,
                },
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "live",
            "synced_count": created_count + updated_count,
            "created_count": created_count,
            "updated_count": updated_count,
            "uploaded_attachments_count": uploaded_attachments_count,
            "pruned_inactive_count": pruned_inactive_count,
            "cleaned_blank_count": cleaned_blank_count,
            "deduped_count": deduped_count,
            "removed_default_fields": removed_default_fields,
            "bitable_url": bitable_url,
            "message": (
                f"飞书多维表格原地校准完成（仅保留在招岗位）！已更新 {updated_count} 条、补写 {created_count} 条"
                f"{extra_str}（关闭/暂停岗位自动撤下行，重开自动恢复；最后一列「简历附件」可直接在线预览原简历）"
            ),
        }
    except Exception as exc:
        log = FeishuEventLog(
            event_type="bitable_sync",
            direction="outbound",
            mode="live",
            external_id=app_token,
            title="全量原地校准飞书多维表格失败",
            status="failed",
            payload_json=json.dumps({"total": len(candidates)}, ensure_ascii=False),
            response_json=json.dumps({"error": str(exc)}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "synced_count": created_count + updated_count,
            "created_count": created_count,
            "updated_count": updated_count,
            "pruned_inactive_count": pruned_inactive_count,
            "cleaned_blank_count": cleaned_blank_count,
            "deduped_count": deduped_count,
            "bitable_url": bitable_url,
            "message": f"批量同步飞书多维表格失败: {exc}",
        }


def _upsert_candidates_batch_live(db: Session, candidates: list[Candidate], *, reason: str = "") -> None:
    """Fast serialized batch in-place upsert for active-JD candidates (pruning any inactive-JD rows)."""
    if not candidates or not settings.is_feishu_bitable_configured:
        return
    jds_map = {j.id: j for j in db.query(JobDescription).all()}
    active_cands: list[Candidate] = []
    inactive_rids: list[str] = []
    cleared_any = False
    for c in candidates:
        jd_obj = jds_map.get(c.jd_id)
        if jd_obj and (jd_obj.status or "active") == "active":
            active_cands.append(c)
        else:
            if _is_real_bitable_record_id(c.feishu_record_id):
                inactive_rids.append(c.feishu_record_id)
            if c.feishu_record_id:
                c.feishu_record_id = ""
                cleared_any = True
    if inactive_rids:
        delete_bitable_records(inactive_rids)
    if cleared_any:
        db.commit()
    if not active_cands:
        return

    candidates = sorted(
        active_cands,
        key=lambda c: (jds_map[c.jd_id].title if c.jd_id in jds_map else "", -float(c.overall_score or 0.0)),
    )
    if len(candidates) == 1:
        cand = candidates[0]
        jd = jds_map.get(cand.jd_id)
        if jd:
            sync_candidate_to_bitable(db, cand, jd, reason=reason)
        return

    app_token = settings.feishu_bitable_app_token.strip()
    table_id = settings.feishu_bitable_table_id.strip()
    if (app_token, table_id, len(STANDARD_BITABLE_FIELDS)) not in _VERIFIED_BITABLES:
        try:
            ensure_bitable_fields(app_token, table_id)
        except Exception:
            pass

    cand_ids = [c.id for c in candidates]
    completed_sessions: dict[str, InterviewSession] = {}
    for s in (
        db.query(InterviewSession)
        .filter(InterviewSession.candidate_id.in_(cand_ids), InterviewSession.status == "completed")
        .order_by(InterviewSession.completed_at.desc())
        .all()
    ):
        completed_sessions.setdefault(s.candidate_id, s)

    try:
        headers = _feishu_headers()
        base_url = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records"
        with _feishu_client(timeout=25.0) as client:
            # Look up remote rows only if any candidate lacks a real record_id
            missing_id_cands = [c for c in candidates if not _is_real_bitable_record_id(c.feishu_record_id)]
            if missing_id_cands:
                remote_recs = _list_bitable_records(client, headers, app_token, table_id)
                by_cid: dict[str, str] = {}
                by_pair: dict[tuple[str, str], str] = {}
                for rec in remote_recs:
                    rid = str(rec.get("record_id") or "")
                    if not _is_real_bitable_record_id(rid) or _is_blank_bitable_record(rec):
                        continue
                    rf = rec.get("fields") or {}
                    cid_val = _bitable_text_val(rf.get("候选人ID"))
                    if cid_val and cid_val not in by_cid:
                        by_cid[cid_val] = rid
                    name_val = _bitable_text_val(rf.get("候选人姓名"))
                    jd_val = _bitable_text_val(rf.get("应聘岗位"))
                    if name_val and (name_val, jd_val) not in by_pair:
                        by_pair[(name_val, jd_val)] = rid
                for c in missing_id_cands:
                    jd_title = jds_map[c.jd_id].title if c.jd_id in jds_map else ""
                    matched = by_cid.get(c.id) or by_pair.get((c.name, jd_title)) or ""
                    if matched:
                        c.feishu_record_id = matched

            to_update = [c for c in candidates if _is_real_bitable_record_id(c.feishu_record_id)]
            to_create = [c for c in candidates if not _is_real_bitable_record_id(c.feishu_record_id)]

            att_tokens: dict[str, str] = {}
            for c in to_update + to_create:
                ft, _ = _ensure_candidate_bitable_attachment(client, headers, app_token, c)
                if ft:
                    att_tokens[c.id] = ft

            updated_n = 0
            created_n = 0
            if to_update:
                for i in range(0, len(to_update), 100):
                    batch = to_update[i : i + 100]
                    body = {
                        "records": [
                            {
                                "record_id": c.feishu_record_id,
                                "fields": _build_bitable_fields(
                                    db,
                                    c,
                                    jds_map.get(c.jd_id),
                                    latest_session=completed_sessions.get(c.id),
                                    lookup_session=False,
                                    attachment_file_token=att_tokens.get(c.id, ""),
                                ),
                            }
                            for c in batch
                        ]
                    }
                    r = client.post(f"{base_url}/batch_update", headers=headers, json=body)
                    data = r.json()
                    if r.status_code < 400 and data.get("code") == 0:
                        updated_n += len(batch)
                    else:
                        # Self-heal per candidate if any individual record_id was deleted remotely
                        for c in batch:
                            jd_obj = jds_map.get(c.jd_id)
                            if jd_obj:
                                sync_candidate_to_bitable(db, c, jd_obj, reason=reason)
                        return

            if to_create:
                for i in range(0, len(to_create), 100):
                    batch = to_create[i : i + 100]
                    body = {
                        "records": [
                            {
                                "fields": _build_bitable_fields(
                                    db,
                                    c,
                                    jds_map.get(c.jd_id),
                                    latest_session=completed_sessions.get(c.id),
                                    lookup_session=False,
                                    attachment_file_token=att_tokens.get(c.id, ""),
                                )
                            }
                            for c in batch
                        ]
                    }
                    r = client.post(f"{base_url}/batch_create", headers=headers, json=body)
                    data = r.json()
                    if r.status_code < 400 and data.get("code") == 0:
                        returned = (data.get("data") or {}).get("records") or []
                        for c, rec in zip(batch, returned):
                            if rec.get("record_id"):
                                c.feishu_record_id = str(rec["record_id"])
                                created_n += 1

        reason_suffix = f"（{reason}）" if reason else ""
        log = FeishuEventLog(
            event_type="bitable_sync",
            direction="outbound",
            mode="live",
            external_id=app_token,
            title=f"自动批量原地同步飞书多维表格{reason_suffix} · 更新 {updated_n} / 新增 {created_n}",
            status="success",
            payload_json=json.dumps({"candidate_ids": cand_ids, "reason": reason}, ensure_ascii=False),
            response_json=json.dumps({"updated": updated_n, "created": created_n}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
    except Exception as exc:
        log = FeishuEventLog(
            event_type="bitable_sync",
            direction="outbound",
            mode="live",
            external_id=app_token,
            title=f"自动批量同步飞书多维表格失败（{reason or '状态更新'}）",
            status="failed",
            payload_json=json.dumps({"candidate_ids": cand_ids, "reason": reason}, ensure_ascii=False),
            response_json=json.dumps({"error": str(exc)}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()


def _run_live_bitable_upsert_job(candidate_ids: list[str], reason: str) -> None:
    from backend.core import database as db_module

    try:
        with db_module.SessionLocal() as db:
            rows = db.query(Candidate).filter(Candidate.id.in_(candidate_ids)).all()
            if not rows:
                return
            _upsert_candidates_batch_live(db, rows, reason=reason)
    except Exception:
        pass


def _run_live_bitable_delete_job(record_ids: list[str], reason: str) -> None:
    from backend.core import database as db_module

    res = delete_bitable_records(record_ids)
    try:
        with db_module.SessionLocal() as db:
            log = FeishuEventLog(
                event_type="bitable_sync",
                direction="outbound",
                mode="live",
                external_id=settings.feishu_bitable_app_token.strip(),
                title=f"同步删除飞书多维表格记录（{reason or '移除候选人'}）· {res.get('deleted_count', 0)} 条",
                status="success" if res.get("ok") else "failed",
                payload_json=json.dumps({"record_ids": record_ids, "reason": reason}, ensure_ascii=False),
                response_json=json.dumps(res, ensure_ascii=False),
            )
            db.add(log)
            db.commit()
    except Exception:
        pass


def schedule_live_bitable_upsert(candidate_ids: list[str], *, reason: str = "") -> bool:
    """Queue a non-blocking, strictly serialized live in-place Bitable upsert when candidate state mutates.

    No-op unless a real Feishu Bitable is configured and `feishu_auto_sync_bitable` is enabled.
    """
    if not settings.feishu_auto_sync_bitable or not settings.is_feishu_bitable_configured:
        return False
    unique_ids = list(dict.fromkeys(cid for cid in candidate_ids if cid))
    if not unique_ids:
        return False
    _BITABLE_SYNC_EXECUTOR.submit(_run_live_bitable_upsert_job, unique_ids, reason)
    return True


def schedule_live_bitable_delete(record_ids: list[str], *, reason: str = "") -> bool:
    """Queue a non-blocking live Bitable row deletion when local candidates/JDs are deleted."""
    if not settings.feishu_auto_sync_bitable or not settings.is_feishu_bitable_configured:
        return False
    real_ids = list(dict.fromkeys(rid.strip() for rid in record_ids if _is_real_bitable_record_id(rid)))
    if not real_ids:
        return False
    _BITABLE_SYNC_EXECUTOR.submit(_run_live_bitable_delete_job, real_ids, reason)
    return True


# ============================================================
# 6. Interactive Card Callback Handler (Inline Card 2.0 Refresh + Auto Actions)
# ============================================================

def _extract_operator_name(body: dict[str, Any]) -> str:
    op = body.get("operator")
    if isinstance(op, str) and op.strip():
        return op.strip()
    if isinstance(op, dict):
        return str(op.get("name") or op.get("open_id") or op.get("user_id") or "飞书群审批人")
    ev_op = (body.get("event") or {}).get("operator")
    if isinstance(ev_op, dict):
        return str(ev_op.get("open_id") or ev_op.get("user_id") or "飞书群审批人")
    return "飞书群审批人"


@lru_cache(maxsize=128)
def _workbook_lock(candidate_id: str) -> threading.Lock:
    # An approval and a booking may request the same workbook a few seconds apart.
    return threading.Lock()


def _ensure_interview_workbook(db: Session, candidate: Candidate, jd: JobDescription) -> str:
    with _workbook_lock(candidate.id):
        db.refresh(candidate)
        if candidate.feishu_doc_url:
            return candidate.feishu_doc_url
        result = create_feishu_doc_via_openapi(db, candidate=candidate, jd=jd, sync_bitable=False)
        if result.get("ok"):
            schedule_live_bitable_upsert([candidate.id], reason="生成云文档题本")
        return str(result.get("doc_url") or "")


def _send_booking_workbook(candidate_id: str, jd_id: str, chat_id: str) -> None:
    from backend.core import database as db_module

    try:
        with db_module.SessionLocal() as db:
            candidate = db.get(Candidate, candidate_id)
            jd = db.get(JobDescription, jd_id)
            if not candidate or not jd or candidate.jd_id != jd.id:
                return
            url = _ensure_interview_workbook(db, candidate, jd)
            if url:
                send_im_message(chat_id, text=f"📄 {candidate.name} 的面试题本：{url}")
                return
    except Exception:
        logging.exception("Failed to prepare interview workbook for %s", candidate_id)
    send_im_message(chat_id, text="会议已预约。题本生成失败，可在候选人卡片上重新生成。")


def _run_post_approval_background(
    *,
    candidate_id: str,
    action: str,
    message_id: str,
    chat_id: str,
    operator: str,
    decision_stage: str,
    session_id: str,
    operator_open_id: str = "",
) -> None:
    """Non-blocking background post-actions (Bitable sync + Auto Feishu Cloud Doc + Schedule Card + Card patch)
    so Feishu card callbacks strictly stay under the 3-second SLA."""
    from backend.core import database as db_module

    with db_module.SessionLocal() as db:
        cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not cand:
            return
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return

        # After clicking "推进正式面试" (or "预约飞书会议"), push the interactive Feishu VC scheduling card!
        if (
            action in ("advance_interview", "open_schedule_card")
            and settings.is_feishu_app_configured
            and (chat_id or settings.feishu_default_chat_id.strip())
        ):
            target_chat = (chat_id or settings.feishu_default_chat_id).strip()
            slots = _compute_quick_interview_slots(db, user_open_id=operator_open_id, duration_minutes=60, max_slots=4)
            sched_card = build_interview_schedule_card(cand, jd, slots)
            send_im_message(target_chat, card=sched_card)
        if action == "open_schedule_card":
            return

        if settings.is_feishu_app_configured:
            ensure_candidate_feishu_resume_url(db, cand)

        if action != "generate_doc" and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
            try:
                status_label = PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status)
                sync_candidate_to_bitable(db, cand, jd, reason=f"飞书卡片审批->{status_label}")
            except Exception:
                pass

        should_create_doc = (
            settings.is_feishu_app_configured
            and not cand.feishu_doc_url
            and (
                action == "generate_doc"
                or (
                    action == "advance_interview"
                    and settings.feishu_auto_doc_on_advance
                    and decision_stage != "interview"
                )
            )
        )
        if should_create_doc:
            doc_url = _ensure_interview_workbook(db, cand, jd)
            if action == "generate_doc" and doc_url and chat_id:
                send_im_message(chat_id, text=f"📄 {cand.name} 的面试题本：{doc_url}")
            if doc_url and message_id:
                eval_data = json.loads(cand.evaluation_json or "{}")
                questions = json.loads(cand.questions_json or "[]")
                actor = _format_operator_display(operator)
                if action == "generate_doc":
                    note = f"📄 **五段式飞书云文档题本已生成**（{_now_cn_str()}），点击下方按钮或链接即可直接查看"
                else:
                    note = (
                        f"✅ **已由 {actor} 更新状态为「{PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status)}」**"
                        f"（{_now_cn_str()}）· 飞书云文档题本已自动生成"
                    )
                if decision_stage == "interview" and session_id:
                    sess = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
                    if sess:
                        rep = json.loads(sess.report_json or "{}")
                        updated = build_interview_report_card(sess, cand, jd, rep, operator_note=note)
                        patch_im_card(message_id, updated["card"])
                else:
                    updated = build_screening_card(cand, jd, eval_data, len(questions), operator_note=note)
                    patch_im_card(message_id, updated["card"])



def handle_card_callback(
    db: Session,
    body: dict[str, Any],
    *,
    mode: str | None = None,
    run_background_post_actions: bool = True,
) -> dict[str, Any]:
    """Handle Feishu Card 2.0 button callbacks (v1, v2 Webhook & WebSocket `card.action.trigger`).

    Returns both `toast` and `card: {"type": "raw", "data": <Card JSON 2.0>}` for instant UI refresh.
    """
    # 1. URL Verification handshake
    if "challenge" in body:
        return {"challenge": body["challenge"]}

    event = body.get("event") if isinstance(body.get("event"), dict) else {}
    action_value = (
        (event.get("action") or {}).get("value")
        or (body.get("action") or {}).get("value")
        or body.get("value")
        or {}
    )
    if isinstance(action_value, str):
        try:
            action_value = json.loads(action_value)
        except json.JSONDecodeError:
            action_value = {}

    action = str(action_value.get("action", ""))
    candidate_id = str(action_value.get("candidate_id", ""))
    session_id = str(action_value.get("session_id", ""))
    decision_stage = str(action_value.get("decision_stage", "screening"))
    operator = _extract_operator_name(body)
    ev_op_obj = event.get("operator") if isinstance(event.get("operator"), dict) else {}
    raw_operator_open_id = str(ev_op_obj.get("open_id") or body.get("open_id") or "").strip()
    if not raw_operator_open_id and operator.startswith("ou_"):
        raw_operator_open_id = operator
    effective_mode = mode or ("live" if body.get("header") else "simulated")
    context_obj = event.get("context") if isinstance(event.get("context"), dict) else {}
    open_message_id = str(context_obj.get("open_message_id") or body.get("open_message_id") or "")
    raw_event_chat_id = str(context_obj.get("open_chat_id") or body.get("open_chat_id") or "").strip()
    open_chat_id = raw_event_chat_id or settings.feishu_default_chat_id or ""

    # Special card action 1: User selected a JD from the Multi-JD Disambiguation Card (dropdown form OR legacy button)!
    if action == "select_pending_jd":
        pending_id = str(action_value.get("pending_id") or "").strip()
        form_val = (
            (event.get("action") or {}).get("form_value")
            or (body.get("action") or {}).get("form_value")
            or {}
        )
        target_jd_id = str(
            (form_val.get("jd_id") if isinstance(form_val, dict) else "")
            or action_value.get("jd_id")
            or ""
        ).strip()
        pend = db.query(PendingResumeUpload).filter(PendingResumeUpload.id == pending_id).first()
        if not pend:
            return {"toast": {"type": "error", "content": "未找到该待筛选简历记录，请重新发送简历文件。"}}
        if pend.status == "completed":
            return {"toast": {"type": "info", "content": "该份简历已完成岗位确认与筛选，无需重复点击。"}}
        target_jd = db.query(JobDescription).filter(JobDescription.id == target_jd_id).first()
        if not target_jd:
            return {"toast": {"type": "error", "content": "所选岗位 JD 不存在，请刷新后再试。"}}
        if (target_jd.status or "active") != "active":
            return {"toast": {"type": "warning", "content": f"岗位「{target_jd.title}」已暂停或已招满结束，请选择其他招聘中的岗位。"}}

        ranked = json.loads(pend.ranked_jds_json or "[]")
        actor = _format_operator_display(operator)
        done_note = (
            f"✅ **已由 {actor} 确认投递岗位为「{target_jd.title}」**（{_now_cn_str()}）\n"
            f"正在执行 LangGraph 深度评估、原文证据核验与多维表格同步，结果卡片即将送达..."
        )
        updated_card = build_jd_selection_card(pend, ranked, operator_note=done_note)["card"]

        if effective_mode == "live" and run_background_post_actions:
            def _bg_finalize():
                from backend.core import database as db_module
                from backend.services.feishu_ws import finalize_pending_resume_screening

                with db_module.SessionLocal() as bg_db:
                    finalize_pending_resume_screening(
                        bg_db,
                        pending_id=pending_id,
                        jd_id=target_jd_id,
                        operator=operator,
                        chat_id=raw_event_chat_id or pend.chat_id or settings.feishu_default_chat_id,
                        reply_message_id=pend.reply_message_id or open_message_id,
                        mode="live",
                    )

            threading.Thread(target=_bg_finalize, daemon=True).start()
            return {
                "ok": True,
                "pending_id": pending_id,
                "selected_jd_id": target_jd.id,
                "toast": {"type": "success", "content": f"已选定「{target_jd.title}」，正在深度分析简历！"},
                "card": {"type": "raw", "data": updated_card},
            }

        from backend.services.feishu_ws import finalize_pending_resume_screening

        fin_res = finalize_pending_resume_screening(
            db,
            pending_id=pending_id,
            jd_id=target_jd_id,
            operator=operator,
            chat_id=raw_event_chat_id or pend.chat_id or settings.feishu_default_chat_id,
            reply_message_id=pend.reply_message_id or open_message_id,
            mode=effective_mode,
        )
        return {
            "ok": fin_res.get("ok", True),
            "pending_id": pending_id,
            "selected_jd_id": target_jd.id,
            "candidate_id": fin_res.get("candidate_id", ""),
            "screening_result": fin_res,
            "toast": {
                "type": "success",
                "content": f"已按「{target_jd.title}」完成简历筛选（{fin_res.get('overall_score', 0):.1f}/10）！",
            },
            "card": {"type": "raw", "data": updated_card},
        }

    # Special card action 2: User clicked "设为默认筛岗岗位" on an auto-created JD card!
    if action == "set_active_jd":
        target_jd_id = str(action_value.get("jd_id") or "").strip()
        target_jd = db.query(JobDescription).filter(JobDescription.id == target_jd_id).first()
        if not target_jd:
            return {"toast": {"type": "error", "content": "未找到目标岗位 JD"}}
        if (target_jd.status or "active") != "active":
            return {"toast": {"type": "warning", "content": f"岗位「{target_jd.title}」已暂停或已招满结束，请先重新开启招聘后再设为默认岗位。"}}
        settings.feishu_active_jd_id = target_jd.id
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": target_jd.id})
        except Exception:
            pass
        parsed_jd_dict = json.loads(target_jd.parsed_json or "{}")
        actor = _format_operator_display(operator)
        note = f"✅ **已由 {actor} 设为当前默认筛岗岗位**（{_now_cn_str()}）· 后续拖入简历将自动按此岗位直筛"
        updated_card = build_jd_created_card(
            target_jd, parsed_jd_dict, top_talent=None, is_active=True, operator_note=note
        )["card"]
        return {
            "ok": True,
            "active_jd_id": target_jd.id,
            "toast": {"type": "success", "content": f"已将「{target_jd.title}」设为默认筛岗岗位！"},
            "card": {"type": "raw", "data": updated_card},
        }

    # Special card action 2b: User submitted the per-criterion hard-criteria form (or cleared criteria) on JD Created Card!
    if action == "set_jd_hard_criteria":
        from backend.services.hard_filter import format_hard_criteria_summary, normalize_hard_criteria

        target_jd_id = str(action_value.get("jd_id") or "").strip()
        target_jd = db.query(JobDescription).filter(JobDescription.id == target_jd_id).first()
        if not target_jd:
            return {"toast": {"type": "error", "content": "未找到目标岗位 JD"}}
        if action_value.get("clear"):
            hc_norm = normalize_hard_criteria({})
        else:
            form_val = (
                (event.get("action") or {}).get("form_value")
                or (body.get("action") or {}).get("form_value")
                or {}
            )
            src = form_val if (isinstance(form_val, dict) and form_val) else action_value

            def _clean_opt(val: Any) -> Any:
                s = str(val or "").strip()
                return None if s.lower() in ("", "any", "none", "null") else s

            hc_norm = normalize_hard_criteria(
                {
                    "min_years": _clean_opt(src.get("min_years")),
                    "max_years": _clean_opt(src.get("max_years")),
                    "min_education": str(src.get("min_education") or "any"),
                    "school_tier": str(src.get("school_tier") or "any"),
                    "required_skills": src.get("required_skills") or [],
                    "min_score": _clean_opt(src.get("min_score")),
                    "location": str(src.get("location") or "").strip(),
                }
            )
        target_jd.hard_criteria_json = json.dumps(hc_norm, ensure_ascii=False)
        db.commit()
        db.refresh(target_jd)
        summary = format_hard_criteria_summary(hc_norm)
        parsed_jd_dict = json.loads(target_jd.parsed_json or "{}")
        actor = _format_operator_display(operator)
        note = (
            f"✅ **已由 {actor} 设定本岗硬性初筛门槛：{summary}**（{_now_cn_str()}）· 后续随时可在卡片、私聊或 Web 端修改"
            if summary
            else f"🔓 **已由 {actor} 清空本岗硬性初筛门槛**（{_now_cn_str()}）"
        )
        updated_card = build_jd_created_card(
            target_jd,
            parsed_jd_dict,
            top_talent=None,
            is_active=(settings.feishu_active_jd_id.strip() == target_jd.id),
            operator_note=note,
        )["card"]
        return {
            "ok": True,
            "jd_id": target_jd.id,
            "hard_criteria": hc_norm,
            "hard_criteria_summary": summary,
            "toast": {
                "type": "success",
                "content": f"已保存硬门槛：{summary}" if summary else "已清空该岗位硬性门槛",
            },
            "card": {"type": "raw", "data": updated_card},
        }

    # Special card action 3: Create standalone Candidate AI First-Round Interview Invite Link!
    if action == "create_ai_invite":
        cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not cand:
            return {"toast": {"type": "error", "content": f"未找到候选人 {candidate_id}"}}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"toast": {"type": "error", "content": "未找到关联岗位 JD"}}
        if effective_mode == "live" and settings.is_feishu_app_configured and run_background_post_actions:
            def _bg_create_ai_invite() -> None:
                from backend.core import database as db_module
                from backend.services.interview_invite import create_candidate_ai_invite

                with db_module.SessionLocal() as bg_db:
                    create_candidate_ai_invite(
                        bg_db,
                        candidate_id=cand.id,
                        persona_id="warm_hr",
                        max_turns=11,
                        notify_feishu_chat=True,
                        chat_id=open_chat_id,
                    )

            threading.Thread(target=_bg_create_ai_invite, daemon=True).start()
            return {
                "ok": True,
                "candidate_id": cand.id,
                "toast": {"type": "info", "content": f"正在为「{cand.name}」生成专属 AI 初面邀请链接，马上发到私聊…"},
            }
        from backend.services.interview_invite import create_candidate_ai_invite

        inv_res = create_candidate_ai_invite(
            db,
            candidate_id=cand.id,
            persona_id="warm_hr",
            max_turns=11,
            notify_feishu_chat=False,
            chat_id=open_chat_id,
        )
        if not inv_res.get("ok"):
            return {"toast": {"type": "error", "content": str(inv_res.get("error") or "生成 AI 初面链接失败")}}
        return {
            "ok": True,
            "candidate_id": cand.id,
            "invite_result": inv_res,
            "toast": {"type": "success", "content": f"已为「{cand.name}」生成专属 AI 初面链接！"},
        }

    # Special card action 3b: Open the interactive Feishu VC Interview Scheduling Card on demand
    if action == "open_schedule_card":
        cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not cand:
            return {"toast": {"type": "error", "content": f"未找到候选人 {candidate_id}"}}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"toast": {"type": "error", "content": "未找到关联岗位 JD"}}
        if effective_mode == "live" and settings.is_feishu_app_configured and run_background_post_actions:
            threading.Thread(
                target=_run_post_approval_background,
                kwargs={
                    "candidate_id": cand.id,
                    "action": "open_schedule_card",
                    "message_id": open_message_id,
                    "chat_id": open_chat_id,
                    "operator": operator,
                    "decision_stage": decision_stage,
                    "session_id": session_id,
                    "operator_open_id": raw_operator_open_id,
                },
                daemon=True,
            ).start()
            return {
                "ok": True,
                "candidate_id": cand.id,
                "toast": {"type": "info", "content": f"正在推送「{cand.name}」的飞书会议预约卡片，请稍候…"},
            }
        slots = _compute_quick_interview_slots(db, user_open_id=raw_operator_open_id, duration_minutes=60, max_slots=4)
        sched_card = build_interview_schedule_card(cand, jd, slots)
        return {
            "ok": True,
            "candidate_id": cand.id,
            "schedule_card": sched_card,
            "slots": slots,
            "toast": {"type": "success", "content": f"已为「{cand.name}」生成飞书会议预约卡片"},
        }

    # Special card action 4: Confirm time slot (quick button OR custom picker_datetime form) -> book real Feishu VC!
    if action == "book_interview_meeting":
        cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
        if not cand:
            return {"toast": {"type": "error", "content": f"未找到候选人 {candidate_id}"}}
        jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
        if not jd:
            return {"toast": {"type": "error", "content": "未找到关联岗位 JD"}}

        booking_mode = str(action_value.get("mode") or "quick_slot")
        if booking_mode == "form":
            form_val = (
                (event.get("action") or {}).get("form_value")
                or (body.get("action") or {}).get("form_value")
                or body.get("form_value")
                or {}
            )
            if isinstance(form_val, str):
                try:
                    form_val = json.loads(form_val)
                except json.JSONDecodeError:
                    form_val = {}
            raw_start = str(form_val.get("start_datetime") or "").strip()
            try:
                dur_mins = max(15, min(240, int(str(form_val.get("duration_minutes") or "60").strip())))
            except ValueError:
                dur_mins = 60
            dt_s = _parse_card_picker_datetime(raw_start)
            if not dt_s:
                return {"toast": {"type": "warning", "content": "请先在日期时间选择器中选定面试开始时间"}}
            start_str = dt_s.strftime("%Y-%m-%d %H:%M")
            end_str = (dt_s + timedelta(minutes=dur_mins)).strftime("%Y-%m-%d %H:%M")
        else:
            start_str = str(action_value.get("start_time") or "").strip()
            end_str = str(action_value.get("end_time") or "").strip()
            dt_s = _parse_card_picker_datetime(start_str)
            if not dt_s or not end_str:
                return {"toast": {"type": "warning", "content": "无效的面试时段，请重新选择"}}

        if dt_s <= datetime.now(CN_TZ) - timedelta(minutes=5):
            return {"toast": {"type": "warning", "content": f"所选时间（{start_str}）已早于当前时间，请选择未来时段"}}

        if effective_mode == "live" and settings.is_feishu_app_configured and run_background_post_actions and open_message_id:
            pending_card = build_interview_schedule_card(
                cand,
                jd,
                [],
                booking_state=f"⏳ **正在为您预定飞书视频会议**：`{start_str} ~ {end_str}`，马上返回真实入会链接…",
            )["card"]

            def _bg_book_vc() -> None:
                from backend.core import database as db_module

                with db_module.SessionLocal() as bg_db:
                    c_bg = bg_db.query(Candidate).filter(Candidate.id == cand.id).first()
                    j_bg = bg_db.query(JobDescription).filter(JobDescription.id == jd.id).first()
                    if not c_bg or not j_bg:
                        return
                    res = create_feishu_interview_event(
                        bg_db,
                        candidate=c_bg,
                        jd=j_bg,
                        start_str=start_str,
                        end_str=end_str,
                        interviewer_name=_format_operator_display(operator),
                        organizer_open_id=raw_operator_open_id,
                        check_conflict=True,
                        refresh_freebusy=(booking_mode != "quick_slot"),
                        auto_create_doc=True,
                        background_chat_id=open_chat_id or settings.feishu_default_chat_id,
                    )
                    if res.get("ok"):
                        done_card = build_interview_booked_card(c_bg, j_bg, res)["card"]
                        patch_im_card(open_message_id, done_card)
                    else:
                        retry_slots = _compute_quick_interview_slots(
                            bg_db, user_open_id=raw_operator_open_id, duration_minutes=60, max_slots=4
                        )
                        err_card = build_interview_schedule_card(
                            c_bg,
                            j_bg,
                            retry_slots,
                            error_note=str(res.get("message") or "日程存在冲突或接口调用失败"),
                        )["card"]
                        patch_im_card(open_message_id, err_card)

            threading.Thread(target=_bg_book_vc, daemon=True).start()
            return {
                "ok": True,
                "candidate_id": cand.id,
                "start_time": start_str,
                "end_time": end_str,
                "toast": {"type": "info", "content": f"正在预定飞书会议（{start_str}），马上返回会议链接！"},
                "card": {"type": "raw", "data": pending_card},
            }

        book_res = create_feishu_interview_event(
            db,
            candidate=cand,
            jd=jd,
            start_str=start_str,
            end_str=end_str,
            interviewer_name=_format_operator_display(operator),
            organizer_open_id=raw_operator_open_id,
            check_conflict=True,
            auto_create_doc=True,
        )
        if not book_res.get("ok"):
            return {
                "ok": False,
                "booking_result": book_res,
                "toast": {"type": "warning", "content": str(book_res.get("message") or "预约面试失败")},
            }
        booked_card = build_interview_booked_card(cand, jd, book_res)["card"]
        return {
            "ok": True,
            "candidate_id": cand.id,
            "booking_result": book_res,
            "toast": {"type": "success", "content": f"飞书面试会议已预定成功（{start_str} ~ {end_str}）！"},
            "card": {"type": "raw", "data": booked_card},
        }

    if not candidate_id or (action not in PIPELINE_STATUS_LABELS and action != "generate_doc"):
        return {"toast": {"type": "warning", "content": "无效的审批指令或候选人 ID"}}

    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        return {"toast": {"type": "error", "content": f"未找到候选人 {candidate_id}"}}
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()

    # Special card action: Generate Feishu Cloud Doc Workbook directly from card!
    if action == "generate_doc":
        if not jd:
            return {"toast": {"type": "error", "content": "未找到关联岗位 JD"}}
        if effective_mode == "live" and settings.is_feishu_app_configured:
            if run_background_post_actions:
                threading.Thread(
                    target=_run_post_approval_background,
                    kwargs={
                        "candidate_id": cand.id,
                        "action": "generate_doc",
                        "message_id": open_message_id,
                        "chat_id": open_chat_id,
                        "operator": operator,
                        "decision_stage": decision_stage,
                        "session_id": session_id,
                    },
                    daemon=True,
                ).start()
            resp_payload: dict[str, Any] = {
                "ok": True,
                "candidate_id": cand.id,
                "new_status": cand.pipeline_status,
                "status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
                "toast": {
                    "type": "info",
                    "content": f"正在按需为「{cand.name}」生成 12 道真人面试题本并同步飞书云文档，完成后将自动刷新卡片！",
                },
            }
            if decision_stage != "interview":
                eval_data = json.loads(cand.evaluation_json or "{}")
                cur_qs = json.loads(cand.questions_json or "[]")
                loading_card = build_screening_card(
                    cand,
                    jd,
                    eval_data,
                    len(cur_qs),
                    doc_generating=True,
                )["card"]
                resp_payload["card"] = {"type": "raw", "data": loading_card}
            return resp_payload
        doc_res = create_feishu_doc_via_openapi(db, candidate=cand, jd=jd, sync_bitable=False)
        return {
            "ok": True,
            "candidate_id": cand.id,
            "new_status": cand.pipeline_status,
            "status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
            "doc_result": doc_res,
            "toast": {"type": "success", "content": doc_res.get("message", "已生成云文档题本预览")},
        }

    # Evidence guardrail on Scenario 2 interview cards
    interview_decision = action == "offer" or decision_stage == "interview" or bool(session_id)
    sess: InterviewSession | None = None
    if interview_decision and action in {"offer", "rejected"}:
        if not session_id:
            return {"toast": {"type": "warning", "content": "此面试决策缺少关联面试记录，请重新打开审批卡片。"}}
        sess = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
        if (
            not sess
            or sess.candidate_id != candidate_id
            or sess.jd_id != cand.jd_id
            or sess.status != "completed"
        ):
            return {"toast": {"type": "warning", "content": "面试记录与候选人不匹配，请重新打开审批卡片。"}}
        try:
            report = json.loads(sess.report_json or "{}")
        except json.JSONDecodeError:
            report = {}
        if not isinstance(report, dict) or report.get("coverage_status") != "complete":
            return {"toast": {"type": "warning", "content": "面试证据尚不完整，只能安排加面复核。"}}

    old_status = cand.pipeline_status
    cand.pipeline_status = action
    cand.last_contacted_at = datetime.now(timezone.utc)
    if action not in ("rejected", "expired"):
        cand.archived_reason = ""
    db.commit()
    db.refresh(cand)

    from backend.services.lifecycle import check_jd_fill_status

    fill_status = check_jd_fill_status(db, jd) if action == "offer" and jd else None
    status_label = PIPELINE_STATUS_LABELS[action]
    fill_hint = (
        f"\n🎉 岗位「{jd.title}」已达计划录用人数（{fill_status['hired_count']}/{fill_status['headcount']}），如需结束招聘可在私聊回复「关闭 {jd.title}」"
        if fill_status and fill_status.get("headcount_reached") and jd
        else ""
    )
    operator_note = f"✅ **审批已生效**：已由 **{_format_operator_display(operator)}** 更新为「**{status_label}**」（{_now_cn_str()}）{fill_hint}"

    # Build updated Card JSON 2.0 for instant inline Feishu card refresh
    updated_card_data: dict[str, Any] | None = None
    if jd:
        if decision_stage == "interview" and session_id:
            sess = sess or db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
            if sess:
                rep = json.loads(sess.report_json or "{}")
                updated_card_data = build_interview_report_card(sess, cand, jd, rep, operator_note=operator_note)["card"]
        if updated_card_data is None:
            eval_data = json.loads(cand.evaluation_json or "{}")
            questions = json.loads(cand.questions_json or "[]")
            updated_card_data = build_screening_card(
                cand, jd, eval_data, len(questions), operator_note=operator_note
            )["card"]

    log = FeishuEventLog(
        event_type="card_callback",
        direction="inbound",
        mode=effective_mode,
        candidate_id=cand.id,
        session_id=session_id,
        external_id=open_message_id,
        title=f"飞书卡片审批回调 · {cand.name} → {status_label}",
        status="success",
        payload_json=json.dumps(body, ensure_ascii=False),
        response_json=json.dumps(
            {"old_status": old_status, "new_status": action, "operator": operator},
            ensure_ascii=False,
        ),
    )
    db.add(log)
    db.commit()

    # Background non-blocking post actions (live Bitable in-place update + auto Cloud Doc generation)
    if run_background_post_actions:
        if effective_mode == "live":
            threading.Thread(
                target=_run_post_approval_background,
                kwargs={
                    "candidate_id": cand.id,
                    "action": action,
                    "message_id": open_message_id,
                    "chat_id": open_chat_id,
                    "operator": operator,
                    "decision_stage": decision_stage,
                    "session_id": session_id,
                    "operator_open_id": raw_operator_open_id,
                },
                daemon=True,
            ).start()
        else:
            schedule_live_bitable_upsert([cand.id], reason=f"审批卡片->{status_label}")

    toast_msg = (
        f"已将「{cand.name}」推进正式面试，正在私聊发送「预约飞书会议」卡片！"
        if action == "advance_interview" and effective_mode == "live"
        else f"已将「{cand.name}」状态更新为：{status_label}（操作人：{_format_operator_display(operator)}）"
    )
    if fill_status and fill_status.get("headcount_reached") and jd:
        toast_msg += f"；岗位「{jd.title}」已招满，可在私聊回复「关闭该岗位」结束招聘"
    response_payload: dict[str, Any] = {
        "ok": True,
        "candidate_id": cand.id,
        "new_status": action,
        "status_label": status_label,
        "toast": {
            "type": "success",
            "content": toast_msg,
        },
    }
    if fill_status is not None:
        response_payload["jd_fill_status"] = fill_status
    if updated_card_data is not None:
        response_payload["card"] = {"type": "raw", "data": updated_card_data}
    return response_payload


# ============================================================
# 7. Active JD Resolution & Upgraded ChatOps Bot Engine
# ============================================================

def resolve_feishu_active_jd(
    db: Session,
    jd_id_override: str = "",
    *,
    active_only: bool = True,
) -> JobDescription | None:
    """Resolve the target JobDescription for Feishu resume drops and ChatOps (prefers active JDs)."""
    if jd_id_override.strip():
        jd = db.query(JobDescription).filter(JobDescription.id == jd_id_override.strip()).first()
        if jd:
            return jd
    if settings.feishu_active_jd_id.strip():
        jd = db.query(JobDescription).filter(JobDescription.id == settings.feishu_active_jd_id.strip()).first()
        if jd and (not active_only or (jd.status or "active") == "active"):
            return jd
    all_jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    for jd in all_jds:
        if (jd.status or "active") == "active":
            return jd
    return None if active_only else (all_jds[0] if all_jds else None)


def is_duplicate_feishu_event(db: Session, event_id: str) -> bool:
    """Return True if this Feishu `event_id` / `message_id` has already been processed."""
    clean_id = (event_id or "").strip()
    if not clean_id:
        return False
    key = f"evt:{clean_id}"
    return (
        db.query(FeishuEventLog)
        .filter(FeishuEventLog.idempotency_key == key)
        .first()
        is not None
    )


def handle_chatops_command(
    db: Session,
    text: str,
    operator: str = "飞书用户",
    *,
    mode: str = "simulated",
    event_id: str = "",
    chat_id: str = "",
) -> dict[str, Any]:
    """Process Feishu group @HirePilot ChatOps commands with multi-JD disambiguation,
    NL2Filter talent search, active JD switching, and Cloud Doc generation."""
    clean_event_id = (event_id or "").strip()
    if clean_event_id and is_duplicate_feishu_event(db, clean_event_id):
        return {"ok": True, "duplicate": True, "command": "", "reply": ""}

    cmd = _strip_mentions(text)
    candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    jds = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    jd_map = {j.id: j for j in jds}
    jd_title_map = {j.id: j.title for j in jds}
    sessions = db.query(InterviewSession).all()

    def _find_target_candidates(raw_arg: str) -> list[Candidate]:
        parts = [p.strip() for p in raw_arg.split() if p.strip()]
        if not parts:
            return []
        name_kw = parts[0]
        jd_kw = " ".join(parts[1:]).lower() if len(parts) > 1 else ""
        matches = [c for c in candidates if name_kw in c.name]
        if jd_kw:
            matches = [c for c in matches if jd_kw in jd_title_map.get(c.jd_id, "").lower()]
        return matches

    def _ambiguous_target_reply(action: str, matches: list[Candidate]) -> str:
        choices = "\n".join(
            f"• {jd_title_map.get(candidate.jd_id, '未关联岗位')}（{candidate.overall_score:.1f}/10）"
            for candidate in matches
        )
        return (
            f"⚠️ 「{matches[0].name}」匹配到多个岗位记录，请先确认岗位，不会修改任何状态。\n"
            f"{choices}\n"
            f"请使用 `/{action} {matches[0].name} <岗位关键词>` 指定岗位。"
        )

    active_jd = resolve_feishu_active_jd(db)

    if cmd.lower() in ("", "/帮助", "帮助", "help", "/help", "你好", "您好", "hi", "hello", "在吗", "开始", "菜单"):
        mode_line = (
            f"\n📌 当前模式：已锁定默认岗位「**{active_jd.title}**」（说「取消默认岗位」可切回多岗智能反问模式）"
            if (settings.feishu_active_jd_id.strip() and active_jd)
            else "\n📌 当前模式：**智能多岗匹配反问模式**（发简历会自动计算与各 JD 的匹配度并弹选项卡片请你确认）"
        )
        reply = (
            "🤖 **你好！我是 HirePilot 飞书自进化招聘 Agent**（私聊直接说大白话即可，无需背命令）\n"
            "• **发 JD 自动建岗**：直接发岗位 JD 文件（PDF/Word/TXT）或贴文字，干净识别并建岗（有需要再说「从人才库帮这个岗位捞人」）\n"
            "• **发简历智能选岗**：未锁定默认岗位时发简历，仅对照「招聘中」的活跃岗位算出匹配度（0–10/百分比）并用选项卡片反问你\n"
            "• **岗位 & 人才活跃管理**：「把核聚变岗位关闭/招满结束」「暂停招聘/重新开启岗位」「巡检人才库并清理超90天失效候选人」「重新激活赵博」\n"
            "• **出报告 & 改表格**：「给赵博出综合录用评审单云文档」「把赵博推进正式面试、HR校准打9.3分并同步表格」\n"
            "• **约面 & 管日程**：「看下我明天下午什么时候空」「帮赵博约明天下午3点60分钟一面」「查下近期日程/改期/取消」\n"
            "• **长期记忆 & 数据飞轮**：「记住：核聚变岗位重点看确定性校验」「查看数据飞轮」「把核心技能权重调到35%重算」「对比赵博和黄骥峥」"
            + mode_line
        )
    elif cmd.startswith(("/统计", "统计", "漏斗", "概况")):
        total = len(candidates)
        adv = sum(1 for c in candidates if c.pipeline_status in ("advance_interview", "interviewing", "offer"))
        avg = round(sum(c.overall_score for c in candidates) / max(1, total), 1)
        active_jd_cnt = sum(1 for j in jds if (j.status or "active") == "active")
        closed_jd_cnt = sum(1 for j in jds if (j.status or "active") == "closed")
        reply = (
            f"📊 **实时招聘漏斗播报**\n"
            f"• 岗位状态：招聘中 **{active_jd_cnt}** 个 · 已招满结束 **{closed_jd_cnt}** 个\n"
            f"• 累计解析简历：**{total}** 份（平均匹配分 **{avg:.1f} / 10**）\n"
            f"• 已推进/面试中/录用：**{adv}** 人\n"
            f"• 已开展 AI 模拟面试：**{len(sessions)}** 场\n"
            f"• 当前默认筛岗：**{active_jd.title if active_jd else '未锁定（智能多岗反问）'}**\n"
            f"• 状态分布："
            + "，".join(
                f"{PIPELINE_STATUS_LABELS[k]} {sum(1 for c in candidates if c.pipeline_status == k)}人"
                for k in ("screened", "advance_interview", "interviewing", "talent_pool", "offer", "expired", "rejected")
                if any(c.pipeline_status == k for c in candidates)
            )
        )
    elif cmd.startswith(("/高分", "高分", "/top", "推荐")):
        top = [c for c in candidates if c.pipeline_status not in ("expired", "rejected")][:6]
        if not top:
            reply = "当前活跃人才库暂无候选人，请直接发简历文件给我，或在 Web 端上传 JD 与简历。"
        else:
            lines = [
                f"{i}. **{c.name}**（{jd_title_map.get(c.jd_id, '未关联岗位')}）— **{c.overall_score:.1f} / 10** | {c.recommendation} | 状态：{PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status)}"
                for i, c in enumerate(top, start=1)
            ]
            reply = "🏆 **Top 活跃高匹配候选人榜单**\n" + "\n".join(lines)
    elif cmd.startswith(("/岗位列表", "/岗位", "岗位列表")):
        if not jds:
            reply = "当前尚未导入任何岗位 JD，请先发一份 JD 文件或文字给我建岗。"
        else:
            status_icons = {"active": "🟢 招聘中", "paused": "⏸ 暂停招聘", "closed": "✅ 已招满结束"}
            lines = []
            for idx, j in enumerate(jds, start=1):
                st = j.status or "active"
                cnt = sum(1 for c in candidates if c.jd_id == j.id)
                hired = sum(1 for c in candidates if c.jd_id == j.id and c.pipeline_status == "offer")
                star = " ⭐（当前默认）" if settings.feishu_active_jd_id.strip() == j.id and st == "active" else ""
                lines.append(
                    f"{idx}. **{j.title}**（{j.department} · {status_icons.get(st, st)} · 录用 {hired}/{j.headcount or 1} · 已筛 {cnt} 人）{star}"
                )
            reply = "📋 **当前在招岗位列表（含活跃状态）**\n" + "\n".join(lines) + "\n\n发送 `/切换岗位 <关键词>` 可切换默认岗位，或直接说「关闭 XX 岗位 / 重新开启 XX 岗位」。"
    elif cmd.startswith(("/切换岗位", "切换岗位")):
        kw = cmd.replace("/切换岗位", "").replace("切换岗位", "").strip().lower()
        if not kw:
            reply = "请提供岗位关键词，例如：`/切换岗位 核聚变` 或 `/切换岗位 Harness`。"
        else:
            matched_jds = [j for j in jds if kw in j.title.lower() or kw in (j.department or "").lower()]
            if not matched_jds:
                reply = f"⚠️ 未找到包含「{kw}」的岗位，发送 `/岗位列表` 查看可用岗位。"
            elif (matched_jds[0].status or "active") != "active":
                reply = f"⚠️ 岗位「{matched_jds[0].title}」当前状态为「{matched_jds[0].status}」，请先说「重新开启 {matched_jds[0].title}」再设为默认筛岗岗位。"
            else:
                chosen = matched_jds[0]
                settings.feishu_active_jd_id = chosen.id
                try:
                    persist_env_values({"FEISHU_ACTIVE_JD_ID": chosen.id})
                except Exception:
                    pass
                reply = (
                    f"✅ 已将当前飞书群默认筛选岗位切换为：**{chosen.title}**（{chosen.department}）。\n"
                    f"现在直接把 PDF / Word 简历文件拖入本群，机器人就会自动按此岗位完成解析、证据打分与 12 道定制出题！"
                )
    elif cmd.startswith(("/搜人", "/搜索", "/检索", "搜人")):
        from backend.core.talent_index import talent_index

        q_text = re.sub(r"^/(?:搜人|搜索|检索)|^搜人", "", cmd).strip()
        if not q_text:
            reply = "请输入检索条件，例如：`/搜人 8分以上 确定性校验` 或 `/搜人 3年以上 硕士 LangGraph`。"
        else:
            res = talent_index.search_candidates(db, query=q_text, top_k=5)
            hits = res.get("results") or []
            filters_str = " · ".join(f["label"] for f in (res.get("parsed_filters") or []))
            if not hits:
                reply = f"🔍 检索「{q_text}」未命中候选人" + (f"（已解析条件：{filters_str}）" if filters_str else "") + "。"
            else:
                lines = []
                for idx, h in enumerate(hits, start=1):
                    matched_tags = "、".join(t["term"] for t in (h.get("matched_terms") or [])[:4])
                    tag_str = f" | 命中：{matched_tags}" if matched_tags else ""
                    lines.append(
                        f"{idx}. **{h['name']}**（{h.get('jd_title', '')}）— **{float(h['overall_score']):.1f}/10** · 契合 {h['match_rate']}%{tag_str}"
                    )
                hdr = f"🔍 **结构化人才库精准检索结果**（共命中 {res['total_matched']} 人"
                hdr += f"，硬条件：{filters_str}）" if filters_str else "）"
                reply = hdr + "\n" + "\n".join(lines)
    elif cmd.startswith(("/题本", "题本", "/云文档")):
        target = re.sub(r"^/(?:题本|云文档)|^题本", "", cmd).strip()
        matches = _find_target_candidates(target)
        if not matches:
            reply = f"⚠️ 未找到姓名包含「{target}」的候选人，可先发送 `/高分候选人` 查看名单。"
        elif len(matches) > 1:
            reply = _ambiguous_target_reply("题本", matches)
        else:
            matched = matches[0]
            jd_obj = jd_map.get(matched.jd_id)
            if not jd_obj:
                reply = f"⚠️ 候选人「{matched.name}」未关联有效岗位 JD。"
            elif matched.feishu_doc_url:
                reply = (
                    f"📄 **{matched.name}**（{jd_obj.title} · {matched.overall_score:.1f}/10）的飞书云文档面试题本已就绪：\n"
                    f"• 直达链接：{matched.feishu_doc_url}"
                )
            else:
                doc_res = create_feishu_doc_via_openapi(db, candidate=matched, jd=jd_obj, sync_bitable=True)
                if doc_res.get("executed_live") and doc_res.get("doc_url"):
                    reply = (
                        f"📄 已为 **{matched.name}**（{jd_obj.title} · {matched.overall_score:.1f}/10）实时创建飞书云文档面试题本：\n"
                        f"• 直达链接：{doc_res['doc_url']}"
                    )
                else:
                    reply = (
                        f"📄 已生成 **{matched.name}**（{jd_obj.title} · {matched.overall_score:.1f}/10）的 12 道定制题本 Markdown 预览。\n"
                        f"（配置 FEISHU_APP_ID / FEISHU_APP_SECRET 后将直接写入真实飞书云文档并返回直链）"
                    )
    elif cmd.startswith(("/推进", "推进")):
        target = cmd.replace("/推进", "").replace("推进", "").strip()
        matches = _find_target_candidates(target)
        if not matches:
            reply = f"⚠️ 未找到姓名包含「{target}」的候选人，可先发送 `/高分候选人` 查看名单。"
        elif len(matches) > 1:
            reply = _ambiguous_target_reply("推进", matches)
        else:
            matched = matches[0]
            jd_obj = jd_map.get(matched.jd_id)
            jd_name = jd_obj.title if jd_obj else "未知岗位"
            matched.pipeline_status = "advance_interview"
            matched.last_contacted_at = datetime.now(timezone.utc)
            matched.archived_reason = ""
            db.commit()
            if jd_obj and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
                sync_candidate_to_bitable(db, matched, jd_obj, reason="ChatOps /推进")
            reply = (
                f"✅ 操作成功！已由 {operator} 将候选人 **{matched.name}**（岗位：{jd_name}，{matched.overall_score:.1f} / 10）"
                f"推进至「已推进正式面试」，并已自动原地更新飞书多维表格对应行。"
            )
    elif cmd.startswith(("/淘汰", "淘汰")):
        target = cmd.replace("/淘汰", "").replace("淘汰", "").strip()
        matches = _find_target_candidates(target)
        if not matches:
            reply = f"⚠️ 未找到姓名包含「{target}」的候选人。"
        elif len(matches) > 1:
            reply = _ambiguous_target_reply("淘汰", matches)
        else:
            matched = matches[0]
            jd_obj = jd_map.get(matched.jd_id)
            jd_name = jd_obj.title if jd_obj else "未知岗位"
            matched.pipeline_status = "rejected"
            db.commit()
            if jd_obj and settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
                sync_candidate_to_bitable(db, matched, jd_obj, reason="ChatOps /淘汰")
            reply = f"🗂 操作成功！已将候选人 **{matched.name}**（岗位：{jd_name}）更新为「已淘汰归档」，并已原地更新飞书多维表格。"
    else:
        reply = (
            f"收到指令「{cmd}」。当前支持 `/统计`、`/高分候选人`、`/岗位列表`、`/切换岗位 <关键词>`、"
            f"`/搜人 <条件>`、`/题本 <姓名>`、`/推进 姓名 [岗位关键词]`、`/淘汰 姓名 [岗位关键词]`、`/帮助`。"
        )

    log = FeishuEventLog(
        event_type="chatops",
        direction="inbound",
        mode=mode,
        idempotency_key=f"evt:{clean_event_id}" if clean_event_id else "",
        external_id=chat_id,
        title=f"飞书群聊 ChatOps · {cmd[:40]}",
        status="success",
        payload_json=json.dumps({"operator": operator, "text": text, "chat_id": chat_id}, ensure_ascii=False),
        response_json=json.dumps({"reply": reply}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    return {"ok": True, "command": cmd, "reply": reply, "log_id": log.id}


# ============================================================
# 8. Feishu Calendar v4 Open API (Free/Busy, Schedule, Reschedule, Cancel)
# ============================================================

_HIRING_CALENDAR_SUMMARY = "HirePilot AI · 智能招聘面试日历"


def _is_feishu_permission_error(resp_data: dict[str, Any]) -> bool:
    code = resp_data.get("code")
    msg = str(resp_data.get("msg") or "").lower()
    return code in {99991672, 99991668, 99991663, 99991664, 190002} or any(
        kw in msg for kw in ("permission", "scope", "access denied", "unauthorized", "forbidden")
    )


def _format_feishu_ts_cn(ts_obj: dict[str, Any] | str | None) -> str:
    """Format a Feishu Calendar v4 `start_time`/`end_time` dict (`{timestamp, date}`) into `YYYY-MM-DD HH:MM`."""
    if not ts_obj:
        return ""
    if isinstance(ts_obj, str):
        return ts_obj
    if ts_obj.get("timestamp"):
        try:
            dt = datetime.fromtimestamp(int(str(ts_obj["timestamp"])), tz=CN_TZ)
            return dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
    if ts_obj.get("date"):
        return str(ts_obj["date"])
    return ""


def _parse_event_dt(ts_obj: dict[str, Any] | str | None) -> datetime | None:
    from backend.services.lark_cli import _parse_dt_cn

    if not ts_obj:
        return None
    if isinstance(ts_obj, dict) and ts_obj.get("timestamp"):
        try:
            return datetime.fromtimestamp(int(str(ts_obj["timestamp"])), tz=CN_TZ)
        except Exception:
            return None
    if isinstance(ts_obj, dict) and ts_obj.get("date"):
        return _parse_dt_cn(str(ts_obj["date"]))
    if isinstance(ts_obj, str):
        return _parse_dt_cn(ts_obj)
    return None


def ensure_hiring_calendar() -> dict[str, Any]:
    """Ensure the Enterprise App Bot owns a dedicated HirePilot shared hiring calendar via Calendar v4."""
    if not settings.is_feishu_app_configured:
        return {"ok": True, "mode": "simulated", "calendar_id": "sim_hirepilot_calendar"}

    if settings.feishu_calendar_id.strip():
        return {"ok": True, "mode": "live", "calendar_id": settings.feishu_calendar_id.strip()}

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=15.0) as client:
            # 1. Check if bot already has a HirePilot hiring calendar
            r_list = client.get(
                "https://open.feishu.cn/open-apis/calendar/v4/calendars",
                headers=headers,
                params={"page_size": 50},
            )
            data_list = r_list.json() if r_list.headers.get("content-type", "").startswith("application/json") else {}
            if r_list.status_code >= 400 or data_list.get("code") != 0:
                perm = _is_feishu_permission_error(data_list)
                return {
                    "ok": False,
                    "mode": "live",
                    "permission_missing": perm,
                    "required_scope": "calendar:calendar",
                    "message": (
                        "飞书应用尚未开通日历权限 `calendar:calendar`，请在飞书开放平台「权限管理」勾选 `calendar:calendar` 并发布新版本。"
                        if perm
                        else f"查询飞书日历失败: {data_list}"
                    ),
                }

            cal_items = (data_list.get("data") or {}).get("calendar_list") or []
            existing = next(
                (c for c in cal_items if str(c.get("summary") or "") == _HIRING_CALENDAR_SUMMARY and c.get("calendar_id")),
                None,
            )
            if existing:
                cal_id = str(existing["calendar_id"])
            else:
                r_create = client.post(
                    "https://open.feishu.cn/open-apis/calendar/v4/calendars",
                    headers=headers,
                    json={
                        "summary": _HIRING_CALENDAR_SUMMARY,
                        "description": "由 HirePilot AI 招聘助手自动创建与维护的面试日程日历（支持飞书私聊自然语言约面、改期与取消）",
                        "permissions": "show_only_free_busy",
                        "summary_alias": "HirePilot 面试日历",
                    },
                )
                data_create = r_create.json() if r_create.headers.get("content-type", "").startswith("application/json") else {}
                if r_create.status_code >= 400 or data_create.get("code") != 0:
                    perm = _is_feishu_permission_error(data_create)
                    return {
                        "ok": False,
                        "mode": "live",
                        "permission_missing": perm,
                        "required_scope": "calendar:calendar",
                        "message": (
                            "飞书应用缺少创建日历权限 `calendar:calendar`，请在飞书开放平台勾选并发布新版本。"
                            if perm
                            else f"创建飞书招聘日历失败: {data_create}"
                        ),
                    }
                cal_id = str(((data_create.get("data") or {}).get("calendar") or {}).get("calendar_id") or "")

        if not cal_id:
            return {"ok": False, "mode": "live", "message": "未能获取有效的飞书 calendar_id"}

        settings.feishu_calendar_id = cal_id
        try:
            persist_env_values({"FEISHU_CALENDAR_ID": cal_id})
        except Exception:
            pass
        return {"ok": True, "mode": "live", "calendar_id": cal_id}
    except Exception as exc:
        return {"ok": False, "mode": "live", "message": f"初始化飞书日历异常: {exc}"}


def _list_sandbox_calendar_events(db: Session) -> list[dict[str, Any]]:
    """Reconstruct active Sandbox/Demo calendar events from FeishuEventLog for zero-config testing."""
    logs = (
        db.query(FeishuEventLog)
        .filter(FeishuEventLog.event_type == "feishu_calendar", FeishuEventLog.mode == "simulated")
        .order_by(FeishuEventLog.created_at.asc())
        .all()
    )
    events: dict[str, dict[str, Any]] = {}
    for lg in logs:
        try:
            resp = json.loads(lg.response_json or "{}")
        except json.JSONDecodeError:
            resp = {}
        ev_id = str(lg.external_id or resp.get("event_id") or "")
        if not ev_id:
            continue
        action = resp.get("calendar_action", "create")
        if action == "delete":
            events.pop(ev_id, None)
        elif action == "update" and ev_id in events:
            for k in ("summary", "start_time", "end_time", "description"):
                if resp.get(k):
                    events[ev_id][k] = resp[k]
        elif action == "create":
            events[ev_id] = {
                "event_id": ev_id,
                "summary": resp.get("summary") or lg.title,
                "start_time": resp.get("start_time", ""),
                "end_time": resp.get("end_time", ""),
                "description": resp.get("description", ""),
                "vc_url": resp.get("vc_url", ""),
                "candidate_id": lg.candidate_id,
                "status": "confirmed",
            }
    return sorted(events.values(), key=lambda x: x.get("start_time", ""))


def list_feishu_calendar_events(
    db: Session,
    *,
    days_ahead: int = 7,
    include_past_hours: int = 2,
) -> dict[str, Any]:
    """List upcoming HirePilot interview events from Feishu Calendar v4 (or Sandbox event store)."""
    if not settings.is_feishu_app_configured:
        items = _list_sandbox_calendar_events(db)
        return {
            "ok": True,
            "mode": "simulated",
            "calendar_id": "sim_hirepilot_calendar",
            "events": items,
            "message": f"沙盒模式：当前共有 {len(items)} 场模拟面试日程",
        }

    cal_res = ensure_hiring_calendar()
    if not cal_res.get("ok"):
        return {**cal_res, "events": []}
    cal_id = str(cal_res["calendar_id"])

    now = datetime.now(CN_TZ)
    start_ts = int((now - timedelta(hours=max(0, include_past_hours))).timestamp())
    end_ts = int((now + timedelta(days=max(1, min(30, days_ahead)))).timestamp())

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=15.0) as client:
            r = client.get(
                f"https://open.feishu.cn/open-apis/calendar/v4/calendars/{cal_id}/events",
                headers=headers,
                params={
                    "start_time": str(start_ts),
                    "end_time": str(end_ts),
                    "page_size": 50,
                },
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code >= 400 or data.get("code") != 0:
                perm = _is_feishu_permission_error(data)
                return {
                    "ok": False,
                    "mode": "live",
                    "permission_missing": perm,
                    "required_scope": "calendar:calendar",
                    "events": [],
                    "message": (
                        "缺少飞书日历读取权限 `calendar:calendar`，请在飞书开放平台开通并发布版本。"
                        if perm
                        else f"获取飞书面试日程失败: {data}"
                    ),
                }
            raw_items = (data.get("data") or {}).get("items") or []
            events: list[dict[str, Any]] = []
            for item in raw_items:
                if item.get("status") == "cancelled":
                    continue
                vchat = item.get("vchat") or {}
                events.append(
                    {
                        "event_id": str(item.get("event_id") or ""),
                        "summary": str(item.get("summary") or "未命名日程"),
                        "start_time": _format_feishu_ts_cn(item.get("start_time")),
                        "end_time": _format_feishu_ts_cn(item.get("end_time")),
                        "description": str(item.get("description") or "")[:300],
                        "vc_url": str(vchat.get("meeting_url") or ""),
                        "status": str(item.get("status") or "confirmed"),
                    }
                )
            events.sort(key=lambda x: x.get("start_time", ""))
            return {
                "ok": True,
                "mode": "live",
                "calendar_id": cal_id,
                "events": events,
                "message": f"已拉取未来 {days_ahead} 天内的 {len(events)} 场真实飞书面试日程",
            }
    except Exception as exc:
        return {"ok": False, "mode": "live", "events": [], "message": f"获取飞书日程异常: {exc}"}


def query_feishu_freebusy(
    db: Session,
    *,
    user_open_id: str = "",
    days_ahead: int = 3,
    slot_minutes: int = 60,
    buffer_minutes: int = 15,
    target_date: str = "",
    refresh: bool = False,
) -> dict[str, Any]:
    """Query real Feishu free/busy intervals (`calendar/v4/freebusy/list`) and compute conflict-free interview slots."""
    from backend.services.lark_cli import (
        CalendarBusyEvent,
        _demo_sample_busy_events,
        _parse_dt_cn,
        compute_free_slots_from_busy,
    )

    now = datetime.now(CN_TZ)
    eff_days = max(1, min(14, int(days_ahead or 3)))
    ref_start = now
    if target_date.strip():
        parsed_day = _parse_dt_cn(f"{target_date.strip()} 08:00")
        if parsed_day:
            if parsed_day.date() > now.date():
                ref_start = parsed_day
                eff_days = max(eff_days, (parsed_day.date() - now.date()).days + 1)

    slot_minutes_eff = max(15, min(180, int(slot_minutes or 60)))
    buffer_minutes_eff = max(0, min(60, int(buffer_minutes or 15)))
    cache_key = (
        f"{settings.feishu_app_id.strip()}:{user_open_id.strip()}",
        eff_days,
        slot_minutes_eff,
        buffer_minutes_eff,
        target_date.strip(),
    )
    now_ts = time.time()
    if not refresh:
        with _FREEBUSY_CACHE_LOCK:
            cached = _FREEBUSY_CACHE.get(cache_key)
            if cached and now_ts - cached[0] < _FREEBUSY_CACHE_TTL_SECONDS:
                return deepcopy(cached[1])

    busy_events: list[CalendarBusyEvent] = []
    data_source = "demo_sample"
    permission_missing = False

    if not settings.is_feishu_app_configured:
        busy_events.extend(_demo_sample_busy_events(now))
        for ev in _list_sandbox_calendar_events(db):
            s_dt = _parse_dt_cn(ev.get("start_time", ""))
            e_dt = _parse_dt_cn(ev.get("end_time", ""))
            if s_dt and e_dt and e_dt > s_dt:
                busy_events.append(CalendarBusyEvent(ev.get("summary", "已约面试"), s_dt, e_dt))
    else:
        headers = _feishu_headers()
        time_min = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        time_max = (now + timedelta(days=eff_days + 2)).replace(hour=23, minute=59, second=59, microsecond=0).isoformat()
        data_source = "real_feishu_calendar"

        # Run the two independent calendar reads together. Keep the DB session on this thread.
        try:
            with _feishu_client(timeout=15.0) as client:
                personal = None
                if user_open_id.strip().startswith("ou_"):
                    personal = _CALENDAR_EXECUTOR.submit(
                        client.post,
                        "https://open.feishu.cn/open-apis/calendar/v4/freebusy/list",
                        headers=headers,
                        params={"user_id_type": "open_id"},
                        json={
                            "time_min": time_min,
                            "time_max": time_max,
                            "user_id": user_open_id.strip(),
                            "include_external_calendar": True,
                            "only_busy": True,
                        },
                    )
                ev_res = list_feishu_calendar_events(db, days_ahead=eff_days + 2)
                if not ev_res.get("ok"):
                    return {**ev_res, "busy_events": [], "recommended_slots": []}
                if personal is not None:
                    response = personal.result()
                    data = response.json()
                    if response.status_code >= 400 or data.get("code") != 0:
                        permission_missing = _is_feishu_permission_error(data)
                        return {
                            "ok": False,
                            "mode": "live",
                            "permission_missing": permission_missing,
                            "required_scope": "calendar:calendar",
                            "busy_events": [],
                            "recommended_slots": [],
                            "message": (
                                "飞书应用缺少日历忙闲权限 calendar:calendar，请开通权限并发布新版本。"
                                if permission_missing else "查询飞书个人日历失败，请稍后重试。"
                            ),
                        }
                    for block in (data.get("data") or {}).get("freebusy_list") or []:
                        start = _parse_event_dt(block.get("start_time"))
                        end = _parse_event_dt(block.get("end_time"))
                        if start and end and end > start:
                            busy_events.append(CalendarBusyEvent("飞书个人忙碌时段", start, end))
        except Exception as exc:
            return {
                "ok": False,
                "mode": "live",
                "busy_events": [],
                "recommended_slots": [],
                "message": f"查询飞书日历忙闲失败: {exc}",
            }
        for ev in ev_res.get("events") or []:
            s_dt = _parse_dt_cn(ev.get("start_time", ""))
            e_dt = _parse_dt_cn(ev.get("end_time", ""))
            if s_dt and e_dt and e_dt > s_dt:
                busy_events.append(CalendarBusyEvent(ev.get("summary", "已约面试"), s_dt, e_dt))

    slots = compute_free_slots_from_busy(
        busy_events,
        reference_now=ref_start,
        days_ahead=eff_days,
        slot_minutes=slot_minutes_eff,
        buffer_minutes=buffer_minutes_eff,
        max_slots=8,
    )
    if target_date.strip():
        slots = [s for s in slots if s["start"].startswith(target_date.strip())]

    result = {
        "ok": True,
        "mode": "live" if settings.is_feishu_app_configured else "simulated",
        "data_source": data_source,
        "permission_missing": permission_missing,
        "busy_events": [b.to_dict() for b in sorted(busy_events, key=lambda x: x.start)],
        "recommended_slots": slots[:6],
        "message": (
            f"已扫描{'真实飞书日历' if settings.is_feishu_app_configured else '演示日历'}，"
            f"检测到 {len(busy_events)} 个忙碌时段，推荐 {len(slots[:6])} 个无冲突 {slot_minutes_eff} 分钟面试空档。"
        ),
    }
    with _FREEBUSY_CACHE_LOCK:
        _FREEBUSY_CACHE[cache_key] = (time.time(), deepcopy(result))
    return result


def create_feishu_interview_event(
    db: Session,
    *,
    candidate: Candidate,
    jd: JobDescription,
    start_str: str,
    end_str: str = "",
    duration_minutes: int = 60,
    organizer_open_id: str = "",
    attendee_open_ids: list[str] | None = None,
    interviewer_name: str = "面试官",
    auto_create_doc: bool = True,
    notes: str = "",
    check_conflict: bool = True,
    refresh_freebusy: bool = True,
    background_chat_id: str = "",
) -> dict[str, Any]:
    """Book a meeting. IM callers can receive a missing workbook separately in the same chat."""
    from backend.services.lark_cli import CalendarBusyEvent, _parse_dt_cn, validate_interview_slot

    dt_start = _parse_dt_cn(start_str)
    if not dt_start:
        return {"ok": False, "error_code": "invalid_time", "message": f"无法解析开始时间「{start_str}」，请提供如 2026-12-21 15:00 格式。"}
    dt_end = _parse_dt_cn(end_str) if end_str.strip() else (dt_start + timedelta(minutes=max(15, min(240, int(duration_minutes or 60)))))
    if not dt_end:
        return {"ok": False, "error_code": "invalid_time", "message": f"无法解析结束时间「{end_str}」。"}

    start_fmt = dt_start.strftime("%Y-%m-%d %H:%M")
    end_fmt = dt_end.strftime("%Y-%m-%d %H:%M")

    # Optional conflict check
    busy_for_check: list[CalendarBusyEvent] = []
    if check_conflict:
        fb = query_feishu_freebusy(
            db,
            user_open_id=organizer_open_id,
            days_ahead=max(3, (dt_start.date() - datetime.now(CN_TZ).date()).days + 1),
            refresh=refresh_freebusy,
        )
        if not fb.get("ok"):
            return fb
        for b in fb.get("busy_events") or []:
            bs = _parse_dt_cn(b.get("start", ""))
            be = _parse_dt_cn(b.get("end", ""))
            if bs and be:
                busy_for_check.append(CalendarBusyEvent(b.get("title", "已有日程"), bs, be))

    _, _, val_err = validate_interview_slot(start_fmt, end_fmt, busy_for_check, buffer_minutes=15)
    if val_err:
        return {"ok": False, **val_err}

    # If candidate already completed a Round-1 AI interview with a transcript + 10 2nd-round questions Cloud Doc,
    # reuse that doc directly for the human 2nd-round interview instead of redundantly generating a Scenario-1 workbook!
    completed_tx_doc_url = ""
    if not (candidate.feishu_doc_url or "").strip():
        latest_done_sess = (
            db.query(InterviewSession)
            .filter(
                InterviewSession.candidate_id == candidate.id,
                InterviewSession.status == "completed",
                InterviewSession.transcript_doc_url != "",
            )
            .order_by(InterviewSession.completed_at.desc())
            .first()
        )
        if latest_done_sess and str(getattr(latest_done_sess, "transcript_doc_url", "") or "").startswith(("http://", "https://")):
            completed_tx_doc_url = str(latest_done_sess.transcript_doc_url).strip()

    has_existing_doc = bool((candidate.feishu_doc_url or "").strip() or completed_tx_doc_url)
    defer_doc = bool(background_chat_id and auto_create_doc and not has_existing_doc)
    if settings.is_feishu_app_configured and not defer_doc:
        ensure_candidate_feishu_resume_url(db, candidate)

    if auto_create_doc and not defer_doc and not has_existing_doc and settings.is_feishu_app_configured:
        try:
            create_feishu_doc_via_openapi(db, candidate=candidate, jd=jd, sync_bitable=False, notify_chat=False)
            db.refresh(candidate)
        except Exception:
            pass

    doc_url = (candidate.feishu_doc_url or "").strip() or completed_tx_doc_url
    doc_is_round2_transcript = bool(completed_tx_doc_url and not (candidate.feishu_doc_url or "").strip())
    resume_url = (getattr(candidate, "feishu_resume_url", "") or "").strip()
    summary = f"【正式面试】{candidate.name} - {jd.title}"
    desc_lines = [
        f"候选人：{candidate.name}（AI 匹配分 {candidate.overall_score:.1f} / 10 · {candidate.recommendation}）",
        f"应聘岗位：{jd.title}（{jd.department}）",
        f"面试官：{interviewer_name}",
        (
            f"AI初面逐字稿与真人复试建议题云文档：{doc_url}"
            if doc_is_round2_transcript
            else f"五段式面试题本云文档：{doc_url or '可在 HirePilot 一键生成'}"
        ),
    ]
    if resume_url:
        desc_lines.append(f"候选人简历原件：{resume_url}")
    if notes.strip():
        desc_lines.append(f"附加备注：{notes.strip()}")
    description = "\n".join(desc_lines)

    if not settings.is_feishu_app_configured:
        sim_event_id = f"sim_evt_{candidate.id[-6:]}_{int(dt_start.timestamp())}"
        if candidate.pipeline_status in ("screened", "talent_pool"):
            candidate.pipeline_status = "advance_interview"
        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="simulated",
            candidate_id=candidate.id,
            external_id=sim_event_id,
            title=f"预约面试日程(沙盒) · {candidate.name} ({start_fmt})",
            status="success",
            payload_json=json.dumps({"summary": summary, "start_time": start_fmt, "end_time": end_fmt}, ensure_ascii=False),
            response_json=json.dumps(
                {
                    "calendar_action": "create",
                    "event_id": sim_event_id,
                    "summary": summary,
                    "start_time": start_fmt,
                    "end_time": end_fmt,
                    "description": description,
                    "vc_url": "",
                },
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "simulated",
            "executed_live": False,
            "event_id": sim_event_id,
            "summary": summary,
            "start_time": start_fmt,
            "end_time": end_fmt,
            "vc_url": "",
            "app_link": "",
            "doc_url": doc_url,
            "doc_is_round2_transcript": doc_is_round2_transcript,
            "resume_url": resume_url,
            "pipeline_status": candidate.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
            "message": f"已在演示日历预约面试「{summary}」（{start_fmt} ~ {end_fmt}），并推进候选人状态为「{PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)}」。",
        }

    cal_res = ensure_hiring_calendar()
    if not cal_res.get("ok"):
        return cal_res
    cal_id = str(cal_res["calendar_id"])

    try:
        headers = _feishu_headers()
        body = {
            "summary": summary,
            "description": description,
            "need_notification": True,
            "start_time": {"timestamp": str(int(dt_start.timestamp())), "timezone": "Asia/Shanghai"},
            "end_time": {"timestamp": str(int(dt_end.timestamp())), "timezone": "Asia/Shanghai"},
            "vchat": {"vc_type": "vc"},
            "attendee_ability": "can_modify_event",
        }
        with _feishu_client(timeout=20.0) as client:
            r = client.post(
                f"https://open.feishu.cn/open-apis/calendar/v4/calendars/{cal_id}/events",
                headers=headers,
                json=body,
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code >= 400 or data.get("code") != 0:
                perm = _is_feishu_permission_error(data)
                return {
                    "ok": False,
                    "mode": "live",
                    "permission_missing": perm,
                    "required_scope": "calendar:calendar",
                    "message": (
                        "飞书应用缺少创建日程权限 `calendar:calendar`，请在飞书开放平台权限管理勾选并发布版本。"
                        if perm
                        else f"创建飞书面试日程失败: {data}"
                    ),
                }
            ev_obj = (data.get("data") or {}).get("event") or {}
            event_id = str(ev_obj.get("event_id") or "")
            vc_url = str((ev_obj.get("vchat") or {}).get("meeting_url") or "")
            app_link = str(ev_obj.get("app_link") or "")

            # Invite organizer (HR chatting in DM) + any extra attendees so event appears on their Feishu Calendar!
            invite_ids: list[str] = []
            if organizer_open_id.strip().startswith("ou_"):
                invite_ids.append(organizer_open_id.strip())
            for oid in attendee_open_ids or []:
                clean_oid = str(oid or "").strip()
                if clean_oid.startswith("ou_") and clean_oid not in invite_ids:
                    invite_ids.append(clean_oid)
            invited_ok = False
            if event_id and invite_ids:
                r_att = client.post(
                    f"https://open.feishu.cn/open-apis/calendar/v4/calendars/{cal_id}/events/{event_id}/attendees",
                    headers=headers,
                    params={"user_id_type": "open_id"},
                    json={
                        "attendees": [{"type": "user", "user_id": oid} for oid in invite_ids],
                        "need_notification": True,
                    },
                )
                att_data = r_att.json() if r_att.headers.get("content-type", "").startswith("application/json") else {}
                invited_ok = r_att.status_code < 400 and att_data.get("code") == 0

        if candidate.pipeline_status in ("screened", "talent_pool"):
            candidate.pipeline_status = "advance_interview"

        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            external_id=event_id,
            title=f"飞书日历约面成功 · {candidate.name} ({start_fmt})",
            status="success",
            payload_json=json.dumps({"calendar_id": cal_id, "summary": summary, "start_time": start_fmt, "end_time": end_fmt}, ensure_ascii=False),
            response_json=json.dumps(
                {
                    "calendar_action": "create",
                    "event_id": event_id,
                    "vc_url": vc_url,
                    "app_link": app_link,
                    "invited_attendees": invite_ids,
                    "invited_ok": invited_ok,
                },
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()
        db.refresh(candidate)
        _invalidate_freebusy_cache()

        # A completed booking must stay successful even if a follow-up service is unavailable.
        try:
            if background_chat_id:
                schedule_live_bitable_upsert([candidate.id], reason="飞书日历约面")
                if defer_doc:
                    _BOOKING_DOC_EXECUTOR.submit(_send_booking_workbook, candidate.id, jd.id, background_chat_id)
            elif settings.feishu_auto_sync_bitable and settings.is_feishu_bitable_configured:
                sync_candidate_to_bitable(db, candidate, jd, reason="飞书日历约面")
        except Exception:
            defer_doc = False
            logging.exception("Failed to start post-booking work for %s", candidate.id)

        return {
            "ok": True,
            "mode": "live",
            "executed_live": True,
            "calendar_id": cal_id,
            "event_id": event_id,
            "summary": summary,
            "start_time": start_fmt,
            "end_time": end_fmt,
            "vc_url": vc_url,
            "app_link": app_link,
            "doc_url": doc_url,
            "doc_is_round2_transcript": doc_is_round2_transcript,
            "resume_url": resume_url,
            "invited_ok": invited_ok,
            "enrichment_deferred": defer_doc,
            "pipeline_status": candidate.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
            "message": (
                f"已成功创建真实飞书面试日程「{summary}」（{start_fmt} ~ {end_fmt}），"
                f"{'已发送飞书日程邀请至你的日历，' if invited_ok else ''}"
                f"当前状态为「{PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)}」。"
            ),
        }
    except Exception as exc:
        return {"ok": False, "mode": "live", "message": f"创建飞书面试日程异常: {exc}"}


def update_feishu_calendar_event(
    db: Session,
    *,
    event_id: str,
    start_str: str = "",
    end_str: str = "",
    duration_minutes: int = 60,
    summary: str = "",
    description: str = "",
) -> dict[str, Any]:
    """Reschedule or update an existing HirePilot Feishu Calendar event (`PATCH .../events/{event_id}`)."""
    from backend.services.lark_cli import _parse_dt_cn

    clean_id = (event_id or "").strip()
    if not clean_id:
        return {"ok": False, "message": "缺少需要修改的日程 event_id"}

    patch_body: dict[str, Any] = {"need_notification": True}
    start_fmt = ""
    end_fmt = ""
    if start_str.strip():
        dt_start = _parse_dt_cn(start_str)
        if not dt_start:
            return {"ok": False, "message": f"无法解析新的开始时间：{start_str}"}
        dt_end = _parse_dt_cn(end_str) if end_str.strip() else (dt_start + timedelta(minutes=max(15, min(240, int(duration_minutes or 60)))))
        if not dt_end or dt_end <= dt_start:
            return {"ok": False, "message": "新的结束时间必须晚于开始时间"}
        start_fmt = dt_start.strftime("%Y-%m-%d %H:%M")
        end_fmt = dt_end.strftime("%Y-%m-%d %H:%M")
        patch_body["start_time"] = {"timestamp": str(int(dt_start.timestamp())), "timezone": "Asia/Shanghai"}
        patch_body["end_time"] = {"timestamp": str(int(dt_end.timestamp())), "timezone": "Asia/Shanghai"}
    if summary.strip():
        patch_body["summary"] = summary.strip()
    if description.strip():
        patch_body["description"] = description.strip()

    if not settings.is_feishu_app_configured:
        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="simulated",
            external_id=clean_id,
            title=f"修改面试日程(沙盒) · {clean_id}",
            status="success",
            payload_json=json.dumps({"event_id": clean_id, "start_time": start_fmt, "end_time": end_fmt}, ensure_ascii=False),
            response_json=json.dumps(
                {
                    "calendar_action": "update",
                    "event_id": clean_id,
                    "summary": summary.strip(),
                    "start_time": start_fmt,
                    "end_time": end_fmt,
                    "description": description.strip(),
                },
                ensure_ascii=False,
            ),
        )
        db.add(log)
        db.commit()
        _invalidate_freebusy_cache()
        return {
            "ok": True,
            "mode": "simulated",
            "event_id": clean_id,
            "start_time": start_fmt,
            "end_time": end_fmt,
            "message": f"已在演示日历更新日程 {clean_id}" + (f"（新时间：{start_fmt} ~ {end_fmt}）" if start_fmt else ""),
        }

    cal_res = ensure_hiring_calendar()
    if not cal_res.get("ok"):
        return cal_res
    cal_id = str(cal_res["calendar_id"])

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=15.0) as client:
            r = client.patch(
                f"https://open.feishu.cn/open-apis/calendar/v4/calendars/{cal_id}/events/{clean_id}",
                headers=headers,
                json=patch_body,
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code >= 400 or data.get("code") != 0:
                perm = _is_feishu_permission_error(data)
                return {
                    "ok": False,
                    "mode": "live",
                    "permission_missing": perm,
                    "required_scope": "calendar:calendar",
                    "message": f"更新飞书日程失败: {data}",
                }
        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="live",
            external_id=clean_id,
            title=f"飞书日历改期成功 · {clean_id}",
            status="success",
            payload_json=json.dumps({"calendar_id": cal_id, "start_time": start_fmt, "end_time": end_fmt}, ensure_ascii=False),
            response_json=json.dumps({"calendar_action": "update", "event_id": clean_id}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        _invalidate_freebusy_cache()
        return {
            "ok": True,
            "mode": "live",
            "event_id": clean_id,
            "start_time": start_fmt,
            "end_time": end_fmt,
            "message": f"已更新真实飞书日程（{clean_id}）并通知参会人" + (f"：新时段 {start_fmt} ~ {end_fmt}" if start_fmt else ""),
        }
    except Exception as exc:
        return {"ok": False, "mode": "live", "message": f"更新飞书日程异常: {exc}"}


def delete_feishu_calendar_event(
    db: Session,
    *,
    event_id: str,
    reason: str = "",
) -> dict[str, Any]:
    """Cancel & delete an existing HirePilot Feishu Calendar event (`DELETE .../events/{event_id}`)."""
    clean_id = (event_id or "").strip()
    if not clean_id:
        return {"ok": False, "message": "缺少需要取消的日程 event_id"}

    if not settings.is_feishu_app_configured:
        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="simulated",
            external_id=clean_id,
            title=f"取消面试日程(沙盒) · {clean_id}",
            status="success",
            payload_json=json.dumps({"event_id": clean_id, "reason": reason}, ensure_ascii=False),
            response_json=json.dumps({"calendar_action": "delete", "event_id": clean_id}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {"ok": True, "mode": "simulated", "event_id": clean_id, "message": f"已取消演示日历中的日程 {clean_id}"}

    cal_res = ensure_hiring_calendar()
    if not cal_res.get("ok"):
        return cal_res
    cal_id = str(cal_res["calendar_id"])

    try:
        headers = _feishu_headers()
        with _feishu_client(timeout=15.0) as client:
            r = client.delete(
                f"https://open.feishu.cn/open-apis/calendar/v4/calendars/{cal_id}/events/{clean_id}",
                headers=headers,
                params={"need_notification": "true"},
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code >= 400 or data.get("code") != 0:
                perm = _is_feishu_permission_error(data)
                return {
                    "ok": False,
                    "mode": "live",
                    "permission_missing": perm,
                    "required_scope": "calendar:calendar",
                    "message": f"取消飞书日程失败: {data}",
                }
        log = FeishuEventLog(
            event_type="feishu_calendar",
            direction="outbound",
            mode="live",
            external_id=clean_id,
            title=f"飞书日历取消日程成功 · {clean_id}",
            status="success",
            payload_json=json.dumps({"calendar_id": cal_id, "reason": reason}, ensure_ascii=False),
            response_json=json.dumps({"calendar_action": "delete", "event_id": clean_id}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        _invalidate_freebusy_cache()
        return {"ok": True, "mode": "live", "event_id": clean_id, "message": f"已成功取消真实飞书面试日程（{clean_id}）并通知参会人。"}
    except Exception as exc:
        return {"ok": False, "mode": "live", "message": f"取消飞书日程异常: {exc}"}
