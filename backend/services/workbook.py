"""Unified 5-Stage Interview Workbook Planner & Custom Must-Ask Question Manager.

Bridges Scenario 1 (Resume Screening & Tailored Workbook) with Scenario 2 (AI Interviewer):
1. Classifies every workbook question into the 5 deterministic interview stages:
   - `intro`: 自我介绍 (Stage 1)
   - `project_intro`: 最近项目概述 (Stage 2)
   - `project_probe`: 项目递进追问 (Stage 3 — dynamic follow-up guided by workbook anchors + custom must-ask)
   - `jd_skill`: 岗位 JD 必备技术问题 (Stage 4 — deterministic from workbook + custom must-ask first!)
   - `closing_fit`: 开放问题 · 协作习惯与求职意向 (Stage 5 — deterministic from workbook + custom must-ask!)
2. Lets HR or technical interviewers append, edit, or delete custom must-ask questions (`source="custom"`,
   `must_ask=True`) after initial workbook generation, and guarantees the AI interviewer prioritizes them.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session

from backend.models.orm import Candidate

WORKBOOK_STAGE_ORDER = ("intro", "project_intro", "project_probe", "jd_skill", "closing_fit")

WORKBOOK_STAGE_LABELS: dict[str, str] = {
    "intro": "自我介绍",
    "project_intro": "最近项目概述",
    "project_probe": "项目递进追问",
    "jd_skill": "岗位技术问题",
    "closing_fit": "开放问题",
}

WORKBOOK_STAGE_SECTION_TITLES: dict[str, str] = {
    "intro": "阶段一：破冰开场 · 自我介绍",
    "project_intro": "阶段二：最近项目概述",
    "project_probe": "阶段三：项目递进追问（业务细节 → 技术方案 → 核心实现 → 难点优化）",
    "jd_skill": "阶段四：岗位 JD 必备技能问答（技术问题）",
    "closing_fit": "阶段五：收尾沟通 · 开放问题（协作习惯与求职意向）",
}

STAGE_TO_DEFAULT_CATEGORY: dict[str, str] = {
    "intro": "行为与STAR",
    "project_intro": "项目核验",
    "project_probe": "项目核验",
    "jd_skill": "技术深挖",
    "closing_fit": "行为与STAR",
}


def normalize_stage_key(raw_stage: str | None) -> str:
    """Normalize Chinese or English stage aliases into canonical 5-stage keys."""
    s = (raw_stage or "").strip().lower()
    if s in WORKBOOK_STAGE_ORDER:
        return s
    if any(k in s for k in ("自我介绍", "破冰", "开场", "intro")):
        return "intro"
    if any(k in s for k in ("项目概述", "最近项目", "介绍项目", "project_intro")):
        return "project_intro"
    if any(k in s for k in ("项目追问", "项目深挖", "项目核验", "project", "probe")):
        return "project_probe"
    if any(k in s for k in ("开放", "协作", "意向", "求职", "文化", "收尾", "closing", "open", "fit", "hr")):
        return "closing_fit"
    if any(k in s for k in ("技术", "技能", "专业", "系统设计", "架构", "skill", "tech")):
        return "jd_skill"
    return "jd_skill"


def classify_workbook_question_stage(
    q: dict[str, Any],
    idx: int = 1,
    total: int = 12,
) -> str:
    """Return canonical stage key (`intro` / `project_intro` / `project_probe` / `jd_skill` / `closing_fit`)."""
    explicit = str(q.get("stage") or "").strip().lower()
    if explicit in WORKBOOK_STAGE_ORDER:
        return explicit

    q_text = str(q.get("question") or "")
    anchor = str(q.get("resume_anchor") or "")
    cat = str(q.get("category") or "")
    combined = f"{q_text} {anchor}"

    if idx == 1 and any(k in combined for k in ("自我介绍", "破冰", "个人背景")):
        return "intro"
    if idx == 2 and any(k in combined for k in ("最近", "项目概述", "代表性项目")) or (idx == 2 and cat == "项目核验"):
        return "project_intro"
    if idx == total and any(k in combined for k in ("协作", "求职", "意向", "团队", "期待", "沟通方式", "30 天", "开放")):
        return "closing_fit"
    if (3 <= idx <= 6 and any(k in combined for k in ("项目", "业务", "架构", "实现", "难点", "踩坑", "复盘", "优化", "分工"))) or cat == "项目核验":
        return "project_probe"
    if any(k in combined for k in ("协作", "求职意向", "入职前 30 天", "沟通协作方式", "开放问题")):
        return "closing_fit"
    return "jd_skill"


def normalize_workbook_questions(raw_questions: list[dict[str, Any]] | str | None) -> list[dict[str, Any]]:
    """Parse & annotate each workbook question with canonical `stage`, `stage_label`, `source`, `must_ask`."""
    if isinstance(raw_questions, str):
        try:
            items = json.loads(raw_questions or "[]")
        except Exception:
            items = []
    elif isinstance(raw_questions, list):
        items = raw_questions
    else:
        items = []

    valid = [dict(q) for q in items if isinstance(q, dict) and str(q.get("question") or "").strip()]
    total = len(valid)
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(valid, start=1):
        stage = classify_workbook_question_stage(item, idx, total)
        source = "custom" if str(item.get("source") or "").strip().lower() == "custom" else "ai"
        # Only HR/Tech custom-added questions may carry `must_ask=True` so LLM-generated
        # questions can never accidentally hijack custom must-ask priority or badges.
        must_ask = bool(item.get("must_ask", True)) if source == "custom" else False
        qid = int(item.get("id") or idx)
        item["id"] = qid
        item["stage"] = stage
        item["stage_label"] = WORKBOOK_STAGE_LABELS.get(stage, "岗位技术问题")
        item["source"] = source
        item["must_ask"] = must_ask
        item["added_by"] = str(item.get("added_by") or ("技术面试官" if source == "custom" else "")).strip()
        normalized.append(item)
    return normalized


def partition_workbook_by_stage(
    raw_questions: list[dict[str, Any]] | str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Group workbook questions by stage, placing custom `must_ask` questions FIRST within each stage."""
    items = normalize_workbook_questions(raw_questions)
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in WORKBOOK_STAGE_ORDER}
    for q in items:
        buckets[q["stage"]].append(q)

    # Guarantee HR/Tech custom must-ask questions always come strictly first within their stage!
    for stage in WORKBOOK_STAGE_ORDER:
        custom_must = [q for q in buckets[stage] if q.get("source") == "custom" and q.get("must_ask")]
        custom_other = [q for q in buckets[stage] if q.get("source") == "custom" and not q.get("must_ask")]
        ai_rest = [q for q in buckets[stage] if q.get("source") != "custom"]
        buckets[stage] = custom_must + custom_other + ai_rest
    return buckets


def compute_effective_max_turns(
    raw_questions: list[dict[str, Any]] | str | None,
    requested_max_turns: int = 11,
) -> int:
    """Keep requested turns while ensuring extra custom must-ask questions aren't silently dropped (capped at 14)."""
    base = max(3, min(14, int(requested_max_turns or 11)))
    items = normalize_workbook_questions(raw_questions)
    custom_items = [q for q in items if q.get("source") == "custom"]
    if not custom_items:
        return base

    # Check if custom open-ended questions exceed the default 1 closing slot (or custom tech > 4)
    custom_closing = sum(1 for q in custom_items if q["stage"] == "closing_fit")
    custom_skills = sum(1 for q in custom_items if q["stage"] == "jd_skill")
    extra_needed = max(0, custom_closing - 1) + max(0, custom_skills - 4)
    return min(14, base + extra_needed)


def select_workbook_question_for_stage(
    raw_questions: list[dict[str, Any]] | str | None,
    *,
    stage: str,
    stage_idx: int = 1,
    asked_question_ids: set[int] | list[int] | None = None,
) -> dict[str, Any] | None:
    """Deterministically pick the next unasked workbook question for `(stage, stage_idx)`.

    Priority:
    1. Any unasked custom/must_ask question in this stage first.
    2. Otherwise the unasked workbook question in this stage (in workbook order).
    3. Never repeats an already-asked workbook question ID.
    """
    buckets = partition_workbook_by_stage(raw_questions)
    pool = buckets.get(stage) or []
    if not pool:
        return None

    asked_set = {int(x) for x in (asked_question_ids or []) if x is not None}
    unasked = [q for q in pool if int(q.get("id", 0)) not in asked_set]
    if not unasked:
        return None

    # Since custom must_ask questions are already sorted first in `pool`, taking unasked[0]
    # guarantees every custom question is asked first and sequentially covers the rest!
    # For project_probe where there are no unasked custom questions, try to match the facet index
    # (1=biz, 2=arch, 3=impl, 4=pitfalls) when available.
    if stage == "project_probe" and unasked[0].get("source") != "custom":
        pos = max(0, stage_idx - 1)
        if pos < len(pool) and int(pool[pos].get("id", 0)) not in asked_set:
            return pool[pos]
    return unasked[0]


def find_workbook_question_by_id(
    raw_questions: list[dict[str, Any]] | str | None,
    question_id: int | None,
) -> dict[str, Any] | None:
    if question_id is None:
        return None
    for q in normalize_workbook_questions(raw_questions):
        if int(q.get("id", 0)) == int(question_id):
            return q
    return None


def extract_asked_workbook_ids(transcript: list[dict[str, Any]]) -> set[int]:
    """Collect all workbook question IDs already asked by the interviewer in this session."""
    asked: set[int] = set()
    for msg in transcript or []:
        if msg.get("role") == "interviewer" and msg.get("workbook_question_id") is not None:
            try:
                asked.add(int(msg["workbook_question_id"]))
            except (TypeError, ValueError):
                pass
    return asked


def add_custom_question_to_candidate(
    db: Session,
    candidate: Candidate,
    *,
    question: str,
    stage: str = "jd_skill",
    added_by: str = "技术面试官",
    competency_focus: str = "",
    expected_good_answer: str = "",
    scoring_rubric: str = "",
    difficulty: str = "进阶",
    resume_anchor: str = "",
    must_ask: bool = True,
) -> dict[str, Any]:
    """Append an HR/Tech interviewer custom must-ask question to `candidate.questions_json`."""
    q_text = (question or "").strip()
    if len(q_text) < 4:
        raise ValueError("自定义问题正文至少需要 4 个字")

    canonical_stage = normalize_stage_key(stage)
    existing = normalize_workbook_questions(candidate.questions_json)
    next_id = max((int(q.get("id", 0)) for q in existing), default=0) + 1
    author = (added_by or "技术面试官").strip() or "技术面试官"
    diff = difficulty if difficulty in ("基础", "进阶", "专家") else "进阶"

    new_q: dict[str, Any] = {
        "id": next_id,
        "category": STAGE_TO_DEFAULT_CATEGORY.get(canonical_stage, "技术深挖"),
        "difficulty": diff,
        "question": q_text,
        "competency_focus": (competency_focus or "").strip() or f"{author}定向必考项（{WORKBOOK_STAGE_LABELS[canonical_stage]}）",
        "resume_anchor": (resume_anchor or "").strip() or f"{author}特别补充必问题",
        "expected_good_answer": (expected_good_answer or "").strip() or "候选人能围绕问题正面回应、思路清晰、结合真实工程或业务实践给出合理说明。",
        "scoring_rubric": (scoring_rubric or "").strip() or "5分：回应切题扎实且有实战洞察；3分：基本理解但深度一般；1分：明显答非所问或缺乏基本认识。",
        "follow_up_hint": "结合候选人第一轮回答，顺势追问具体落地方案或实际边界。",
        "stage": canonical_stage,
        "stage_label": WORKBOOK_STAGE_LABELS[canonical_stage],
        "source": "custom",
        "added_by": author,
        "must_ask": bool(must_ask),
    }

    existing.append(new_q)
    candidate.questions_json = json.dumps(existing, ensure_ascii=False)
    db.commit()
    db.refresh(candidate)
    return new_q


def update_candidate_workbook_question(
    db: Session,
    candidate: Candidate,
    question_id: int,
    *,
    question: str | None = None,
    stage: str | None = None,
    added_by: str | None = None,
    competency_focus: str | None = None,
    expected_good_answer: str | None = None,
    scoring_rubric: str | None = None,
    difficulty: str | None = None,
    must_ask: bool | None = None,
) -> dict[str, Any] | None:
    """Edit an existing workbook question in place."""
    existing = normalize_workbook_questions(candidate.questions_json)
    updated: dict[str, Any] | None = None
    for item in existing:
        if int(item.get("id", 0)) == int(question_id):
            if question is not None and question.strip():
                item["question"] = question.strip()
            if stage is not None and stage.strip():
                cs = normalize_stage_key(stage)
                item["stage"] = cs
                item["stage_label"] = WORKBOOK_STAGE_LABELS[cs]
                if item.get("source") == "custom":
                    item["category"] = STAGE_TO_DEFAULT_CATEGORY.get(cs, item.get("category", "技术深挖"))
            if added_by is not None:
                item["added_by"] = added_by.strip()
            if competency_focus is not None:
                item["competency_focus"] = competency_focus.strip()
            if expected_good_answer is not None:
                item["expected_good_answer"] = expected_good_answer.strip()
            if scoring_rubric is not None:
                item["scoring_rubric"] = scoring_rubric.strip()
            if difficulty in ("基础", "进阶", "专家"):
                item["difficulty"] = difficulty
            if must_ask is not None:
                item["must_ask"] = bool(must_ask)
            updated = item
            break
    if updated is None:
        return None
    candidate.questions_json = json.dumps(existing, ensure_ascii=False)
    db.commit()
    db.refresh(candidate)
    return updated


def delete_candidate_workbook_question(
    db: Session,
    candidate: Candidate,
    question_id: int,
) -> bool:
    """Remove a question by ID from `candidate.questions_json`."""
    existing = normalize_workbook_questions(candidate.questions_json)
    kept = [q for q in existing if int(q.get("id", 0)) != int(question_id)]
    if len(kept) == len(existing):
        return False
    candidate.questions_json = json.dumps(kept, ensure_ascii=False)
    db.commit()
    db.refresh(candidate)
    return True
