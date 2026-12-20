"""Curated Real-World Interview Question Bank & RAG Retrieval Service.

Provides fast, zero-dependency, deterministic retrieval over `backend/data/interview_question_bank.json`
(distilled & privacy-scrubbed from real AI/Engineering interviews) to ground:
1. Scenario 2 (AI First-Round Screening Interviewer) — Phase 4 JD Must-Have Skill Q&A (Q7-Q10)
   and real senior-interviewer answer rubrics (`point_analysis`, `answer_thoughts`).
2. Scenario 1 (Tailored 10-15 Question Generator) — Real-world question & rubric grounding.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

BANK_PATH = Path(__file__).resolve().parent.parent / "data" / "interview_question_bank.json"

# Canonical skill/keyword -> bank tag mapping so JD skills retrieve accurately even with aliases
SKILL_TO_TAGS: dict[str, list[str]] = {
    "langgraph": ["LangGraph", "Agent"],
    "langchain": ["LangChain", "LangGraph", "Agent"],
    "llamaindex": ["RAG", "Embedding/向量库", "LangChain"],
    "agent": ["Agent", "LangGraph", "MCP", "Function Calling"],
    "智能体": ["Agent", "LangGraph", "MCP"],
    "multi-agent": ["Agent", "LangGraph"],
    "多智能体": ["Agent", "LangGraph"],
    "mcp": ["MCP", "Function Calling", "Agent"],
    "function calling": ["Function Calling", "MCP", "Agent"],
    "tool": ["Function Calling", "MCP", "Agent"],
    "工具调用": ["Function Calling", "MCP", "Agent"],
    "rag": ["RAG", "Embedding/向量库", "幻觉/可靠性"],
    "检索": ["RAG", "Embedding/向量库"],
    "知识库": ["RAG", "Embedding/向量库"],
    "向量": ["Embedding/向量库", "RAG"],
    "embedding": ["Embedding/向量库", "RAG"],
    "milvus": ["Embedding/向量库", "RAG"],
    "chroma": ["Embedding/向量库", "RAG"],
    "rerank": ["RAG", "Embedding/向量库"],
    "重排": ["RAG"],
    "prompt": ["Prompt/上下文工程", "幻觉/可靠性"],
    "提示词": ["Prompt/上下文工程"],
    "context": ["Prompt/上下文工程", "Memory/记忆管理"],
    "记忆": ["Memory/记忆管理", "Agent"],
    "memory": ["Memory/记忆管理", "Agent"],
    "幻觉": ["幻觉/可靠性", "RAG", "Prompt/上下文工程"],
    "eval": ["模型评测/Eval", "RAG", "幻觉/可靠性"],
    "评测": ["模型评测/Eval", "RAG"],
    "python": ["Python", "FastAPI/Web后端"],
    "fastapi": ["FastAPI/Web后端", "Python"],
    "pydantic": ["Python", "FastAPI/Web后端", "Prompt/上下文工程"],
    "后端": ["FastAPI/Web后端", "数据库/SQL", "Redis/缓存"],
    "redis": ["Redis/缓存", "并发/分布式"],
    "缓存": ["Redis/缓存"],
    "mysql": ["数据库/SQL"],
    "postgresql": ["数据库/SQL", "Embedding/向量库"],
    "sqlite": ["数据库/SQL"],
    "sql": ["数据库/SQL"],
    "数据库": ["数据库/SQL", "Redis/缓存"],
    "并发": ["并发/分布式", "FastAPI/Web后端"],
    "异步": ["Python", "FastAPI/Web后端", "并发/分布式"],
    "docker": ["Docker/K8s/部署"],
    "k8s": ["Docker/K8s/部署"],
    "kubernetes": ["Docker/K8s/部署"],
    "linux": ["Docker/K8s/部署"],
    "部署": ["Docker/K8s/部署", "推理加速/量化/蒸馏"],
    "lora": ["微调/LoRA/对齐"],
    "微调": ["微调/LoRA/对齐"],
    "sft": ["微调/LoRA/对齐"],
    "rlhf": ["微调/LoRA/对齐"],
    "dpo": ["微调/LoRA/对齐"],
    "transformer": ["Transformer/大模型原理"],
    "llm": ["Transformer/大模型原理", "Prompt/上下文工程", "Agent"],
    "大模型": ["Transformer/大模型原理", "Prompt/上下文工程", "Agent"],
    "量化": ["推理加速/量化/蒸馏"],
    "蒸馏": ["推理加速/量化/蒸馏"],
    "vllm": ["推理加速/量化/蒸馏"],
}


# High-level skill families so Q7-Q10 span distinct technical pillars rather than repeating the same stack
SKILL_FAMILY_RULES: list[tuple[str, list[str], list[str]]] = [
    # (family_id, match_keywords, preferred_anchor_keywords)
    ("python_backend", ["python", "fastapi", "flask", "django", "pydantic", "uvicorn", "后端", "异步"], ["python", "fastapi"]),
    ("agent_orchestration", ["langgraph", "langchain", "multi-agent", "多智能体", "agent", "智能体", "a2a", "编排", "工作流"], ["langgraph", "multi-agent", "多智能体", "agent"]),
    ("rag_retrieval", ["rag", "llamaindex", "检索", "知识库", "向量", "embedding", "milvus", "chroma", "faiss", "rerank", "重排", "切片", "文档解析"], ["rag", "混合检索", "知识库", "向量"]),
    ("tool_protocol", ["mcp", "function calling", "tool calling", "工具调用"], ["mcp", "function calling"]),
    ("llm_governance", ["prompt", "提示词", "context", "幻觉", "harness", "结构化输出", "评测", "eval", "记忆", "memory"], ["prompt", "幻觉", "记忆", "评测"]),
    ("data_storage", ["mysql", "postgresql", "sqlite", "sql", "数据库", "redis", "缓存"], ["redis", "mysql", "postgresql", "数据库"]),
    ("model_training", ["lora", "qlora", "微调", "sft", "rlhf", "dpo", "transformer", "量化", "蒸馏", "vllm"], ["lora", "微调", "transformer", "vllm"]),
    ("infra_ops", ["docker", "k8s", "kubernetes", "linux", "容器", "部署", "ci/cd", "并发", "消息队列", "kafka"], ["docker", "k8s", "并发"]),
]


def classify_skill_family(skill: str) -> str:
    """Map a skill string to its canonical technical pillar (or a unique custom family)."""
    low = (skill or "").strip().lower()
    if not low:
        return "custom:empty"
    for family_id, match_kws, _ in SKILL_FAMILY_RULES:
        if any(k in low for k in match_kws):
            return family_id
    return f"custom:{low}"


def select_diverse_jd_skills(
    must_have_skills: list[str],
    domain_keywords: list[str] | None = None,
    limit: int = 8,
) -> list[str]:
    """Select an ordered list of JD skills spanning distinct skill families first (1 representative per family).

    For example, ['Python', 'FastAPI', 'Pydantic', 'LangGraph', 'LangChain', 'LlamaIndex', 'RAG 混合检索', 'Prompt 工程', 'MCP']
    yields ['Python', 'LangGraph', 'RAG 混合检索', 'Prompt 工程', 'MCP', ...] so 4 JD skill rounds cover 4 distinct pillars.
    """
    raw_skills = list(dict.fromkeys([s.strip() for s in [*(must_have_skills or []), *(domain_keywords or [])] if s and s.strip()]))
    if not raw_skills:
        return []

    family_buckets: dict[str, list[str]] = {}
    family_order: list[str] = []
    for sk in raw_skills:
        fam = classify_skill_family(sk)
        if fam not in family_buckets:
            family_buckets[fam] = []
            family_order.append(fam)
        family_buckets[fam].append(sk)

    anchors_by_family = {fam: anchors for fam, _, anchors in SKILL_FAMILY_RULES}
    picked: list[str] = []
    used_skills: set[str] = set()

    # Pass 1: Pick the best anchor representative from each skill family in order of first appearance
    for fam in family_order:
        if len(picked) >= limit:
            break
        bucket = family_buckets[fam]
        anchors = anchors_by_family.get(fam, [])
        best = bucket[0]
        for anchor in anchors:
            hit = next((sk for sk in bucket if anchor in sk.lower()), None)
            if hit:
                best = hit
                break
        picked.append(best)
        used_skills.add(best)

    # Pass 2: Fill any remaining slots up to `limit` with additional JD skills
    if len(picked) < limit:
        for sk in raw_skills:
            if len(picked) >= limit:
                break
            if sk not in used_skills:
                picked.append(sk)
                used_skills.add(sk)

    return picked


@lru_cache(maxsize=1)
def load_question_bank() -> list[dict[str, Any]]:
    """Load and cache the curated zero-PII interview question bank."""
    if not BANK_PATH.exists():
        return []
    try:
        data = json.loads(BANK_PATH.read_text(encoding="utf-8"))
        return [row for row in data if isinstance(row, dict) and row.get("question")]
    except Exception:
        return []


def get_question_bank_stats() -> dict[str, Any]:
    """Return lightweight stats for health checks and telemetry."""
    bank = load_question_bank()
    tag_counts: dict[str, int] = {}
    for row in bank:
        for t in row.get("tags", []):
            tag_counts[t] = tag_counts.get(t, 0) + 1
    top_tags = sorted(tag_counts.items(), key=lambda kv: -kv[1])[:10]
    return {
        "total_questions": len(bank),
        "covered_domains": len(tag_counts),
        "top_domains": [{"domain": k, "count": v} for k, v in top_tags],
    }


def _char_trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[\s\W_]+", "", (text or "").lower())
    if len(cleaned) < 3:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def _is_too_similar(q: str, history_texts: list[str], threshold: float = 0.38) -> bool:
    q_grams = _char_trigrams(q)
    if not q_grams:
        return False
    for prev in history_texts:
        p_grams = _char_trigrams(prev)
        if not p_grams:
            continue
        inter = len(q_grams & p_grams)
        if inter / max(1, min(len(q_grams), len(p_grams))) >= threshold:
            return True
    return False


def _resolve_target_tags(skill_text: str) -> list[str]:
    low = (skill_text or "").strip().lower()
    if not low:
        return []
    tags: list[str] = []
    for kw, mapped in SKILL_TO_TAGS.items():
        if kw in low:
            for t in mapped:
                if t not in tags:
                    tags.append(t)
    return tags


def retrieve_questions_for_skill(
    skill: str,
    *,
    already_asked: list[str] | None = None,
    used_ids: set[str] | None = None,
    prefer_difficulty: str = "基础",
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Retrieve best matching standalone real interview questions for one specific JD skill."""
    bank = load_question_bank()
    if not bank or not (skill or "").strip():
        return []

    low_skill = skill.strip().lower()
    target_tags = _resolve_target_tags(low_skill)
    tokens = [tok for tok in re.split(r"[\s/,，、·()（）+\-]+", low_skill) if len(tok) >= 2]
    asked_list = list(already_asked or [])
    excluded_ids = set(used_ids or set())

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in bank:
        if item.get("id") in excluded_ids:
            continue
        q = item.get("question", "")
        if _is_too_similar(q, asked_list):
            continue

        q_low = q.lower()
        pa_low = (item.get("point_analysis") or "").lower()
        item_tags = item.get("tags", [])

        score = 0.0
        # Direct skill mention in question text is the strongest signal
        if low_skill in q_low:
            score += 6.0
        for tok in tokens:
            if tok in q_low:
                score += 2.5
            elif tok in pa_low:
                score += 1.0

        # Canonical tag match
        for idx, t in enumerate(target_tags):
            if t in item_tags:
                score += max(1.5, 4.0 - idx * 0.9)

        if score <= 0.0:
            continue

        # Prefer friendly foundational questions for first-round screening
        if prefer_difficulty and item.get("difficulty") == prefer_difficulty:
            score += 1.2
        # Prefer crisp conceptual / comparison / how-to questions over bare yes/no questions
        if re.search(r"原理|区别|作用|机制|核心|如何|为什么|优缺点|场景|流程|概念|设计", q):
            score += 1.4
        if q.endswith(("吗？", "吗?")) and not re.search(r"区别|原理|如何|为什么|作用|机制", q):
            score -= 1.8
        # Prefer crisp, conversational length (16-62 chars)
        if 16 <= len(q) <= 62:
            score += 0.6

        scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], len(pair[1].get("question", ""))))
    picked: list[dict[str, Any]] = []
    for _, item in scored:
        if any(_is_too_similar(item["question"], [p["question"]], threshold=0.45) for p in picked):
            continue
        picked.append(item)
        if len(picked) >= top_k:
            break
    return picked


def retrieve_jd_skill_set(
    *,
    must_have_skills: list[str],
    domain_keywords: list[str] | None = None,
    already_asked: list[str] | None = None,
    prefer_difficulty: str = "基础",
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Retrieve `top_k` diverse real interview questions across distinct JD skill families."""
    ordered_skills = select_diverse_jd_skills(must_have_skills, domain_keywords, limit=max(8, top_k * 2))
    picked: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_primary_tags: set[str] = set()
    used_families: set[str] = set()
    asked = list(already_asked or [])

    # Pass 1: One distinct question per JD skill family, enforcing both family & tag diversity
    for sk in ordered_skills:
        if len(picked) >= top_k:
            break
        fam = classify_skill_family(sk)
        if fam in used_families:
            continue
        matches = retrieve_questions_for_skill(
            sk,
            already_asked=asked + [p["question"] for p in picked],
            used_ids=used_ids,
            prefer_difficulty=prefer_difficulty,
            top_k=3,
        )
        chosen = None
        for m in matches:
            primary = (m.get("tags") or [""])[0]
            if primary not in used_primary_tags:
                chosen = m
                break
        if chosen is None and matches:
            chosen = matches[0]
        if chosen is not None:
            used_ids.add(chosen["id"])
            used_families.add(fam)
            if chosen.get("tags"):
                used_primary_tags.add(chosen["tags"][0])
            picked.append({**chosen, "matched_skill": sk, "skill_family": fam})

    # Pass 2: If fewer than top_k matched directly, allow second hits on core JD skills
    if len(picked) < top_k:
        for sk in ordered_skills:
            if len(picked) >= top_k:
                break
            matches = retrieve_questions_for_skill(
                sk,
                already_asked=asked + [p["question"] for p in picked],
                used_ids=used_ids,
                prefer_difficulty=prefer_difficulty,
                top_k=2,
            )
            for m in matches:
                if len(picked) >= top_k:
                    break
                used_ids.add(m["id"])
                picked.append({**m, "matched_skill": sk})

    return picked


def find_rubric_for_question(question_text: str) -> dict[str, Any] | None:
    """Find the closest matching question rubric in the bank to ground answer evaluation."""
    bank = load_question_bank()
    if not bank or not (question_text or "").strip():
        return None
    q_grams = _char_trigrams(question_text)
    if not q_grams:
        return None
    best_score = 0.0
    best_item: dict[str, Any] | None = None
    for item in bank:
        cand_grams = _char_trigrams(item.get("question", ""))
        if not cand_grams:
            continue
        inter = len(q_grams & cand_grams)
        # Overlap coefficient works well even when interviewer wraps a bank question with conversational intro
        overlap = inter / max(1, min(len(q_grams), len(cand_grams)))
        if overlap > best_score:
            best_score = overlap
            best_item = item
    return best_item if best_score >= 0.35 else None


def format_bank_references_for_prompt(items: list[dict[str, Any]], include_rubric: bool = True) -> str:
    """Render retrieved real interview questions into a compact prompt grounding block."""
    if not items:
        return ""
    lines = ["<real_interview_question_bank_references>"]
    for idx, item in enumerate(items, start=1):
        skill_hint = f" | 对应技能: {item['matched_skill']}" if item.get("matched_skill") else ""
        tags_str = "/".join((item.get("tags") or [])[:2])
        lines.append(f"{idx}. [{tags_str}{skill_hint}] 真题参考：{item['question']}")
        if include_rubric:
            if item.get("point_analysis"):
                lines.append(f"   - 考察点：{item['point_analysis'][:140]}")
            if item.get("answer_thoughts"):
                lines.append(f"   - 参考答题思路：{item['answer_thoughts'][:180]}")
    lines.append("</real_interview_question_bank_references>")
    return "\n".join(lines)
