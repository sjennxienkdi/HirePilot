"""Structured Relational Talent Pool Index, NL2Filter Parser & Evidence Recall Engine.

Architectural Rationale:
Resumes extracted by LLM are structured entities (skills, years_experience, education_level,
location, work_experience, projects, overall_score, pipeline_status). Relying on a vector DB
or feature-hashing cosine similarity introduces noisy false-positive scores, fails hard
numerical/categorical filters ("3+ years", "Master's", "score >= 8.0"), and creates dual-write
sync bugs with SQLite.

This module uses SQLite as the single source of truth and provides:
1. NL2Filter (Natural Language -> Deterministic Structured Filters):
   Parses natural language queries into explicit constraints (min_years, min_education,
   min_score, location) + normalized search terms with recruitment domain synonym expansion.
2. Field-Weighted Exact/Lexical Structured Matching:
   Matches terms across structured fields with explicit priority weights:
   skills (4.0) > projects (3.0) > work_experience/title (2.2) > awards/summary/raw_text (1.2).
   Zero-hit noise candidates are strictly excluded; every hit returns explainable matched_terms,
   missed_terms, field sources, and a context-centered snippet.
3. Structured Facet Aggregation & Cross-JD Deduplication:
   Computes live top skill facets, education/location/status counts, and deduplicates candidates
   evaluated across multiple JDs (keeping their best matching record unless a specific JD is selected).
4. Deterministic Evidence Recall for Scenario 1 Screening:
   Replaces hash-vector RAG with structured project/work-experience chunk scoring against
   ParsedJD must-have/nice-to-have skills and domain keywords.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from backend.models.orm import Candidate, JobDescription
from backend.services.feishu import PIPELINE_STATUS_LABELS


# Canonical skill/concept synonym groups (lowercase)
SYNONYM_GROUPS: list[tuple[str, ...]] = [
    ("llm", "大模型", "大语言模型", "gpt", "qwen", "通义千问", "deepseek", "claude", "kimi", "anthropic", "openai"),
    ("langgraph", "stategraph", "langchain", "llamaindex", "工作流编排"),
    ("agent", "智能体", "多智能体", "multi-agent", "multiagent", "workflow", "工作流", "react", "function calling", "tool calling", "mcp", "fastmcp", "a2a"),
    ("harness", "runtime", "沙箱", "sandbox", "trace", "可观测", "langsmith", "prometheus", "grafana", "断点续跑", "确定性校验", "事件重放", "自愈", "fallback", "溯源"),
    ("rag", "检索增强", "bm25", "rrf", "bge-m3", "bge", "rerank", "crossencoder", "hyde", "ragas", "向量检索", "混合检索", "知识库"),
    ("finetune", "微调", "sft", "lora", "qlora", "deepspeed", "vllm", "sglang", "onnx", "知识蒸馏", "量化", "awq", "gptq", "grpo", "dpo", "rlhf"),
    ("python", "fastapi", "django", "flask", "asyncio", "pydantic"),
    ("golang", "go", "rust", "java", "c++", "typescript", "nodejs", "node.js"),
    ("frontend", "react", "vue", "nextjs", "tailwind", "streamlit", "gradio", "chainlit", "前端"),
    ("k8s", "kubernetes", "docker", "devops", "ci/cd", "容器", "微服务", "消息队列", "kafka", "高并发"),
    ("sql", "mysql", "postgresql", "sqlite", "redis", "mongodb", "neo4j", "minio", "pgvector", "elasticsearch", "数据库"),
    ("feishu", "飞书", "lark", "钉钉", "企业微信", "多维表格", "bitable", "webhook", "机器人", "openclaw"),
    ("multimodal", "多模态", "ocr", "paddleocr", "whisper", "funasr", "asr", "tts", "yolo", "opencv", "语音", "音频", "图像", "视觉"),
    ("prompt", "提示词", "prompt registry", "eval", "benchmark", "评测", "回归", "防幻觉", "结构化输出"),
    ("design_pm", "建筑学", "室内设计", "景观设计", "全屋定制", "装修", "酷家乐", "comfyui", "设计作品集", "审美", "产品经理"),
    ("game_trade", "游戏资产", "估值", "动态定价", "交易撮合", "供需匹配", "议价", "反欺诈", "风控"),
    ("fusion_rd", "可控核聚变", "核聚变", "聚变装置", "托卡马克", "等离子体", "磁体", "真空", "诊断控制", "实验数据", "科研", "工业制造", "能源", "硬件研发", "图纸"),
]

# Build reverse lookup: term -> small cluster of closely related synonyms
_TIGHT_SYNONYMS: dict[str, set[str]] = {
    "k8s": {"kubernetes"},
    "kubernetes": {"k8s"},
    "大模型": {"llm", "大语言模型"},
    "llm": {"大模型", "大语言模型"},
    "大语言模型": {"llm", "大模型"},
    "智能体": {"agent", "multi-agent", "多智能体"},
    "agent": {"智能体"},
    "多智能体": {"multi-agent", "multiagent", "agent"},
    "multi-agent": {"多智能体", "multiagent"},
    "微调": {"sft", "lora", "qlora", "finetune"},
    "sft": {"微调", "lora", "qlora"},
    "lora": {"qlora", "微调", "sft"},
    "qlora": {"lora", "微调", "sft"},
    "飞书": {"lark"},
    "lark": {"飞书"},
    "多模态": {"multimodal", "ocr", "音频", "语音", "图像"},
    "multimodal": {"多模态"},
    "语音": {"音频", "asr", "tts", "whisper", "funasr"},
    "音频": {"语音", "asr", "whisper", "funasr"},
    "可观测": {"trace", "langsmith", "prometheus", "grafana"},
    "trace": {"可观测", "langsmith"},
    "提示词": {"prompt"},
    "prompt": {"提示词"},
    "评测": {"eval", "benchmark", "ragas"},
    "eval": {"评测", "benchmark", "ragas"},
    "benchmark": {"评测", "eval", "ragas"},
    "防幻觉": {"幻觉", "溯源", "校验", "harness", "grounding"},
    "幻觉": {"防幻觉", "溯源"},
    "结构化输出": {"pydantic", "json schema", "structured output", "schema", "确定性校验"},
    "结构化信息抽取": {"结构化", "实体", "抽取", "提取"},
    "多轮对话记忆": {"记忆", "memory", "长短期记忆", "滑动窗口", "上下文"},
    "记忆": {"memory", "长短期记忆", "滑动窗口"},
    "数据飞轮": {"badcase", "回流", "闭环", "迭代", "评测"},
    "端到端": {"0-1", "0 到 1", "从 0 到 1", "全流程", "落地"},
    "核聚变": {"可控核聚变", "聚变", "托卡马克", "等离子体"},
    "可控核聚变": {"核聚变", "聚变", "托卡马克"},
    "golang": {"go"},
    "nodejs": {"node.js"},
    "node.js": {"nodejs"},
    "postgres": {"postgresql"},
    "postgresql": {"postgres"},
    "确定性校验": {"确定性代码", "校验"},
    "标书": {"投标"},
    "投标": {"标书"},
}

EDUCATION_RANK: dict[str, int] = {
    "大专": 1,
    "专科": 1,
    "本科": 2,
    "学士": 2,
    "硕士": 3,
    "研究生": 3,
    "博士": 4,
    "phd": 4,
}

KNOWN_CITIES = (
    "北京", "上海", "杭州", "成都", "深圳", "广州", "武汉", "南京", "西安", "苏州", "重庆", "天津", "厦门", "长沙", "合肥", "珠海"
)

STOP_WORDS = {
    "熟练", "熟悉", "掌握", "具备", "拥有", "经验", "相关", "能力", "以上", "候选人", "简历",
    "以及", "或者", "并且", "需要", "要求", "有", "会", "的", "和", "与", "及", "能", "做过",
    "负责", "参与", "开发", "工程", "工程师", "技术", "系统", "平台", "应用", "方向", "岗位",
    "年", "年以上", "分", "分以上", "学历", "工作", "查找", "寻找", "筛选", "推荐",
}

_CN_NUM_MAP = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def education_to_rank(edu: str) -> int:
    s = (edu or "").strip().lower()
    if not s:
        return 0
    for key, rank in sorted(EDUCATION_RANK.items(), key=lambda x: -x[1]):
        if key in s:
            return rank
    return 0


def _normalize_str(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _extract_terms(text: str) -> list[str]:
    """Extract clean English/technical tokens and meaningful Chinese phrases."""
    raw = (text or "").strip()
    if not raw:
        return []

    # Preserve well-known multi-word English phrases first
    preserved: list[str] = []
    lower = raw.lower()
    for phrase in ("prompt registry", "function calling", "tool calling", "multi-agent", "ai agent", "github actions"):
        if phrase in lower:
            preserved.append(phrase)
            lower = lower.replace(phrase, " ")

    # Split by whitespace and common punctuation
    chunks = re.split(r"[\s,，、;；/|｜+＋()（）【】\[\]\"'“”]+", lower)
    terms: list[str] = list(preserved)

    for ch in chunks:
        ch = ch.strip()
        if not ch or ch in STOP_WORDS:
            continue
        # Separate mixed English + Chinese chunks like "会langgraph" or "熟悉fastapi"
        sub_parts = re.findall(r"[a-z][a-z0-9\.\-\+#]*|[\u4e00-\u9fff]+", ch)
        for sp in sub_parts:
            if not sp or sp in STOP_WORDS:
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]+", sp):
                # Strip common leading filler verbs like "熟悉"/"有"/"会"
                cleaned = re.sub(r"^(熟悉|熟练掌握|掌握|具备|拥有|精通|了解|做过|负责|有|会)+", "", sp)
                cleaned = re.sub(r"(经验|能力|背景|方向|相关)+$", "", cleaned)
                if not cleaned or cleaned in STOP_WORDS:
                    continue
                if len(cleaned) >= 2:
                    terms.append(cleaned)
            else:
                if len(sp) >= 2 or sp in {"c", "r"}:
                    terms.append(sp)

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def parse_nl_talent_query(
    query: str,
    *,
    min_years: float | None = None,
    min_education: str | None = None,
    min_score: float | None = None,
    location: str | None = None,
    required_skills: list[str] | None = None,
) -> dict[str, Any]:
    """Parse natural language query into deterministic structured constraints + normalized keywords."""
    remaining = (query or "").strip()
    parsed_min_years = min_years
    parsed_min_edu = (min_education or "").strip() or None
    parsed_min_score = min_score
    parsed_location = (location or "").strip() or None
    extracted_filters: list[dict[str, str]] = []

    # 1. Years of experience constraint: e.g. "3年以上", "≥3年", "3年+", "三年以上"
    m_yr = re.search(r"(?:>=|≥|不少于|至少)?\s*(\d+(?:\.\d+)?)\s*年(?:以上|\+|及以上)?", remaining)
    if not m_yr:
        m_yr_cn = re.search(r"([一二两三四五六七八九十])\s*年(?:以上|\+|及以上)", remaining)
        if m_yr_cn:
            yr_val = float(_CN_NUM_MAP[m_yr_cn.group(1)])
            if parsed_min_years is None:
                parsed_min_years = yr_val
            remaining = remaining[: m_yr_cn.start()] + " " + remaining[m_yr_cn.end() :]
    else:
        yr_val = float(m_yr.group(1))
        if parsed_min_years is None:
            parsed_min_years = yr_val
        remaining = remaining[: m_yr.start()] + " " + remaining[m_yr.end() :]

    # 2. Score threshold constraint: e.g. "8分以上", ">=7.5分", "评分≥8"
    m_sc = re.search(r"(?:评分|匹配分|初筛分)?\s*(?:>=|≥|不低于)?\s*(\d+(?:\.\d+)?)\s*分(?:以上|\+|及以上)?", remaining)
    if m_sc:
        sc_val = float(m_sc.group(1))
        if sc_val > 10.0:
            sc_val = round(sc_val / 10.0, 1)
        if 0.0 < sc_val <= 10.0 and parsed_min_score is None:
            parsed_min_score = sc_val
        remaining = remaining[: m_sc.start()] + " " + remaining[m_sc.end() :]

    # 3. Education constraint: 博士 / 硕士 / 研究生 / 本科
    for edu_kw, canonical_edu in (("博士", "博士"), ("硕士", "硕士"), ("研究生", "硕士"), ("本科", "本科")):
        m_edu = re.search(rf"{edu_kw}(?:及以上|以上|学历)?", remaining)
        if m_edu:
            if not parsed_min_edu:
                parsed_min_edu = canonical_edu
            remaining = remaining[: m_edu.start()] + " " + remaining[m_edu.end() :]
            break

    # 4. City / location constraint
    for city in KNOWN_CITIES:
        if city in remaining:
            if not parsed_location:
                parsed_location = city
            remaining = remaining.replace(city, " ")
            break

    # Build human-readable parsed filter chips
    if parsed_min_years is not None and parsed_min_years > 0:
        extracted_filters.append({"field": "years_experience", "label": f"经验 ≥ {parsed_min_years:g}年"})
    if parsed_min_edu:
        extracted_filters.append({"field": "education_level", "label": f"学历 ≥ {parsed_min_edu}"})
    if parsed_min_score is not None and parsed_min_score > 0:
        extracted_filters.append({"field": "overall_score", "label": f"初筛分 ≥ {parsed_min_score:g}/10"})
    if parsed_location:
        extracted_filters.append({"field": "location", "label": f"城市：{parsed_location}"})

    # Combine explicit required_skills + free-text terms
    explicit_skills = [s.strip() for s in (required_skills or []) if s and s.strip()]
    for sk in explicit_skills:
        extracted_filters.append({"field": "skill", "label": f"必选技能：{sk}"})

    terms = _extract_terms(remaining)
    return {
        "min_years": parsed_min_years,
        "min_education": parsed_min_edu,
        "min_score": parsed_min_score,
        "location": parsed_location,
        "required_skills": explicit_skills,
        "terms": terms,
        "parsed_filters": extracted_filters,
    }


def _term_variants(term: str) -> list[str]:
    t = term.lower().strip()
    variants = [t]
    if t in _TIGHT_SYNONYMS:
        variants.extend(sorted(_TIGHT_SYNONYMS[t]))
    return variants


def _contains_term(haystack_lower: str, term: str) -> str | None:
    """Check if exact term or tight synonym exists in text; return the matched surface token."""
    if not haystack_lower:
        return None
    for variant in _term_variants(term):
        if re.fullmatch(r"[a-z0-9\.\-\+#]+", variant) and len(variant) <= 3:
            # Avoid false substring match for very short ASCII tokens like 'go', 'c', 'ai'
            if re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", haystack_lower):
                return variant
        else:
            if variant in haystack_lower:
                return variant
    return None


def _decompose_skill_phrase(skill_phrase: str) -> tuple[list[str], list[str]]:
    """Split a composite Live-LLM JD skill phrase into (parenthetical_options, atomic_terms).

    Example:
        "多智能体编排（LangGraph / Function Calling / MCP）"
        -> options=['langgraph', 'function calling', 'mcp'], atomic=['多智能体编排', '多智能体', '编排', ...]
    """
    raw = (skill_phrase or "").strip()
    if not raw:
        return [], []

    # Extract explicit OR-alternatives inside parentheses: e.g. （A / B / C） or (A/B)
    options: list[str] = []
    for m in re.finditer(r"[（(]([^）)]{2,120})[）)]", raw):
        inner = m.group(1)
        for part in re.split(r"[/|、,，;；]|(?:\s+or\s+)|(?:或)", inner, flags=re.IGNORECASE):
            cleaned = part.strip().lower()
            if len(cleaned) >= 2 and cleaned not in STOP_WORDS:
                options.append(cleaned)

    # Also treat top-level slash-separated items as alternatives (e.g. "飞书开放平台 / lark-cli")
    stripped_parens = re.sub(r"[（(][^）)]*[）)]", " ", raw)
    if "/" in stripped_parens or "／" in stripped_parens:
        for part in re.split(r"[/／|]", stripped_parens):
            cleaned = part.strip().lower()
            if len(cleaned) >= 2 and cleaned not in STOP_WORDS:
                options.append(cleaned)

    # Extract atomic tokens from the full phrase (splitting compound Chinese clauses on 与/和/及/的/与/构建/设计/机制/治理/编排)
    normalized_for_terms = re.sub(r"(构建|设计|机制|治理|体系|框架|能力|落地|交付|梳理|生产|应用|开放平台)", " ", raw)
    normalized_for_terms = re.sub(r"[与和及的到在]+", " ", normalized_for_terms)
    atomic = _extract_terms(normalized_for_terms)
    # Keep high-signal multi-word terms from original phrase too
    for tok in _extract_terms(raw):
        if tok not in atomic:
            atomic.append(tok)

    # Deduplicate options preserving order
    uniq_options = list(dict.fromkeys(options))
    uniq_atomic = [t for t in dict.fromkeys(atomic) if t not in {"mvp", "llm"} or len(atomic) <= 2]
    if not uniq_atomic:
        uniq_atomic = list(dict.fromkeys(atomic))
    return uniq_options, uniq_atomic


def _split_required_skill_clauses(skill_phrase: str) -> list[str]:
    """Split conjunctions outside parentheses while preserving parenthetical alternatives."""
    clauses: list[str] = []
    start = 0
    depth = 0
    index = 0
    conjunctions = ("并且", "以及", "与", "和", "及")
    while index < len(skill_phrase):
        char = skill_phrase[index]
        if char in "（(":
            depth += 1
        elif char in "）)":
            depth = max(0, depth - 1)
        if depth == 0:
            conjunction = next((item for item in conjunctions if skill_phrase.startswith(item, index)), None)
            if conjunction:
                clause = skill_phrase[start:index].strip(" ，,、;；")
                if clause:
                    clauses.append(clause)
                index += len(conjunction)
                start = index
                continue
        index += 1
    final_clause = skill_phrase[start:].strip(" ，,、;；")
    if final_clause:
        clauses.append(final_clause)
    return clauses


def skill_phrase_search_terms(skill_phrase: str) -> list[str]:
    """Return useful lexical terms for searching evidence for a composite skill phrase."""
    options, atomic = _decompose_skill_phrase(skill_phrase)
    return list(dict.fromkeys([*options, *atomic]))


def _score_skill_segment(haystack_lower: str, skill_phrase: str) -> float:
    if not haystack_lower or not (skill_phrase or "").strip():
        return 0.0

    # 1. Exact atomic/synonym match
    if _contains_term(haystack_lower, skill_phrase):
        return 1.0

    options, atomic = _decompose_skill_phrase(skill_phrase)

    # 2. Alternatives inside a single requirement count as one capability.
    if options:
        opt_hits = sum(1 for opt in options if _contains_term(haystack_lower, opt))
        if opt_hits >= 1:
            non_opt_atomic = [t for t in atomic if t not in options]
            prefix_hit = any(_contains_term(haystack_lower, t) for t in non_opt_atomic)
            if opt_hits >= 2 or prefix_hit or len(options) <= 2:
                return 1.0
            return 0.85

    # 3. Decomposed atomic token overlap (for composite Chinese/English JD requirements)
    if not atomic:
        return 0.0
    hits = [t for t in atomic if _contains_term(haystack_lower, t)]
    if not hits:
        return 0.0
    ratio = len(hits) / len(atomic)
    if ratio >= 0.5 or len(hits) >= 2:
        return 1.0
    # Single sub-token match on a multi-token composite phrase gets calibrated partial credit
    return round(min(0.75, 0.4 + ratio * 0.6), 2)


def skill_phrase_match_score(haystack_lower: str, skill_phrase: str) -> float:
    """Return [0, 1] coverage while requiring every conjunction clause to be represented."""
    clauses = _split_required_skill_clauses(skill_phrase)
    if len(clauses) <= 1:
        return _score_skill_segment(haystack_lower, skill_phrase)
    return round(
        sum(_score_skill_segment(haystack_lower, clause) for clause in clauses) / len(clauses),
        2,
    )


def _extract_context_snippet(text: str, matched_tokens: list[str], max_len: int = 220) -> str:
    """Extract a clean context snippet centered around the first matched term."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return ""
    lower = clean.lower()
    best_pos = -1
    for tok in matched_tokens:
        idx = lower.find(tok.lower())
        if idx != -1:
            best_pos = idx
            break
    if best_pos == -1:
        return clean[:max_len] + ("..." if len(clean) > max_len else "")
    start = max(0, best_pos - 45)
    end = min(len(clean), start + max_len)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


class StructuredTalentIndexService:
    """Single-Source-of-Truth SQLite Structured Talent Search & Screening Evidence Recall Engine."""

    backend_name = "sqlite_structured_index"

    # ---------- 1. Structured Talent Pool Search (Dashboard / ATS) ----------

    def search_candidates(
        self,
        db: Session,
        *,
        query: str = "",
        top_k: int = 10,
        jd_id: str | None = None,
        min_years: float | None = None,
        min_education: str | None = None,
        min_score: float | None = None,
        pipeline_status: str | None = None,
        location: str | None = None,
        skills: list[str] | None = None,
        deduplicate_by_person: bool = True,
    ) -> dict[str, Any]:
        """Execute deterministic SQLite faceted filtering + NL2Filter + field-weighted term matching."""
        parsed_q = parse_nl_talent_query(
            query,
            min_years=min_years,
            min_education=min_education,
            min_score=min_score,
            location=location,
            required_skills=skills,
        )

        # 1. SQL-level deterministic pre-filtering on Candidate table
        q = db.query(Candidate)
        if jd_id:
            q = q.filter(Candidate.jd_id == jd_id)
        if parsed_q["min_years"] is not None:
            q = q.filter(Candidate.years_experience >= float(parsed_q["min_years"]))
        if parsed_q["min_score"] is not None:
            q = q.filter(Candidate.overall_score >= float(parsed_q["min_score"]))
        if pipeline_status and pipeline_status != "all":
            q = q.filter(Candidate.pipeline_status == pipeline_status)

        all_candidates = q.order_by(Candidate.overall_score.desc()).all()
        jd_title_map = {j.id: j.title for j in db.query(JobDescription).all()}

        # Deduplicate same candidate screened across multiple JDs or uploaded under different filenames
        def _person_key(cand: Candidate) -> str:
            email = (cand.email or "").strip().lower()
            if email and "@" in email:
                return f"email:{email}"
            phone_digits = re.sub(r"\D+", "", cand.phone or "")
            if len(phone_digits) >= 7:
                return f"phone:{phone_digits[-11:]}"
            norm_name = re.sub(r"\s+", "", (cand.name or "")).strip().lower()
            if norm_name and norm_name not in {"未命名候选人", "候选人"}:
                return f"name:{norm_name}"
            return f"file:{(cand.source_filename or cand.id).strip().lower()}"

        if deduplicate_by_person and not jd_id:
            best_by_person: dict[str, Candidate] = {}
            for cand in all_candidates:
                person_key = _person_key(cand)
                if person_key not in best_by_person or cand.overall_score > best_by_person[person_key].overall_score:
                    best_by_person[person_key] = cand
            candidates = list(best_by_person.values())
        else:
            candidates = all_candidates

        min_edu_rank = education_to_rank(parsed_q["min_education"] or "")
        req_location = (parsed_q["location"] or "").lower()
        req_skills = parsed_q["required_skills"]
        query_terms = parsed_q["terms"]

        hits: list[dict[str, Any]] = []
        for cand in candidates:
            parsed = json.loads(cand.parsed_json or "{}")
            cand_edu = cand.education_level or parsed.get("education_level", "")
            cand_loc = cand.location or parsed.get("location", "")
            cand_skills: list[str] = parsed.get("skills", []) or []

            # Structured hard facet checks
            if min_edu_rank > 0 and education_to_rank(cand_edu) < min_edu_rank:
                continue
            if req_location:
                loc_hay = f"{cand_loc} {cand.raw_text[:800]}".lower()
                if req_location not in loc_hay:
                    continue

            # Build structured field corpora
            skills_text = " ".join(cand_skills).lower()
            projects_list = parsed.get("projects", []) or []
            projects_text = " ".join(
                f"{p.get('name', '')} {p.get('role', '')} {' '.join(p.get('tech_stack', []))} "
                f"{p.get('description', '')} {p.get('quantified_impact', '')}"
                for p in projects_list
            )
            work_list = parsed.get("work_experience", []) or []
            work_text = " ".join(
                f"{w.get('company', '')} {w.get('department', '')} {w.get('role', '')} "
                f"{' '.join(w.get('tech_stack', []) or [])} {' '.join(w.get('highlights', []) or [])}"
                for w in work_list
            )
            edu_list = parsed.get("education", []) or []
            edu_text = " ".join(
                f"{e.get('school', '')} {e.get('degree', '')} {e.get('major', '')} "
                f"{e.get('degree_type', '')} {e.get('gpa_or_honors', '')}"
                for e in edu_list
            )
            meta_text = " ".join(
                [
                    cand.name or "",
                    parsed.get("current_title", ""),
                    parsed.get("target_role", ""),
                    cand_edu,
                    edu_text,
                    cand_loc,
                    " ".join(parsed.get("languages", []) or []),
                    " ".join(parsed.get("certifications_and_awards", []) or []),
                    parsed.get("summary", ""),
                ]
            )
            raw_text = cand.raw_text or ""

            # Explicit required skill tags MUST all match (in skills, projects, work, or raw_text)
            full_profile_lower = f"{skills_text} {projects_text} {work_text} {meta_text} {raw_text}".lower()
            if req_skills and not all(_contains_term(full_profile_lower, sk) for sk in req_skills):
                continue

            # Field-weighted exact matching for free-text query terms
            matched_details: list[dict[str, str]] = []
            missed_terms: list[str] = []
            matched_surface_tokens: list[str] = []
            weighted_score = 0.0
            max_possible_weight = max(1.0, len(query_terms) * 4.0)

            projects_lower = projects_text.lower()
            work_lower = work_text.lower()
            meta_lower = meta_text.lower()
            raw_lower = raw_text.lower()

            for term in query_terms:
                hit_field = ""
                hit_weight = 0.0
                surface = None

                if (s := _contains_term(skills_text, term)) is not None:
                    hit_field = "技能标签"
                    hit_weight = 4.0
                    surface = s
                elif (s := _contains_term(projects_lower, term)) is not None:
                    hit_field = "项目经历"
                    hit_weight = 3.2
                    surface = s
                elif (s := _contains_term(work_lower, term)) is not None:
                    hit_field = "工作履历"
                    hit_weight = 2.6
                    surface = s
                elif (s := _contains_term(meta_lower, term)) is not None:
                    hit_field = "档案概览"
                    hit_weight = 2.0
                    surface = s
                elif (s := _contains_term(raw_lower, term)) is not None:
                    hit_field = "简历原文"
                    hit_weight = 1.6
                    surface = s

                if hit_field and surface:
                    weighted_score += hit_weight
                    matched_details.append({"term": term, "field": hit_field, "matched": surface})
                    matched_surface_tokens.append(surface)
                else:
                    missed_terms.append(term)

            # Strict zero-noise policy: if user entered search keywords and candidate hits ZERO terms, exclude!
            if query_terms and not matched_details:
                continue

            # Compute honest, explainable match percentage (0–100)
            if query_terms:
                coverage = len(matched_details) / len(query_terms)
                field_quality = weighted_score / max_possible_weight
                # 70% exact keyword coverage + 25% structured field priority + 5% candidate overall quality
                match_pct = round(
                    min(100.0, coverage * 70.0 + field_quality * 25.0 + (cand.overall_score / 10.0) * 5.0),
                    1,
                )
            else:
                # Pure structured facet filter mode (no free-text keywords): rank by structured evaluation score
                match_pct = round(min(100.0, cand.overall_score * 10.0), 1)

            # Build best context snippet (prioritize projects -> work -> raw_text)
            snippet_source = ""
            if matched_surface_tokens:
                for corpus in (projects_text, work_text, raw_text):
                    if any(tok.lower() in corpus.lower() for tok in matched_surface_tokens):
                        snippet_source = corpus
                        break
            if not snippet_source:
                snippet_source = parsed.get("summary") or projects_text or raw_text
            snippet = _extract_context_snippet(snippet_source, matched_surface_tokens or req_skills)

            # Build concise human-readable match reasons
            reasons: list[str] = []
            if query_terms:
                reasons.append(f"命中 {len(matched_details)}/{len(query_terms)} 检索词")
            if req_skills:
                reasons.append(f"满足必选技能：{', '.join(req_skills)}")
            if cand_edu:
                reasons.append(cand_edu)
            if cand.years_experience > 0:
                reasons.append(f"{cand.years_experience:g}年经验")
            if cand_loc:
                reasons.append(cand_loc)

            hits.append(
                {
                    "candidate_id": cand.id,
                    "name": cand.name,
                    "jd_id": cand.jd_id,
                    "jd_title": jd_title_map.get(cand.jd_id, ""),
                    "source_filename": cand.source_filename,
                    "created_at": (
                        cand.created_at.replace(tzinfo=None).isoformat() + "+00:00"
                        if cand.created_at and cand.created_at.tzinfo is None
                        else (cand.created_at.isoformat() if cand.created_at else "")
                    ),
                    "current_title": parsed.get("current_title", ""),
                    "education_level": cand_edu,
                    "years_experience": cand.years_experience,
                    "location": cand_loc,
                    "pipeline_status": cand.pipeline_status,
                    "pipeline_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
                    "skills": ", ".join(cand_skills[:14]),
                    "skills_list": cand_skills[:14],
                    "overall_score": cand.overall_score,
                    "similarity": match_pct,  # backward-compatible field name, now honest structured match %
                    "match_rate": match_pct,
                    "matched_terms": matched_details,
                    "missed_terms": missed_terms,
                    "match_reasons": reasons,
                    "snippet": snippet,
                }
            )

        # Sort by: 1) matched keyword count, 2) honest match_pct, 3) overall_score
        hits.sort(
            key=lambda h: (len(h["matched_terms"]), h["match_rate"], h["overall_score"]),
            reverse=True,
        )

        return {
            "query": query,
            "backend": self.backend_name,
            "parsed_filters": parsed_q["parsed_filters"],
            "query_terms": query_terms,
            "total_matched": len(hits),
            "results": hits[:top_k],
        }

    # ---------- 2. Structured Facet Metadata & Stats (Dashboard UI) ----------

    def get_facets_and_stats(self, db: Session) -> dict[str, Any]:
        """Aggregate live structured facets (top skills, educations, locations, counts) from SQLite."""
        candidates = db.query(Candidate).all()
        # Deduplicate unique talent profiles by normalized identity (email -> phone -> name -> filename)
        unique_map: dict[str, Candidate] = {}
        for c in candidates:
            email = (c.email or "").strip().lower()
            phone_digits = re.sub(r"\D+", "", c.phone or "")
            norm_name = re.sub(r"\s+", "", (c.name or "")).strip().lower()
            if email and "@" in email:
                key = f"email:{email}"
            elif len(phone_digits) >= 7:
                key = f"phone:{phone_digits[-11:]}"
            elif norm_name and norm_name not in {"未命名候选人", "候选人"}:
                key = f"name:{norm_name}"
            else:
                key = f"file:{(c.source_filename or c.id).strip().lower()}"
            if key not in unique_map or c.overall_score > unique_map[key].overall_score:
                unique_map[key] = c

        skill_counter: Counter[str] = Counter()
        edu_counter: Counter[str] = Counter()
        loc_counter: Counter[str] = Counter()
        total_projects = 0

        for cand in unique_map.values():
            parsed = json.loads(cand.parsed_json or "{}")
            seen_skills: set[str] = set()
            for sk in parsed.get("skills", []) or []:
                clean_sk = str(sk).strip()
                if clean_sk and clean_sk.lower() not in seen_skills:
                    seen_skills.add(clean_sk.lower())
                    skill_counter[clean_sk] += 1
            if cand.education_level:
                edu_counter[cand.education_level] += 1
            if cand.location:
                loc_counter[cand.location] += 1
            total_projects += len(parsed.get("projects", []) or [])

        return {
            "backend": self.backend_name,
            "indexed_candidates": len(unique_map),
            "total_evaluations": len(candidates),
            "indexed_projects": total_projects,
            "indexed_chunks": total_projects,  # backward-compatible stat alias
            "embedding_mode": "structured_sql_nl2filter",
            "top_skills": [{"skill": k, "count": v} for k, v in skill_counter.most_common(14)],
            "educations": [{"label": k, "count": v} for k, v in edu_counter.most_common(6)],
            "locations": [{"label": k, "count": v} for k, v in loc_counter.most_common(8)],
        }

    # ---------- 3. Scenario-1 Structured Evidence Recall & JD Overlap ----------

    def compute_jd_resume_overlap(
        self,
        parsed_jd: dict[str, Any],
        parsed_resume: dict[str, Any],
        raw_jd_text: str,
        raw_resume_text: str,
    ) -> float:
        """Compute deterministic, explainable JD-Resume structured skill & domain overlap (0–100)."""
        must_skills = [str(s).strip() for s in (parsed_jd.get("must_have_skills") or []) if str(s).strip()]
        nice_skills = [str(s).strip() for s in (parsed_jd.get("nice_to_have_skills") or []) if str(s).strip()]
        domain_kws = [str(s).strip() for s in (parsed_jd.get("domain_keywords") or []) if str(s).strip()]

        resume_skills_str = " ".join(parsed_resume.get("skills") or []).lower()
        resume_projects_str = " ".join(
            f"{p.get('name', '')} {' '.join(p.get('tech_stack', []))} {p.get('description', '')} {p.get('quantified_impact', '')}"
            for p in (parsed_resume.get("projects") or [])
        ).lower()
        resume_full = f"{resume_skills_str} {resume_projects_str} {(raw_resume_text or '').lower()}"

        # 1. Must-have skill coverage (55% weight) — handles both atomic and composite Live-LLM skill phrases
        must_hits = sum(skill_phrase_match_score(resume_full, sk) for sk in must_skills)
        must_ratio = must_hits / max(1, len(must_skills)) if must_skills else 0.5

        # 2. Domain keyword & concept alignment (30% weight)
        domain_pool = domain_kws or _extract_terms(raw_jd_text)[:12]
        dom_hits = sum(skill_phrase_match_score(resume_full, kw) for kw in domain_pool)
        dom_ratio = dom_hits / max(1, len(domain_pool)) if domain_pool else 0.5

        # 3. Nice-to-have skill bonus (15% weight)
        nice_hits = sum(skill_phrase_match_score(resume_full, sk) for sk in nice_skills)
        nice_ratio = nice_hits / max(1, len(nice_skills)) if nice_skills else 0.4

        raw_score = (must_ratio * 0.55 + dom_ratio * 0.30 + nice_ratio * 0.15) * 100.0
        # Smooth into [18, 98] so domain mismatches stay clearly low while strong matches shine
        return round(max(18.0, min(98.0, 12.0 + raw_score * 0.88)), 1)

    def recall_evidence_chunks(
        self,
        parsed_jd: dict[str, Any],
        parsed_resume: dict[str, Any],
        raw_jd_text: str,
        raw_resume_text: str,
        top_k: int = 5,
    ) -> list[str]:
        """Recall the top-K most JD-relevant structured project/work/resume segments via lexical weighting."""
        # Gather structured candidate evidence units
        units: list[str] = []
        for p in parsed_resume.get("projects") or []:
            stack = ", ".join(p.get("tech_stack") or [])
            block = (
                f"[项目经历] {p.get('name', '')} ({p.get('role', '')}) | 技术栈: {stack} | "
                f"{p.get('description', '')} 成果: {p.get('quantified_impact', '')}"
            ).strip()
            if len(block) > 15:
                units.append(block)

        for w in parsed_resume.get("work_experience") or []:
            hl = "；".join(w.get("highlights") or [])
            block = f"[工作履历] {w.get('company', '')} · {w.get('role', '')} ({w.get('duration', '')}) | {hl}".strip()
            if len(block) > 15:
                units.append(block)

        # Also segment raw_resume_text paragraphs as verbatim fallback evidence
        paragraphs = [p.strip() for p in re.split(r"\n{1,}", raw_resume_text or "") if len(p.strip()) >= 20]
        buf = ""
        for para in paragraphs:
            if len(buf) + len(para) + 1 <= 280:
                buf = f"{buf}\n{para}".strip()
            else:
                if buf:
                    units.append(buf)
                buf = para[:280]
        if buf:
            units.append(buf)

        if not units:
            return [(raw_resume_text or "")[:300]]

        # Build weighted query keyword list from ParsedJD (expanding composite phrases cleanly)
        weighted_keywords: list[tuple[str, float]] = []
        seen_kw: set[str] = set()

        def _add_weighted(phrase: str, weight: float) -> None:
            clean = str(phrase).strip().lower()
            if not clean:
                return
            if clean not in seen_kw:
                seen_kw.add(clean)
                weighted_keywords.append((clean, weight))
            opts, atomics = _decompose_skill_phrase(clean)
            for sub in [*opts, *atomics[:4]]:
                if sub and sub not in seen_kw:
                    seen_kw.add(sub)
                    weighted_keywords.append((sub, weight * 0.75))

        for sk in parsed_jd.get("must_have_skills") or []:
            _add_weighted(sk, 3.0)
        for kw in parsed_jd.get("domain_keywords") or []:
            _add_weighted(kw, 2.2)
        for sk in parsed_jd.get("nice_to_have_skills") or []:
            _add_weighted(sk, 1.5)
        if not weighted_keywords:
            for t in _extract_terms(raw_jd_text)[:15]:
                _add_weighted(t, 2.0)

        # BM25-inspired lexical scoring with length normalization
        avg_len = sum(len(u) for u in units) / max(1, len(units))
        scored_units: list[tuple[float, str]] = []
        for u in units:
            u_low = u.lower()
            score = 0.0
            for kw, w in weighted_keywords:
                if kw and _contains_term(u_low, kw):
                    score += w
            # Prefer structured project/work entries slightly on ties
            if u.startswith("[项目经历]"):
                score += 0.6
            elif u.startswith("[工作履历]"):
                score += 0.4
            norm_factor = 1.0 + 0.15 * math.log1p(len(u) / max(40.0, avg_len))
            scored_units.append((score / norm_factor, u))

        scored_units.sort(key=lambda x: x[0], reverse=True)

        # Deduplicate overlapping snippets
        selected: list[str] = []
        seen_sig: set[str] = set()
        for _, text in scored_units:
            sig = re.sub(r"\s+", "", text[:60]).lower()
            if sig not in seen_sig:
                seen_sig.add(sig)
                selected.append(text)
            if len(selected) >= top_k:
                break
        return selected


talent_index = StructuredTalentIndexService()
