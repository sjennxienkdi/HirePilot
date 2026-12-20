"""Content-aware deterministic analyzer for zero-config Demo Mode & graceful fallback.

Battle-tested against real-world enterprise JDs (DingTalk Harness Engineer, Hologrow
Agent Backend, Game-Asset Valuation Agent Algorithm, Kujiale Design-Industry AI Agent PM)
and real Chinese PDF/DOCX resumes with watermarks, anonymized names, and multi-page projects.
"""

from __future__ import annotations

import re
from typing import Any

from backend.core.talent_index import skill_phrase_match_score, skill_phrase_search_terms
from backend.models.schemas import (
    AnswerAnalysis,
    DimensionScore,
    EducationItem,
    InterviewCompetencyDimension,
    InterviewEvaluationReport,
    InterviewQuestion,
    InterviewTurnResponse,
    ParsedJD,
    ParsedResume,
    ProjectExperienceItem,
    QuestionCritiqueResult,
    QuestionSetOutput,
    RawMatchingEvaluation,
    RedFlagItem,
    WorkExperienceItem,
)
from backend.prompts.templates import INTERVIEWER_PERSONAS


KNOWN_SKILLS = [
    # Core Languages & Backend
    "Python", "Go", "Rust", "TypeScript", "Node.js", "Java", "C++", "FastAPI", "Django", "Flask",
    "Spring Boot", "Pydantic", "SQLModel", "WebSocket", "SSE", "gRPC",
    # Agent & Harness Engineering
    "Agent", "Multi-Agent", "LangGraph", "LangChain", "LlamaIndex", "AutoGen", "CrewAI",
    "StateGraph", "ReAct", "MCP", "FastMCP", "A2A", "Function Calling", "Tool Calling",
    "Harness", "Runtime", "Sandbox", "沙箱", "Human-in-the-loop", "断点续跑", "状态机",
    "Trace", "LangSmith", "可观测", "Eval", "Benchmark", "RAGAS", "Prompt", "Structured Output",
    "Dify", "Coze", "RAGFlow", "n8n", "OpenClaw", "Claude Code", "Cursor", "Codex",
    # LLM Inference & Fine-tuning
    "OpenAI", "Claude", "Anthropic", "Qwen", "DeepSeek", "Kimi", "vLLM", "SGLang",
    "LoRA", "QLoRA", "SFT", "DeepSpeed", "Llama-Factory", "ONNX", "GPTQ", "AWQ", "知识蒸馏",
    "PyTorch", "Transformers", "BERT", "RoBERTa", "Scikit-learn", "XGBoost", "NumPy", "Pandas",
    # RAG & Vector / Data Infra
    "RAG", "Milvus", "FAISS", "Chroma", "ChromaDB", "Pinecone", "pgvector", "Elasticsearch",
    "BM25", "RRF", "BGE-M3", "BGE-Reranker", "CrossEncoder", "HyDE", "Neo4j", "知识图谱",
    "PostgreSQL", "MySQL", "SQLite", "Redis", "MongoDB", "MinIO", "Kafka",
    # DevOps & Multimodal
    "Docker", "Kubernetes", "CI/CD", "GitHub Actions", "Prometheus", "Grafana", "Linux", "Git",
    "PaddleOCR", "PyMuPDF", "Whisper", "FunASR", "Paraformer", "FFmpeg", "TTS", "ASR",
    "YOLOv5", "OpenCV", "多模态", "数字人",
    # Frontend & Enterprise Collaboration
    "React", "Next.js", "Vue", "Tailwind", "Streamlit", "Gradio", "Chainlit",
    "飞书", "Lark", "钉钉", "多维表格", "Webhook", "分布式", "微服务", "消息队列", "高并发",
    # Domain-Specific (Nuclear Fusion R&D, Design PM & Game Asset Valuation)
    "可控核聚变", "核聚变", "托卡马克", "等离子体", "实验数据", "诊断控制", "科研文档", "工业制造", "DWG/DXF",
    "ComfyUI", "建筑学", "室内设计", "景观设计", "全屋定制", "装修", "设计作品集", "审美能力",
    "产品规划", "用户调研", "需求分析", "原型设计", "商业化",
    "游戏资产", "资产估值", "动态定价", "交易撮合", "供需匹配", "风控", "反欺诈", "推荐系统",
]

QUANT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:%|倍|×|ms|秒|分钟|小时|天|万|千|亿|人|个|次|条|份|张|件|标|元|QPS|TPS|F1|mAP|WER|TTFT|Hit@K|P99|P90))"
)

SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Multi-Agent": ("Multi-Agent", "Multi Agent", "多 Agent", "多智能体"),
    "Function Calling": ("Function Calling", "Function Call", "函数调用"),
    "Tool Calling": ("Tool Calling", "Tool Call", "工具调用"),
    "Runtime": ("Runtime", "运行时"),
    "Sandbox": ("Sandbox", "沙箱"),
    "状态机": ("状态机", "State Machine"),
}

# Role-track classifiers for cross-domain discrimination
FUSION_AGENT_MARKERS = ("可控核聚变", "核聚变", "聚变装置", "托卡马克", "等离子体", "磁体", "真空", "诊断控制", "研发线", "职能线")
DESIGN_PM_MARKERS = ("产品经理", "酷家乐", "建筑学", "室内设计", "景观设计", "全屋定制", "装修公司", "设计作品集", "审美能力", "设计行业")
HARNESS_MARKERS = ("harness", "runtime", "沙箱", "事件重放", "场景启动器", "插件/技能", "多 engine", "千问办公", "可观测")
GAME_TRADE_MARKERS = ("游戏资产", "资产估值", "交易撮合", "动态定价", "反欺诈", "游戏产品", "议价")
AGENT_BACKEND_MARKERS = ("work trace", "组织智能", "hologrow", "统一调用层", "限流", "降级", "benchmark", "eval", "后端工程师")


def _detect_jd_track(raw_text: str, title: str) -> str:
    combined = (title + "\n" + raw_text).lower()
    if sum(1 for k in DESIGN_PM_MARKERS if k in combined) >= 3:
        return "design_pm"
    if sum(1 for k in FUSION_AGENT_MARKERS if k in combined) >= 2:
        return "fusion_agent"
    if sum(1 for k in HARNESS_MARKERS if k in combined) >= 3:
        return "agent_harness"
    if sum(1 for k in GAME_TRADE_MARKERS if k in combined) >= 2:
        return "game_agent_algo"
    if sum(1 for k in AGENT_BACKEND_MARKERS if k in combined) >= 3:
        return "agent_backend"
    return "general_agent"


def _mentions(text: str, term: str) -> bool:
    if not term:
        return False
    if term.isascii():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text, re.I))
    return term.lower() in text.lower()


def _skill_terms(skill: str) -> tuple[str, ...]:
    canonical = _canonical_skill(skill)
    aliases = SKILL_ALIASES.get(canonical, (skill,))
    phrase_terms = skill_phrase_search_terms(skill)
    return tuple(dict.fromkeys([*aliases, *phrase_terms]))


def _canonical_skill(skill: str) -> str:
    normalized = skill.strip().lower()
    for canonical, terms in SKILL_ALIASES.items():
        if any(normalized == term.lower() for term in (canonical, *terms)):
            return canonical
    return skill


def _unique_skill_labels(skills: list[str]) -> list[str]:
    return list(dict.fromkeys(_canonical_skill(skill) for skill in skills))


def _skill_mentioned(text: str, skill: str) -> bool:
    return any(_mentions(text, term) for term in _skill_terms(skill))


def _extract_skills(text: str) -> list[str]:
    return _unique_skill_labels([skill for skill in KNOWN_SKILLS if _skill_mentioned(text, skill)])


def _find_best_quote(raw_text: str, keywords: list[str]) -> str:
    """Keep the actual match in the excerpt, even for a long paragraph."""
    best_quote = ""
    best_score = 0.0
    for line in re.split(r"[\n。；;]+", raw_text):
        matches = [
            term
            for skill in keywords
            for term in _skill_terms(skill)
            if _mentions(line, term)
        ]
        if not matches:
            continue
        score = len(matches) + (0.6 if QUANT_PATTERN.search(line) else 0)
        if score > best_score:
            best_score = score
            pos = line.lower().find(matches[0].lower())
            start = max(0, min(pos - 20, len(line) - 95))
            best_quote = line[start : start + 95].strip()
    return best_quote


def demo_parse_jd(raw_text: str, title_hint: str | None = None, dept_hint: str | None = None) -> ParsedJD:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    title = (title_hint or "").strip()
    if not title:
        for ln in lines[:6]:
            m = re.search(r"(?:岗位名称|职位名称|招聘岗位|职位|岗位)[：:\s]+(.{3,60})", ln)
            if m:
                title = m.group(1).strip()
                break
        if not title and lines:
            first = re.split(r"薪资待遇|工作城市", lines[0])[0]
            title = re.sub(r"^[#【\[\s]+|[】\]\s]+$", "", first)[:48].strip()
    if not title:
        title = "AI Agent 工程师"

    # Extract company / department
    department = (dept_hint or "").strip()
    if not department:
        cm = re.search(r"招聘公司[：:\s]*\[?([^\]\(\n（]{2,24})", raw_text)
        dm = re.search(r"所属部门[：:\s]*([^\n]{2,24})", raw_text)
        department = (dm.group(1) if dm else (cm.group(1) if cm else "")).strip()

    years_m = re.search(r"(?<!\d)(\d{1,2})\s*(?:[-–~至]\s*\d+\s*年|年以上|年及以上|\+\s*年|年(?:工作|开发|相关)经验)", raw_text)
    min_years = float(years_m.group(1)) if years_m and int(years_m.group(1)) <= 30 else 0.0

    edu = ""
    if "硕士" in raw_text and "本科" not in raw_text:
        edu = "硕士及以上"
    elif "本科及以上" in raw_text or "本科" in raw_text:
        edu = "本科及以上"
    elif "大专" in raw_text:
        edu = "大专及以上"

    # Split must-have vs nice-to-have
    plus_split = re.split(r"(?:加分项|优先条件|优先考虑|Nice to have|投递附带建议)", raw_text, flags=re.IGNORECASE)
    if len(plus_split) >= 2:
        must_skills = _extract_skills(plus_split[0])
        nice_skills = [s for s in _extract_skills(plus_split[1]) if s not in must_skills]
    else:
        must_skills = _extract_skills(raw_text)
        nice_skills = []

    resp_lines = [
        re.sub(r"^[\d\.\-\•\*、\s]+", "", ln)[:100]
        for ln in lines
        if any(k in ln for k in ("负责", "设计", "搭建", "开发", "参与", "建设", "实现", "探索", "优化", "落地"))
    ][:6]
    if not resp_lines:
        resp_lines = [ln[:90] for ln in lines[1:5]]

    track = _detect_jd_track(raw_text, title)
    level = next((word for word in ("资深", "专家", "高级", "中级", "初级", "实习", "Senior", "Lead") if word in title), "")
    track_labels = {
        "fusion_agent": "可控核聚变研发与职能线 AI Agent 效能方向（重工程防幻觉、飞书协同闭环与数据飞轮）",
        "design_pm": "设计行业 AI Agent 产品方向（强行业背景与审美/作品集要求）",
        "agent_harness": "AI Agent 底层 Harness / Runtime 工程方向（强稳定性、沙箱、Trace 与评测驱动）",
        "game_agent_algo": "游戏资产估值与交易 AI Agent 算法方向（多模态识别、动态定价、交易风控与多 Agent 编排）",
        "agent_backend": "AI Agent 后端与组织智能方向（多模型调用治理、Work Trace、Eval 回归与分布式后端）",
        "general_agent": "",
    }

    return ParsedJD(
        title=title,
        department=department,
        level=level,
        min_years=min_years,
        education_requirement=edu,
        must_have_skills=must_skills[:14],
        nice_to_have_skills=nice_skills[:10],
        core_responsibilities=resp_lines,
        domain_keywords=list(dict.fromkeys([track] + must_skills[:6] + nice_skills[:4])),
        summary=" · ".join(filter(None, [title, department, level, f"{min_years:g}年+" if min_years else "", edu, track_labels[track], '、'.join(must_skills[:6])])),
    )


def _clean_candidate_name(raw_name: str, filename: str) -> str:
    cleaned = re.sub(r"[\^\*\_\|｜\s]+", "", raw_name or "").strip()
    is_masked = (
        not cleaned
        or len(cleaned) < 2
        or cleaned.lower() in {"xxx", "xxxx", "个人简历", "简历", "求职意向", "专业技能", "resume", "cv"}
        or all(ch in "xX^*" for ch in cleaned)
    )
    if not is_masked and len(cleaned) <= 12:
        return cleaned

    # Try meaningful stem from filename (e.g., "04_陈工_法律AI平台与微调.docx" -> "陈工")
    if filename:
        stem = Path_stem(filename)
        parts = [p for p in re.split(r"[_\-\s]+", stem) if p and not re.match(r"^\d+$", p)]
        if parts and not parts[0].startswith("media"):
            return parts[0][:14]
    return "匿名候选人" if not cleaned else cleaned[:12]


def Path_stem(filename: str) -> str:
    return filename.rsplit(".", 1)[0] if "." in filename else filename


def demo_parse_resume(raw_text: str, filename: str = "") -> ParsedResume:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    # Extract name robustly (only check header lines 0-2, reject technical phrases & masked tokens)
    NAME_STOPWORDS = {
        "个人简历", "求职意向", "专业技能", "个人优势", "工作经历", "项目经历", "基本信息",
        "工程经验", "稀疏向量", "稠密向量", "大模型", "算法", "简历", "教育背景", "教育经历",
        "联系方式", "技能清单", "个人技能", "核心职责", "项目背景", "工作内容", "岗位意向",
    }
    raw_name = ""
    m_name = re.search(r"(?:姓名|Name)[：:\s]*([\u4e00-\u9fff]{2,4}[xX]{0,2}|[A-Za-z ]{3,20})", "\n".join(lines[:10]))
    if m_name:
        raw_name = m_name.group(1).strip()
    if not raw_name:
        for ln in lines[:3]:
            if len(ln) > 45:
                continue
            m_cn = re.search(r"(?:^|[\s\|｜])([\u4e00-\u9fff]{2,3}|[\u4e00-\u9fff][xX]{2})(?:$|[\s\|｜（\(])", ln)
            if m_cn and m_cn.group(1) not in NAME_STOPWORDS:
                raw_name = m_cn.group(1)
                break
    name = _clean_candidate_name(raw_name, filename)

    email_m = re.search(r"[a-zA-Z0-9._%+\-\*xX]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", raw_text)
    phone_m = re.search(r"(?:\+?86[\-\s]?)?1[3-9]\d[\-\s]?[\dxX\*]{4}[\-\s]?[\dxX\*]{3,4}", raw_text)
    loc_m = re.search(r"(北京|上海|深圳|杭州|广州|成都|南京|苏州|武汉|西安|合肥|亳州|南昌|福州)", raw_text)

    years = 0.0
    # Strict 1-2 digit regex so calendar years like "2023 年 4 月" are NEVER misread as work experience!
    ym = re.search(
        r"(?:(?:工作年限|工作经验)[：:\s]*(\d{1,2}(?:\.\d+)?)\s*年|(?<!\d)(\d{1,2}(?:\.\d+)?)\s*年\s*(?:工作经验|AI\s*工程经验|研发经验|开发经验|经验|从业))",
        raw_text,
    )
    if ym:
        years = float(ym.group(1) or ym.group(2))
    if years > 50:
        years = 0.0

    edu_level = ""
    if "博士" in raw_text:
        edu_level = "博士"
    elif "硕士" in raw_text or "研究生" in raw_text:
        edu_level = "硕士"
    elif "本科" in raw_text or "学士" in raw_text:
        edu_level = "本科"
    elif "大专" in raw_text or "专科" in raw_text:
        edu_level = "大专"

    skills = _extract_skills(raw_text)

    # Education extraction
    education: list[EducationItem] = []
    school_m = re.search(r"([\u4e00-\u9fffxX\^]{1,12}(?:大学|学院|理工|科大))[^\n]{0,45}", raw_text)
    if school_m:
        seg = school_m.group(0)
        major_m = re.search(
            r"(计算机科学与技术|计算机|软件工程|人工智能|统计学|自动化|电子信息|数据科学|数字媒体技术|信息管理|数学|建筑学|室内设计|环境艺术)[\u4e00-\u9fff]*",
            raw_text,
        )
        period_m = re.search(r"20\d{2}[\.\-/年]?\d{0,2}\s*[-~至—]+\s*20\d{2}[\.\-/年]?\d{0,2}", seg)
        school_clean = re.sub(r"[\^\s]+", "", school_m.group(1))
        if not school_clean or school_clean in {"大学", "学院"}:
            school_clean = "某高校（简历已匿名）"
        education.append(
            EducationItem(
                school=school_clean,
                degree=edu_level,
                major=major_m.group(0) if major_m else "",
                period=period_m.group(0) if period_m else "",
            )
        )

    # Work experiences
    work_items: list[WorkExperienceItem] = []
    for ln in lines:
        if re.search(r"20\d{2}[\.\-/年]", ln) and any(
            k in ln for k in ("科技", "公司", "集团", "研究院", "银行")
        ) and not ln.startswith("项目"):
            dur_m = re.search(r"(20\d{2}[\.\-/年]\d{0,2}\s*[-–~至—]+\s*(?:至今|现在|20\d{2}[\.\-/年]\d{0,2}))", ln)
            dur = dur_m.group(1) if dur_m else ""
            cleaned = ln.replace(dur, "").strip(" |｜-/·▪■")
            parts = [p.strip() for p in re.split(r"[\|｜]|[\s]{2,}", cleaned) if p.strip()]
            company = parts[0] if parts else cleaned[:28]
            role = parts[1] if len(parts) > 1 else ""
            if company not in {w.company for w in work_items}:
                work_items.append(WorkExperienceItem(company=company[:34], role=role[:34], duration=dur, highlights=[]))

    # Project extraction tuned to real Chinese resume formats (reject narrative clauses!)
    projects: list[ProjectExperienceItem] = []
    seen_proj: set[str] = set()
    for idx, ln in enumerate(lines):
        if len(ln) < 6 or len(ln) > 72 or any(p in ln for p in ("。", "，", "；", ";")):
            continue
        if ln.startswith(("项目经历", "核心项目", "个人项目", "主要职责", "项目背景", "项目成果", "核心职责", "项目描述", "工作内容")):
            continue
        lookahead = "\n".join(lines[idx + 1 : min(len(lines), idx + 4)])
        is_proj_header = bool(
            re.match(r"^(?:[▪■◼●•]\s*)?项目[一二三四五1-5][：:\s]", ln)
            or (
                any(k in ln for k in ("系统", "平台", "助手", "引擎", "MaILQAS", "OpenClaw", "EduRAG", "情感分类", "智能审查", "标书", "决策", "抽取"))
                and (
                    re.search(r"20\d{2}[\.\-/]", ln)
                    or "｜" in ln
                    or "|" in ln
                    or "——" in ln
                    or ln.startswith(("▪", "■", "◼"))
                    or any(h in lookahead for h in ("技术栈", "项目背景", "项目描述", "内容:", "内容：", "核心职责"))
                )
            )
        )
        if not is_proj_header:
            continue

        pname = re.sub(r"^(?:[▪■◼●•]\s*)?(?:项目[一二三四五1-5]|[0-9]+[\.、])[\s：:\-]*", "", ln)
        pname = re.split(r"[\|｜]|项目周期|20\d{2}[\.\-/]|AI\s*算法工程师|大模型算法工程师|核心开发工程师", pname)[0].strip("【】— ")
        if len(pname) < 4 or pname in seen_proj:
            continue
        seen_proj.add(pname)

        end = idx + 1
        while end < min(len(lines), idx + 12) and not re.match(r"^(?:[▪■◼●•]\s*)?项目[一二三四五1-5][：:\s]", lines[end]):
            end += 1
        block = "\n".join(lines[idx:end])
        quants = QUANT_PATTERN.findall(block)
        projects.append(
            ProjectExperienceItem(
                name=pname[:48],
                role=next((role for role in ("项目负责人", "核心开发", "主导", "参与") if role in block), ""),
                tech_stack=_extract_skills(block)[:10],
                description=block[:280],
                quantified_impact="；".join(dict.fromkeys(quants[:5])) if quants else "",
            )
        )
        if len(projects) >= 5:
            break

    role_m = re.search(r"(?:求职意向|岗位意向|职位)[：:\s]*([^\n\|｜]{3,28})", raw_text)
    current_title = role_m.group(1).strip() if role_m else next((w.role for w in work_items if w.role), "")
    certs = [
        ln[:65]
        for ln in lines
        if any(k in ln for k in ("开源", "GitHub", "获奖", "专利", "论文", "竞赛", "奖学金", "985", "211", "北京理工"))
    ][:4]

    return ParsedResume(
        name=name,
        email=email_m.group(0) if email_m else "",
        phone=phone_m.group(0) if phone_m else "",
        location=loc_m.group(1) if loc_m else "",
        current_title=current_title,
        years_experience=years,
        education_level=edu_level,
        skills=skills,
        education=education,
        work_experience=work_items[:5],
        projects=projects,
        certifications_and_awards=certs,
        summary=" · ".join(filter(None, [
            name, current_title, edu_level or "学历待核实", f"{years:g} 年经验" if years else "年限待核实",
            "、".join(skills[:7]), "、".join(p.name for p in projects[:2]),
        ])),
    )


def demo_match_and_score(
    jd: ParsedJD,
    resume: ParsedResume,
    raw_resume_text: str,
    rag_chunks: list[str],
    raw_jd_text: str = "",
) -> RawMatchingEvaluation:
    """Track-aware 5-dimension evaluation with genuine verbatim quotes & cross-domain discrimination."""
    jd_track = _detect_jd_track(jd.summary + " " + " ".join(jd.core_responsibilities + jd.must_have_skills), jd.title)
    raw_lower = raw_resume_text.lower()

    # Handle "at least one of [Python / Go / TypeScript / Rust / Java]" language alternatives fairly!
    lang_set = {"python", "go", "rust", "typescript", "node.js", "java"}
    required_skills = _unique_skill_labels(jd.must_have_skills)
    nice_skills = _unique_skill_labels(jd.nice_to_have_skills)
    jd_langs = [s for s in required_skills if s.lower() in lang_set]
    alternatives = len(jd_langs) > 1 and any(
        re.search(r"至少一门|任选|或", line) and all(_mentions(line, lang) for lang in jd_langs)
        for line in raw_jd_text.splitlines()
    )
    structured_skill_text = " ".join(resume.skills).lower()
    # Capability equivalence groups (avoid penalizing semantically equivalent / superset stacks as literal missing keywords)
    equiv_groups: tuple[tuple[str, ...], ...] = (
        ("langgraph", "langchain", "llamaindex", "autogen", "crewai", "dify", "coze", "agent编排", "多智能体"),
        ("prompt", "prompt工程", "提示词", "agent", "langgraph", "langchain", "rag", "大模型", "llm"),
        ("milvus", "chroma", "pgvector", "faiss", "qdrant", "pinecone", "向量数据库", "向量检索"),
        ("fastapi", "django", "flask", "aiohttp", "tornado"),
        ("飞书", "lark", "钉钉", "企业微信", "im集成"),
        ("function calling", "tool calling", "mcp", "工具调用"),
    )

    def _transferable_skill_score(skill: str) -> float:
        direct = max(
            skill_phrase_match_score(raw_lower, skill),
            skill_phrase_match_score(structured_skill_text, skill),
        )
        if direct >= 0.85:
            return direct
        s_low = skill.lower()
        for grp in equiv_groups:
            if any(tok in s_low for tok in grp):
                if any(tok in raw_lower or tok in structured_skill_text for tok in grp):
                    return max(direct, 0.88)
        return direct

    must_scores = {skill: _transferable_skill_score(skill) for skill in required_skills}
    matched_must = [s for s, score in must_scores.items() if score >= 0.75]
    missing_must = [s for s, score in must_scores.items() if score < 0.75]
    must_ratio = sum(must_scores.values()) / max(1, len(required_skills))
    if alternatives:
        language_scores = [must_scores[s] for s in jd_langs]
        language_best = max(language_scores, default=0.0)
        must_ratio = (
            sum(score for skill, score in must_scores.items() if skill not in jd_langs) + language_best
        ) / max(1, len(required_skills) - len(jd_langs) + 1)
        missing_must = [s for s in missing_must if s not in jd_langs]
        if language_best < 0.75:
            missing_must.append(" / ".join(jd_langs) + "（任选一门）")
    effective_must_total = len(required_skills) - (len(jd_langs) - 1 if alternatives else 0)
    matched_nice = [s for s in nice_skills if _skill_mentioned(raw_resume_text, s)]
    full_hits = sum(score >= 0.95 for score in must_scores.values())
    coverage = f"岗位技能明确覆盖 {full_hits}/{len(required_skills)} 项" if required_skills else "岗位技能要求待确认"
    nice_ratio = len(matched_nice) / max(1, len(jd.nice_to_have_skills)) if jd.nice_to_have_skills else 0.5
    quant_matches = QUANT_PATTERN.findall(raw_resume_text)
    has_quant = len(quant_matches) >= 3

    # Track-specific domain depth bonuses / cross-domain mismatch penalties
    red_flags: list[RedFlagItem] = []
    domain_bonus = 0.0
    domain_mismatch_penalty = 0.0
    track_note = ""

    if jd_track == "design_pm":
        design_hits = [
            kw for kw in ("建筑", "室内设计", "景观", "装修", "全屋定制", "酷家乐", "家具设计", "环境艺术", "comfyui", "作品集", "产品经理", "用户调研")
            if kw in raw_lower
        ]
        if len(design_hits) <= 1:
            domain_mismatch_penalty = 30.0
            track_note = "候选人背景高度偏向纯算法/后端工程，与「设计行业 AI Agent 产品经理」所需的建筑/室内设计行业从业经验、审美评估与产品规划存在显著跨界鸿沟。"
            red_flags.append(
                RedFlagItem(
                    severity="high",
                    category="核心行业背景与岗位方向严重错配",
                    description="JD 明确要求半年以上建筑/室内/景观/全屋定制等设计行业实操经验及审美与产品方案能力，简历未体现任何设计行业项目、设计作品集或产品经理闭环经历。",
                    evidence_quote="简历原文未提及建筑、室内设计、装修或设计作品集经历",
                )
            )
            red_flags.append(
                RedFlagItem(
                    severity="medium",
                    category="缺少 ComfyUI / 图像生成工作流与商业化案例",
                    description="岗位重点围绕酷家乐多模态图像生成与设计工作流重构，简历缺少 ComfyUI 及付费转化/商业化产品经验。",
                    evidence_quote="简历原文未提及 ComfyUI 或设计行业商业化产品规划",
                )
            )
        else:
            domain_bonus = 8.0
            track_note = f"具备设计行业与产品相关背景（命中 {'、'.join(design_hits[:4])}），跨界融合基础良好。"

    elif jd_track == "fusion_agent":
        fusion_eng_hits = [
            kw for kw in ("langgraph", "mcp", "rag", "确定性", "校验", "溯源", "幻觉", "fastapi", "飞书", "lark", "dwg", "dxf", "ocr", "评测", "eval", "ragas", "badcase", "闭环", "核聚变", "聚变", "托卡马克", "等离子体", "实验数据", "科研")
            if kw in raw_lower
        ]
        fusion_domain_hits = [
            kw for kw in ("核聚变", "聚变", "托卡马克", "等离子体", "磁体", "真空", "实验数据", "科研", "dwg", "dxf", "图纸", "工业")
            if kw in raw_lower
        ]
        domain_bonus = min(19.0, len(fusion_eng_hits) * 2.2 + len(fusion_domain_hits) * 1.5)
        track_note = (
            f"简历涉及 {len(fusion_eng_hits)} 项核聚变 AI 效能核心实践（{'、'.join(fusion_eng_hits[:6])}）。"
            if fusion_eng_hits
            else "缺少企业级 AI Agent 工程落地依据。"
        )
        if not any(k in raw_lower for k in ("飞书", "lark", "bitable", "多维表格", "钉钉", "企业微信")):
            red_flags.append(
                RedFlagItem(
                    severity="medium",
                    category="飞书/企业协同流集成经验待补齐",
                    description="简历未体现飞书开放平台、审批卡片、多维表格或 lark-cli 集成经验，需在面试中评估其嵌入员工日常办公流的落地速度。",
                    evidence_quote=_find_best_quote(raw_resume_text, ["工作流", "系统", "平台", "mcp"]) or "简历侧重核心算法与后端工程，未提及飞书集成",
                )
            )
        if not fusion_domain_hits:
            red_flags.append(
                RedFlagItem(
                    severity="low",
                    category="核聚变/科研与复杂工业文档场景待评估",
                    description="简历未直接涉及可控核聚变研发线（磁体/真空/诊断控制/实验数据）或科研工程文档场景，建议考察其跨领域业务需求拆解能力。",
                    evidence_quote=_find_best_quote(raw_resume_text, ["项目", "负责", "主导"]) or "简历以通用/垂直软件场景为主",
                )
            )

    elif jd_track == "agent_harness":
        harness_hits = [
            kw for kw in ("langgraph", "stategraph", "mcp", "a2a", "确定性", "校验", "溯源", "断点续跑", "trace", "langsmith", "prometheus", "ragas", "回放", "journal", "沙箱", "降级", "重试", "human-in-the-loop", "prompt registry", "热切换", "eval", "structured output")
            if kw in raw_lower
        ]
        domain_bonus = min(20.0, len(harness_hits) * 2.5)
        track_note = f"简历涉及 {len(harness_hits)} 项 Harness 相关实践（{'、'.join(harness_hits[:6])}）。" if harness_hits else "缺少 Harness 工程实践依据。"
        if not any(k in raw_lower for k in ("sandbox", "沙箱", "kubernetes", "k8s", "browser", "computer use")):
            red_flags.append(
                RedFlagItem(
                    severity="low",
                    category="容器沙箱与远程执行隔离经验待核验",
                    description="请核实候选人对沙箱执行、插件权限隔离与容器运行时的实际经验。",
                    evidence_quote="简历原文未提及沙箱隔离或 Kubernetes 远程执行环境",
                )
            )

    elif jd_track == "game_agent_algo":
        algo_hits = [kw for kw in ("langgraph", "mcp", "rag", "多模态", "ocr", "yolo", "lora", "vllm", "sglang", "定价", "调价", "报价", "估价") if kw in raw_lower]
        game_hits = [kw for kw in ("游戏", "交易撮合", "反欺诈", "风控", "动态定价", "推荐") if kw in raw_lower]
        domain_bonus = min(14.0, len(algo_hits) * 2.0)
        if not game_hits:
            domain_mismatch_penalty = 6.0
            red_flags.append(
                RedFlagItem(
                    severity="medium",
                    category="缺少游戏资产估值与交易风控业务经验",
                    description="候选人具备扎实 Agent/RAG/多模态能力，但简历未涉及游戏物品/账号估值、交易撮合与反欺诈风控场景，需评估业务迁移速度。",
                    evidence_quote="简历原文未提及游戏资产交易、撮合或反欺诈风控经历",
                )
            )
        red_flags.append(
            RedFlagItem(
                severity="low",
                category="硬性门槛核验：在线运营 7 个月+ Agent 项目",
                description="JD 明确要求「至少一个在线运营 7 个月以上的成功 Agent 项目」，需结合项目上线时间与真实日活/稳定性数据当面核实。",
                evidence_quote=_find_best_quote(raw_resume_text, ["上线", "运营", "累计"]),
            )
        )
        track_note = "需核实游戏资产定价与交易风控的业务经验。"

    elif jd_track == "agent_backend":
        be_hits = [kw for kw in ("fastapi", "python", "langgraph", "postgresql", "redis", "trace", "ragas", "eval", "benchmark", "重试", "降级", "异步", "mcp", "pydantic", "docker") if kw in raw_lower]
        domain_bonus = min(18.0, len(be_hits) * 2.0)
        track_note = f"简历涉及 {len(be_hits)} 项 Agent 后端相关技术，需结合项目核实。"
        if "mongodb" not in raw_lower and "postgresql" not in raw_lower:
            red_flags.append(
                RedFlagItem(
                    severity="low",
                    category="目标数据库（PostgreSQL / MongoDB）实践待核验",
                    description="简历侧重 MySQL/向量库，需确认 PostgreSQL / MongoDB 与分布式队列高并发治理经验。",
                    evidence_quote="简历原文未提及 PostgreSQL 或 MongoDB 生产调优",
                )
            )

    # 1. Core Skills Score
    skill_score = round(
        min(96.0, max(24.0, 34.0 + must_ratio * 52.0 + nice_ratio * 8.0 + domain_bonus * 0.85 - domain_mismatch_penalty)),
        1,
    )

    # 2. Project Depth Score
    proj_relevant = sum(
        1
        for p in resume.projects
        if any(skill_phrase_match_score(p.description.lower(), s) >= 0.5 for s in required_skills)
    )
    project_score = round(
        min(
            96.0,
            max(
                28.0,
                46.0
                + min(proj_relevant, 3) * 11.0
                + min(len(quant_matches), 8) * 2.2
                + domain_bonus * 0.7
                - domain_mismatch_penalty * 0.9,
            ),
        ),
        1,
    )

    # 3. Work Experience Fit
    year_ratio = min(1.25, resume.years_experience / jd.min_years) if jd.min_years else float(bool(resume.years_experience))
    exp_score = round(
        min(
            95.0,
            max(32.0, 48.0 + year_ratio * 34.0 + (6.0 if len(resume.work_experience) >= 2 else 2.0) - domain_mismatch_penalty * 0.7),
        ),
        1,
    )

    # 4. Education & Fundamentals
    edu_map = {"博士": 94.0, "硕士": 90.0, "本科": 82.0, "大专": 62.0}
    edu_base = edu_map.get(resume.education_level, 50.0)

    # 5. Bonus & Growth Potential
    bonus_hits = sum(
        1
        for kw in ("langgraph", "mcp", "a2a", "vllm", "sglang", "ragas", "langsmith", "飞书", "openclaw", "prometheus", "ci/cd", "确定性", "幻觉")
        if kw in raw_lower
    )
    bonus_score = round(
        min(96.0, max(38.0, 48.0 + bonus_hits * 4.8 + domain_bonus * 0.4 - domain_mismatch_penalty * 0.6)),
        1,
    )

    # Authentic verbatim quotes directly from the uploaded resume text
    project = resume.projects[0].name if resume.projects else ""
    q_skills = _find_best_quote(raw_resume_text, matched_must)
    q_proj = _find_best_quote(raw_resume_text, [project, "缩短", "提升", "降低", "主导"]) if project else ""
    q_exp = _find_best_quote(raw_resume_text, ["工作经验", "工作年限", "工程经验", "开发经验", "研发经验", "年经验", "年从业"])
    if not q_exp:
        q_exp = _find_best_quote(raw_resume_text, [w.company for w in resume.work_experience])
    q_edu = _find_best_quote(raw_resume_text, [resume.education_level, "学士", "研究生", "专科"])
    q_bonus = _find_best_quote(raw_resume_text, matched_nice or ["幻觉", "溯源", "LangSmith", "RAGAS", "MCP", "vLLM", "飞书", "CI/CD", "开源"])
    experience = f"简历标明 {resume.years_experience:g} 年经验" if resume.years_experience else "工作年限待核实"
    if jd.min_years:
        experience += f"，岗位要求至少 {jd.min_years:g} 年"

    dimensions = [
        DimensionScore(
            dimension="核心技能匹配",
            weight=0.30,
            score=round(skill_score / 10.0, 1),
            score_100=skill_score,
            reasoning=(
                coverage + (f"，涉及 {'、'.join(matched_must[:7])}。" if matched_must else "。")
                + (f"待核实 {'、'.join(missing_must[:5])}。" if missing_must else "")
            ),
            evidence_quote=q_skills,
        ),
        DimensionScore(
            dimension="项目深度与含金量",
            weight=0.25,
            score=round(project_score / 10.0, 1),
            score_100=project_score,
            reasoning=(
                f"识别到 {len(resume.projects)} 段项目，全文含 {len(quant_matches)} 处量化信息。{track_note}"
            ),
            evidence_quote=q_proj,
        ),
        DimensionScore(
            dimension="工作经验契合度",
            weight=0.20,
            score=round(exp_score / 10.0, 1),
            score_100=exp_score,
            reasoning=experience + "。" + (f"岗位方向为「{resume.current_title}」。" if resume.current_title else ""),
            evidence_quote=q_exp,
        ),
        DimensionScore(
            dimension="教育与基础素质",
            weight=0.10,
            score=round(edu_base / 10.0, 1),
            score_100=edu_base,
            reasoning=f"简历学历为{resume.education_level or '待核实'}，岗位学历要求为{jd.education_requirement or '未注明'}。",
            evidence_quote=q_edu,
        ),
        DimensionScore(
            dimension="加分项与成长潜力",
            weight=0.15,
            score=round(bonus_score / 10.0, 1),
            score_100=bonus_score,
            reasoning=f"命中岗位加分项 {'、'.join(matched_nice[:5])}。" if matched_nice else "岗位加分项待核实。",
            evidence_quote=q_bonus,
        ),
    ]

    # General RedFlag checks
    if len(missing_must) >= max(4, int(effective_must_total * 0.55)):
        red_flags.append(
            RedFlagItem(
                severity="high" if len(missing_must) >= max(5, int(effective_must_total * 0.65)) else "medium",
                category="岗位必备技能存在较多缺口",
                description=f"简历中未明确体现以下岗位高频技能：{'、'.join(missing_must[:6])}，需重点评估上手周期。",
                evidence_quote=f"简历原文未提及 {'、'.join(missing_must[:4])}",
            )
        )
    if not has_quant:
        red_flags.append(
            RedFlagItem(
                severity="medium",
                category="量化产出证据偏少",
                description="简历中可验证的性能/准确率/ROI 量化数据较少，面试中需深挖真实落地效果。",
                evidence_quote=q_proj,
            )
        )
    if 0 < resume.years_experience < jd.min_years:
        red_flags.append(
            RedFlagItem(
                severity="medium",
                category="工作年限略低于岗位基线",
                description=f"候选人约 {resume.years_experience:g} 年经验，低于岗位要求 {jd.min_years:g} 年，需核验架构独立负责度。",
                evidence_quote=q_exp,
            )
        )

    strengths = []
    if matched_must:
        strengths.append(f"核心栈匹配：覆盖 {'、'.join(matched_must[:6])} 等关键技术")
    if has_quant:
        strengths.append(f"可供追问的量化信息包括 {'、'.join(dict.fromkeys(quant_matches[:4]))}")
    if project:
        strengths.append(f"代表项目「{project}」")

    rationale = (
        f"{coverage}。" + (f"代表项目为「{project}」。" if project else "项目经历待补充。")
        + track_note + (f"建议核实{'、'.join(f.category for f in red_flags[:2])}。" if red_flags else "")
    )

    return RawMatchingEvaluation(
        dimensions=dimensions,
        matched_skills=list(dict.fromkeys(matched_must + matched_nice)),
        missing_skills=missing_must,
        strengths=strengths,
        red_flags=red_flags,
        detailed_rationale=rationale.strip(),
    )


def demo_generate_questions(
    jd: ParsedJD,
    resume: ParsedResume,
    evaluation: RawMatchingEvaluation,
    critique_feedback: str = "",
) -> QuestionSetOutput:
    """Generate 12 track-specific, project-anchored interview questions with quantifiable rubrics."""
    jd_track = _detect_jd_track(jd.summary + " " + " ".join(jd.core_responsibilities + jd.must_have_skills), jd.title)
    proj_1 = resume.projects[0].name if resume.projects else "最近一次实际交付"
    proj_2 = resume.projects[1].name if len(resume.projects) > 1 else proj_1
    top_skills = evaluation.matched_skills[:4] or resume.skills[:4]
    skill_topic = "、".join(top_skills[:2]) or (jd.must_have_skills or [jd.title])[0]
    risk_note = evaluation.red_flags[0].category if evaluation.red_flags else "交付质量与验收标准"
    verification_topic = evaluation.missing_skills[0] if evaluation.missing_skills else risk_note
    company_1 = resume.work_experience[0].company if resume.work_experience else "近期团队"

    # Track-customized domain questions (Q4 & Q9)
    track_q_map = {
        "agent_harness": (
            "假设要为「千问办公」设计企业级 Agent Harness 底层架构，同时适配多模型 Engine、MCP/Plugin/Skill 动态加载、沙箱权限隔离与会话事件重放（Event Replay），你会如何划分 Runtime 协议边界与故障恢复机制？",
            "在你的项目实战中，如何把 Agent 线上偶发的不稳定、难复现问题（如上下文静默截断、工具调用漂移）沉淀为可回归的本地/云端调试 Harness、Trace 面板和 Benchmark 评测体系？",
        ),
        "agent_backend": (
            "针对 Hologrow「组织智能层」需要捕获人与 AI 真实协作轨迹（Work Trace）并沉淀自进化 Skill 的场景，请设计统一多模型调用网关（超时/重试/限流/降级）与全链路 Trace 采集存储架构。",
            "当 Prompt 调整或底层模型升级后，如何构建自动化 Benchmark / Eval 回归流水线，快速定位某个 Skill 发生隐蔽退化的具体原因与改动节点？",
        ),
        "game_agent_algo": (
            "围绕「游戏资产识别 + 动态估值定价 + 交易撮合风控」场景，如何把多模态图像/属性解析、实时行情 RAG 与确定性定价模型结合，既保证估值可解释又能随市场波动实时更新？",
            "在真实游戏资产交易撮合中，如果出现恶意刷单、虚假截图或诱导 Agent 给出异常高估价的对抗攻击，你会如何设计多层风控与反欺诈护栏？",
        ),
        "design_pm": (
            "针对酷家乐建筑/室内设计师从『客户沟通 → 概念构思 → 方案设计 → 效果交付』的真实工作流，你认为当前最值得用 AI Agent 重构的 1 个高频痛点是什么？如何定义 MVP 与验收指标？",
            "对于 AI 生成的室内效果图或设计方案，如何把主观的「空间、构图、材质、光影审美判断」拆解为可量化、可指导算法团队持续迭代的产品评价标准？",
        ),
        "general_agent": (
            "假设要设计一个面向企业高频办公流的 Multi-Agent 自动化平台，日均处理数千份非标 PDF/Word 文档，请设计核心状态机编排、双库存储（关系库+向量库）与异常降级架构。",
            "如果将 AI Agent 产品深度融入飞书/钉钉日常办公流（交互式审批卡片、多维表格、ChatOps），你会如何设计高留存触点并量化真实业务 ROI？",
        ),
    }
    q4_text, q9_text = track_q_map.get(jd_track, track_q_map["general_agent"])

    questions = [
        InterviewQuestion(
            id=1,
            category="项目核验",
            difficulty="进阶",
            question=f"请以「{proj_1}」为例，说明你和团队的分工。哪项关键决策由你负责，出了问题你会怎样定位原因？",
            competency_focus="真实项目主导度、复杂系统架构拆解与线上根因排障能力",
            resume_anchor=f"核心项目：{proj_1}",
            expected_good_answer="能清晰阐述上下游数据流、个人独立决策点与团队分工边界，复盘真实故障的根因定位路径、止血措施与机制级防复发手段。",
            scoring_rubric="5分：架构清晰+个人核心决策明确+有真实踩坑与量化复盘；3分：流程清楚但技术权衡偏浅；1分：仅背诵项目简介、细节经不起追问。",
            follow_up_hint="追问如果调用量或文档复杂度再翻 10 倍，这套架构最先遇到瓶颈的环节在哪里？",
        ),
        InterviewQuestion(
            id=2,
            category="技术深挖",
            difficulty="专家",
            question=f"结合你在「{proj_1}」中的实践，如何从 Harness 工程层将『语义判断交给大模型』与『切块、计算、溯源校验、写回交给确定性代码』做清晰解耦，以根治幻觉和格式错乱？",
            competency_focus="Agent Harness 确定性治理、防幻觉溯源硬闸门与 Schema 强校验",
            resume_anchor=f"简历核心技术栈：{', '.join(top_skills[:3])}",
            expected_good_answer="明确区分推理层与确定性校验层，提及 Pydantic/JSON Schema 强契约、Validation Error 自愈重试、原文证据回验（Grounding）、数值计算脱离 LLM 等闭环方案。",
            scoring_rubric="5分：具备系统化确定性防线+真实量化降错案例；3分：仅停留在调 Prompt 或调低 temperature；1分：缺乏工程兜底思路。",
            follow_up_hint="追问当模型输出自信度很高但引用对象错配（如张冠李戴）时，你的硬闸门如何拦截？",
        ),
        InterviewQuestion(
            id=3,
            category="技术深挖",
            difficulty="进阶",
            question=f"围绕「{skill_topic}」，请分享一次你亲自参与的优化。如何选定基线，怎样验证收益和成本？",
            competency_focus="核心技术底层掌握度与效果/延迟/成本三角权衡能力",
            resume_anchor=f"考察方向：{skill_topic}",
            expected_good_answer="给出具体基线数据与优化后对比、定位瓶颈的 Profiling 工具、方案引入的 Trade-off 及线上灰度验证过程。",
            scoring_rubric="5分：原理准确+数据翔实+权衡清醒；3分：能说出常规优化手段但缺少实测数据；1分：仅停留在调包与概念层。",
            follow_up_hint="当时还评估过哪些备选方案，为什么最终淘汰了它们？",
        ),
        InterviewQuestion(
            id=4,
            category="系统设计",
            difficulty="专家",
            question=q4_text,
            competency_focus=f"针对「{jd.title}」核心业务架构的端到端系统设计能力",
            resume_anchor=f"岗位核心职责：{jd.title}",
            expected_good_answer="覆盖核心状态机与协议抽象、隔离与权限边界、异构数据/工具容错、全链路 Trace 可观测与可扩展性设计。",
            scoring_rubric="5分：架构完备、抽象优雅且兼顾容错/安全/成本；3分：能搭出主干流程但忽略异常恢复与边界安全；1分：方案碎片化难以落地。",
            follow_up_hint="追问如果上游工具或模型突发连续超时与限流，整个状态机如何优雅降级且支持断点续跑？",
        ),
        InterviewQuestion(
            id=5,
            category="项目核验",
            difficulty="进阶",
            question=f"再看你的项目「{proj_2}」，当时业务痛点和验收口径是如何定下来的？如果让你今天重构这个项目，最想推翻重做的架构决策是什么？",
            competency_focus="技术反思深度、业务目标对齐能力与架构演进视野",
            resume_anchor=f"项目经历：{proj_2}",
            expected_good_answer="能客观看待过往技术债，指出当时受限于时间/认知的妥协点，并给出结合最新 Agent/Harness 生态的演进方案。",
            scoring_rubric="5分：反思真诚深刻+演进思路清晰可落地；3分：泛泛而谈『可以加更多模型』；1分：认为原方案毫无缺陷或说不清演进逻辑。",
            follow_up_hint="当时有没有遇到『越优化某个指标、另一个指标反而变差』的跷跷板现象？怎么定位的？",
        ),
        InterviewQuestion(
            id=6,
            category="风险排查",
            difficulty="进阶",
            question=f"针对「{verification_topic}」，有哪些实际案例能说明你的经验？如果还没有相关实践，入职第一个月你会怎样验证方案并交付？",
            competency_focus=f"核实「{verification_topic}」的经验范围与迁移能力",
            resume_anchor=f"初筛待核实项：{verification_topic}",
            expected_good_answer="坦诚界定当前能力边界，不虚夸经验，提出基于既有知识的迁移方案、最小可验证原型（MVP）与评测验收基线。",
            scoring_rubric="5分：诚实客观+结构化迁移方案极强；3分：表态积极但缺少落地拆解；1分：强行编造未做过的经历或防御心重。",
            follow_up_hint="你会怎么在前两周尽早发现自己对新领域认知的盲区？",
        ),
        InterviewQuestion(
            id=7,
            category="技术深挖",
            difficulty="进阶",
            question="在复杂企业文档 RAG 场景中，多粒度分块（如父子块）、混合检索（稠密向量 + BM25 + RRF）、Rerank 精排与生成后引用回验之间如何配合？你用哪些离线与线上指标持续防退化？",
            competency_focus="RAG 全链路检索调优、幻觉抑制与量化评测（Hit@K / Faithfulness / RAGAS）",
            resume_anchor="RAG 检索增强与评测体系",
            expected_good_answer="结合真实分块边界设计、同义词/专有名词召回痛点、精排阈值拒答策略以及 Hit@K、Context Recall、Faithfulness 自动化回归闭环。",
            scoring_rubric="5分：全链路细节扎实+有可复现评测集与 badcase 回流；3分：了解常规组件但缺少评测闭环；1分：仅停留在基础切分+向量 topK。",
            follow_up_hint="面对扫描件 PDF、跨行合并表格或图片图表，你的文档预处理与兜底链路怎么建？",
        ),
        InterviewQuestion(
            id=8,
            category="系统设计",
            difficulty="专家",
            question="在多 Agent 协作与多轮交互系统中，如何设计状态持久化、长短期记忆压缩、工具权限隔离与安全防护（防 Prompt Injection / 防越权调用）？",
            competency_focus="Multi-Agent 状态管理、记忆策略与生产级安全沙箱意识",
            resume_anchor="多智能体协作与运行时稳定性",
            expected_good_answer="阐述显式 TypedDict/Schema 状态契约、滑动窗口+摘要记忆压缩、XML/数据边界隔离防注入、最小权限工具注册与高危动作人工审批闸门（Human-in-the-loop）。",
            scoring_rubric="5分：兼顾状态一致、上下文窗口成本与安全权限隔离；3分：仅靠历史消息拼接；1分：无状态隔离与安全意识。",
            follow_up_hint="当多 Agent 之间出现信息冲突或工具调用死循环时，仲裁与短路出口怎么设计？",
        ),
        InterviewQuestion(
            id=9,
            category="业务场景",
            difficulty="进阶",
            question=q9_text,
            competency_focus="岗位真实业务痛点洞察、可观测/评测或产品闭环落地能力",
            resume_anchor=f"业务场景核心挑战：{jd.department}",
            expected_good_answer="紧扣具体业务场景闭环与真实 ROI，能把技术指标翻译为业务可感知的效率、准确率或转化率收益。",
            scoring_rubric="5分：业务洞察敏锐+方案可衡量可落地；3分：偏纯技术视角；1分：脱离真实业务约束空谈概念。",
            follow_up_hint="如何判断某一步该用大模型动态决策，还是应该退回规则引擎或传统小模型？",
        ),
        InterviewQuestion(
            id=10,
            category="行为与STAR",
            difficulty="基础",
            question=f"请用 STAR 结构分享一段你在「{company_1}」或过往团队中，业务方需求模糊或对 AI 预期过高时，你如何对齐预期、划分优先级并推动方案从 0 到 1 上线的经历。",
            competency_focus="跨团队沟通协作、需求抽象与高度不确定环境下的推进力",
            resume_anchor=f"团队协作背景：{company_1}",
            expected_good_answer="情境具体、行动聚焦个人如何用原型/数据建立共识、结果有真实业务反馈及自我复盘。",
            scoring_rubric="5分：STAR 完整+同理心与推动力兼具+有量化结果；3分：叙事流畅但偏流水账；1分：归咎业务方不懂技术或无实质案例。",
            follow_up_hint="如果重来一次，你会把哪一步沟通前置以减少返工？",
        ),
        InterviewQuestion(
            id=11,
            category="风险排查",
            difficulty="基础",
            question="面对高频迭代的 AI 工程研发，你平时如何使用 Claude Code / Cursor / Codex 等 AI 编程工具链提效，同时守住代码可读性、测试覆盖率与密钥/数据安全底线？",
            competency_focus="现代 AI Coding 工具链成熟度与工程规范底线",
            resume_anchor="工程规范与 AI 研发提效",
            expected_good_answer="清晰区分人机职责（架构契约与边界把控由人主导，样板与单测由 AI 加速）、严格 Code Review、环境变量管理密钥、自动化测试门禁。",
            scoring_rubric="5分：具备系统化 AI 辅助开发与质量门禁实践；3分：仅当自动补全用；1分：盲信生成代码不验证边界与安全。",
            follow_up_hint="分享一次 AI 编程工具帮你发现或反向埋下隐蔽 Bug 的真实经历。",
        ),
        InterviewQuestion(
            id=12,
            category="业务场景",
            difficulty="基础",
            question=f"如果加入我们担任「{jd.title}」，入职前 30 天你会如何快速摸清现有业务与系统现状，并交付第一个能证明价值的里程碑？",
            competency_focus="自驱力、Owner 意识与从 0 到 1 务实交付节奏",
            resume_anchor=f"目标岗位定位：{jd.title}",
            expected_good_answer="第 1 周调研痛点/数据/评测基线，第 2-3 周跑通最小闭环并建立回归指标，第 4 周收集一线反馈迭代并沉淀可复用工程工具。",
            scoring_rubric="5分：节奏清晰、紧扣评测与业务价值闭环；3分：偏被动等待分配任务；1分：规划空泛不切实际。",
            follow_up_hint="你在挑选新机会时，最看重团队的哪两项特质？",
        ),
    ]
    if critique_feedback and (resume.projects or top_skills):
        # Rebuild prompts around the candidate's own projects and measurements.
        impact = resume.projects[0].quantified_impact if resume.projects else ""
        if impact:
            questions[0].follow_up_hint = f"你提到的「{impact}」是怎样测量的？请说明基线、样本范围和你的贡献。"
        questions[6].question = (
            f"以「{proj_2}」作为资料来源，假设要为团队搭建可查证的问答服务，"
            "你会如何组织资料、评估召回质量并验证回答引用？"
        )
        questions[6].resume_anchor = f"项目迁移：{proj_2}"
        questions[7].question = (
            f"如果把「{proj_1}」交给多个 Agent 协作，哪一步最容易出错？"
            "你会怎样划分工具权限，并在任务中断后恢复进度？"
        )
        questions[7].resume_anchor = f"项目扩展：{proj_1}"
        questions[10].question = (
            f"假如同事使用 AI 编程工具修改「{proj_2}」，你在评审时会优先检查哪些数据风险和回归用例？"
        )
        questions[10].resume_anchor = f"项目风险：{proj_2}"
        questions[11].question = (
            f"从「{proj_1}」到「{jd.title}」，你会优先复用哪一项经验？如何验证它在入职前 30 天带来的实际收益？"
        )
        questions[11].resume_anchor = f"经验迁移：{proj_1}"
    return QuestionSetOutput(questions=questions)


def demo_critique_questions(
    questions: QuestionSetOutput,
    resume: ParsedResume,
    evaluation: RawMatchingEvaluation,
) -> QuestionCritiqueResult:
    """Score the submitted questions independently of the generation pass."""
    anchors = [p.name for p in resume.projects] + [w.company for w in resume.work_experience]
    anchors.extend(s for s in resume.skills if s.lower() not in {"agent", "ai", "prompt"})
    anchors.extend(f.category for f in evaluation.red_flags)
    anchors.extend(evaluation.missing_skills)
    items = questions.questions
    anchored = sum(any(_mentions(q.question, a) for a in anchors) for q in items)
    ratio = anchored / len(items)
    issues = []
    if ratio < 0.6:
        issues.append(f"仅 {anchored}/{len(items)} 题直接涉及项目、技能、公司或初筛风险，请围绕原始履历补充情境题")
    if len({q.question.strip() for q in items}) != len(items):
        issues.append("请替换重复题目")
    if len({q.category for q in items}) < 6 or len({q.difficulty for q in items}) < 3:
        issues.append("请补齐六类考察方向和三个难度层级")
    weak = [str(q.id) for q in items if len(set(re.findall(r"\d+\s*分", q.scoring_rubric))) < 3
            or not (q.competency_focus.strip() and q.expected_good_answer.strip() and q.follow_up_hint.strip())]
    if weak:
        issues.append(f"请补充第 {'、'.join(weak)} 题的三档评分标准、考察点、回答要点或追问")
    return QuestionCritiqueResult(
        approved=not issues,
        quality_score=max(1, 10 - 3 * len(issues) - round(2 * (1 - ratio))),
        resume_grounding_ratio=round(ratio, 3),
        issues=issues,
        improvement_instructions="。".join(issues),
    )


# ============================================================
# Scenario 2: Context-Aware Dynamic Mock Interviewer Simulator
# ============================================================

PROJECT_PROBE_FACETS: list[tuple[str, str]] = [
    (
        "业务细节与职责",
        "围绕候选人刚介绍的最近项目，温和追问具体的业务场景、要解决什么业务痛点、以及候选人本人在其中承担的核心分工",
    ),
    (
        "技术方案与架构",
        "紧接候选人刚说的内容，请对方展开聊聊这个项目的整体技术方案/架构是怎么设计的、核心模块或技术栈选型的考量",
    ),
    (
        "核心技术实现",
        "围绕候选人刚提到的项目技术链条，挑 1 个关键环节轻松追问具体技术实现方式（如数据流、模型/工具调用、检索或状态编排怎么落地）",
    ),
    (
        "难点与优化复盘",
        "聊聊这个项目推进或上线过程中遇到的主要技术/业务难点或踩过的坑，当时怎么解决优化的，回头看还有哪些可改进之处",
    ),
    (
        "效果验收与复盘",
        "了解一下这个项目最终的落地反馈或业务同事的使用评价，以及这段经历带给自己最大的收获",
    ),
]


def compute_interview_blueprint(max_turns: int) -> dict[str, int]:
    """Compute exact 5-stage turn counts for the first-round screening interview.

    Default (11 turns):
      1 自我介绍 -> 1 最近项目概述 -> 4 项目追问 -> 4 JD必备技能问答 -> 1 协作习惯/求职意向
    Total questions answered by candidate = max_turns; wrap_up triggers after Turn max_turns.
    """
    n = max(3, int(max_turns))
    if n == 11:
        return {"intro": 1, "project_intro": 1, "project_probes": 4, "jd_skills": 4, "closing_fit": 1}
    if n == 10:
        return {"intro": 1, "project_intro": 1, "project_probes": 3, "jd_skills": 4, "closing_fit": 1}
    if n == 12:
        return {"intro": 1, "project_intro": 1, "project_probes": 4, "jd_skills": 5, "closing_fit": 1}
    if n >= 13:
        extra = n - 12
        return {
            "intro": 1,
            "project_intro": 1,
            "project_probes": 4 + (extra // 2),
            "jd_skills": 5 + (extra - extra // 2),
            "closing_fit": 1,
        }
    if n == 9:
        return {"intro": 1, "project_intro": 1, "project_probes": 3, "jd_skills": 3, "closing_fit": 1}
    if n == 8:
        return {"intro": 1, "project_intro": 1, "project_probes": 2, "jd_skills": 3, "closing_fit": 1}
    if n == 7:
        return {"intro": 1, "project_intro": 1, "project_probes": 2, "jd_skills": 2, "closing_fit": 1}
    if n == 6:
        return {"intro": 1, "project_intro": 1, "project_probes": 2, "jd_skills": 1, "closing_fit": 1}
    if n == 5:
        return {"intro": 1, "project_intro": 1, "project_probes": 1, "jd_skills": 1, "closing_fit": 1}
    if n == 4:
        return {"intro": 1, "project_intro": 1, "project_probes": 1, "jd_skills": 1, "closing_fit": 0}
    return {"intro": 1, "project_intro": 1, "project_probes": 0, "jd_skills": 1, "closing_fit": 0}


def plan_next_question_stage(turn_index: int, max_turns: int) -> dict[str, Any]:
    """Determine the exact next question stage after candidate submits Answer `turn_index` (1-based)."""
    bp = compute_interview_blueprint(max_turns)
    n = max(3, int(max_turns))
    if turn_index >= n:
        return {
            "stage": "wrap_up",
            "question_num": n,
            "stage_idx": 1,
            "stage_total": 1,
            "facet_name": "初面收尾",
            "facet_guidance": "感谢候选人参加本次初面交流，语气真诚友好，告知接下来会整理初面评估反馈给招聘团队。",
            "strategy_label": "✅ 初面收尾 · 即将生成初筛报告",
            "default_action": "wrap_up",
            "blueprint": bp,
        }

    next_q = turn_index + 1
    c_intro = bp["intro"]  # 1
    c_proj_intro = c_intro + bp["project_intro"]  # 2
    c_proj_probe = c_proj_intro + bp["project_probes"]  # 6 (for 11 turns)
    c_jd_skills = c_proj_probe + bp["jd_skills"]  # 10 (for 11 turns)

    if next_q <= c_proj_intro:
        return {
            "stage": "project_intro",
            "question_num": next_q,
            "stage_idx": 1,
            "stage_total": bp["project_intro"],
            "facet_name": "最近项目概述",
            "facet_guidance": "自然承接候选人的自我介绍，请对方挑最近做过的一个代表性项目大概介绍一下（背景、目标以及自己在里面的角色）。",
            "strategy_label": "📂 第2题 · 最近项目概述",
            "default_action": "next_topic",
            "blueprint": bp,
        }

    if next_q <= c_proj_probe:
        probe_idx = next_q - c_proj_intro  # 1..project_probes
        probe_total = max(1, bp["project_probes"])
        facet_name, facet_guidance = PROJECT_PROBE_FACETS[(probe_idx - 1) % len(PROJECT_PROBE_FACETS)]
        return {
            "stage": "project_probe",
            "question_num": next_q,
            "stage_idx": probe_idx,
            "stage_total": probe_total,
            "facet_name": facet_name,
            "facet_guidance": facet_guidance,
            "strategy_label": f"🔍 项目追问 ({probe_idx}/{probe_total}) · {facet_name}",
            "default_action": "follow_up_probe",
            "blueprint": bp,
        }

    if next_q <= c_jd_skills:
        skill_idx = next_q - c_proj_probe  # 1..jd_skills
        skill_total = max(1, bp["jd_skills"])
        return {
            "stage": "jd_skill",
            "question_num": next_q,
            "stage_idx": skill_idx,
            "stage_total": skill_total,
            "facet_name": f"JD必备技能 ({skill_idx}/{skill_total})",
            "facet_guidance": "围绕岗位 JD 明确列出的必备专业技能温和提问，试探是否了解原理和基本用法，对方不熟礼貌接住即可、绝不施压。",
            "strategy_label": f"💡 JD必备技能 ({skill_idx}/{skill_total})",
            "default_action": "tech_basics",
            "blueprint": bp,
        }

    return {
        "stage": "closing_fit",
        "question_num": next_q,
        "stage_idx": 1,
        "stage_total": max(1, bp["closing_fit"]),
        "facet_name": "协作习惯与求职意向",
        "facet_guidance": "轻松聊聊平时团队沟通与协作风格，以及为什么关注这个岗位、对下一份机会最看重什么。",
        "strategy_label": "🤝 收尾沟通 · 协作习惯与求职意向",
        "default_action": "next_topic",
        "blueprint": bp,
    }


STRATEGY_LABELS = {
    "opening": "👋 第1题 · 自我介绍",
    "follow_up_probe": "🔍 项目追问 · 业务与技术细节",
    "pressure_verify": "📌 初面交流 · 深入沟通",
    "next_topic": "📌 初面推进 · 下一阶段",
    "tech_basics": "💡 JD必备技能 · 专业技能问答",
    "wrap_up": "✅ 初面收尾 · 即将生成初筛报告",
}


def demo_opening_turn(
    jd: ParsedJD,
    resume: ParsedResume,
    persona_id: str,
) -> InterviewTurnResponse:
    persona = INTERVIEWER_PERSONAS[persona_id]
    proj_name = resume.projects[0].name if resume.projects else "近期核心项目"
    core_skills = "、".join((resume.skills or [])[:3]) or "AI 应用与后端工程"

    openings = {
        "strict_cto": (
            f"{resume.name}你好，我是技术总监陈锋，很高兴和你交流「{jd.title}」这个岗位。"
            f"我们先轻松开个场——方便先用一两分钟做个简单的自我介绍，说说你过往的工作背景和最擅长的方向吗？"
        ),
        "warm_hr": (
            f"{resume.name}你好呀，欢迎来聊「{jd.title}」，我是 HRBP 林婉，今天就像平时聊天一样轻松就好～"
            f"开始前，先请你简单做个自我介绍吧，比如过往经历、最近主要在做什么方向？"
        ),
        "sharp_architect": (
            f"{resume.name}你好，我是 AI 架构师周明远，今天主要想轻松了解一下你的经历和技术思路。"
            f"先麻烦你做个简短的自我介绍，聊聊你这几年的工作背景和核心技术方向吧？"
        ),
        "product_vp": (
            f"{resume.name}你好，我是产品与解决方案负责人沈知行，很高兴认识你。"
            f"我们按轻松聊天的节奏来，先请你简单介绍一下自己和过往最熟悉的工作领域吧？"
        ),
        "fusion_lead": (
            f"{resume.name}你好，我是可控核聚变研发线负责人周承宇，欢迎参加「{jd.title}」初面。"
            f"先请你简单做个自我介绍，聊聊你的教育/工作背景和平时最擅长解决哪类问题？"
        ),
    }

    return InterviewTurnResponse(
        reply_text=openings.get(persona_id, openings["warm_hr"]),
        strategy_used="opening",
        strategy_label=STRATEGY_LABELS["opening"],
        strategy_reason=f"已载入「{persona.name}」人设，第 1 题先以自我介绍轻松破冰",
        topic_covered="第1题：自我介绍与背景破冰",
        suggested_candidate_hints=[
            f"你好！我叫{resume.name}，有{resume.years_experience or 3}年相关经验，主要深耕 {core_skills} 方向。最近重点负责过「{proj_name}」的方案设计与落地，比较擅长把复杂业务需求拆成稳定可运行的系统。",
            f"你好，我是{resume.name}，平时主要做 {core_skills} 相关开发和工程落地。对咱们「{jd.title}」的方向特别感兴趣，期待今天能和您多交流。",
        ],
    )


def demo_analyze_answer(
    candidate_message: str,
    turn_index: int,
    max_turns: int,
    consecutive_probes: int,
    resume: ParsedResume,
) -> AnswerAnalysis:
    msg = candidate_message.strip()
    length = len(msg)
    has_quant = bool(QUANT_PATTERN.search(msg))
    has_tech = len(_extract_skills(msg)) >= 1 or any(
        k in msg.lower()
        for k in ("架构", "schema", "校验", "重试", "缓存", "异步", "降级", "向量", "rag", "prompt", "评测", "权衡", "复盘", "确定性", "溯源", "沙箱", "trace", "状态图", "节点", "工具", "接口", "数据库", "记忆", "模型")
    )
    has_substance = (
        sum(1 for k in ("背景", "目标", "负责", "主导", "方案", "解决", "结果", "提升", "降低", "复盘", "上线", "核心", "因为", "所以", "主要", "比如", "问题", "思路") if k in msg) >= 1
    )

    # Fair, response-focused scoring (no STAR penalty, no mandatory percentage penalty!)
    if length < 15:
        relevance, clarity, depth = 4, 5, 4
    elif length < 35:
        relevance = 6 if (has_tech or has_substance) else 5
        clarity = 6
        depth = 6 if has_tech else 5
    else:
        relevance = min(10, 7 + (1 if has_substance else 0) + (1 if length >= 55 else 0) + (1 if has_tech else 0))
        clarity = min(10, 7 + (1 if length >= 45 else 0) + (1 if has_substance else 0) + (1 if length >= 95 else 0))
        depth = min(10, 7 + (1 if has_tech else 0) + (1 if (has_quant or length >= 75) else 0) + (1 if len(_extract_skills(msg)) >= 2 else 0))

    gaps: list[str] = []
    if length < 35:
        gaps.append("回答相对简短，可以稍微多展开一点思路")
    elif not has_tech and not has_substance:
        gaps.append("可以再补充一点具体的做法或想法")

    plan = plan_next_question_stage(turn_index, max_turns)
    stage = plan["stage"]
    if stage == "wrap_up":
        action = "wrap_up"
        reason = f"已完成全部 {turn_index} 轮五段式初面交流，信息量已足够生成初筛评估报告，礼貌收尾。"
    elif stage == "project_intro":
        if length < 30:
            action = "follow_up_probe"
            reason = "自我介绍偏简短，结合最近一个核心项目自然展开了解更多实战背景。"
        else:
            action = "next_topic"
            reason = "自我介绍清晰自然，切入第 2 题了解候选人最近的一个核心项目。"
    elif stage == "project_probe":
        if max_turns <= 5 and consecutive_probes >= 1 and length >= 35:
            action = "next_topic"
            reason = f"回应扎实详尽，顺势推进项目追问（{plan['facet_name']}）。"
        else:
            action = "follow_up_probe"
            reason = f"围绕最近项目开展第 {plan['stage_idx']}/{plan['stage_total']} 轮递进追问：{plan['facet_name']}。"
    elif stage == "jd_skill":
        action = "tech_basics"
        reason = f"项目了解已较完善，进入岗位 JD 必备专业技能问答（第 {plan['stage_idx']}/{plan['stage_total']} 题）。"
    else:
        action = "next_topic"
        reason = "JD 核心技能试探完成，进入最后 1 题了解团队协作习惯与求职意向。"

    snippet = msg[:36].replace("\n", " ")
    return AnswerAnalysis(
        relevance_score=relevance,
        clarity_score=clarity,
        depth_score=depth,
        star_completeness=relevance,
        detected_gaps=gaps,
        key_takeaway=f"第 {turn_index} 轮回应「{snippet}...」，切题度 {relevance}/10，清晰度 {clarity}/10，扎实度 {depth}/10。",
        recommended_action=action,
        strategy_reason=reason,
    )


def _build_jd_skill_questions(
    jd: ParsedJD,
    resume: ParsedResume,
    already_asked: list[str] | None = None,
    skill_offset: int = 0,
) -> list[tuple[str, str, list[str]]]:
    """Build ordered JD-must-have skill Q&As prioritizing distinct skill families from the curated real bank."""
    from backend.services.question_bank import retrieve_jd_skill_set, select_diverse_jd_skills

    result: list[tuple[str, str, list[str]]] = []
    used_titles: set[str] = set()

    # Deduplicate JD skills by high-level skill family first, then rotate by skill_offset!
    base_skills = select_diverse_jd_skills(jd.must_have_skills or [], jd.domain_keywords or [], limit=8)
    if base_skills and skill_offset > 0:
        rot = skill_offset % len(base_skills)
        rotated_skills = base_skills[rot:] + base_skills[:rot]
    else:
        rotated_skills = base_skills

    # 0. First retrieve authentic, non-repeating real interview questions matched to distinct JD skill families!
    bank_hits = retrieve_jd_skill_set(
        must_have_skills=rotated_skills,
        domain_keywords=jd.domain_keywords or [],
        already_asked=already_asked or [],
        prefer_difficulty="基础",
        top_k=6,
    )
    for item in bank_hits:
        matched_sk = item.get("matched_skill") or (item.get("tags") or ["核心技能"])[0]
        title = f"JD必备技能：{matched_sk}（真题参考）"
        if title in used_titles:
            title = f"JD必备技能：{matched_sk} · {item['id']}"
        used_titles.add(title)
        hints = [
            item.get("reference_summary") or item.get("answer_thoughts") or "结合概念定义、适用场景和自己平时用过的体会来回答即可。",
        ]
        if item.get("answer_thoughts") and item["answer_thoughts"] != hints[0]:
            hints.append(f"回答要点：{item['answer_thoughts'][:120]}")
        result.append((title, item["question"], hints))

    curated_rules: list[tuple[tuple[str, ...], str, str, list[str]]] = [
        (
            ("langgraph", "langchain", "agent", "工作流", "编排", "multi-agent"),
            "JD必备技能：LangGraph 与 Agent 编排",
            "我看岗位 JD 里有提到 Agent 编排（比如 LangGraph / 工作流），你平时有了解过吗？能简单说说它和普通线性调用相比主要解决什么问题吗？",
            [
                "LangGraph 核心是把 Agent 执行建模成带共享 State 的有向状态图（节点 + 条件边），支持循环反思、人工介入和断点续跑，比普通线性 Chain 更适合复杂分支和容错。",
                "它把控制流交给确定性图结构，大模型只在单个节点里做推理和决策，这样流程可控、容易追踪和调试。",
            ],
        ),
        (
            ("rag", "向量", "检索", "知识库", "milvus", "chroma", "embedding"),
            "JD必备技能：RAG 检索增强原理",
            "岗位 JD 里也用到了 RAG / 知识库检索，从文档切片、召回到重排这套基本链路里，你觉得平时最容易影响效果的是哪一环？",
            [
                "最常见的是文档切片破坏了上下文语义，以及纯向量检索对精确专有名词或数字不敏感，一般会配合关键词混合检索加一层精排来缓解。",
                "另外召回后给模型加原文引用校验也很关键，能直观看出回答是不是基于检索片段生成的。",
            ],
        ),
        (
            ("mcp", "function calling", "tool", "工具调用", "插件"),
            "JD必备技能：Function Calling 与 MCP",
            "JD 里涉及模型调用外部工具（Function Calling / MCP），你能简单聊聊它们各自解决什么问题，平时开发里怎么配合吗？",
            [
                "Function Calling 让模型能按 JSON Schema 结构化地调用外部工具，而 MCP 进一步统一了工具和上下文资源的接入协议，相当于给 AI 接外部系统做了一个标准接口。",
                "实际工程里用 MCP 解耦工具服务和 Agent 主体，不同应用就能复用同一套业务或办公系统接口，不用重复写胶水代码。",
            ],
        ),
        (
            ("fastapi", "python", "pydantic", "后端", "异步"),
            "JD必备技能：Python / FastAPI 与数据校验",
            "这个岗位对 Python / FastAPI 后端工程也有要求，你在平时开发中，FastAPI 异步特性或 Pydantic 数据校验一般怎么帮你解决实际问题？",
            [
                "FastAPI 的异步很适合调用大模型 API、数据库和第三方 HTTP 这类 I/O 密集型场景，能避免单个慢请求卡死整个服务；Pydantic 则在入口和模型输出处做强类型校验。",
                "尤其是配合 LLM 结构化输出时，用 Pydantic Schema 可以第一时间拦截缺字段或类型错乱，再决定自动修复还是降级。",
            ],
        ),
        (
            ("prompt", "提示词", "幻觉", "结构化", "评测", "eval"),
            "JD必备技能：Prompt 工程与防幻觉",
            "岗位核心工作里经常要处理大模型输出不稳定或幻觉问题，从基础工程和 Prompt 设计的角度，你平时一般有哪些思路来缓解？",
            [
                "常见思路是把推理和确定性逻辑分开：用 Schema 约束格式、用检索/原文引用约束事实依据，数值计算和状态写入尽量交给代码完成。",
                "同时配一小套代表性测试集，改 Prompt 或换模型前跑一遍回归，能提前发现大多数退化问题。",
            ],
        ),
        (
            ("sql", "sqlite", "postgres", "mysql", "redis", "缓存", "数据库"),
            "JD必备技能：数据库与缓存选型",
            "在构建稳定的业务后端时，你一般怎么看关系型数据库（如 MySQL/PostgreSQL/SQLite）和缓存（如 Redis）各自适合存什么数据？",
            [
                "核心业务状态、主记录、审批流和强条件筛选一定放关系型数据库作为单一事实源，避免双写不一致。",
                "缓存适合放高频只读数据、会话态或外部 Token，配合过期策略既提速又不容易脏数据。",
            ],
        ),
        (
            ("docker", "k8s", "kubernetes", "ci/cd", "部署", "linux"),
            "JD必备技能：容器化与工程部署",
            "岗位里也关注工程化交付（比如 Docker 容器化或线上部署），你平时对服务打包、环境隔离或基础排障这块了解多吗？",
            [
                "平时会用 Dockerfile 把 Python/前端依赖和运行环境固定下来，敏感配置通过环境变量注入，避免本地能跑线上报错的问题。",
                "上线前会配好健康检查接口和关键日志，遇到异常能第一时间通过日志定位是外部接口还是自身逻辑问题。",
            ],
        ),
    ]

    used_curated: set[int] = set()

    # 1. Walk JD's own must_have_skills & domain_keywords in order to fill any uncovered custom skills!
    ordered_jd_skills = list(dict.fromkeys([*(jd.must_have_skills or []), *(jd.domain_keywords or [])]))
    for raw_skill in ordered_jd_skills:
        sk = raw_skill.strip()
        if not sk:
            continue
        low = sk.lower()
        matched_idx: int | None = None
        for idx, (keys, title, body, hints) in enumerate(curated_rules):
            if idx not in used_curated and any(k in low for k in keys):
                matched_idx = idx
                break
        if matched_idx is not None:
            _, title, body, hints = curated_rules[matched_idx]
            used_curated.add(matched_idx)
            used_titles.add(title)
            result.append((title, body, hints))
        else:
            title = f"JD必备技能：{sk}"
            if title not in used_titles:
                used_titles.add(title)
                result.append(
                    (
                        title,
                        f"我看这个岗位 JD 里有提到「{sk}」，你平时在项目或学习里接触过吗？能简单聊聊你对它的理解和常见使用场景吗？",
                        [
                            f"平时在项目里用过「{sk}」，它主要用来解决核心业务流程里的关键痛点，落地时会结合团队现有技术栈做轻量化封装。",
                            f"对「{sk}」的核心原理和适用边界有一定了解，即便有没覆盖到的细节也能结合文档和实践很快上手。",
                        ],
                    )
                )

    # 2. Fill remaining slots with relevant general foundational tech questions if JD had < 5 skills
    fallback_extras: list[tuple[str, str, list[str]]] = [
        (
            "JD必备技能：长对话记忆与上下文管理",
            "多轮对话应用在聊到很多轮以后，容易出现上下文太长或前面信息遗忘，你了解常见有哪些基础的记忆管理思路吗？",
            [
                "常见做法是把短期对话滑动窗口（保留最近几轮）和长期结构化记忆（把关键实体、偏好落数据库按需注入）拆开管理。",
                "对较长历史还可以定期做摘要压缩，只把核心事实和当前状态注入上下文，既省成本又不容易跑偏。",
            ],
        ),
        *[
            (title, body, hints)
            for idx, (_, title, body, hints) in enumerate(curated_rules)
            if idx not in used_curated
        ],
    ]
    for item in fallback_extras:
        if len(result) >= 6:
            break
        if item[0] not in used_titles:
            used_titles.add(item[0])
            result.append(item)

    return result


def demo_interviewer_reply(
    *,
    persona_id: str,
    jd: ParsedJD,
    resume: ParsedResume,
    candidate_message: str,
    analysis: AnswerAnalysis,
    topic_index: int,
    turn_index: int,
    max_turns: int = 11,
    already_asked: list[str] | None = None,
) -> InterviewTurnResponse:
    action = analysis.recommended_action
    plan = plan_next_question_stage(turn_index, max_turns)
    stage = plan["stage"]
    stage_label = plan["strategy_label"]
    echo_terms = _extract_skills(candidate_message)[:2]
    echo_phrase = f"你刚才提到的「{' / '.join(echo_terms)}」" if echo_terms else "你刚才的分享"
    recent_proj = resume.projects[0].name if resume.projects else "你最近做的一个核心项目"

    if stage == "wrap_up" or action == "wrap_up":
        closing_map = {
            "strict_cto": "好的，感谢你的回答。今天的初面交流就到这里，我对你的项目经历和技术基础已经有了比较清晰的了解。系统正在整理初面评估报告，稍后同步给招聘团队。",
            "warm_hr": f"非常感谢 {resume.name} 今天轻松真诚的分享！从项目到专业技能聊得都很清楚，今天的初面就先告一段落啦。系统马上为你生成初面评估报告，祝你一切顺利！",
            "sharp_architect": f"收到，你对项目实现和岗位核心技能的思路我都记录下来了。本轮初面到此结束，接下来系统会结合全部 {turn_index} 轮对话生成综合初筛评估报告。",
            "product_vp": "聊得很顺畅，感谢你的时间！今天的初面沟通就先到这里，系统正在汇总你的表现并生成初面评估报告同步给团队。",
            "fusion_lead": "感谢你的认真交流，今天对你的项目落地经验和核心技能了解度有了直观认识。系统正在生成结构化初面评估报告，稍后会有同事跟进。",
        }
        return InterviewTurnResponse(
            reply_text=closing_map.get(persona_id, closing_map["warm_hr"]),
            strategy_used="wrap_up",
            strategy_label=stage_label,
            strategy_reason=analysis.strategy_reason,
            topic_covered="初面总结与收尾",
            suggested_candidate_hints=[],
        )

    if stage == "project_intro":
        reply = (
            f"谢谢你的自我介绍，背景挺清晰的！"
            f"那我们直接切入项目经历吧——看你简历里最近做过「{recent_proj}」，能先大概介绍一下这个项目是做什么的、背景是什么，以及你在里面主要负责哪一块吗？"
        )
        return InterviewTurnResponse(
            reply_text=reply,
            strategy_used=action,
            strategy_label=stage_label,
            strategy_reason=analysis.strategy_reason,
            topic_covered=f"第2题：最近项目概述（{recent_proj}）",
            suggested_candidate_hints=[
                f"「{recent_proj}」主要是为了解决团队人工处理流程耗时长、容易出错的痛点。我在里面担任核心开发，负责整体方案设计、关键模块落地和上线联调。",
                f"这个项目是我最近主导落地的，业务方希望用 AI 提效，我先从高频痛点切入跑通了最小闭环，再逐步补齐稳定性和办公流集成。",
            ],
        )

    if stage == "project_probe":
        probe_idx = plan["stage_idx"]
        probe_total = plan["stage_total"]
        facet_name = plan["facet_name"]
        probe_bank = [
            (
                f"明白，{echo_phrase}听起来背景挺有意思的。顺着这个项目多了解一下业务细节——当时使用这个系统的核心用户是谁，业务上最想解决的痛点和你本人的具体职责边界是怎么划分的？",
                [
                    "核心用户是一线研发和职能同事，之前大家每天要手工整理大量文档和表格。我负责把核心业务流程抽象成自动化流水线，同时和产品一起对齐验收口径。",
                    "团队里我主要负责后端和 Agent 编排这块，前端同事配合做交互展示，业务方负责提供真实样本和最终验收。",
                ],
            ),
            (
                f"清楚了，业务场景挺实在的。那技术方案上能展开说说吗——针对刚才聊的这个项目，整体架构和关键模块你是怎么设计的，当时为什么选了这套技术栈？",
                [
                    "整体上我拆成了文档解析、AI 编排推理、确定性校验和业务数据落库四层，选 LangGraph + FastAPI + SQLite 是兼顾了开发效率、状态可控性和后续维护成本。",
                    "我们把大模型擅长的语义理解和代码擅长的计算校验做了明确分工，这样既发挥了模型灵活性，又不会让核心业务数据出错。",
                ],
            ),
            (
                f"架构拆得挺清晰的！顺着{echo_phrase}再问一个具体的技术实现细节——在核心链路里，比如数据流转、模型调用或者结果可靠性这块，具体代码或流程是怎么落地的？",
                [
                    "具体实现上我们用了结构化 Schema（Pydantic）强制约束模型输出，并在入库前做了一层确定性校验与原文溯源，遇到格式异常会自动重试或平滑降级。",
                    "工具调用和状态更新是解耦的，每一步执行都会记 Trace 日志，出问题时能快速定位到具体节点和输入输出。",
                ],
            ),
            (
                f"了解，实现思路很务实。最后一个关于这个项目的问题——推进过程中遇到过最棘手的一次难点或踩坑是什么？当时怎么排查优化的，回头看还有哪块觉得能做得更好？",
                [
                    "最大的难点是模型偶尔会漏字段或回复不稳定，后来我们加了确定性校验闸门和一小套回归样例，发版前自动跑一遍，稳定性提升特别明显。",
                    "回头看如果时间更充裕，我会把评测集和业务反馈闭环做得更早一些，这样调优 Prompt 和换模型时心里更有底。",
                ],
            ),
        ]
        q_body, q_hints = probe_bank[(probe_idx - 1) % len(probe_bank)]
        return InterviewTurnResponse(
            reply_text=q_body,
            strategy_used=action,
            strategy_label=stage_label,
            strategy_reason=analysis.strategy_reason,
            topic_covered=f"项目追问 ({probe_idx}/{probe_total})：{facet_name}",
            suggested_candidate_hints=q_hints,
        )

    if stage == "jd_skill":
        skill_idx = plan["stage_idx"]
        skill_total = plan["stage_total"]
        jd_skill_qs = _build_jd_skill_questions(
            jd,
            resume,
            already_asked=already_asked,
            skill_offset=max(0, skill_idx - 1),
        )
        # With rotated skills + already_asked filtering, index 0 is the freshest hit for the current JD skill!
        q_title, q_body, q_hints = jd_skill_qs[0] if (already_asked and jd_skill_qs) else jd_skill_qs[(skill_idx - 1) % len(jd_skill_qs)]
        if skill_idx == 1:
            intro = (
                "好呀，这个项目的业务和技术细节我了解得很清楚了！接下来帮技术团队顺便聊几道岗位 JD 里的必备技能问答，轻松答就行——"
                if persona_id == "warm_hr"
                else "项目这块我了解得很透彻了，接下来围绕岗位 JD 里的几个必备专业技能，轻松聊几道问答看看你的了解程度——"
            )
        else:
            intro = f"嗯，{echo_phrase}说得挺清楚的。那我们接着聊下一道岗位必备技能题："
        return InterviewTurnResponse(
            reply_text=f"{intro}{q_body}",
            strategy_used="tech_basics",
            strategy_label=stage_label,
            strategy_reason=analysis.strategy_reason,
            topic_covered=q_title,
            suggested_candidate_hints=q_hints,
        )

    # stage == "closing_fit"
    reply = (
        f"专业技能这块聊得挺顺畅的！最后轻松问一个收尾问题——平时在团队里和业务、产品或其他研发同事配合时，"
        f"你比较习惯什么样的沟通协作方式？以及看机会时为什么对我们「{jd.title}」比较感兴趣？"
    )
    return InterviewTurnResponse(
        reply_text=reply,
        strategy_used="next_topic",
        strategy_label=stage_label,
        strategy_reason=analysis.strategy_reason,
        topic_covered="收尾沟通：团队协作习惯与求职意向",
        suggested_candidate_hints=[
            "平时协作我习惯先把目标和边界对齐清楚，有卡点早同步、不闷头硬扛；看咱们这个岗位主要是业务场景真实、团队工程氛围好，很契合我接下来的成长方向。",
            "我比较喜欢跨团队直接沟通需求，先快速出可演示的小版本收集反馈再迭代；这次看机会最看重能把 AI 能力真正落到业务里产生价值。",
        ],
    )


def demo_generate_report(
    jd: ParsedJD,
    resume: ParsedResume,
    persona_id: str,
    transcript: list[dict[str, Any]],
    turn_analyses: list[dict[str, Any]],
) -> InterviewEvaluationReport:
    """Synthesize a cited, realistic post-interview report from actual conversation turns."""
    candidate_turns = [m for m in transcript if m.get("role") == "candidate"]
    turn_count = len(candidate_turns)

    if turn_analyses:
        avg_clarity = sum(a.get("clarity_score", 7.5) for a in turn_analyses) / len(turn_analyses)
        avg_depth = sum(a.get("depth_score", 7.5) for a in turn_analyses) / len(turn_analyses)
        avg_rel = sum(a.get("relevance_score", a.get("star_completeness", 7.5)) for a in turn_analyses) / len(turn_analyses)
    else:
        avg_clarity, avg_depth, avg_rel = 7.6, 7.5, 7.6

    combined_answers = " ".join(m.get("content", "") for m in candidate_turns)
    skill_hits = len(_extract_skills(combined_answers))

    # Fair response-based report calibration (judged by actual answer quality & transferability, NOT keyword counting!)
    fit_score = round(min(96.0, max(50.0, 56.0 + avg_rel * 3.8 + (2.0 if avg_depth >= 7.0 else 0.0))), 1)
    tech_score = round(min(96.0, max(48.0, 52.0 + avg_depth * 4.4)), 1)
    comm_score = round(min(95.0, max(54.0, 52.0 + avg_clarity * 4.4)), 1)
    problem_score = round(min(95.0, max(50.0, 50.0 + (avg_depth + avg_rel) * 2.25)), 1)
    biz_score = round(
        min(
            94.0,
            max(
                56.0,
                54.0
                + avg_rel * 3.8
                + (3.0 if any(k in combined_answers for k in ("飞书", "业务", "HR", "协作", "团队", "落地", "同事")) else 0.0),
            ),
        ),
        1,
    )

    completeness_factor = 1.0 if turn_count >= 3 else (0.92 if turn_count >= 1 else 0.78)
    overall_100 = round(
        (fit_score * 0.25 + tech_score * 0.25 + comm_score * 0.20 + problem_score * 0.15 + biz_score * 0.15)
        * completeness_factor,
        1,
    )
    overall = round(overall_100 / 10.0, 1)
    fit_10 = round(fit_score / 10.0, 1)
    tech_10 = round(tech_score / 10.0, 1)
    comm_10 = round(comm_score / 10.0, 1)
    problem_10 = round(problem_score / 10.0, 1)
    biz_10 = round(biz_score / 10.0, 1)

    if overall >= 8.3:
        rec = "强烈推荐进入终面"
    elif overall >= 7.2:
        rec = "推荐推进下一轮"
    elif overall >= 6.0:
        rec = "建议加面复核"
    else:
        rec = "暂不推荐"

    dims = [
        InterviewCompetencyDimension(
            dimension="问题回应质量",
            score=fit_10,
            comment=f"在 {turn_count} 轮初面问答中（回应切题均分 {avg_rel:.1f}/10），"
            + ("能够正面、真诚且切题地回应面试官的各类问题。" if fit_10 >= 7.5 else "基本能回应问题主干，部分话题回答略显简略。"),
            turn_reference="全流程回应",
        ),
        InterviewCompetencyDimension(
            dimension="个人沟通表达",
            score=comm_10,
            comment=f"整体沟通表达清晰度均分 {avg_clarity:.1f}/10，"
            + ("表达自然流畅、条理清楚，听得懂提问意图且沟通顺畅。" if avg_clarity >= 7.5 else "表达诚恳自然，回答重点可以稍微更聚焦一些。"),
            turn_reference=f"全流程 {turn_count} 轮",
        ),
        InterviewCompetencyDimension(
            dimension="项目经历真实性",
            score=problem_10,
            comment="在项目背景、个人分工与遇到困难的处理交流中，"
            + ("叙述前后自洽，能看出是亲身参与并有真实沉淀的经历。" if problem_10 >= 7.4 else "大致经历清晰，个人具体承担边界可在二面进一步确认。"),
            turn_reference="第 1–5 轮",
        ),
        InterviewCompetencyDimension(
            dimension="JD核心技术了解度",
            score=tech_10,
            comment=f"针对「{jd.title}」核心关键技术试探（扎实度均分 {avg_depth:.1f}/10），"
            + ("对岗位核心概念与常见用法有比较靠谱的理解，具备良好基础。" if tech_10 >= 7.5 else "对部分核心概念有初步了解，建议二面技术官进一步摸底。"),
            turn_reference=f"第 {min(max(1, turn_count), max(2, turn_count // 2 + 1))} 轮",
        ),
        InterviewCompetencyDimension(
            dimension="协作与初面契合度",
            score=biz_10,
            comment="结合沟通态度、团队配合思路与对岗位的关注点，"
            + ("展现出不错的协作意识和初面整体契合度，适合推进给用人团队复试。" if biz_10 >= 7.6 else "整体态度不错，后续可由用人部门进一步确认工作节奏契合度。"),
            turn_reference=f"第 {max(1, turn_count)} 轮",
        ),
    ]

    highlights: list[str] = []
    risks: list[str] = []
    for idx, m in enumerate(candidate_turns, start=1):
        content = str(m.get("content", "")).strip()
        snippet = content[:48].replace("\n", " ")
        turn_analysis = turn_analyses[idx - 1] if idx - 1 < len(turn_analyses) else None
        clarity = int(turn_analysis.get("clarity_score", 7)) if isinstance(turn_analysis, dict) else 7
        depth = int(turn_analysis.get("depth_score", 7)) if isinstance(turn_analysis, dict) else 7
        if snippet and len(content) >= 28 and clarity >= 6 and depth >= 6:
            highlights.append(f"[第{idx}轮] 正面且清晰地回应了问题：「{snippet}...」（清晰度 {clarity}/10 · 扎实度 {depth}/10）。")
        elif snippet and (clarity <= 4 or depth <= 4 or len(content) < 20):
            risks.append(f"[第{idx}轮] 回应偏简略（「{snippet}」），建议在下一轮进一步聊聊细节与想法。")
    highlights = highlights[:3]
    if not highlights and turn_count >= 3:
        highlights.append("[综合观察] 候选人配合完成了全部交流轮次，建议下一轮结合具体岗位场景深入聊聊实战思路。")

    if turn_count < 3:
        risks.append(f"[对话覆盖度] 本次仅完成 {turn_count} 轮候选人回答，部分话题尚未展开，建议补充交流后再下定论。")
    for a in turn_analyses:
        for g in a.get("detected_gaps", [])[:1]:
            risks.append(f"[对话观察] {g}")
    risks = list(dict.fromkeys(risks))[:4]
    if not risks:
        risks.append("[下一轮关注] 建议二面结合具体业务场景聊聊实际落地取舍与团队协作节奏。")

    persona = INTERVIEWER_PERSONAS[persona_id]
    return InterviewEvaluationReport(
        overall_score=overall,
        hiring_recommendation=rec,  # type: ignore[arg-type]
        executive_summary=(
            f"本次由「{persona.name}」主持，共完成 {turn_count} 轮交流（项目经历 + 基础技术知识点）。"
            f"候选人「{resume.name}」综合得分 {overall:.1f} / 10，结论为「{rec}」。"
            f"其在沟通回应（{comm_10:.1f}/10）与岗位匹配（{fit_10:.1f}/10）表现不错，建议结合下方关注点安排下一轮交流。"
        ),
        dimensions=dims,
        communication_assessment=(
            f"候选人沟通表达评分为 {comm_10:.1f} / 10（表达清晰度均值 {avg_clarity:.1f}/10，回应切题度均值 {avg_rel:.1f}/10）。"
            "能够自然承接并正面回应面试官的各类问题，态度坦诚流畅，具备良好的跨团队沟通基础。"
        ),
        job_fit_assessment=(
            f"结合简历初筛与本轮交流，候选人的实际项目迁移能力与思路和「{jd.title}」核心诉求"
            + (f"契合度较高（{fit_10:.1f} / 10），具备快速上手交付的能力。" if overall >= 7.2 else f"有一定契合度（{fit_10:.1f} / 10），建议结合业务场景进一步交流。")
        ),
        highlights=highlights,
        potential_risks=risks,
        next_round_suggestions=[
            f"建议下一轮技术面试结合团队真实业务场景，聊聊候选人对「{jd.must_have_skills[0] if jd.must_have_skills else '核心工程方案'}」的整体架构思考与实践取舍。",
            "可进一步了解候选人在代表项目中主导推进的协作方式，以及面对需求变化时的优先级判断习惯。",
            "如涉及跨部门落地，可邀请业务/产品同事参与交流，评估双方沟通同频度与合作预期。",
        ],
    )
