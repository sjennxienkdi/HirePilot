"""Scenario 1: LangGraph Multi-Agent Screening, Grounding & Question-Reflection Workflow.

Graph topology:
    [parse_resume]
          │
          ▼
    [structured_index_recall] (Structured skill/domain overlap + lexical top-K project/work evidence recall)
          │
          ▼
    [match_and_score] (5-dim rubric + RedFlag scan + Harness Evidence Grounding & Score Calibration)
          │
          ▼
    [generate_questions] (≥10 tailored questions with rubrics & follow-up hints)
          │
          ▼
    [critic_reflect] ──(approved=False & round < 1)──► [generate_questions] (Self-Reflection Loop)
          │
     (approved=True)
          ▼
        [END]
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from backend.agents.local_intelligence import (
    demo_critique_questions,
    demo_generate_questions,
    demo_match_and_score,
    demo_parse_jd,
    demo_parse_resume,
)
from backend.core.talent_index import talent_index
from backend.harness.grounding import calibrate_evaluation
from backend.harness.llm_gateway import llm_gateway
from backend.models.schemas import (
    CalibratedMatchingEvaluation,
    HarnessStepTrace,
    ParsedJD,
    ParsedResume,
    QuestionCritiqueResult,
    QuestionSetOutput,
    RawMatchingEvaluation,
)
from backend.prompts.templates import PROMPTS
from backend.services.question_bank import format_bank_references_for_prompt, retrieve_jd_skill_set


class ScreeningState(TypedDict, total=False):
    candidate_id: str
    jd_id: str
    filename: str
    raw_jd_text: str
    raw_resume_text: str
    parsed_jd: dict[str, Any]
    parsed_resume: dict[str, Any]
    semantic_similarity: float
    rag_chunks: list[str]
    calibration_memory: str
    custom_weights: dict[str, float] | None
    flywheel_meta: dict[str, Any]
    generate_questions_mode: str  # "all" | "recommended_only" | "skip"
    evaluation: dict[str, Any]
    questions: list[dict[str, Any]]
    critique: dict[str, Any]
    reflection_round: int
    traces: list[dict[str, Any]]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_job_description(
    raw_jd_text: str,
    title_hint: str | None = None,
    department_hint: str | None = None,
) -> tuple[ParsedJD, HarnessStepTrace]:
    """Parse raw JD text into structured ParsedJD contract via Harness LLM Gateway."""
    user_prompt = (
        f"<job_description>\n{raw_jd_text[:6000]}\n</job_description>\n"
        + (f"提示岗位标题：{title_hint}\n" if title_hint else "")
        + (f"提示所属部门：{department_hint}\n" if department_hint else "")
    )
    return llm_gateway.invoke_structured(
        node_name="parse_jd_agent",
        schema_cls=ParsedJD,
        system_prompt=PROMPTS["jd_parser"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_parse_jd(raw_jd_text, title_hint, department_hint),
    )


def _node_parse_resume(state: ScreeningState) -> ScreeningState:
    from backend.agents.local_intelligence import enrich_parsed_resume_dict

    raw_resume = state["raw_resume_text"]
    filename = state.get("filename", "")
    user_prompt = f"<resume_text>\n{raw_resume[:9000]}\n</resume_text>"

    parsed, trace = llm_gateway.invoke_structured(
        node_name="parse_resume_agent",
        schema_cls=ParsedResume,
        system_prompt=PROMPTS["resume_parser"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_parse_resume(raw_resume, filename),
    )
    enriched = enrich_parsed_resume_dict(parsed.model_dump(), raw_resume)
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {"parsed_resume": enriched, "traces": traces}


def _node_structured_index_recall(state: ScreeningState) -> ScreeningState:
    started = time.perf_counter()
    parsed_jd = state.get("parsed_jd") or {}
    parsed_resume = state.get("parsed_resume") or {}
    overlap = talent_index.compute_jd_resume_overlap(
        parsed_jd=parsed_jd,
        parsed_resume=parsed_resume,
        raw_jd_text=state["raw_jd_text"],
        raw_resume_text=state["raw_resume_text"],
    )
    evidence_chunks = talent_index.recall_evidence_chunks(
        parsed_jd=parsed_jd,
        parsed_resume=parsed_resume,
        raw_jd_text=state["raw_jd_text"],
        raw_resume_text=state["raw_resume_text"],
        top_k=5,
    )
    latency = max(3, int((time.perf_counter() - started) * 1000))
    skills_cnt = len(parsed_resume.get("skills") or [])
    proj_cnt = len(parsed_resume.get("projects") or [])
    trace = HarnessStepTrace(
        node="structured_index_recall",
        status="success",
        latency_ms=latency,
        retries=0,
        detail=(
            f"SQLite 结构化建档完成（{skills_cnt} 项技能 · {proj_cnt} 段项目经历），"
            f"JD-简历结构化技能/领域契合度 {overlap}%，精准召回 {len(evidence_chunks)} 段项目与履历证据"
        ),
        timestamp=_now_iso(),
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {
        "semantic_similarity": overlap,
        "rag_chunks": evidence_chunks,
        "traces": traces,
    }


_CORE_CS_MAJOR_KEYWORDS = (
    "计算机",
    "软件工程",
    "人工智能",
    "数据科学",
    "大数据",
    "自动化",
    "数学",
    "应用数学",
    "计算数学",
    "信息与计算科学",
    "运筹学",
    "统计学",
    "电子信息",
    "电子科学",
    "微电子",
    "集成电路",
    "通信工程",
    "信息工程",
    "信息安全",
    "网络工程",
    "网络空间安全",
    "模式识别",
    "机器学习",
    "智能科学",
    "机器人工程",
    "物理",
    "应用物理",
    "核工程",
    "核物理",
    "控制工程",
    "控制科学",
    "computer science",
    "software engineering",
    "artificial intelligence",
    "mathematics",
    "statistics",
    "physics",
)
_STEM_ADJACENT_MAJOR_KEYWORDS = (
    "数字媒体技术",
    "物联网",
    "信息管理",
    "机械",
    "电气",
    "测控",
    "仪器",
    "光电",
    "光学",
    "力学",
    "材料",
    "能源",
    "动力",
    "航空",
    "航天",
    "工业工程",
    "生物医学工程",
    "化学工程",
    "化工",
    "地理信息",
    "遥感",
    "测绘",
    "土木",
    "环境工程",
    "交通工程",
    "车辆工程",
    "工程",
    "理工",
    "技术",
)
_HARD_CREDENTIAL_KEYWORDS = (
    "论文",
    "acl",
    "emnlp",
    "neurips",
    "icml",
    "cvpr",
    "iclr",
    "aaai",
    "专利",
    "acm",
    "icpc",
    "kaggle",
    "国家奖学金",
    "一等奖",
    "github",
    "开源项目",
    "contributor",
    "star",
)


def _audit_objective_candidate_facts(
    jd: ParsedJD,
    resume: ParsedResume,
    raw_jd_text: str,
    raw_resume: str,
) -> dict[str, Any]:
    """Deterministically evaluate school tier, 3-tier major fit, degree gap, and objective credentials before scoring."""
    from backend.services.hard_filter import detect_university_info, parse_education_rank

    parsed_dict = resume.model_dump()
    uni_info = detect_university_info(parsed_dict, raw_resume)
    edu_rank = parse_education_rank(resume.education_level or "")
    jd_edu_text = f"{jd.education_requirement or ''} {raw_jd_text[:1800]}"
    jd_min_edu_rank = 3 if ("仅硕士" in jd_edu_text or "硕士及以上" in jd_edu_text) else (2 if "本科" in jd_edu_text else 0)
    jd_prefers_cs_or_elite = any(
        k in jd_edu_text.lower()
        for k in ("计算机", "软件工程", "人工智能", "985", "211", "硕士", "算法", "agent", "llm")
    )

    majors = [str(e.major or "").strip() for e in (resume.education or []) if str(e.major or "").strip()]
    major_blob = " ".join(majors).lower()
    if not majors:
        major_fit = "unknown"
    elif any(k in major_blob for k in _CORE_CS_MAJOR_KEYWORDS):
        major_fit = "core"
    elif any(k in major_blob for k in _STEM_ADJACENT_MAJOR_KEYWORDS):
        major_fit = "stem_adjacent"
    else:
        major_fit = "non_stem"

    cred_blob = (" ".join(resume.certifications_and_awards or []) + " " + raw_resume).lower()
    has_hard_credentials = any(k in cred_blob for k in _HARD_CREDENTIAL_KEYWORDS)

    return {
        "school_name": uni_info.get("school_name") or "",
        "school_tier": uni_info.get("school_tier") or "未识别",
        "education_level": resume.education_level or "未注明",
        "edu_rank": edu_rank,
        "jd_min_edu_rank": jd_min_edu_rank,
        "majors": majors,
        "major_fit": major_fit,
        "jd_prefers_cs_or_elite": jd_prefers_cs_or_elite,
        "has_hard_credentials": has_hard_credentials,
    }


def _apply_anti_inflation_guardrail(
    raw_eval: RawMatchingEvaluation,
    facts: dict[str, Any],
) -> tuple[RawMatchingEvaluation, list[str]]:
    """Deterministic Harness anti-inflation guardrail with fair 3-tier STEM major differentiation."""
    notes: list[str] = []
    updated_dims = []
    tier = facts["school_tier"]
    edu_rank = facts["edu_rank"]
    jd_min_rank = facts["jd_min_edu_rank"]
    major_fit = facts["major_fit"]
    has_creds = facts["has_hard_credentials"]
    is_ordinary_school = tier in ("普通院校", "未识别")

    # Compute deterministic ceiling for 教育与基础素质 across 3 fair major tiers
    edu_cap: float | None = None
    edu_cap_reason = ""
    maj_str = "、".join(facts["majors"][:2]) or "未注明专业"
    if jd_min_rank > 0 and 0 < edu_rank < jd_min_rank:
        edu_cap = 4.5
        edu_cap_reason = f"学历({facts['education_level']})低于岗位要求，上限封顶 4.5"
    elif facts["jd_prefers_cs_or_elite"] and is_ordinary_school and edu_rank <= 2 and not has_creds:
        if major_fit == "non_stem":
            edu_cap = 5.0
            edu_cap_reason = f"普通院校本科+非理工跨专业({maj_str})且无学术/开源背书，教育维度封顶 5.0"
        elif major_fit == "stem_adjacent":
            edu_cap = 6.0
            edu_cap_reason = f"普通院校本科+理工科跨专业({maj_str})认可一定数理工程基础但非核心CS/数学专业，教育维度封顶 6.0"
        elif major_fit == "core":
            edu_cap = 6.8
            edu_cap_reason = f"普通院校本科核心对口专业({maj_str})且无学术/竞赛背书，教育维度封顶 6.8"

    med_or_high_flags = sum(1 for rf in (raw_eval.red_flags or []) if rf.severity in ("medium", "high"))
    bonus_cap: float | None = None
    if not has_creds and med_or_high_flags >= 2:
        bonus_cap = 6.5

    for dim in raw_eval.dimensions:
        sc = float(dim.score)
        sc100 = float(dim.score_100) if dim.score_100 > 0 else round(sc * 10.0, 1)
        reasoning = dim.reasoning

        if dim.dimension == "教育与基础素质":
            cleaned_reasoning = re.sub(r"[^，。；]*对多模态[^，。；]*加成[，；。]?", "", reasoning).strip()
            if edu_cap is not None and sc > edu_cap:
                sc = edu_cap
                sc100 = round(edu_cap * 10.0, 1)
                reasoning = cleaned_reasoning or (
                    f"{facts['education_level']}学历（{tier}，专业：{maj_str}），具备一定理工科基础但非核心 CS/AI 对口专业。"
                    if major_fit == "stem_adjacent"
                    else f"{facts['education_level']}学历（{tier}，专业：{maj_str}），非核心对口专业且缺少竞赛/论文背书。"
                )
                notes.append(f"教育维度防通胀校准 -> {edu_cap:.1f}（{edu_cap_reason}）")
            elif cleaned_reasoning != reasoning:
                reasoning = cleaned_reasoning or reasoning
        elif dim.dimension == "加分项与成长潜力" and bonus_cap is not None and sc > bonus_cap:
            sc = bonus_cap
            sc100 = round(bonus_cap * 10.0, 1)
            notes.append(f"加分项防通胀校准 -> {bonus_cap:.1f}（无硬核开源/论文/竞赛背书且存在多项业务或工程缺口）")

        updated_dims.append(
            dim.model_copy(update={"score": sc, "score_100": sc100, "reasoning": reasoning})
        )

    if not notes:
        return raw_eval, []
    return raw_eval.model_copy(update={"dimensions": updated_dims}), notes


def _node_match_and_score(state: ScreeningState) -> ScreeningState:
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    rag_chunks = state.get("rag_chunks", [])
    raw_resume = state["raw_resume_text"]
    sim = float(state.get("semantic_similarity", 60.0))
    calibration_memory = state.get("calibration_memory") or ""
    custom_weights = state.get("custom_weights")
    flywheel_meta = state.get("flywheel_meta") or {}

    fact_audit = _audit_objective_candidate_facts(jd, resume, state["raw_jd_text"], raw_resume)
    major_fit_cn = {
        "core": "核心强对口理工/数理专业（计算机/AI/软件/数学/统计/物理/电子自动化等，正面认可）",
        "stem_adjacent": "其他理工科跨专业（认可一定数理/工程基础，客观给 5.2–6.0 基础分；但非核心 CS/AI 专业，严禁硬夸「对多模态有加成」）",
        "non_stem": "非理工跨专业（无明显专业加成，客观按实际学历和硬核实绩给分）",
        "unknown": "专业未注明",
    }[fact_audit["major_fit"]]
    fact_audit_xml = (
        "<objective_fact_audit>\n"
        f"- 院校层次判定：{fact_audit['school_tier']}（学校：{fact_audit['school_name'] or '未注明'}）\n"
        f"- 学历与专业对口度：{fact_audit['education_level']} · 专业：{'、'.join(fact_audit['majors']) or '未注明'}（{major_fit_cn}）\n"
        f"- 硬核背书核查（顶会论文/专利/ACM/Kaggle/高星开源）：{'有明确佐证' if fact_audit['has_hard_credentials'] else '未检测到客观硬核背书（严禁把「跟踪前沿技术」等空话当加分项）'}\n"
        "</objective_fact_audit>\n\n"
    )

    user_prompt = (
        f"<job_description_structured>\n{json.dumps(jd.model_dump(), ensure_ascii=False)}\n</job_description_structured>\n\n"
        f"<resume_structured>\n{json.dumps(resume.model_dump(), ensure_ascii=False)}\n</resume_structured>\n\n"
        + fact_audit_xml
        + f"<rag_top_evidence_chunks>\n" + "\n---\n".join(rag_chunks) + "\n</rag_top_evidence_chunks>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + f"<resume_text>\n{raw_resume[:7500]}\n</resume_text>"
    )

    raw_eval, llm_trace = llm_gateway.invoke_structured(
        node_name="evidence_matcher_agent",
        schema_cls=RawMatchingEvaluation,
        system_prompt=PROMPTS["evidence_matcher"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_match_and_score(jd, resume, raw_resume, rag_chunks, state["raw_jd_text"]),
    )

    # Harness deterministic Evidence Grounding + Anti-Inflation + Score Calibration + Anti-Bias Audit
    cal_started = time.perf_counter()
    guarded_eval, inflation_notes = _apply_anti_inflation_guardrail(raw_eval, fact_audit)
    calibrated, audit_meta = calibrate_evaluation(guarded_eval, raw_resume, sim, custom_weights=custom_weights)
    cal_latency = max(3, int((time.perf_counter() - cal_started) * 1000))

    weight_note = "，已启用岗位自定义飞轮权重" if audit_meta.get("custom_weights_applied") else ""
    inf_note = f"，防通胀校准：{'；'.join(inflation_notes)}" if inflation_notes else ""
    cal_trace = HarnessStepTrace(
        node="harness_grounding_calibrator",
        status="success",
        latency_ms=cal_latency,
        retries=0,
        detail=(
            f"证据链原文核验率 {int(audit_meta['grounding_rate'] * 100)}%"
            f"（{audit_meta['verified_dims']}/{audit_meta['total_dims']} 维度精确命中原文），"
            f"确定性加权校准分 {calibrated.overall_score:.1f}/10（内部精度 {calibrated.overall_score_100}/100，风险校准 -{audit_meta['risk_penalty']}），"
            f"反偏见护栏={'通过' if audit_meta['bias_guardrail_passed'] else '告警'}{weight_note}{inf_note}"
        ),
        timestamp=_now_iso(),
    )

    extra_traces: list[dict[str, Any]] = []
    if flywheel_meta.get("active"):
        extra_traces.append(
            HarnessStepTrace(
                node="flywheel_calibration_memory",
                status="success",
                latency_ms=2,
                retries=0,
                detail=(
                    f"已注入{flywheel_meta.get('scope', '当前岗位')} HR 校准飞轮记忆"
                    f"（{flywheel_meta.get('calibration_count', 0)} 条评分校准 · "
                    f"{flywheel_meta.get('question_feedback_count', 0)} 条题库偏好"
                    + (" · 含自定义五维权重" if flywheel_meta.get("has_custom_weights") else "")
                    + "）"
                ),
                timestamp=_now_iso(),
            ).model_dump()
        )

    traces = list(state.get("traces", [])) + extra_traces + [llm_trace.model_dump(), cal_trace.model_dump()]
    return {
        "evaluation": calibrated.model_dump(),
        "traces": traces,
    }


def _node_generate_questions(state: ScreeningState) -> ScreeningState:
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    evaluation = CalibratedMatchingEvaluation.model_validate(state["evaluation"])
    critique = state.get("critique") or {}
    reflection_round = int(state.get("reflection_round", 0))
    feedback_text = critique.get("improvement_instructions", "") if reflection_round > 0 else ""
    calibration_memory = state.get("calibration_memory") or ""

    bank_refs = retrieve_jd_skill_set(
        must_have_skills=[*(jd.must_have_skills or []), *(resume.skills or [])[:4]],
        domain_keywords=jd.domain_keywords or [],
        prefer_difficulty="",
        top_k=6,
    )
    bank_block = format_bank_references_for_prompt(bank_refs, include_rubric=True)

    user_prompt = (
        f"<job_description_structured>\n{json.dumps(jd.model_dump(), ensure_ascii=False)}\n</job_description_structured>\n\n"
        f"<resume_structured>\n{json.dumps(resume.model_dump(), ensure_ascii=False)}\n</resume_structured>\n\n"
        f"<matching_evaluation>\n{json.dumps(evaluation.model_dump(), ensure_ascii=False)}\n</matching_evaluation>\n"
        + (
            f"\n{bank_block}\n"
            "（以上为真实面试真题库检索出的高相关参考题与考察思路，可借鉴其真实提问角度和可衡量评分标准，"
            "并务必紧密结合候选人简历项目与岗位缺口做定制化命题。）\n"
            if bank_block
            else ""
        )
        + (f"\n{calibration_memory}\n" if calibration_memory else "")
    )
    if feedback_text:
        user_prompt += (
            f"\n<critic_reflection_feedback>\n上一轮生成的试题未通过审校，请严格依据以下反思意见重写并强化质量：\n"
            f"{feedback_text}\n发现问题：{critique.get('issues', [])}\n</critic_reflection_feedback>"
        )

    q_output, trace = llm_gateway.invoke_structured(
        node_name=f"question_generator_r{reflection_round + 1}",
        schema_cls=QuestionSetOutput,
        system_prompt=PROMPTS["question_generator"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_generate_questions(jd, resume, evaluation, feedback_text),
        temperature=0.35,
    )
    if reflection_round > 0 and trace.status == "success":
        trace.status = "reflected"
        trace.detail = f"根据 Critic 反思建议完成第 {reflection_round + 1} 轮题库重写（共 {len(q_output.questions)} 道定制题）"

    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {
        "questions": [q.model_dump() for q in q_output.questions],
        "traces": traces,
    }


def _node_critic_reflect(state: ScreeningState) -> ScreeningState:
    resume = ParsedResume.model_validate(state["parsed_resume"])
    q_output = QuestionSetOutput(questions=state["questions"])
    # The Critic needs the calibrated screening result so it can anchor questions
    # to real missing skills and red flags.  Passing the reflection counter here
    # used to crash every demo screening with ``int has no attribute red_flags``.
    evaluation = CalibratedMatchingEvaluation.model_validate(state["evaluation"])
    reflection_round = int(state.get("reflection_round", 0))

    user_prompt = (
        f"<resume_projects_and_skills>\n项目: {[p.name for p in resume.projects]}\n技能: {resume.skills}\n</resume_projects_and_skills>\n\n"
        f"<generated_questions>\n{json.dumps([q.model_dump() for q in q_output.questions], ensure_ascii=False)}\n</generated_questions>"
    )

    critique, trace = llm_gateway.invoke_structured(
        node_name=f"question_critic_reflect_r{reflection_round + 1}",
        schema_cls=QuestionCritiqueResult,
        system_prompt=PROMPTS["question_critic"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_critique_questions(q_output, resume, evaluation),
        temperature=0.1,
    )
    trace.status = "success" if critique.approved else "reflected"
    trace.detail = (
        f"Critic 质量审校分 {critique.quality_score}/10，简历锚定率 {int(critique.resume_grounding_ratio * 100)}%，"
        + ("审校通过 ✅" if critique.approved else f"触发自反思重写 🔁（{critique.issues[0] if critique.issues else '提升针对性'}）")
    )

    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {
        "critique": critique.model_dump(),
        "reflection_round": reflection_round + 1,
        "traces": traces,
    }


def _node_skip_questions_roi(state: ScreeningState) -> ScreeningState:
    """Fast-screen ROI gate: skip expensive 12-question generation when configured for non-advancing candidates."""
    mode = state.get("generate_questions_mode", "all")
    evaluation = state.get("evaluation") or {}
    score = float(evaluation.get("overall_score", 0.0))
    reason = (
        "已选择「仅初筛模式」，跳过 12 道面试题生成，可随时在候选人页一键按需生成"
        if mode == "skip"
        else f"当前候选人综合分 {score:.1f}/10 未达建议推进阈值，按 ROI 提速策略跳过 12 道定制题生成（支持一键按需补生成）"
    )
    trace = HarnessStepTrace(
        node="question_roi_gate",
        status="success",
        latency_ms=1,
        retries=0,
        detail=reason,
        timestamp=_now_iso(),
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {"questions": [], "traces": traces}


def _route_after_match(state: ScreeningState) -> Literal["generate_questions", "skip_questions_roi"]:
    mode = (state.get("generate_questions_mode") or "all").strip().lower()
    if mode == "skip":
        return "skip_questions_roi"
    if mode == "recommended_only":
        evaluation = state.get("evaluation") or {}
        if not bool(evaluation.get("should_advance", False)):
            return "skip_questions_roi"
    return "generate_questions"


def _route_after_critic(state: ScreeningState) -> Literal["generate_questions", "__end__"]:
    critique = state.get("critique") or {}
    approved = bool(critique.get("approved", True))
    reflection_round = int(state.get("reflection_round", 1))
    # Cap self-reflection to 1 rewrite pass (2 total generations) to prevent runaway latency/cost
    if not approved and reflection_round < 2:
        return "generate_questions"
    return END


def _build_screening_graph():
    graph = StateGraph(ScreeningState)
    graph.add_node("parse_resume", _node_parse_resume)
    graph.add_node("structured_index_recall", _node_structured_index_recall)
    graph.add_node("match_and_score", _node_match_and_score)
    graph.add_node("generate_questions", _node_generate_questions)
    graph.add_node("critic_reflect", _node_critic_reflect)
    graph.add_node("skip_questions_roi", _node_skip_questions_roi)

    graph.set_entry_point("parse_resume")
    graph.add_edge("parse_resume", "structured_index_recall")
    graph.add_edge("structured_index_recall", "match_and_score")
    graph.add_conditional_edges(
        "match_and_score",
        _route_after_match,
        {
            "generate_questions": "generate_questions",
            "skip_questions_roi": "skip_questions_roi",
        },
    )
    graph.add_edge("skip_questions_roi", END)
    graph.add_edge("generate_questions", "critic_reflect")
    graph.add_conditional_edges(
        "critic_reflect",
        _route_after_critic,
        {
            "generate_questions": "generate_questions",
            END: END,
        },
    )
    return graph.compile()


screening_workflow = _build_screening_graph()


def _build_question_only_graph():
    graph = StateGraph(ScreeningState)
    graph.add_node("generate_questions", _node_generate_questions)
    graph.add_node("critic_reflect", _node_critic_reflect)
    graph.set_entry_point("generate_questions")
    graph.add_edge("generate_questions", "critic_reflect")
    graph.add_conditional_edges(
        "critic_reflect",
        _route_after_critic,
        {
            "generate_questions": "generate_questions",
            END: END,
        },
    )
    return graph.compile()


question_only_workflow = _build_question_only_graph()


NODE_STAGE_LABELS: dict[str, str] = {
    "parse_resume": "简历结构化信息抽取",
    "structured_index_recall": "人才档案建档与证据召回",
    "match_and_score": "五维证据链打分与核验校准",
    "generate_questions": "定制面试题库生成（≥10道）",
    "critic_reflect": "题库质量自反思审校",
    "skip_questions_roi": "ROI 提速策略（按需再出题）",
}


def run_screening_pipeline(
    *,
    candidate_id: str,
    jd_id: str,
    filename: str,
    raw_jd_text: str,
    parsed_jd: dict[str, Any],
    raw_resume_text: str,
    calibration_memory: str = "",
    custom_weights: dict[str, float] | None = None,
    flywheel_meta: dict[str, Any] | None = None,
    generate_questions_mode: str = "all",
    on_node_complete: Any = None,
) -> dict[str, Any]:
    """Execute full LangGraph Scenario-1 pipeline for one candidate resume (with optional live step callback)."""
    initial_state: ScreeningState = {
        "candidate_id": candidate_id,
        "jd_id": jd_id,
        "filename": filename,
        "raw_jd_text": raw_jd_text,
        "parsed_jd": parsed_jd,
        "raw_resume_text": raw_resume_text,
        "calibration_memory": calibration_memory,
        "custom_weights": custom_weights,
        "flywheel_meta": flywheel_meta or {},
        "generate_questions_mode": generate_questions_mode,
        "reflection_round": 0,
        "traces": [],
    }
    if on_node_complete is None:
        final_state = screening_workflow.invoke(initial_state)
        return dict(final_state)

    merged_state: dict[str, Any] = dict(initial_state)
    for event in screening_workflow.stream(initial_state):
        for node_name, node_output in event.items():
            if isinstance(node_output, dict):
                merged_state.update(node_output)
            try:
                on_node_complete(
                    node_name,
                    NODE_STAGE_LABELS.get(node_name, node_name),
                    merged_state,
                )
            except Exception:
                pass
    return merged_state


def generate_questions_for_candidate(
    *,
    parsed_jd: dict[str, Any],
    parsed_resume: dict[str, Any],
    evaluation: dict[str, Any],
    calibration_memory: str = "",
) -> dict[str, Any]:
    """Run on-demand Generator + Critic self-reflection loop for an already-screened candidate."""
    initial_state: ScreeningState = {
        "parsed_jd": parsed_jd,
        "parsed_resume": parsed_resume,
        "evaluation": evaluation,
        "calibration_memory": calibration_memory,
        "reflection_round": 0,
        "traces": [],
    }
    final_state = question_only_workflow.invoke(initial_state)
    return {
        "questions": final_state.get("questions", []),
        "traces": final_state.get("traces", []),
        "critique": final_state.get("critique", {}),
    }
