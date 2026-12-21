"""Scenario 2: LangGraph Stateful AI Mock Interviewer Agent.

Graph topology per candidate turn:
    [analyze_answer]  (Scores clarity, technical depth, STAR completeness; detects gaps)
           │
           ▼
    [route_strategy]  (Deterministic memory guardrails: caps consecutive probes <=2, enforces max_turns wrap_up)
           │
           ▼
    [generate_reply]  (Persona-consistent Chinese interviewer dialogue with context memory)
           │
           ▼
         [END]

Post-interview:
    [generate_interview_report] -> 5-dimension cited evaluation report with next-round advice.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from backend.agents.local_intelligence import (
    STRATEGY_LABELS,
    compute_interview_blueprint,
    demo_analyze_answer,
    demo_generate_report,
    demo_generate_second_round_questions,
    demo_interviewer_reply,
    demo_opening_turn,
    plan_next_question_stage,
)
from backend.harness.llm_gateway import llm_gateway
from backend.models.schemas import (
    AnswerAnalysis,
    HarnessStepTrace,
    InterviewEvaluationReport,
    InterviewTurnResponse,
    ParsedJD,
    ParsedResume,
    QuestionSetOutput,
)
from backend.prompts.templates import INTERVIEWER_PERSONAS, PROMPTS
from backend.services.question_bank import (
    find_rubric_for_question,
    format_bank_references_for_prompt,
    retrieve_jd_skill_set,
    retrieve_questions_for_skill,
    select_diverse_jd_skills,
)
from backend.services.workbook import (
    extract_asked_workbook_ids,
    find_workbook_question_by_id,
    normalize_workbook_questions,
    select_workbook_question_for_stage,
)


class InterviewTurnState(TypedDict, total=False):
    persona_id: str
    parsed_jd: dict[str, Any]
    parsed_resume: dict[str, Any]
    screening_red_flags: list[dict[str, Any]]
    workbook_questions: list[dict[str, Any]]
    transcript: list[dict[str, Any]]
    candidate_message: str
    turn_index: int
    max_turns: int
    consecutive_probes: int
    topic_index: int
    clarification_count: int
    consecutive_clarifications: int
    max_turns_delta: int
    calibration_memory: str
    flywheel_meta: dict[str, Any]
    analysis: dict[str, Any]
    reply: dict[str, Any]
    traces: list[dict[str, Any]]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_transcript(transcript: list[dict[str, Any]], limit: int = 16) -> str:
    lines = []
    for item in transcript[-limit:]:
        role = "面试官" if item.get("role") == "interviewer" else "候选人"
        lines.append(f"[{role} 第{item.get('turn', 0)}轮]: {item.get('content', '')}")
    return "\n".join(lines)


def _filter_custom_questions(workbook_questions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Only keep explicit HR/Tech manually-added custom must-ask questions for Scenario 2.

    Scenario 2 is a 100% dynamic, memory-driven 5-stage adaptive interviewer backed by the curated
    RAG question bank — it NEVER mechanically reads Scenario 1's pre-generated AI questions 1-by-1.
    """
    return [
        q
        for q in normalize_workbook_questions(workbook_questions)
        if q.get("source") == "custom"
    ]


def _count_custom_closing(workbook_questions: list[dict[str, Any]] | None) -> int:
    return sum(
        1
        for q in _filter_custom_questions(workbook_questions)
        if q.get("stage") == "closing_fit"
    )


def generate_opening_turn(
    *,
    jd: ParsedJD,
    resume: ParsedResume,
    persona_id: str,
    calibration_memory: str = "",
    workbook_questions: list[dict[str, Any]] | None = None,
) -> tuple[InterviewTurnResponse, HarnessStepTrace]:
    persona = INTERVIEWER_PERSONAS[persona_id]
    custom_qs = _filter_custom_questions(workbook_questions)
    intro_q = select_workbook_question_for_stage(custom_qs, stage="intro", stage_idx=1) if custom_qs else None
    wb_block = ""
    if intro_q:
        wb_block = (
            f"<custom_must_ask_question id=\"Q{intro_q['id']}\" author=\"{intro_q.get('added_by') or 'HR'}\" stage=\"自我介绍\">\n"
            f"开场必问原题：{intro_q['question']}\n"
            f"核心考察点：{intro_q.get('competency_focus', '过往背景与沟通表达')}\n"
            f"</custom_must_ask_question>\n\n"
        )
    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>\n{json.dumps(jd.model_dump(), ensure_ascii=False)}\n</job_description>\n\n"
        f"<candidate_resume>\n{json.dumps(resume.model_dump(), ensure_ascii=False)}\n</candidate_resume>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + wb_block
        + "请生成一段轻松、亲切、口语化的初面开场白（50-100字）：\n"
        "1. 先和候选人热情打个招呼、简短自我介绍面试官身份和本次初面岗位；\n"
        "2. **阶段一（自我介绍）**：请候选人做一个简短自然的自我介绍（过往背景、最近主要在做的方向或擅长的领域），轻松好接话；\n"
        "3. **不要在开场白就追问项目细节或专业技术题**（项目介绍会在第 2 轮根据对方回答自然展开）。\n"
        'strategy_used 固定为 "opening"，strategy_label 固定为 "👋 第1题 · 自我介绍"。'
    )
    reply, trace = llm_gateway.invoke_structured(
        node_name="interview_init_persona",
        schema_cls=InterviewTurnResponse,
        system_prompt=PROMPTS["interview_reply"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_opening_turn(jd, resume, persona_id, workbook_question=intro_q),
        temperature=0.45,
    )
    reply.strategy_used = "opening"
    reply.strategy_label = STRATEGY_LABELS["opening"]
    if intro_q:
        reply.workbook_question_id = int(intro_q["id"])
        reply.workbook_question_source = "custom"
        reply.workbook_question_added_by = str(intro_q.get("added_by") or "")
        reply.workbook_question_text = str(intro_q.get("question") or "")
        trace = trace.model_copy(update={"detail": f"{trace.detail} | ★ 执行开场必问 Q{intro_q['id']}".strip(" |")})
    else:
        reply.workbook_question_id = None
        reply.workbook_question_source = ""
        reply.workbook_question_added_by = ""
        reply.workbook_question_text = ""
    return reply, trace


def _node_analyze_answer(state: InterviewTurnState) -> InterviewTurnState:
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    transcript = state.get("transcript", [])
    workbook_questions = state.get("workbook_questions") or []
    msg = state["candidate_message"]
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    consecutive_probes = int(state.get("consecutive_probes", 0))
    clarification_count = int(state.get("clarification_count", 0))
    effective_turn = max(1, turn_index - clarification_count)
    effective_max = max(3, max_turns - clarification_count)

    calibration_memory = state.get("calibration_memory") or ""
    plan = plan_next_question_stage(
        effective_turn,
        effective_max,
        custom_closing_count=_count_custom_closing(workbook_questions),
    )
    last_ai_msg = next(
        (m for m in reversed(transcript) if m.get("role") == "interviewer"),
        None,
    )
    last_ai_q = str((last_ai_msg or {}).get("content") or "")
    last_wb_q = (
        find_workbook_question_by_id(
            _filter_custom_questions(workbook_questions),
            (last_ai_msg or {}).get("workbook_question_id"),
        )
        if (last_ai_msg or {}).get("workbook_question_source") == "custom"
        else None
    )
    rubric_block = ""
    if last_wb_q:
        rubric_block = (
            f"<workbook_rubric_reference id=\"Q{last_wb_q['id']}\">\n"
            f"上一题对应定制题本原题：{last_wb_q.get('question', '')}\n"
            f"核心考察点：{last_wb_q.get('competency_focus', '')}\n"
            f"理想回应参考：{str(last_wb_q.get('expected_good_answer') or '')[:220]}\n"
            f"初面评分标准：{str(last_wb_q.get('scoring_rubric') or '')[:220]}\n"
            f"（提示：仅供初面判断回应是否切题与靠谱，大白话讲清核心思路即应公正给 7.5-9.0 分，严禁按标准答案逐字扣分）\n"
            f"</workbook_rubric_reference>\n"
        )
    else:
        rubric_hit = find_rubric_for_question(last_ai_q)
        if rubric_hit:
            rubric_block = (
                f"<question_rubric_reference>\n"
                f"上一题真题参考考察点：{rubric_hit.get('point_analysis', '')[:160]}\n"
                f"参考核心答题思路：{rubric_hit.get('answer_thoughts', '')[:200]}\n"
                f"（提示：仅供初面判断候选人是否基本了解该知识点，用大白话讲清核心原理即应给予 7.5-9.0 分，严禁按标准答案逐条扣分）\n"
                f"</question_rubric_reference>\n"
            )
    resume_facts = {
        "name": resume.name,
        "years_experience": resume.years_experience,
        "education_level": resume.education_level,
        "education": [e.model_dump() for e in resume.education[:3]],
        "work_experience": [
            {"company": w.company, "role": w.role, "duration": w.duration} for w in resume.work_experience[:4]
        ],
        "projects": [{"name": p.name, "role": p.role, "tech_stack": p.tech_stack[:6]} for p in resume.projects[:4]],
    }
    user_prompt = (
        f"<job_title>{jd.title}（必备技能：{', '.join(jd.must_have_skills[:8])}）</job_title>\n"
        f"<candidate_resume>{json.dumps(resume_facts, ensure_ascii=False)}</candidate_resume>\n"
        + (f"{calibration_memory}\n" if calibration_memory else "")
        + rubric_block
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{msg}\n</latest_candidate_answer>\n"
        f"当前候选人刚完成第 {turn_index}/{max_turns} 轮作答；下一题规划阶段：{plan['strategy_label']}（{plan['facet_name']}）。\n"
        f"请评估本轮回应质量，同时核查是否存在【非常明显、客观确凿】的简历冲突、前后自我矛盾或核心事实/概念硬伤（轻微口误或诚实说不熟必须标为 anomaly_detected=false）。"
    )

    analysis, trace = llm_gateway.invoke_structured(
        node_name=f"interview_analyze_turn_{turn_index}",
        schema_cls=AnswerAnalysis,
        system_prompt=PROMPTS["interview_analyzer"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_analyze_answer(
            msg,
            turn_index,
            max_turns,
            consecutive_probes,
            resume,
            transcript=transcript,
            effective_turn=effective_turn,
            effective_max_turns=effective_max,
        ),
        temperature=0.15,
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {"analysis": analysis.model_dump(), "traces": traces}


_HONEST_UNFAMILIAR_RE = re.compile(r"(不太了解|不太熟悉|没用过|没怎么用过|记不太清|不太清楚|没接触过)")


def _node_route_strategy(state: InterviewTurnState) -> InterviewTurnState:
    """Deterministic Harness guardrail over LLM routing decisions following the 5-stage blueprint + clear-anomaly verification."""
    started = time.perf_counter()
    analysis = AnswerAnalysis.model_validate(state["analysis"])
    raw_msg = (state.get("candidate_message") or "").strip()
    msg_len = len(raw_msg)
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    consecutive_probes = int(state.get("consecutive_probes", 0))
    topic_index = int(state.get("topic_index", 0))
    clarification_count = int(state.get("clarification_count", 0))
    consecutive_clarifications = int(state.get("consecutive_clarifications", 0))
    workbook_questions = state.get("workbook_questions") or []

    effective_turn = max(1, turn_index - clarification_count)
    effective_max = max(3, max_turns - clarification_count)
    plan = plan_next_question_stage(
        effective_turn,
        effective_max,
        custom_closing_count=_count_custom_closing(workbook_questions),
    )
    stage = plan["stage"]
    llm_action = analysis.recommended_action
    override_note = ""

    # High-precision deterministic guardrail: ONLY trigger immediate clarification on CLEAR, evidenced anomalies!
    honest_admission_only = (
        analysis.anomaly_type == "factual_error"
        and msg_len < 45
        and bool(_HONEST_UNFAMILIAR_RE.search(raw_msg))
    )
    should_clarify = (
        bool(analysis.anomaly_detected)
        and analysis.anomaly_severity == "clear"
        and analysis.anomaly_type in {"resume_conflict", "self_contradiction", "factual_error"}
        and len((analysis.anomaly_evidence or "").strip()) >= 8
        and not honest_admission_only
        and consecutive_clarifications == 0
        and clarification_count < 2
        and turn_index < max_turns
        and stage != "wrap_up"
    )

    max_turns_delta = 0
    if should_clarify:
        action = "clarify_anomaly"
        next_clarification_count = clarification_count + 1
        next_consecutive_clarifications = 1
        # Compensate +1 turn (up to 14) so this clarification NEVER crowds out any workbook or custom must-ask question!
        if max_turns < 14:
            max_turns_delta = 1
        type_cn = {
            "resume_conflict": "口述与简历明显冲突",
            "self_contradiction": "前后对话明显自相矛盾",
            "factual_error": "明显核心事实/概念错误",
        }.get(analysis.anomaly_type, "明显矛盾/错误")
        override_note = f"检测到{type_cn}（{analysis.anomaly_evidence[:42]}），礼貌核实一次后再继续原定题本"
        next_probes = consecutive_probes
        next_topic_idx = topic_index
    else:
        next_clarification_count = clarification_count
        next_consecutive_clarifications = 0
        if stage == "wrap_up":
            action = "wrap_up"
            override_note = f"已完成全部 {turn_index} 轮五段式初面，礼貌收尾并生成初筛报告"
        elif stage == "project_intro":
            if msg_len < 30:
                action = "follow_up_probe"
                override_note = "自我介绍偏简短，结合第 2 题「最近项目概述」温和引导展开"
            else:
                action = "next_topic"
                override_note = "自我介绍已完成，切入第 2 题「最近项目概述」"
        elif stage == "project_probe":
            if effective_max <= 5 and consecutive_probes >= 1 and msg_len >= 35:
                action = "next_topic"
                override_note = f"回应详实，顺势推进项目追问（{plan['facet_name']}）"
            else:
                action = "follow_up_probe"
                override_note = f"进入项目追问 ({plan['stage_idx']}/{plan['stage_total']})：{plan['facet_name']}"
        elif stage == "jd_skill":
            action = "tech_basics"
            override_note = (
                f"项目追问已完成，进入「JD 必备专业技能问答」（第 {plan['stage_idx']}/{plan['stage_total']} 题）"
                if plan["stage_idx"] == 1
                else f"继续「JD 必备专业技能问答」（第 {plan['stage_idx']}/{plan['stage_total']} 题）"
            )
        else:
            # stage == "closing_fit"
            action = "next_topic"
            override_note = "JD 必备技能问答已完成，进入收尾沟通（协作习惯与求职意向）"

        # Hard guardrail: first-round AI screening NEVER emits stress testing (`pressure_verify`)
        if action == "pressure_verify":
            action = "next_topic"
            override_note = "初面不做压力测试，平滑推进当前阶段"

        if action == "follow_up_probe":
            next_probes = consecutive_probes + 1
            next_topic_idx = topic_index + 1 if stage == "project_probe" else topic_index
        elif action in {"next_topic", "tech_basics"}:
            next_probes = 0
            next_topic_idx = topic_index + 1
        else:
            next_probes = 0
            next_topic_idx = topic_index

    reason_text = analysis.strategy_reason or ""
    if override_note and override_note not in reason_text and llm_action != action:
        final_reason = f"{reason_text}（{override_note}）" if reason_text else override_note
    elif override_note and override_note not in reason_text:
        final_reason = f"{reason_text}（{override_note}）" if reason_text else override_note
    else:
        final_reason = reason_text or override_note

    updated_analysis = analysis.model_copy(
        update={
            "recommended_action": action,
            "strategy_reason": final_reason,
        }
    )

    detail_stage = STRATEGY_LABELS["clarify_anomaly"] if action == "clarify_anomaly" else plan["strategy_label"]
    trace = HarnessStepTrace(
        node=f"interview_strategy_router_t{turn_index}",
        status="success",
        latency_ms=max(2, int((time.perf_counter() - started) * 1000)),
        retries=0,
        detail=(
            f"阶段={detail_stage} | 决策动作={action} | 回应切题={analysis.relevance_score} "
            f"清晰度={analysis.clarity_score} 扎实度={analysis.depth_score}"
            + (f" | 核实异常={analysis.anomaly_type}" if action == "clarify_anomaly" else "")
        ),
        timestamp=_now_iso(),
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {
        "analysis": updated_analysis.model_dump(),
        "consecutive_probes": next_probes,
        "topic_index": next_topic_idx,
        "clarification_count": next_clarification_count,
        "consecutive_clarifications": next_consecutive_clarifications,
        "max_turns_delta": max_turns_delta,
        "traces": traces,
    }


def _node_generate_reply(state: InterviewTurnState) -> InterviewTurnState:
    persona_id = state["persona_id"]
    persona = INTERVIEWER_PERSONAS[persona_id]
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    analysis = AnswerAnalysis.model_validate(state["analysis"])
    transcript = state.get("transcript", [])
    workbook_questions = state.get("workbook_questions") or []
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    topic_index = int(state.get("topic_index", 0))
    clarification_count = int(state.get("clarification_count", 0))
    action = analysis.recommended_action

    # Remember: when action == "clarify_anomaly", clarification_count was already incremented by router for NEXT turn,
    # while for non-clarify turns effective_turn = turn_index - clarification_count keeps the 5-stage workbook aligned!
    effective_turn = max(1, turn_index - clarification_count)
    effective_max = max(3, max_turns - clarification_count)
    custom_closing_cnt = _count_custom_closing(workbook_questions)
    plan = plan_next_question_stage(effective_turn, effective_max, custom_closing_count=custom_closing_cnt)
    stage = plan["stage"]
    stage_label = STRATEGY_LABELS["clarify_anomaly"] if action == "clarify_anomaly" else plan["strategy_label"]
    calibration_memory = state.get("calibration_memory") or ""
    recent_proj = resume.projects[0].name if resume.projects else "最近做过的一个核心项目"

    asked_wb_ids = extract_asked_workbook_ids(transcript)
    custom_only_qs = _filter_custom_questions(workbook_questions)
    # Scenario 2 NEVER mechanically reads pre-generated AI workbook questions 1-by-1;
    # it ONLY honors explicit HR/Tech manually-added custom must-ask questions (`source == "custom"`),
    # while running 100% dynamic adaptive 5-stage questioning + curated RAG question bank retrieval!
    selected_wb_q = (
        select_workbook_question_for_stage(
            custom_only_qs,
            stage=stage,
            stage_idx=int(plan.get("stage_idx", 1)),
            asked_question_ids=asked_wb_ids,
        )
        if (custom_only_qs and stage != "wrap_up" and action != "clarify_anomaly")
        else None
    )
    wb_is_custom = bool(selected_wb_q and selected_wb_q.get("source") == "custom")
    wb_author = str((selected_wb_q or {}).get("added_by") or "技术面试官")
    wb_block = ""

    # Build skill-family-deduplicated JD + transferable resume skill pillars for dynamic RAG-grounded technical Q&A
    jd_core_points = select_diverse_jd_skills(
        [*(jd.must_have_skills or []), *(jd.nice_to_have_skills or []), *(resume.skills or [])[:6]],
        jd.domain_keywords or [],
        limit=8,
    )
    for _pad_skill in ("Prompt 工程与防幻觉", "数据库与缓存选型", "系统设计与工程实践", "容器化与线上排障"):
        if len(jd_core_points) >= 4:
            break
        if _pad_skill not in jd_core_points:
            jd_core_points.append(_pad_skill)
    already_asked_skill_texts = [
        m.get("content", "")
        for m in transcript
        if m.get("role") == "interviewer" and m.get("strategy_used") == "tech_basics"
    ]
    already_asked_skill_topics = [
        str(m.get("topic_covered") or "").strip()
        for m in transcript
        if m.get("role") == "interviewer" and m.get("strategy_used") == "tech_basics"
    ]
    bank_ref_block = ""
    rag_trace_note = ""
    gaps_hint = (
        f"（上轮回答中尚未展开/可顺势追问的线索：{'；'.join(analysis.detected_gaps[:2])}）"
        if analysis.detected_gaps
        else ""
    )

    if action == "clarify_anomaly":
        atype_cn = {
            "resume_conflict": "口述与简历信息明显不一致",
            "self_contradiction": "前后对话存在明显矛盾",
            "factual_error": "存在明显核心事实或概念误差",
        }.get(analysis.anomaly_type, "明显细节矛盾/误差")
        wb_block = (
            f"<anomaly_clarification type=\"{analysis.anomaly_type}\" label=\"{atype_cn}\">\n"
            f"核实依据：{analysis.anomaly_evidence}\n"
            f"建议切入方式：{analysis.clarification_hint or '温和礼貌地请候选人核对并澄清上述细节，给对方留出解释空间。'}\n"
            f"</anomaly_clarification>"
        )
        phase_instruction = (
            f"【🔎 明显矛盾/事实错误 · 当场礼貌核实（仅此 1 轮，绝不审讯）】\n"
            f"针对上方 <anomaly_clarification> 指出的具体冲突或明显错误，用**非常自然、温和、尊重、给台阶下**的真人面试官口吻当场核实清楚"
            f"（例如「不好意思顺便跟你确认一个小细节，刚才听你提到……，我这边看简历/前面聊到写的是……，是我听岔了还是中间有调整呢？」"
            f"或「刚才听你提到……，方便再稍微展开说说你是怎么理解这块机制的吗？」）。\n"
            f"**红线**：严禁出现「你答错了」「你前后矛盾」「你在撒谎」等指责字眼；只聚焦澄清这 1 处明显问题，不要顺带抛新题（原定五段式节奏会在候选人说明后顺延继续），55-120字。"
        )
    elif stage == "project_intro":
        if selected_wb_q and wb_is_custom:
            wb_block = (
                f"<custom_must_ask_question id=\"Q{selected_wb_q['id']}\" author=\"{wb_author}\" stage=\"项目介绍\">\n"
                f"必问原题：{selected_wb_q['question']}\n"
                f"核心考察点：{selected_wb_q.get('competency_focus', '')}\n"
                f"</custom_must_ask_question>"
            )
            phase_instruction = (
                f"【阶段二 · 项目介绍（优先融入 {wb_author} 补充必问 Q{selected_wb_q['id']}）】\n"
                f"先用 1 句自然友好的话承接候选人刚做的自我介绍，再提出上方必问题（50-110字）。"
            )
        else:
            phase_instruction = (
                f"【阶段二 · 项目介绍（动态衔接自我介绍）】\n"
                f"先用 1 句自然友好的话回应候选人刚做的自我介绍（具体点到对方刚才提到的方向或经历），"
                f"再请对方挑一个最近做过且最有代表性的项目展开聊聊（如简历或刚提到的「{recent_proj}」）："
                f"大概是解决什么业务问题的、整体怎么做的、自己主要负责哪一块？（55-105字，轻松好接话，具体深挖留到后面项目追问阶段。）"
            )
    elif stage == "project_probe":
        probe_idx = plan["stage_idx"]
        probe_total = plan["stage_total"]
        facet_name = plan["facet_name"]
        facet_guidance = plan["facet_guidance"]
        if selected_wb_q and wb_is_custom:
            wb_block = (
                f"<custom_must_ask_question id=\"Q{selected_wb_q['id']}\" author=\"{wb_author}\" stage=\"项目追问\">\n"
                f"必问原题：{selected_wb_q['question']}\n"
                f"核心考察点：{selected_wb_q.get('competency_focus', '')}\n"
                f"</custom_must_ask_question>"
            )
            stage_label = f"★ {wb_author}必问 · 项目追问 ({probe_idx}/{probe_total})"
            phase_instruction = (
                f"【★ {wb_author}特别关注/必问内容（Q{selected_wb_q['id']}）· 项目追问】\n"
                f"先用半句自然承接候选人上一轮刚聊的项目内容，然后**紧密围绕上方 <custom_must_ask_question> 里 {wb_author} 特别想问的方向或原题，用自然口语化的面试官语气清晰提出针对性问题**，"
                f"确保把该关注点问到位、不可跳过或改偏题；保持温和友善、55-115字、一次只问这一题。"
            )
        else:
            phase_instruction = (
                f"【阶段三 · 动态项目追问 ({probe_idx}/{probe_total}) · 建议切面：{facet_name}】\n"
                f"**根据候选人上一轮刚说过的真实内容动态调整追问，绝不机械照搬固定问题！**{gaps_hint}\n"
                f"先简短回应对方上一轮提到的具体细节（体现你在认真听并记住了上下文），再围绕切面「{facet_guidance}」顺势追问 1 个具体问题；"
                f"如果对方前面已经把这一切面讲透了，就顺着对方刚才提过但还没展开的技术/业务线索灵活深挖；"
                f"语气尊重温和、绝不做压力测试，55-110字、一次只问 1 个清晰问题。"
            )
    elif stage == "jd_skill":
        skill_idx = plan["stage_idx"]
        skill_total = plan["stage_total"]
        hr_framing = (
            "（你作为 HRBP，用亲和自然的口吻帮技术团队摸一下底，如『帮研发同事顺便了解一下』，对方不熟也没关系、绝不施压）"
            if persona_id == "warm_hr"
            else "（保持初面友好摸底的口吻，试探是否理解原理和常见用法即可，绝不做压力测试）"
        )
        if selected_wb_q and wb_is_custom:
            wb_block = (
                f"<custom_must_ask_question id=\"Q{selected_wb_q['id']}\" author=\"{wb_author}\" stage=\"技术问答\">\n"
                f"必问技术原题：{selected_wb_q['question']}\n"
                f"核心考察点：{selected_wb_q.get('competency_focus', '')}\n"
                f"理想回应参考：{str(selected_wb_q.get('expected_good_answer') or '')[:180]}\n"
                f"</custom_must_ask_question>"
            )
            stage_label = f"★ {wb_author}必问 · 技术问答 ({skill_idx}/{skill_total})"
            transition = (
                "先自然过渡一句（如「刚才这个项目的业务和技术细节我了解得很清楚了，接下来进入岗位技术问答环节」），"
                if skill_idx == 1
                else "先友好回应候选人上一题的回答（即便对方说不太熟也温和接住），"
            )
            phase_instruction = (
                f"【★ {wb_author}特别关注/必问技术内容（Q{selected_wb_q['id']}）】{hr_framing}\n"
                f"{transition}紧密围绕上方 <custom_must_ask_question> 里 {wb_author} 特别想问的技术方向或原题，用自然口语化的面试官语气清晰提出针对性问题（若对方填的是考察要点，请顺势组织成清晰好接话的提问），严禁跳过或偏题（55-115字、不施压、一次只问 1 题）。"
            )
        else:
            # Dynamically adapt RAG difficulty based on candidate's recent technical depth
            rag_diff = "进阶" if analysis.depth_score >= 8 else "基础"
            target_skill = jd_core_points[(skill_idx - 1) % len(jd_core_points)] if jd_core_points else "核心专业技能"
            direct_hits = retrieve_questions_for_skill(
                target_skill,
                already_asked=already_asked_skill_texts,
                prefer_difficulty=rag_diff,
                top_k=3,
            )
            if direct_hits:
                bank_hits = [{**h, "matched_skill": target_skill} for h in direct_hits]
            else:
                rotated_skills = jd_core_points[skill_idx - 1 :] + jd_core_points[: skill_idx - 1] if jd_core_points else []
                bank_hits = retrieve_jd_skill_set(
                    must_have_skills=rotated_skills or jd_core_points,
                    domain_keywords=jd.domain_keywords,
                    already_asked=already_asked_skill_texts,
                    prefer_difficulty=rag_diff,
                    top_k=3,
                )
            bank_ref_block = format_bank_references_for_prompt(bank_hits, include_rubric=True)
            rag_trace_note = f"📚 RAG真题检索({target_skill}·{rag_diff}·命中{len(bank_hits)}题)"
            adapt_hint = (
                "（候选人前面回答很扎实，可顺势结合真实应用场景或权衡点稍微深入一步）"
                if analysis.depth_score >= 8
                else "（保持友好摸底，从核心原理或日常使用场景轻松切入即可）"
            )
            if skill_idx == 1:
                phase_instruction = (
                    f"【阶段四 · 真题库 RAG 技术问答（第 1/{skill_total} 题）｜本轮技能大类：{target_skill}】{hr_framing}\n"
                    f"先自然过渡一句（如「刚才这个项目聊得很清楚，接下来咱们结合岗位核心技术栈轻松聊几道技术问答」），"
                    f"**优先从下方 <real_interview_question_bank_references> 检索到的真题库资料中挑选/改编 1 道最契合「{target_skill}」和候选人背景的问题**，"
                    f"用自然口语化的方式提问{adapt_hint}（55-110字、一次只问 1 题）。"
                )
            else:
                phase_instruction = (
                    f"【阶段四 · 真题库 RAG 技术问答（第 {skill_idx}/{skill_total} 题）｜本轮技能大类：{target_skill}】{hr_framing}\n"
                    f"先友好回应候选人上一题的回答（即便对方说不太熟也温和接住），再**切换到新的技能大类「{target_skill}」提问**"
                    f"（优先从下方 <real_interview_question_bank_references> 检索到的真题库资料中挑选/改编，严禁重复前面已经问过的同一技术大类或框架），"
                    f"{adapt_hint}（55-110字、一次只问 1 题）。"
                )
    elif stage == "closing_fit":
        if selected_wb_q and wb_is_custom:
            wb_block = (
                f"<custom_must_ask_question id=\"Q{selected_wb_q['id']}\" author=\"{wb_author}\" stage=\"开放问答\">\n"
                f"必问开放原题：{selected_wb_q['question']}\n"
                f"核心考察点：{selected_wb_q.get('competency_focus', '')}\n"
                f"</custom_must_ask_question>"
            )
            stage_label = f"★ {wb_author}必问 · 开放问答"
            phase_instruction = (
                f"【阶段五 · 开放问答（围绕 {wb_author} 特别关注内容 Q{selected_wb_q['id']}）】\n"
                f"先礼貌肯定刚才的交流，再**紧密围绕上方 {wb_author} 特别想问的内容/原题，用轻松自然的口语化方式向候选人提出清晰问题**"
                f"（保留核心关切、不偏题、55-115字）。"
            )
        else:
            phase_instruction = (
                f"【阶段五 · 开放问答（协作习惯与求职意向）】\n"
                f"先结合前面整场对话自然肯定候选人的交流表现，再轻松过渡到收尾开放问题："
                f"聊聊候选人平时在团队里和业务、产品或研发同事配合时习惯什么样的沟通协作方式，以及这次看机会为什么对「{jd.title}」感兴趣/最看重什么（55-105字）。"
            )
    else:
        phase_instruction = "【收尾阶段】真诚友好地感谢候选人参加本次初面交流，告知接下来会整理完整面试文字稿与初面评估报告同步给招聘团队。"

    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>{jd.title}，JD必备技能：{', '.join(jd.must_have_skills[:8])}</job_description>\n"
        f"<candidate_resume>{resume.summary}；核心项目：{[p.name for p in resume.projects[:3]]}；技术栈：{', '.join(resume.skills[:10])}</candidate_resume>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + (f"{wb_block}\n\n" if wb_block else "")
        + (f"{bank_ref_block}\n\n" if bank_ref_block else "")
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{state['candidate_message']}\n</latest_candidate_answer>\n\n"
        f"<strategy_instruction>\n"
        f"本轮动作：{action}\n"
        f"前端策略标签固定为：{stage_label}\n"
        f"{phase_instruction}\n"
        f"策略理由：{analysis.strategy_reason}\n"
        f"</strategy_instruction>\n"
        "请像真人初面面试官一样自然承接候选人上一轮刚说过的真实内容，结合当前五段式阶段与真题库 RAG 资料动态提出 1 个清晰好接话的主干问题（55-115字）。"
    )

    reply, trace = llm_gateway.invoke_structured(
        node_name=f"interview_persona_reply_t{turn_index}",
        schema_cls=InterviewTurnResponse,
        system_prompt=PROMPTS["interview_reply"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_interviewer_reply(
            persona_id=persona_id,
            jd=jd,
            resume=resume,
            candidate_message=state["candidate_message"],
            analysis=analysis,
            topic_index=topic_index,
            turn_index=turn_index,
            max_turns=max_turns,
            already_asked=already_asked_skill_texts,
            already_asked_topics=already_asked_skill_topics,
            workbook_question=selected_wb_q,
            custom_closing_count=custom_closing_cnt,
            effective_turn=effective_turn,
            effective_max_turns=effective_max,
        ),
        temperature=0.45,
    )
    # Normalize strategy, stage label, anomaly metadata & deterministic workbook linkage for full auditability
    reply.strategy_used = action
    reply.strategy_label = stage_label
    if action == "clarify_anomaly":
        reply.anomaly_type = analysis.anomaly_type
        reply.anomaly_evidence = analysis.anomaly_evidence
        reply.workbook_question_id = None
        reply.workbook_question_source = ""
        reply.workbook_question_added_by = ""
        reply.workbook_question_text = ""
        trace = trace.model_copy(
            update={"detail": f"{trace.detail} | 🔎 核实明显异常({analysis.anomaly_type})".strip(" |")}
        )
    elif selected_wb_q:
        reply.anomaly_type = ""
        reply.anomaly_evidence = ""
        reply.workbook_question_id = int(selected_wb_q["id"])
        reply.workbook_question_source = str(selected_wb_q.get("source") or "ai")
        reply.workbook_question_added_by = str(selected_wb_q.get("added_by") or "")
        reply.workbook_question_text = str(selected_wb_q.get("question") or "")
        tag = f"★ 执行{wb_author}必问 Q{selected_wb_q['id']}" if wb_is_custom else f"依据题本 Q{selected_wb_q['id']}"
        trace = trace.model_copy(update={"detail": f"{trace.detail} | {tag}".strip(" |")})
    else:
        reply.anomaly_type = ""
        reply.anomaly_evidence = ""
        reply.workbook_question_id = None
        reply.workbook_question_source = ""
        reply.workbook_question_added_by = ""
        reply.workbook_question_text = ""
        if rag_trace_note:
            trace = trace.model_copy(update={"detail": f"{trace.detail} | {rag_trace_note}".strip(" |")})

    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {"reply": reply.model_dump(), "traces": traces}


def _build_interview_turn_graph():
    graph = StateGraph(InterviewTurnState)
    graph.add_node("analyze_answer", _node_analyze_answer)
    graph.add_node("route_strategy", _node_route_strategy)
    graph.add_node("generate_reply", _node_generate_reply)

    graph.set_entry_point("analyze_answer")
    graph.add_edge("analyze_answer", "route_strategy")
    graph.add_edge("route_strategy", "generate_reply")
    graph.add_edge("generate_reply", END)
    return graph.compile()


interview_turn_workflow = _build_interview_turn_graph()


def run_interview_turn(
    *,
    persona_id: str,
    parsed_jd: dict[str, Any],
    parsed_resume: dict[str, Any],
    screening_red_flags: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    candidate_message: str,
    turn_index: int,
    max_turns: int,
    consecutive_probes: int,
    topic_index: int,
    clarification_count: int = 0,
    consecutive_clarifications: int = 0,
    calibration_memory: str = "",
    flywheel_meta: dict[str, Any] | None = None,
    workbook_questions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one full stateful LangGraph turn for Scenario 2."""
    state: InterviewTurnState = {
        "persona_id": persona_id,
        "parsed_jd": parsed_jd,
        "parsed_resume": parsed_resume,
        "screening_red_flags": screening_red_flags,
        "workbook_questions": list(workbook_questions or []),
        "transcript": transcript,
        "candidate_message": candidate_message,
        "turn_index": turn_index,
        "max_turns": max_turns,
        "consecutive_probes": consecutive_probes,
        "topic_index": topic_index,
        "clarification_count": clarification_count,
        "consecutive_clarifications": consecutive_clarifications,
        "max_turns_delta": 0,
        "calibration_memory": calibration_memory,
        "flywheel_meta": flywheel_meta or {},
        "traces": [],
    }
    return dict(interview_turn_workflow.invoke(state))


def generate_final_interview_report(
    *,
    jd: ParsedJD,
    resume: ParsedResume,
    persona_id: str,
    transcript: list[dict[str, Any]],
    turn_analyses: list[dict[str, Any]],
) -> tuple[InterviewEvaluationReport, HarnessStepTrace]:
    """Compile comprehensive post-interview assessment report with turn citations & anomaly verification audit."""
    persona = INTERVIEWER_PERSONAS[persona_id]
    clarifications: list[str] = []
    for idx, msg in enumerate(transcript):
        if msg.get("role") == "interviewer" and msg.get("strategy_used") == "clarify_anomaly":
            follow_ans = ""
            if idx + 1 < len(transcript) and transcript[idx + 1].get("role") == "candidate":
                follow_ans = str(transcript[idx + 1].get("content") or "")[:200]
            clarifications.append(
                f"- [第{msg.get('turn', 0)}轮触发核实 · {msg.get('anomaly_type', 'anomaly')}] "
                f"依据：{msg.get('anomaly_evidence', '')}｜候选人现场澄清：{follow_ans or '未继续作答'}"
            )
    clarify_block = (
        f"<anomaly_clarifications>\n" + "\n".join(clarifications) + "\n</anomaly_clarifications>\n"
        if clarifications
        else ""
    )
    user_prompt = (
        f"<interviewer>{persona.name}（{persona.title}）</interviewer>\n"
        f"<job_description>{json.dumps(jd.model_dump(), ensure_ascii=False)}</job_description>\n"
        f"<candidate_resume>{json.dumps(resume.model_dump(), ensure_ascii=False)}</candidate_resume>\n"
        + clarify_block
        + f"<full_transcript>\n{_format_transcript(transcript, limit=40)}\n</full_transcript>\n"
        f"<per_turn_analyses>\n{json.dumps(turn_analyses, ensure_ascii=False)}\n</per_turn_analyses>"
    )
    report, trace = llm_gateway.invoke_structured(
        node_name="interview_report_generator",
        schema_cls=InterviewEvaluationReport,
        system_prompt=PROMPTS["interview_report"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_generate_report(jd, resume, persona_id, transcript, turn_analyses),
        temperature=0.2,
    )
    return _apply_interview_evidence_guardrail(report, transcript, turn_analyses), trace


def _apply_interview_evidence_guardrail(
    report: InterviewEvaluationReport,
    transcript: list[dict[str, Any]],
    turn_analyses: list[dict[str, Any]],
) -> InterviewEvaluationReport:
    """Prevent a short or incomplete conversation from producing a hiring decision."""
    candidate_turns = [
        item for item in transcript if item.get("role") == "candidate" and str(item.get("content", "")).strip()
    ]
    turn_count = len(candidate_turns)
    substantive_turns = 0
    for index, item in enumerate(candidate_turns):
        answer = re.sub(r"[\s，。！？、,.!?；;：:]+", "", str(item.get("content", "")))
        analysis = turn_analyses[index] if index < len(turn_analyses) else {}
        try:
            clarity = float(analysis.get("clarity_score", 0)) if isinstance(analysis, dict) else 0.0
        except (TypeError, ValueError):
            clarity = 0.0
        try:
            depth = float(analysis.get("depth_score", 0)) if isinstance(analysis, dict) else 0.0
        except (TypeError, ValueError):
            depth = 0.0
        if len(answer) >= 30 and clarity >= 5 and depth >= 5:
            substantive_turns += 1

    if substantive_turns >= 3:
        return report.model_copy(
            update={
                "coverage_status": "complete",
                "evidence_note": "至少 3 轮回答具备足够内容，且清晰度与专业深度达到复核门槛。",
            }
        )

    coverage_status = "insufficient" if turn_count == 0 else "partial"
    if turn_count == 0:
        return report.model_copy(
            update={
                "overall_score": 0.0,
                "hiring_recommendation": "暂不推荐",
                "coverage_status": coverage_status,
                "evidence_note": "尚未收到候选人回答，无法生成有效面试结论。",
                "executive_summary": "尚未收到候选人回答，当前记录不构成面试评估。请先完成有效问答，再由 HR 复核。",
                "highlights": [],
                "potential_risks": ["[证据覆盖度] 尚未收到候选人回答，五个评估维度均缺少对话证据。"],
            }
        )

    # Answers that fail the content or analysis threshold cannot support a hiring decision.
    dimensions = []
    for dimension in report.dimensions:
        dimensions.append(
            dimension.model_copy(
                update={
                    "score": min(dimension.score, 5.5),
                    "comment": f"本次仅完成 {turn_count} 轮候选人回答，证据不足以判断此维度表现，需通过专项追问复核。",
                    "turn_reference": "待补充面试",
                }
            )
        )

    coverage_risk = (
        f"[证据覆盖度] 本次收到 {turn_count} 轮回答，其中 {substantive_turns} 轮达到实质内容门槛，"
        "不能据此决定推进或淘汰。"
    )
    analyses_note = "已记录回答分析" if turn_analyses else "尚未形成回答分析"
    return report.model_copy(
        update={
            "overall_score": min(report.overall_score, 6.9),
            "hiring_recommendation": "建议加面复核",
            "coverage_status": coverage_status,
            "evidence_note": (
                f"收到 {turn_count} 轮回答，其中 {substantive_turns} 轮达到实质内容门槛，{analyses_note}。"
                "该报告只适合作为初步观察，"
                "需补充面试后再做推进决定。"
            ),
            "executive_summary": (
                f"本次收到 {turn_count} 轮回答，其中仅 {substantive_turns} 轮达到实质内容门槛。"
                "报告只保留初步信号，证据覆盖不足，"
                "不能据此作出推进或淘汰决定。请完成后续技术、行为与业务追问后再由 HR 复核。"
            ),
            "dimensions": dimensions,
            "communication_assessment": "回答轮次不足，暂不评价沟通与结构化表达，需补充多轮追问后复核。",
            "job_fit_assessment": "回答轮次不足，暂不评价岗位匹配度，需补充专项技术与业务问题后复核。",
            "highlights": [],
            "potential_risks": [coverage_risk],
        }
    )


def should_generate_second_round_questions(report: dict[str, Any] | InterviewEvaluationReport | None) -> bool:
    """Return True when Round-1 AI interview has complete evidence and recommends moving forward to human 2nd-round interview."""
    if not report:
        return False
    rep = report.model_dump() if isinstance(report, InterviewEvaluationReport) else dict(report)
    if rep.get("coverage_status") != "complete":
        return False
    rec = str(rep.get("hiring_recommendation") or "").strip()
    if not rec or "暂不推荐" in rec or "不建议" in rec or "淘汰" in rec:
        return False
    return True


def generate_second_round_questions_from_interview(
    *,
    jd: ParsedJD,
    resume: ParsedResume,
    report: dict[str, Any] | InterviewEvaluationReport,
    transcript: list[dict[str, Any]],
    calibration_memory: str = "",
) -> tuple[list[dict[str, Any]], HarnessStepTrace]:
    """Generate 10 targeted 2nd-round human interviewer questions grounded in Round-1 AI interview outcomes + RAG bank."""
    rep_dict = report.model_dump() if isinstance(report, InterviewEvaluationReport) else dict(report)
    already_asked = [str(m.get("content") or "") for m in transcript if m.get("role") == "interviewer"]
    diverse_skills = select_diverse_jd_skills(
        [*(jd.must_have_skills or []), *(jd.nice_to_have_skills or []), *(resume.skills or [])[:6]],
        jd.domain_keywords or [],
        limit=8,
    )
    bank_hits = retrieve_jd_skill_set(
        must_have_skills=diverse_skills,
        domain_keywords=jd.domain_keywords or [],
        already_asked=already_asked,
        prefer_difficulty="进阶",
        top_k=5,
    )
    bank_block = format_bank_references_for_prompt(bank_hits, include_rubric=True)

    rep_digest = {
        "overall_score": rep_dict.get("overall_score"),
        "hiring_recommendation": rep_dict.get("hiring_recommendation"),
        "executive_summary": rep_dict.get("executive_summary"),
        "dimensions": [
            {"dimension": d.get("dimension"), "score": d.get("score"), "comment": d.get("comment")}
            for d in (rep_dict.get("dimensions") or [])
        ],
        "highlights": rep_dict.get("highlights") or [],
        "potential_risks": rep_dict.get("potential_risks") or [],
        "next_round_suggestions": rep_dict.get("next_round_suggestions") or [],
    }
    user_prompt = (
        f"<job_description>{json.dumps(jd.model_dump(), ensure_ascii=False)}</job_description>\n\n"
        f"<candidate_resume>{json.dumps(resume.model_dump(), ensure_ascii=False)}</candidate_resume>\n\n"
        f"<ai_first_round_report>{json.dumps(rep_digest, ensure_ascii=False)}</ai_first_round_report>\n\n"
        f"<ai_first_round_transcript>\n{_format_transcript(transcript, limit=36)}\n</ai_first_round_transcript>\n\n"
        + (f"{bank_block}\n\n" if bank_block else "")
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + "请基于以上一轮 AI 初面真实问答、短板风险与复试建议，为下一轮真人复试面试官生成 10 道高含金量定制复试深挖题（严禁重复一轮已问透的基础题）。"
    )
    q_output, trace = llm_gateway.invoke_structured(
        node_name="second_round_question_generator",
        schema_cls=QuestionSetOutput,
        system_prompt=PROMPTS["second_round_question_generator"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_generate_second_round_questions(jd, resume, rep_dict, transcript),
        temperature=0.35,
    )
    questions = []
    for idx, q in enumerate(q_output.questions, start=1):
        d = q.model_dump()
        d["id"] = idx
        d["source"] = "ai_round2"
        d["must_ask"] = False
        questions.append(d)
    trace = trace.model_copy(
        update={
            "detail": f"基于一轮 AI 初面表现定向生成 {len(questions)} 道真人复试推荐题（已避开初面已问基础题 · 融合真题库 RAG）"
        }
    )
    return questions, trace
