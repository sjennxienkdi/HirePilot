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
)
from backend.prompts.templates import INTERVIEWER_PERSONAS, PROMPTS
from backend.services.question_bank import (
    find_rubric_for_question,
    format_bank_references_for_prompt,
    retrieve_jd_skill_set,
    retrieve_questions_for_skill,
    select_diverse_jd_skills,
)


class InterviewTurnState(TypedDict, total=False):
    persona_id: str
    parsed_jd: dict[str, Any]
    parsed_resume: dict[str, Any]
    screening_red_flags: list[dict[str, Any]]
    transcript: list[dict[str, Any]]
    candidate_message: str
    turn_index: int
    max_turns: int
    consecutive_probes: int
    topic_index: int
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


def generate_opening_turn(
    *,
    jd: ParsedJD,
    resume: ParsedResume,
    persona_id: str,
    calibration_memory: str = "",
) -> tuple[InterviewTurnResponse, HarnessStepTrace]:
    persona = INTERVIEWER_PERSONAS[persona_id]
    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>\n{json.dumps(jd.model_dump(), ensure_ascii=False)}\n</job_description>\n\n"
        f"<candidate_resume>\n{json.dumps(resume.model_dump(), ensure_ascii=False)}\n</candidate_resume>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + "请生成一段轻松、亲切、口语化的初面开场白（45-85字）：\n"
        "1. 先和候选人热情打个招呼、简短自我介绍面试官身份和本次初面岗位；\n"
        "2. **第 1 题固定请候选人做一个简短的自我介绍**（比如过往背景、最近主要在做的方向或擅长的领域），轻松好接话；\n"
        "3. **不要在开场白就追问项目细节或专业技术题**（项目会在第 2 题专门展开）。\n"
        'strategy_used 固定为 "opening"，strategy_label 固定为 "👋 第1题 · 自我介绍"。'
    )
    reply, trace = llm_gateway.invoke_structured(
        node_name="interview_init_persona",
        schema_cls=InterviewTurnResponse,
        system_prompt=PROMPTS["interview_reply"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_opening_turn(jd, resume, persona_id),
        temperature=0.45,
    )
    reply.strategy_used = "opening"
    reply.strategy_label = STRATEGY_LABELS["opening"]
    return reply, trace


def _node_analyze_answer(state: InterviewTurnState) -> InterviewTurnState:
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    transcript = state.get("transcript", [])
    msg = state["candidate_message"]
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    consecutive_probes = int(state.get("consecutive_probes", 0))

    calibration_memory = state.get("calibration_memory") or ""
    plan = plan_next_question_stage(turn_index, max_turns)
    last_ai_q = next(
        (m.get("content", "") for m in reversed(transcript) if m.get("role") == "interviewer"),
        "",
    )
    rubric_hit = find_rubric_for_question(last_ai_q)
    rubric_block = (
        f"<question_rubric_reference>\n"
        f"上一题真题参考考察点：{rubric_hit.get('point_analysis', '')[:160]}\n"
        f"参考核心答题思路：{rubric_hit.get('answer_thoughts', '')[:200]}\n"
        f"（提示：仅供初面判断候选人是否基本了解该知识点，用大白话讲清核心原理即应给予 7.5-9.0 分，严禁按标准答案逐条扣分）\n"
        f"</question_rubric_reference>\n"
        if rubric_hit
        else ""
    )
    user_prompt = (
        f"<job_title>{jd.title}（必备技能：{', '.join(jd.must_have_skills[:8])}）</job_title>\n"
        f"<candidate_summary>{resume.summary}；核心项目：{[p.name for p in resume.projects]}</candidate_summary>\n"
        + (f"{calibration_memory}\n" if calibration_memory else "")
        + rubric_block
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{msg}\n</latest_candidate_answer>\n"
        f"当前候选人刚完成第 {turn_index}/{max_turns} 轮作答；下一题规划阶段：{plan['strategy_label']}（{plan['facet_name']}），"
        f"请重点客观评估本轮回应质量、沟通表达与理解扎实度（严禁压力测试）。"
    )

    analysis, trace = llm_gateway.invoke_structured(
        node_name=f"interview_analyze_turn_{turn_index}",
        schema_cls=AnswerAnalysis,
        system_prompt=PROMPTS["interview_analyzer"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_analyze_answer(msg, turn_index, max_turns, consecutive_probes, resume),
        temperature=0.15,
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {"analysis": analysis.model_dump(), "traces": traces}


def _node_route_strategy(state: InterviewTurnState) -> InterviewTurnState:
    """Deterministic Harness guardrail over LLM routing decisions following the 5-stage blueprint."""
    started = time.perf_counter()
    analysis = AnswerAnalysis.model_validate(state["analysis"])
    msg_len = len((state.get("candidate_message") or "").strip())
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    consecutive_probes = int(state.get("consecutive_probes", 0))
    topic_index = int(state.get("topic_index", 0))

    plan = plan_next_question_stage(turn_index, max_turns)
    stage = plan["stage"]
    llm_action = analysis.recommended_action
    override_note = ""

    if stage == "wrap_up":
        action = "wrap_up"
        override_note = f"已完成全部 {max_turns} 轮五段式初面，礼貌收尾并生成初筛报告"
    elif stage == "project_intro":
        if msg_len < 30:
            action = "follow_up_probe"
            override_note = "自我介绍偏简短，结合第 2 题「最近项目概述」温和引导展开"
        else:
            action = "next_topic"
            override_note = "自我介绍已完成，切入第 2 题「最近项目概述」"
    elif stage == "project_probe":
        if max_turns <= 5 and consecutive_probes >= 1 and msg_len >= 35:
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

    trace = HarnessStepTrace(
        node=f"interview_strategy_router_t{turn_index}",
        status="success",
        latency_ms=max(2, int((time.perf_counter() - started) * 1000)),
        retries=0,
        detail=f"阶段={plan['strategy_label']} | 决策动作={action} | 回应切题={analysis.relevance_score} 清晰度={analysis.clarity_score} 扎实度={analysis.depth_score}",
        timestamp=_now_iso(),
    )
    traces = list(state.get("traces", [])) + [trace.model_dump()]
    return {
        "analysis": updated_analysis.model_dump(),
        "consecutive_probes": next_probes,
        "topic_index": next_topic_idx,
        "traces": traces,
    }


def _node_generate_reply(state: InterviewTurnState) -> InterviewTurnState:
    persona_id = state["persona_id"]
    persona = INTERVIEWER_PERSONAS[persona_id]
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    analysis = AnswerAnalysis.model_validate(state["analysis"])
    transcript = state.get("transcript", [])
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 11))
    topic_index = int(state.get("topic_index", 0))
    action = analysis.recommended_action

    plan = plan_next_question_stage(turn_index, max_turns)
    stage = plan["stage"]
    stage_label = plan["strategy_label"]
    calibration_memory = state.get("calibration_memory") or ""
    recent_proj = resume.projects[0].name if resume.projects else "最近做过的一个核心项目"

    # Build skill-family-deduplicated JD core skill pillars so Q7-Q10 cover 4 distinct technical domains!
    jd_core_points = select_diverse_jd_skills(jd.must_have_skills or [], jd.domain_keywords or [], limit=8)
    merged_skills = list(dict.fromkeys([*jd_core_points, *(resume.skills or [])]))[:10]
    skills_str = "、".join(merged_skills) or "LangGraph、RAG、Python、FastAPI、Prompt工程"
    already_asked_skill_texts = [
        m.get("content", "")
        for m in transcript
        if m.get("role") == "interviewer" and m.get("strategy_used") == "tech_basics"
    ]
    bank_ref_block = ""

    if stage == "project_intro":
        phase_instruction = (
            f"【第 2 题 · 最近项目概述】\n"
            f"先自然承接候选人刚做的自我介绍（1 句友好肯定），然后请对方介绍一下最近做过的一个代表性项目"
            f"（简历中提到如「{recent_proj}」）：大概是做什么的、业务背景是什么、自己主要负责哪一块？"
            f"（45-95字，轻松好接话，先从全局聊起，细节留到后面 4 轮项目追问再展开。）"
        )
    elif stage == "project_probe":
        probe_idx = plan["stage_idx"]
        probe_total = plan["stage_total"]
        facet_name = plan["facet_name"]
        facet_guidance = plan["facet_guidance"]
        phase_instruction = (
            f"【项目追问 ({probe_idx}/{probe_total}) · {facet_name}】\n"
            f"紧贴候选人上一轮刚聊到的这个项目自然承接，重点追问本轮切面：{facet_guidance}。\n"
            f"注意：如果候选人前面已经顺带讲透了这一块，请顺着他提到的具体技术或业务线索延伸问一个还没展开的相关环节，绝不机械重复问；"
            f"语气尊重温和、绝不做压力测试，45-95字、一次只问 1 个清晰问题。"
        )
    elif stage == "jd_skill":
        skill_idx = plan["stage_idx"]
        skill_total = plan["stage_total"]
        target_skill = jd_core_points[(skill_idx - 1) % len(jd_core_points)] if jd_core_points else "核心专业技能"
        # Retrieve authentic, non-repeating real interview questions specifically targeting THIS skill pillar!
        direct_hits = retrieve_questions_for_skill(
            target_skill,
            already_asked=already_asked_skill_texts,
            prefer_difficulty="基础",
            top_k=2,
        )
        if direct_hits:
            bank_hits = [{**h, "matched_skill": target_skill} for h in direct_hits]
        else:
            rotated_skills = jd_core_points[skill_idx - 1 :] + jd_core_points[: skill_idx - 1] if jd_core_points else []
            bank_hits = retrieve_jd_skill_set(
                must_have_skills=rotated_skills or jd_core_points,
                domain_keywords=jd.domain_keywords,
                already_asked=already_asked_skill_texts,
                prefer_difficulty="基础",
                top_k=2,
            )
        bank_ref_block = format_bank_references_for_prompt(bank_hits, include_rubric=True)
        hr_framing = (
            "（你作为 HRBP，用亲和自然的口吻帮技术团队摸一下底，如『帮研发同事顺便了解一下』，对方不熟也没关系、绝不施压）"
            if persona_id == "warm_hr"
            else "（保持初面友好摸底的口吻，试探是否基本了解即可，绝不做压力测试）"
        )
        if skill_idx == 1:
            phase_instruction = (
                f"【阶段切换 · JD 必备技能问答（第 1/{skill_total} 题）｜本轮指定方向：{target_skill}】{hr_framing}\n"
                f"先自然过渡一句（如「刚才这个项目的业务和技术细节我了解得很清楚了，接下来围绕我们这个岗位 JD 里的几个必备技能轻松聊几道题」），"
                f"**本轮请专门围绕「{target_skill}」提问**（优先参考下方 <real_interview_question_bank_references> 中的真题，用轻松口语化的方式提问），"
                f"试探是否了解原理或常见用途（45-95字、不重复前文）。"
            )
        else:
            phase_instruction = (
                f"【JD 必备技能问答（第 {skill_idx}/{skill_total} 题）｜本轮指定方向：{target_skill}】{hr_framing}\n"
                f"先友好回应候选人上一题的回答（即便对方说不太熟也温和接住），再**必须切换到新的技能大类「{target_skill}」提问**"
                f"（优先参考下方 <real_interview_question_bank_references> 中的真题，严禁重复前面第 7–10 轮已经问过的同一技术大类或框架），"
                f"试探基本理解与使用场景即可，不考偏难题、不施压、45-95字、一次只问 1 题。"
            )
    elif stage == "closing_fit":
        phase_instruction = (
            f"【最后 1 题 · 协作习惯与求职意向】\n"
            f"先礼貌肯定刚才的专业技能交流，再轻松过渡到最后一个收尾问题："
            f"聊聊候选人平时在团队里和业务、产品或其他研发同事配合时习惯什么样的沟通协作方式，以及这次看机会为什么对「{jd.title}」感兴趣/最看重什么（45-95字）。"
        )
    else:
        phase_instruction = "【收尾阶段】真诚友好地感谢候选人参加本次初面交流，告知接下来会整理初面评估报告同步给招聘团队。"

    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>{jd.title}，JD必备技能：{', '.join(jd.must_have_skills[:8])}</job_description>\n"
        f"<candidate_resume>{resume.summary}；核心项目：{[p.name for p in resume.projects[:3]]}；技术栈：{', '.join(resume.skills[:10])}</candidate_resume>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + (f"{bank_ref_block}\n\n" if bank_ref_block else "")
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{state['candidate_message']}\n</latest_candidate_answer>\n\n"
        f"<strategy_instruction>\n"
        f"本轮动作：{action}\n"
        f"前端策略标签固定为：{stage_label}\n"
        f"{phase_instruction}\n"
        f"策略理由：{analysis.strategy_reason}\n"
        f"</strategy_instruction>\n"
        "请像真人初面面试官一样自然承接候选人刚说的内容，严格按当前阶段提出 1 个轻松好接话的主干问题（45-95字）。"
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
        ),
        temperature=0.5,
    )
    # Normalize strategy & stage label for clean UI consistency
    reply.strategy_used = action
    reply.strategy_label = stage_label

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
    calibration_memory: str = "",
    flywheel_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one full stateful LangGraph turn for Scenario 2."""
    state: InterviewTurnState = {
        "persona_id": persona_id,
        "parsed_jd": parsed_jd,
        "parsed_resume": parsed_resume,
        "screening_red_flags": screening_red_flags,
        "transcript": transcript,
        "candidate_message": candidate_message,
        "turn_index": turn_index,
        "max_turns": max_turns,
        "consecutive_probes": consecutive_probes,
        "topic_index": topic_index,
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
    """Compile comprehensive post-interview assessment report with turn citations."""
    persona = INTERVIEWER_PERSONAS[persona_id]
    user_prompt = (
        f"<interviewer>{persona.name}（{persona.title}）</interviewer>\n"
        f"<job_description>{json.dumps(jd.model_dump(), ensure_ascii=False)}</job_description>\n"
        f"<candidate_resume>{json.dumps(resume.model_dump(), ensure_ascii=False)}</candidate_resume>\n"
        f"<full_transcript>\n{_format_transcript(transcript, limit=40)}\n</full_transcript>\n"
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
