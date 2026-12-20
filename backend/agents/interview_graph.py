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
    demo_analyze_answer,
    demo_generate_report,
    demo_interviewer_reply,
    demo_opening_turn,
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


def _compute_tech_phase_start(max_turns: int) -> int:
    """Split an interview cleanly into Phase 1 (Project Experience) + Phase 2 (Foundational Tech Q&A).

    - max_turns=10 (default): tech_start=5 -> Answers 1..5 (5 turns project experience) + Answers 6..10 (5 turns foundational tech Q&A) -> wrap_up!
    - max_turns=8: tech_start=4 -> 4 project + 4 tech
    - max_turns=6: tech_start=3 -> 3 project + 3 tech
    - max_turns=12: tech_start=6 -> 6 project + 6 tech
    - max_turns=4: tech_start=3 -> 3 project (turns 1..2 project, turn 3 tech, turn 4 wrap_up)
    """
    if max_turns <= 3:
        return max_turns
    if max_turns <= 5:
        return max_turns - 1
    return max_turns // 2


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_transcript(transcript: list[dict[str, Any]], limit: int = 12) -> str:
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
        + "请生成一段轻松、口语化的真实面试开场白（45-85字）：先打个招呼，然后请候选人挑简历里最有代表性的一个项目，"
        "大概聊聊这个项目是做什么的、自己主要负责哪一块（轻松好接话，不要一上来就问指标、细节或术语）。"
        "strategy_used 固定为 \"opening\"，strategy_label 固定为 \"🎯 项目经历 · 自然开场\"。"
    )
    return llm_gateway.invoke_structured(
        node_name="interview_init_persona",
        schema_cls=InterviewTurnResponse,
        system_prompt=PROMPTS["interview_reply"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_opening_turn(jd, resume, persona_id),
        temperature=0.45,
    )


def _node_analyze_answer(state: InterviewTurnState) -> InterviewTurnState:
    jd = ParsedJD.model_validate(state["parsed_jd"])
    resume = ParsedResume.model_validate(state["parsed_resume"])
    transcript = state.get("transcript", [])
    msg = state["candidate_message"]
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 10))
    consecutive_probes = int(state.get("consecutive_probes", 0))

    calibration_memory = state.get("calibration_memory") or ""
    tech_start = _compute_tech_phase_start(max_turns)
    phase_desc = (
        f"第二阶段·基础技术知识点考察（第 {turn_index - tech_start + 1}/{max(1, max_turns - tech_start)} 题）"
        if turn_index >= tech_start and turn_index < max_turns
        else f"第一阶段·项目经历交流（共 {tech_start} 轮项目问答）"
    )
    user_prompt = (
        f"<job_title>{jd.title}（必备技能：{', '.join(jd.must_have_skills[:8])}）</job_title>\n"
        f"<candidate_summary>{resume.summary}；核心项目：{[p.name for p in resume.projects]}</candidate_summary>\n"
        + (f"{calibration_memory}\n" if calibration_memory else "")
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{msg}\n</latest_candidate_answer>\n"
        f"当前第 {turn_index}/{max_turns} 轮（{phase_desc}），同话题已连续追问 {consecutive_probes} 次。"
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
    """Deterministic Harness guardrail over LLM routing decisions."""
    started = time.perf_counter()
    analysis = AnswerAnalysis.model_validate(state["analysis"])
    turn_index = int(state.get("turn_index", 1))
    max_turns = int(state.get("max_turns", 10))
    consecutive_probes = int(state.get("consecutive_probes", 0))
    topic_index = int(state.get("topic_index", 0))
    tech_start = _compute_tech_phase_start(max_turns)

    action = analysis.recommended_action
    override_note = ""

    if turn_index >= max_turns:
        action = "wrap_up"
        override_note = f"已达最大轮次 {max_turns}，路由强制收尾"
    elif turn_index >= tech_start:
        tech_q_num = turn_index - tech_start + 1
        tech_q_total = max(1, max_turns - tech_start)
        action = "tech_basics"
        override_note = (
            f"第一阶段初面交流已完成，进入第二阶段「JD 核心技术点试探」（第 {tech_q_num}/{tech_q_total} 题）"
            if tech_q_num == 1
            else f"继续第二阶段「JD 核心技术点试探」（第 {tech_q_num}/{tech_q_total} 题）"
        )
    elif action == "pressure_verify":
        # First-round AI screening never runs stress tests: smoothly route to next_topic
        action = "next_topic"
        override_note = "初面不做压力测试，自然推进到下一个初面交流话题"
    elif action == "tech_basics":
        action = "next_topic"
        override_note = "仍在第一阶段项目与初面摸底中，继续轻松交流"
    elif action == "follow_up_probe" and consecutive_probes >= 1:
        action = "next_topic"
        override_note = "同一话题已追问过 1 次，保持轻松初面节奏切入下一话题"

    if action in {"follow_up_probe", "pressure_verify"}:
        next_probes = consecutive_probes + 1
        next_topic_idx = topic_index
    elif action in {"next_topic", "tech_basics"}:
        next_probes = 0
        next_topic_idx = topic_index + 1
    else:
        next_probes = 0
        next_topic_idx = topic_index

    updated_analysis = analysis.model_copy(
        update={
            "recommended_action": action,
            "strategy_reason": f"{analysis.strategy_reason}" + (f"（{override_note}）" if override_note else ""),
        }
    )

    trace = HarnessStepTrace(
        node=f"interview_strategy_router_t{turn_index}",
        status="success",
        latency_ms=max(2, int((time.perf_counter() - started) * 1000)),
        retries=0,
        detail=f"决策动作={action} | 回应切题={analysis.relevance_score} 清晰度={analysis.clarity_score} 扎实度={analysis.depth_score}",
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
    max_turns = int(state.get("max_turns", 10))
    topic_index = int(state.get("topic_index", 0))
    action = analysis.recommended_action
    tech_start = _compute_tech_phase_start(max_turns)

    calibration_memory = state.get("calibration_memory") or ""
    gap_hint_line = (
        f"可顺势了解的一个切入点（选 1 个大方向即可，不要抠琐碎参数）：{analysis.detected_gaps[:1]}\n"
        if action in {"follow_up_probe", "pressure_verify"} and analysis.detected_gaps
        else ""
    )

    # Prioritize the JD's own core must-have skills & domain keywords first for Phase 2 tech probing!
    jd_core_points = list(dict.fromkeys([*(jd.must_have_skills or []), *(jd.domain_keywords or [])]))[:8]
    merged_skills = list(dict.fromkeys([*jd_core_points, *(resume.skills or [])]))[:10]
    skills_str = "、".join(merged_skills) or "LangGraph、RAG、Python、FastAPI、Prompt工程"
    if action == "tech_basics":
        tech_q_num = max(1, turn_index - tech_start + 1)
        tech_q_total = max(1, max_turns - tech_start)
        hr_framing = (
            "（你作为 HRBP，用亲和自然的口吻帮技术团队摸一下底，如『帮研发同事顺便了解一下』，对方不熟也没关系、绝不施压）"
            if persona_id == "warm_hr"
            else "（保持初面友好摸底的口吻，试探是否基本了解即可，绝不做压力测试）"
        )
        if tech_q_num == 1:
            phase_instruction = (
                f"【阶段切换：进入第二阶段 · 岗位 JD 核心关键点试探（第 1/{tech_q_total} 题）】{hr_framing}\n"
                f"先自然过渡一句（如「项目经历和协作这块我了解得差不多了，接下来针对我们这个岗位的几个核心要求，轻松聊几道基础技术题看看你的了解情况」），"
                f"再优先从本岗位 JD 核心要求（{skills_str}）里挑 **1 个关键技术/概念** 温和提问"
                f"（例如「我看岗位核心要求里用到了 LangGraph，你平时有了解过吗？能简单介绍一下它主要用来做什么吗？」），45-90字、绝不重复前文。"
            )
        else:
            phase_instruction = (
                f"【第二阶段 · 岗位 JD 核心关键点试探（第 {tech_q_num}/{tech_q_total} 题）】{hr_framing}\n"
                f"先友好回应候选人上一题的说法（即便对方说不太熟也温和接住），再从岗位 JD 核心要求（{skills_str}）中换 **1 个前面没问过的关键技术/知识点** 轻松提问"
                f"（试探是否了解概念和基本用途，不考偏难题、不施压），45-90字、一次只问 1 题。"
            )
    elif action == "wrap_up":
        phase_instruction = "【收尾阶段】感谢候选人参加本次初面交流，语气真诚友好，告知接下来会整理初面评估反馈给招聘团队。"
    else:
        phase_instruction = (
            f"【第一阶段 · 项目经历与初面摸底（第 {turn_index + 1}/{tech_start} 轮）】\n"
            f"轻松聊初面最需要摸清的事情：项目职责、踩过什么坑、平时和团队怎么沟通配合、为什么考虑这个机会或对岗位的期待（45-90字，不做压力测试，暂不进入纯技术概念题）。"
        )

    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>{jd.title}，核心方向：{', '.join(jd.must_have_skills[:8])}</job_description>\n"
        f"<candidate_resume>{resume.summary}；核心项目：{[p.name for p in resume.projects[:3]]}；技术栈：{', '.join(resume.skills[:10])}</candidate_resume>\n\n"
        + (f"{calibration_memory}\n\n" if calibration_memory else "")
        + f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{state['candidate_message']}\n</latest_candidate_answer>\n\n"
        f"<strategy_instruction>\n"
        f"本轮动作：{action}\n"
        f"前端策略标签固定为：{STRATEGY_LABELS.get(action, action)}\n"
        f"{gap_hint_line}"
        f"{phase_instruction}\n"
        f"策略理由：{analysis.strategy_reason}\n"
        f"</strategy_instruction>\n"
        "请像真人面试官一样自然承接候选人刚说的内容，再提出 1 个轻松好接话的主干问题（55-110字）。"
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
        ),
        temperature=0.5,
    )
    # Normalize label for clean UI consistency
    reply.strategy_used = action
    reply.strategy_label = STRATEGY_LABELS.get(action, reply.strategy_label)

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
