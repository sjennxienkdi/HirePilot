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
    analysis: dict[str, Any]
    reply: dict[str, Any]
    traces: list[dict[str, Any]]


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
) -> tuple[InterviewTurnResponse, HarnessStepTrace]:
    persona = INTERVIEWER_PERSONAS[persona_id]
    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>\n{json.dumps(jd.model_dump(), ensure_ascii=False)}\n</job_description>\n\n"
        f"<candidate_resume>\n{json.dumps(resume.model_dump(), ensure_ascii=False)}\n</candidate_resume>\n\n"
        "请生成自然、贴合人设的面试开场白并直接切入第一个锚定候选人简历代表项目的核心问题。"
        "strategy_used 固定为 \"opening\"，strategy_label 固定为 \"🎯 定制开场 · 简历锚定\"。"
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
    max_turns = int(state.get("max_turns", 6))
    consecutive_probes = int(state.get("consecutive_probes", 0))

    user_prompt = (
        f"<job_title>{jd.title}（必备技能：{', '.join(jd.must_have_skills[:8])}）</job_title>\n"
        f"<candidate_summary>{resume.summary}；核心项目：{[p.name for p in resume.projects]}</candidate_summary>\n"
        f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{msg}\n</latest_candidate_answer>\n"
        f"当前第 {turn_index}/{max_turns} 轮，同话题已连续追问 {consecutive_probes} 次。"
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
    max_turns = int(state.get("max_turns", 6))
    consecutive_probes = int(state.get("consecutive_probes", 0))
    topic_index = int(state.get("topic_index", 0))

    action = analysis.recommended_action
    override_note = ""

    if turn_index >= max_turns:
        action = "wrap_up"
        override_note = f"已达最大轮次 {max_turns}，路由强制收尾"
    elif action in {"follow_up_probe", "pressure_verify"} and consecutive_probes >= 2:
        action = "next_topic"
        override_note = "同一话题连续追问已达上限(2次)，防死循环切换下一维度"

    if action in {"follow_up_probe", "pressure_verify"}:
        next_probes = consecutive_probes + 1
        next_topic_idx = topic_index
    elif action == "next_topic":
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
        detail=f"决策动作={action} | 清晰度={analysis.clarity_score} 深度={analysis.depth_score} STAR={analysis.star_completeness}",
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
    topic_index = int(state.get("topic_index", 0))
    action = analysis.recommended_action

    user_prompt = (
        f"<interviewer_persona>\n{persona.name} ({persona.title})\n{persona.system_instruction}\n</interviewer_persona>\n\n"
        f"<job_description>{jd.title}，必备技能：{', '.join(jd.must_have_skills[:8])}</job_description>\n"
        f"<candidate_resume>{resume.summary}；项目：{[p.name for p in resume.projects]}；风险点：{state.get('screening_red_flags', [])}</candidate_resume>\n\n"
        f"<conversation_history>\n{_format_transcript(transcript)}\n</conversation_history>\n"
        f"<latest_candidate_answer>\n{state['candidate_message']}\n</latest_candidate_answer>\n\n"
        f"<strategy_instruction>\n"
        f"本轮必须执行的动作：{action}\n"
        f"前端策略标签固定为：{STRATEGY_LABELS.get(action, action)}\n"
        f"分析引擎诊断缺口：{analysis.detected_gaps}\n"
        f"策略理由：{analysis.strategy_reason}\n"
        f"</strategy_instruction>\n"
        "请基于对话记忆自然回应候选人刚说的内容，并精准执行上述追问或切题指令。"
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
    return llm_gateway.invoke_structured(
        node_name="interview_report_generator",
        schema_cls=InterviewEvaluationReport,
        system_prompt=PROMPTS["interview_report"]["system"],
        user_prompt=user_prompt,
        demo_builder=lambda: demo_generate_report(jd, resume, persona_id, transcript, turn_analyses),
        temperature=0.2,
    )
