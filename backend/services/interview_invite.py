"""Standalone Candidate AI First-Round Interview Invite & Public Portal Service (Plan A).

Flow:
1. HR clicks "发起 AI 初面邀请" (in Feishu Screening Card OR Web UI).
2. System creates a token-scoped `InterviewSession` (192-bit URL-safe `invite_token`) and returns
   an isolated candidate link (`/?invite=<token>`) plus copy-ready invitation text.
3. Candidate opens the link in any browser -> sees ONLY the friendly 11-turn 5-stage AI Interviewer
   (voice TTS + voice STT + text) with ZERO access to HR admin data, scores, hints, or reports.
4. Upon completion, the system automatically generates the 5-dimension report, pushes the interactive
   report card (with a 1-click "预约复试飞书会议" button!) to HR's Feishu DM, and syncs Bitable.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.interview_graph import (
    generate_final_interview_report,
    generate_second_round_questions_from_interview,
    run_interview_turn,
    should_generate_second_round_questions,
)
from backend.agents.local_intelligence import demo_opening_turn
from backend.core.config import settings
from backend.models.orm import Candidate, InterviewSession, JobDescription
from backend.models.schemas import HarnessStepTrace, ParsedJD, ParsedResume
from backend.prompts.templates import INTERVIEWER_PERSONAS
from backend.services.flywheel import build_calibration_memory_xml
from backend.services.workbook import (
    compute_effective_max_turns,
    normalize_workbook_questions,
    select_workbook_question_for_stage,
)


def _resolve_invite_base_url(override_base: str = "") -> str:
    base = (override_base or settings.public_base_url or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{settings.app_host}:{settings.app_port}"
    return base


def _friendly_candidate_stage_label(raw_label: str) -> str:
    """Present clean, reassuring stage pills to the candidate without exposing internal routing jargon."""
    lbl = (raw_label or "").strip()
    if "自我介绍" in lbl:
        return "自我介绍"
    if "最近项目" in lbl:
        return "项目概述"
    if "项目追问" in lbl:
        return "项目深入交流"
    if "JD必备技能" in lbl or "技能" in lbl:
        return "岗位技能交流"
    if "细节核实" in lbl or "矛盾" in lbl or "澄清" in lbl:
        return "细节确认"
    if "协作" in lbl or "意向" in lbl:
        return "协作与求职意向"
    if "收尾" in lbl:
        return "初面完成"
    return "初面交流"


def build_candidate_ai_invitation_text(
    *,
    candidate_name: str,
    jd_title: str,
    invite_url: str,
    persona_name: str = "林婉",
    max_turns: int = 11,
) -> str:
    return (
        f"【AI 初面邀请】{candidate_name} 您好！诚邀您参加「{jd_title}」线上 AI 初面（由 {persona_name} 主持，共 {max_turns} 轮轻松问答，预计 10–15 分钟，支持语音或文字作答）。\n"
        f"• 专属初面链接：{invite_url}\n"
        f"• 交流环节：自我介绍 → 最近项目交流 → 岗位相关技能问答 → 协作与意向沟通\n"
        f"请在安静环境下使用电脑或手机浏览器直接打开链接即可开始，期待与您交流！"
    )


def serialize_public_interview_session(
    session: InterviewSession,
    jd: JobDescription | None,
) -> dict[str, Any]:
    """Strictly sanitized candidate-facing interview state (ZERO internal scores, hints, or reports)."""
    persona = INTERVIEWER_PERSONAS.get(session.persona_id)
    raw_transcript = json.loads(session.transcript_json or "[]")
    safe_transcript = [
        {
            "role": m.get("role", "interviewer"),
            "turn": int(m.get("turn", 0)),
            "content": str(m.get("content") or ""),
            "stage_label": _friendly_candidate_stage_label(str(m.get("strategy_label") or ""))
            if m.get("role") == "interviewer"
            else "",
            "timestamp": m.get("timestamp", ""),
        }
        for m in raw_transcript
    ]
    return {
        "invite_token": session.invite_token,
        "candidate_name": session.candidate_name,
        "jd_title": jd.title if jd else "",
        "jd_department": jd.department if jd else "",
        "persona_id": session.persona_id,
        "persona_name": persona.name if persona else session.persona_name,
        "persona_title": persona.title if persona else "招聘初面面试官",
        "status": session.status,
        "current_turn": session.current_turn,
        "max_turns": session.max_turns,
        "transcript": safe_transcript,
    }


def create_candidate_ai_invite(
    db: Session,
    *,
    candidate_id: str,
    persona_id: str = "warm_hr",
    max_turns: int = 11,
    force_new: bool = False,
    notify_feishu_chat: bool = False,
    chat_id: str = "",
    public_base_url: str = "",
) -> dict[str, Any]:
    """Create (or reuse active) token-scoped AI First-Round Interview session & return invite link + script."""
    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        return {"ok": False, "error": "候选人不存在"}
    jd = db.query(JobDescription).filter(JobDescription.id == cand.jd_id).first()
    if not jd:
        return {"ok": False, "error": "关联岗位 JD 不存在"}

    eff_persona_id = persona_id if persona_id in INTERVIEWER_PERSONAS else "warm_hr"
    persona = INTERVIEWER_PERSONAS[eff_persona_id]
    base_url = _resolve_invite_base_url(public_base_url)

    session: InterviewSession | None = None
    reused = False
    if not force_new:
        session = (
            db.query(InterviewSession)
            .filter(
                InterviewSession.candidate_id == cand.id,
                InterviewSession.status == "active",
                InterviewSession.invite_token != "",
            )
            .order_by(InterviewSession.created_at.desc())
            .first()
        )
        if session:
            reused = True

    if session is None:
        parsed_jd = ParsedJD.model_validate(json.loads(jd.parsed_json or "{}"))
        parsed_resume = ParsedResume.model_validate(json.loads(cand.parsed_json or "{}"))
        calibration_memory, _, flywheel_meta = build_calibration_memory_xml(db, jd.id)
        workbook_questions = normalize_workbook_questions(cand.questions_json)
        eff_max_turns = compute_effective_max_turns(workbook_questions, max_turns)
        # Stage-1 self-intro greeting is generated instantaneously via persona template (preserving any
        # HR/Tech custom `intro` must-ask question), avoiding a ~4s blocking LLM wait when HR clicks
        # "发起 AI 初面". All candidate Q&A turns and final evaluation still run full live LLM!
        custom_qs = [q for q in workbook_questions if q.get("source") == "custom"]
        intro_q = select_workbook_question_for_stage(custom_qs, stage="intro", stage_idx=1) if custom_qs else None
        opening = demo_opening_turn(parsed_jd, parsed_resume, eff_persona_id, workbook_question=intro_q)
        trace = HarnessStepTrace(
            node="interview_init_persona",
            status="success",
            latency_ms=2,
            retries=0,
            detail=(
                f"已极速初始化「{persona.name}」人设开场白"
                + (f" | ★ 执行开场必问 Q{intro_q['id']}" if intro_q else "")
            ),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        init_traces = [trace.model_dump()]
        if flywheel_meta.get("active"):
            init_traces.insert(
                0,
                HarnessStepTrace(
                    node="flywheel_interview_memory",
                    status="success",
                    latency_ms=2,
                    retries=0,
                    detail="已注入本岗位团队用人偏好记忆",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ).model_dump(),
            )
        transcript = [
            {
                "role": "interviewer",
                "turn": 0,
                "content": opening.reply_text,
                "strategy_used": opening.strategy_used,
                "strategy_label": opening.strategy_label,
                "strategy_reason": opening.strategy_reason,
                "topic_covered": opening.topic_covered,
                "suggested_candidate_hints": opening.suggested_candidate_hints,
                "workbook_question_id": opening.workbook_question_id,
                "workbook_question_source": opening.workbook_question_source,
                "workbook_question_added_by": opening.workbook_question_added_by,
                "workbook_question_text": opening.workbook_question_text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ]
        state = {
            "consecutive_probes": 0,
            "topic_index": 0,
            "turn_analyses": [],
            "flywheel_active": bool(flywheel_meta.get("active")),
            "flywheel_signals": int(flywheel_meta.get("signal_count", 0)),
            "workbook_loaded_count": len(workbook_questions),
            "channel": "candidate_portal",
        }
        session = InterviewSession(
            invite_token=secrets.token_urlsafe(24),
            jd_id=jd.id,
            candidate_id=cand.id,
            candidate_name=cand.name,
            persona_id=persona.id,
            persona_name=persona.name,
            status="active",
            current_turn=0,
            max_turns=eff_max_turns,
            transcript_json=json.dumps(transcript, ensure_ascii=False),
            state_json=json.dumps(state, ensure_ascii=False),
            harness_trace_json=json.dumps(init_traces, ensure_ascii=False),
        )
        db.add(session)
        if cand.pipeline_status in ("screened", "advance_interview", "talent_pool"):
            cand.pipeline_status = "interviewing"
            cand.last_contacted_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(session)
        db.refresh(cand)

        from backend.services.feishu import schedule_live_bitable_upsert

        schedule_live_bitable_upsert([cand.id], reason="发出AI初面邀请")

    invite_url = f"{base_url}/?invite={session.invite_token}"
    invitation_text = build_candidate_ai_invitation_text(
        candidate_name=cand.name,
        jd_title=jd.title,
        invite_url=invite_url,
        persona_name=persona.name.split("·")[0].strip(),
        max_turns=session.max_turns,
    )

    feishu_card_sent = False
    target_chat = (chat_id or settings.feishu_default_chat_id or "").strip()
    if notify_feishu_chat and settings.is_feishu_app_configured and target_chat:
        try:
            from backend.services.feishu import build_ai_interview_invite_card, send_im_message

            card = build_ai_interview_invite_card(
                cand,
                jd,
                session=session,
                invite_url=invite_url,
                invitation_text=invitation_text,
            )
            send_res = send_im_message(target_chat, card=card)
            feishu_card_sent = bool(send_res.get("ok"))
        except Exception:
            feishu_card_sent = False

    return {
        "ok": True,
        "reused": reused,
        "session_id": session.id,
        "invite_token": session.invite_token,
        "invite_url": invite_url,
        "invitation_text": invitation_text,
        "persona_id": session.persona_id,
        "persona_name": session.persona_name,
        "max_turns": session.max_turns,
        "candidate_id": cand.id,
        "candidate_name": cand.name,
        "jd_title": jd.title,
        "feishu_card_sent": feishu_card_sent,
    }


def _auto_deliver_completed_interview_to_hr(
    db: Session,
    session: InterviewSession,
    cand: Candidate,
    jd: JobDescription,
    report_dict: dict[str, Any],
) -> None:
    """When candidate completes standalone AI interview, auto-generate 2nd-round human interview questions (when recommended),
    create full transcript + 2nd-round guide Cloud Doc, push 5-dim card to HR DM & sync Bitable."""
    from backend.services.feishu import (
        build_interview_report_card,
        create_feishu_transcript_doc_via_openapi,
        ensure_candidate_feishu_resume_url,
        push_interactive_card,
        schedule_live_bitable_upsert,
    )

    def _run_delivery(work_db: Session, sess_id: str, cand_id: str, jd_id: str, rep_data: dict[str, Any]) -> None:
        s_obj = work_db.query(InterviewSession).filter(InterviewSession.id == sess_id).first()
        c_obj = work_db.query(Candidate).filter(Candidate.id == cand_id).first()
        j_obj = work_db.query(JobDescription).filter(JobDescription.id == jd_id).first()
        if not s_obj or not c_obj or not j_obj:
            return

        # 1. If Round-1 AI interview recommends moving forward to human 2nd round, auto-generate 10 targeted 2nd-round questions!
        st = json.loads(s_obj.state_json or "{}")
        if should_generate_second_round_questions(rep_data) and not st.get("second_round_questions"):
            try:
                cal_mem, _, _ = build_calibration_memory_xml(work_db, j_obj.id)
                r2_qs, r2_trace = generate_second_round_questions_from_interview(
                    jd=ParsedJD.model_validate(json.loads(j_obj.parsed_json or "{}")),
                    resume=ParsedResume.model_validate(json.loads(c_obj.parsed_json or "{}")),
                    report=rep_data,
                    transcript=json.loads(s_obj.transcript_json or "[]"),
                    calibration_memory=cal_mem,
                )
                st["second_round_questions"] = r2_qs
                trs = json.loads(s_obj.harness_trace_json or "[]")
                trs.append(r2_trace.model_dump())
                s_obj.state_json = json.dumps(st, ensure_ascii=False)
                s_obj.harness_trace_json = json.dumps(trs, ensure_ascii=False)
                work_db.commit()
                work_db.refresh(s_obj)
            except Exception:
                pass

        if settings.is_feishu_app_configured:
            try:
                ensure_candidate_feishu_resume_url(work_db, c_obj)
                if not (getattr(s_obj, "transcript_doc_url", "") or "").strip():
                    create_feishu_transcript_doc_via_openapi(
                        work_db,
                        session=s_obj,
                        candidate=c_obj,
                        jd=j_obj,
                        sync_bitable=False,
                    )
            except Exception:
                pass

        schedule_live_bitable_upsert([c_obj.id], reason="候选人完成AI初面")
        if settings.is_feishu_app_configured and settings.feishu_default_chat_id.strip():
            try:
                has_tx_doc = bool((getattr(s_obj, "transcript_doc_url", "") or "").strip())
                r2_cnt = len(st.get("second_round_questions") or [])
                r2_part = f"与 **{r2_cnt} 道基于一轮表现生成的真人复试建议题**" if r2_cnt else ""
                note = (
                    f"🎉 **候选人已完成独立 AI 初面并自动提交**，已自动生成 **5 维评估报告**、**完整面试文字稿云文档**{r2_part}，可直接查阅或一键推进复试约面。"
                    if has_tx_doc
                    else f"🎉 **候选人已完成独立 AI 初面并自动提交**，下方已生成 5 维评估报告{r2_part}，可直接推进复试并一键预约飞书视频会议。"
                )
                card_payload = build_interview_report_card(
                    s_obj,
                    c_obj,
                    j_obj,
                    rep_data,
                    operator_note=note,
                )
                is_complete = rep_data.get("coverage_status") == "complete"
                title = (
                    f"AI 初面完成回传 · {c_obj.name}（{s_obj.overall_score:.1f} / 10）"
                    if is_complete
                    else f"AI 初面提前结束 · {c_obj.name}（证据不足）"
                )
                push_interactive_card(
                    work_db,
                    event_type="interview_card",
                    title=title,
                    candidate_id=c_obj.id,
                    session_id=s_obj.id,
                    payload=card_payload,
                )
            except Exception:
                pass

    # In Live LLM mode, run 2nd-round question generation + Cloud Doc + Feishu Card push in a background thread
    # so the candidate gets an instant thank-you confirmation without waiting ~20s!
    if settings.is_llm_configured:
        import threading
        from backend.core import database as db_module

        def _bg() -> None:
            with db_module.SessionLocal() as bg_db:
                _run_delivery(bg_db, session.id, cand.id, jd.id, dict(report_dict))

        threading.Thread(target=_bg, daemon=True).start()
    else:
        _run_delivery(db, session.id, cand.id, jd.id, report_dict)


def process_public_candidate_turn(
    db: Session,
    *,
    invite_token: str,
    message: str,
) -> dict[str, Any]:
    """Process one candidate answer on the isolated public portal; auto-completes & notifies HR on final turn."""
    session = db.query(InterviewSession).filter(InterviewSession.invite_token == invite_token).first()
    if not session:
        return {"ok": False, "status_code": 404, "error": "面试邀请链接无效或已失效"}
    if session.status == "completed":
        return {"ok": False, "status_code": 400, "error": "您已完成本次 AI 初面，无需重复提交"}

    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        return {"ok": False, "status_code": 404, "error": "关联岗位或候选人信息缺失"}

    transcript: list[dict[str, Any]] = json.loads(session.transcript_json or "[]")
    state: dict[str, Any] = json.loads(session.state_json or "{}")
    traces: list[dict[str, Any]] = json.loads(session.harness_trace_json or "[]")
    eval_data = json.loads(cand.evaluation_json or "{}")
    calibration_memory, _, flywheel_meta = build_calibration_memory_xml(db, jd.id)

    next_turn = session.current_turn + 1
    transcript.append(
        {
            "role": "candidate",
            "turn": next_turn,
            "content": message.strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    turn_result = run_interview_turn(
        persona_id=session.persona_id,
        parsed_jd=json.loads(jd.parsed_json or "{}"),
        parsed_resume=json.loads(cand.parsed_json or "{}"),
        screening_red_flags=eval_data.get("red_flags", []),
        workbook_questions=normalize_workbook_questions(cand.questions_json),
        transcript=transcript,
        candidate_message=message.strip(),
        turn_index=next_turn,
        max_turns=session.max_turns,
        consecutive_probes=int(state.get("consecutive_probes", 0)),
        topic_index=int(state.get("topic_index", 0)),
        clarification_count=int(state.get("clarification_count", 0)),
        consecutive_clarifications=int(state.get("consecutive_clarifications", 0)),
        calibration_memory=calibration_memory,
        flywheel_meta=flywheel_meta,
    )

    analysis = turn_result["analysis"]
    reply = turn_result["reply"]
    traces.extend(turn_result.get("traces", []))

    transcript.append(
        {
            "role": "interviewer",
            "turn": next_turn,
            "content": reply["reply_text"],
            "strategy_used": reply["strategy_used"],
            "strategy_label": reply["strategy_label"],
            "strategy_reason": reply.get("strategy_reason", ""),
            "topic_covered": reply.get("topic_covered", ""),
            "suggested_candidate_hints": reply.get("suggested_candidate_hints", []),
            "workbook_question_id": reply.get("workbook_question_id"),
            "workbook_question_source": reply.get("workbook_question_source", ""),
            "workbook_question_added_by": reply.get("workbook_question_added_by", ""),
            "workbook_question_text": reply.get("workbook_question_text", ""),
            "anomaly_type": reply.get("anomaly_type", ""),
            "anomaly_evidence": reply.get("anomaly_evidence", ""),
            "analysis_snapshot": analysis,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    turn_analyses = list(state.get("turn_analyses", [])) + [analysis]
    state["consecutive_probes"] = turn_result.get("consecutive_probes", 0)
    state["topic_index"] = turn_result.get("topic_index", 0)
    state["clarification_count"] = int(turn_result.get("clarification_count", state.get("clarification_count", 0)))
    state["consecutive_clarifications"] = int(turn_result.get("consecutive_clarifications", 0))
    state["turn_analyses"] = turn_analyses
    state["flywheel_active"] = bool(flywheel_meta.get("active"))
    state["flywheel_signals"] = int(flywheel_meta.get("signal_count", 0))

    max_turns_delta = int(turn_result.get("max_turns_delta", 0))
    if max_turns_delta > 0 and session.max_turns < 14:
        session.max_turns = min(14, session.max_turns + max_turns_delta)

    session.current_turn = next_turn
    session.transcript_json = json.dumps(transcript, ensure_ascii=False)
    session.state_json = json.dumps(state, ensure_ascii=False)
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    completed_report_dict: dict[str, Any] | None = None
    if reply["strategy_used"] == "wrap_up":
        report, rep_trace = generate_final_interview_report(
            jd=ParsedJD.model_validate(json.loads(jd.parsed_json or "{}")),
            resume=ParsedResume.model_validate(json.loads(cand.parsed_json or "{}")),
            persona_id=session.persona_id,
            transcript=transcript,
            turn_analyses=turn_analyses,
        )
        traces.append(rep_trace.model_dump())
        completed_report_dict = report.model_dump()
        session.status = "completed"
        session.completed_at = datetime.now(timezone.utc)
        session.report_json = json.dumps(completed_report_dict, ensure_ascii=False)
        session.overall_score = report.overall_score
        session.recommendation = report.hiring_recommendation
        session.harness_trace_json = json.dumps(traces, ensure_ascii=False)

    db.commit()
    db.refresh(session)

    if completed_report_dict is not None:
        _auto_deliver_completed_interview_to_hr(db, session, cand, jd, completed_report_dict)

    return {
        "ok": True,
        "session": serialize_public_interview_session(session, jd),
        "completed": session.status == "completed",
    }


def finish_public_candidate_interview(db: Session, *, invite_token: str) -> dict[str, Any]:
    """Allow candidate to submit & finish early (requires >=1 answer); compiles report & notifies HR."""
    session = db.query(InterviewSession).filter(InterviewSession.invite_token == invite_token).first()
    if not session:
        return {"ok": False, "status_code": 404, "error": "面试邀请链接无效或已失效"}
    jd = db.query(JobDescription).filter(JobDescription.id == session.jd_id).first()
    cand = db.query(Candidate).filter(Candidate.id == session.candidate_id).first()
    if not jd or not cand:
        return {"ok": False, "status_code": 404, "error": "关联岗位或候选人信息缺失"}

    if session.status == "completed":
        return {"ok": True, "session": serialize_public_interview_session(session, jd), "completed": True}
    if session.current_turn < 1:
        return {"ok": False, "status_code": 400, "error": "请至少完成第 1 轮自我介绍后再提交结束"}

    transcript = json.loads(session.transcript_json or "[]")
    state = json.loads(session.state_json or "{}")
    traces = json.loads(session.harness_trace_json or "[]")
    report, rep_trace = generate_final_interview_report(
        jd=ParsedJD.model_validate(json.loads(jd.parsed_json or "{}")),
        resume=ParsedResume.model_validate(json.loads(cand.parsed_json or "{}")),
        persona_id=session.persona_id,
        transcript=transcript,
        turn_analyses=state.get("turn_analyses", []),
    )
    traces.append(rep_trace.model_dump())
    report_dict = report.model_dump()

    session.status = "completed"
    session.completed_at = datetime.now(timezone.utc)
    session.report_json = json.dumps(report_dict, ensure_ascii=False)
    session.overall_score = report.overall_score
    session.recommendation = report.hiring_recommendation
    session.harness_trace_json = json.dumps(traces, ensure_ascii=False)
    db.commit()
    db.refresh(session)

    _auto_deliver_completed_interview_to_hr(db, session, cand, jd, report_dict)
    return {
        "ok": True,
        "session": serialize_public_interview_session(session, jd),
        "completed": True,
    }
