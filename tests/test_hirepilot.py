"""Comprehensive automated test suite for HirePilot AI.

Covers:
1. Real-world document extraction (6 real-derived PDF/DOCX resumes, watermark stripping,
   visual coordinate ordering, invalid/empty/scanned file guardrails)
2. Agent Harness Governance (JSON extraction, Evidence Grounding, Deterministic Score Calibration)
3. Scenario 1: 4 real enterprise JDs + 6 reference resumes, >=10 customized questions, Critic reflection trace
4. Cross-domain discrimination test (same AI engineer scores High on DingTalk Harness JD vs Low on Design-Industry PM JD)
5. Vector Store semantic search & RAG recall
6. Scenario 2: Multi-turn adaptive Mock Interviewer (vague -> follow-up probe, detailed -> verify/next, report)
7. Bonus: Feishu Interactive Card push, Bitable sync, url_verification challenge, card callback status update, ChatOps
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.document_parser import DocumentParseError, _normalize_text, extract_document
from backend.harness.grounding import calibrate_evaluation, verify_quote_against_source
from backend.harness.llm_gateway import extract_json_payload
from backend.main import app
from backend.models.schemas import DimensionScore, RawMatchingEvaluation, RedFlagItem
from backend.services.sample_data import SAMPLE_JDS, ensure_sample_files_generated


@pytest.fixture(scope="module")
def client():
    from backend.core.config import settings

    prev_demo = settings.demo_mode
    settings.demo_mode = True
    try:
        with TestClient(app) as c:
            yield c
    finally:
        settings.demo_mode = prev_demo


def test_document_parser_pdf_docx_watermarks_and_guardrails():
    files = ensure_sample_files_generated()
    assert len(files) == 6

    for f in files:
        doc = extract_document(f["filename"], Path(f["path"]).read_bytes())
        assert doc.char_count > 600
        assert doc.page_count >= 1

    # Watermark & CJK spaced form-label normalization
    dirty = "试用水印\n姓    名：黄骥峥\nE m a i l：test@example.com\n年  龄：26岁"
    cleaned = _normalize_text(dirty)
    assert "试用水印" not in cleaned
    assert "姓名：黄骥峥" in cleaned
    assert "Email：test@example.com" in cleaned
    assert "年龄：26岁" in cleaned

    # Guardrails
    with pytest.raises(DocumentParseError):
        extract_document("malicious.exe", b"MZ\x90\x00")
    with pytest.raises(DocumentParseError):
        extract_document("empty.txt", b"")
    with pytest.raises(DocumentParseError):
        extract_document("tiny.txt", "你好".encode("utf-8"))


def test_harness_json_extraction_and_grounding_calibrator():
    fenced = "好的，结果如下：\n```json\n{\"score\": 92, \"ok\": true}\n```\n祝好！"
    parsed = json.loads(extract_json_payload(fenced))
    assert parsed == {"score": 92, "ok": True}

    source = "确立语义判断交给模型，切块、计算、校验与写回全部由确定性代码完成的架构原则，单份标书制作缩短至 1 小时以内。"
    assert verify_quote_against_source("语义判断交给模型，切块、计算、校验与写回全部由确定性代码完成", source) == "verified"
    assert verify_quote_against_source("完全捏造的一段不存在于简历的经历", source) == "unverified"

    raw = RawMatchingEvaluation(
        dimensions=[
            DimensionScore(dimension="核心技能匹配", weight=0.30, score=92, reasoning="好", evidence_quote="语义判断交给模型"),
            DimensionScore(dimension="项目深度与含金量", weight=0.25, score=90, reasoning="好", evidence_quote="单份标书制作缩短至 1 小时以内"),
            DimensionScore(dimension="工作经验契合度", weight=0.20, score=86, reasoning="好", evidence_quote="校验与写回全部由确定性代码完成"),
            DimensionScore(dimension="教育与基础素质", weight=0.10, score=88, reasoning="好", evidence_quote="确立语义判断交给模型"),
            DimensionScore(dimension="加分项与成长潜力", weight=0.15, score=85, reasoning="好", evidence_quote="切块、计算、校验与写回"),
        ],
        matched_skills=["LangGraph", "Harness"],
        missing_skills=[],
        strengths=["确定性工程架构突出"],
        red_flags=[RedFlagItem(severity="low", category="测试项", description="低风险", evidence_quote="语义判断交给模型")],
        detailed_rationale="综合表现优秀。",
    )
    cal, meta = calibrate_evaluation(raw, source, semantic_similarity=86.0)
    assert cal.overall_score >= 82.0
    assert cal.should_advance is True
    assert cal.grounding_rate == 1.0
    assert meta["bias_guardrail_passed"] is True


def test_full_end_to_end_real_jds_resumes_interview_and_feishu(client: TestClient):
    # 1. Health check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Load 4 real JDs + screen 6 real reference resumes on primary DingTalk Harness JD
    r_seed = client.post("/api/demo/load-samples")
    assert r_seed.status_code == 200
    seed_data = r_seed.json()
    assert seed_data["ok"] is True
    assert seed_data["jds_loaded"] == len(SAMPLE_JDS) == 4
    cands = seed_data["candidates"]
    assert len(cands) == 6

    top_cand = cands[0]
    assert top_cand["overall_score"] >= 78.0
    assert len(top_cand["questions"]) >= 10
    assert top_cand["grounding_rate"] >= 0.8
    trace_nodes = [t["node"] for t in top_cand["harness_trace"]]
    assert any("critic_reflect" in n for n in trace_nodes)
    assert any("grounding_calibrator" in n for n in trace_nodes)

    # 3. Cross-domain discrimination test: re-screen same 6 engineers against Design-Industry AI Agent PM JD!
    all_jds = client.get("/api/jds").json()["items"]
    design_pm_jd = next(j for j in all_jds if "产品经理" in j["title"])
    rescreen_pm = client.post("/api/screening/rescreen-samples", data={"jd_id": design_pm_jd["id"]})
    assert rescreen_pm.status_code == 200
    pm_cands = rescreen_pm.json()["candidates"]
    assert len(pm_cands) == 6
    # Pure tech engineers MUST score significantly lower on Design-Industry PM JD & flag domain mismatch!
    assert pm_cands[0]["overall_score"] < top_cand["overall_score"] - 15.0
    assert any("错配" in rf["category"] for rf in pm_cands[0]["evaluation"]["red_flags"])

    # Verify Markdown question export
    exp = client.get(f"/api/candidates/{top_cand['id']}/questions/export")
    assert exp.status_code == 200
    assert "Q10." in exp.text

    # 4. Verify Vector Semantic Search across indexed candidates
    vs = client.post("/api/vector/search", json={"query": "标书 确定性代码 溯源硬闸门 LangGraph", "top_k": 3})
    assert vs.status_code == 200
    assert vs.json()["results"][0]["name"] == "黄骥峥"

    # 5. Scenario 2: Multi-turn AI Mock Interview with dynamic follow-up
    start_res = client.post(
        "/api/interview/sessions",
        json={
            "jd_id": top_cand["jd_id"],
            "candidate_id": top_cand["id"],
            "persona_id": "strict_cto",
            "max_turns": 4,
        },
    )
    assert start_res.status_code == 200
    sess = start_res.json()["session"]
    assert sess["status"] == "active"

    # Turn 1: vague short answer -> MUST trigger follow_up_probe
    m1 = client.post(
        f"/api/interview/sessions/{sess['id']}/message",
        json={"message": "我主要参与了这个系统的开发，效果还不错。"},
    )
    assert m1.status_code == 200
    assert m1.json()["session"]["transcript"][-1]["strategy_used"] == "follow_up_probe"

    # Turn 2: detailed answer with quantified metrics -> should advance or pressure_verify
    m2 = client.post(
        f"/api/interview/sessions/{sess['id']}/message",
        json={
            "message": (
                "我独立主导了 LangGraph 多阶段工作流与不可变模板 journal 重放机制，"
                "确立语义判断交给模型、切块计算校验写回全由确定性代码完成，落地 record_id 溯源硬闸门，"
                "单份标书从一周缩短至 1 小时以内，40+ 份真实投标零废标。"
            )
        },
    )
    assert m2.status_code == 200
    assert m2.json()["session"]["transcript"][-1]["strategy_used"] in ("pressure_verify", "next_topic")

    # End interview & verify comprehensive report
    end_res = client.post(f"/api/interview/sessions/{sess['id']}/end")
    assert end_res.status_code == 200
    ended = end_res.json()["session"]
    assert ended["status"] == "completed"
    assert len(ended["report"]["dimensions"]) == 5
    assert len(ended["report"]["next_round_suggestions"]) >= 2

    # 6. Bonus: Feishu Integration
    fp = client.post(
        "/api/feishu/push-interview",
        json={"candidate_id": top_cand["id"], "session_id": sess["id"], "sync_bitable": True},
    )
    assert fp.status_code == 200
    assert fp.json()["ok"] is True

    ch = client.post("/api/feishu/webhook/card", json={"challenge": "verify_token_12345"})
    assert ch.status_code == 200
    assert ch.json() == {"challenge": "verify_token_12345"}

    cb = client.post(
        "/api/feishu/webhook/card",
        json={
            "operator": "测试审批官",
            "action": {"value": {"action": "offer", "candidate_id": top_cand["id"]}},
        },
    )
    assert cb.status_code == 200
    assert cb.json()["new_status"] == "offer"

    detail = client.get(f"/api/candidates/{top_cand['id']}").json()["candidate"]
    assert detail["pipeline_status"] == "offer"

    co = client.post("/api/feishu/chatops/simulate", json={"text": "@HirePilot /统计"})
    assert co.status_code == 200
    assert "实时招聘漏斗播报" in co.json()["reply"]

    # 7. Official lark-cli (@larksuite/cli) Suite Endpoints (Docs, Calendar Agenda, Schedule, IM)
    cli_st = client.get("/api/feishu/cli/status")
    assert cli_st.status_code == 200
    assert "install_guide" in cli_st.json()

    cli_doc = client.post(
        "/api/feishu/cli/create-doc",
        json={"candidate_id": top_cand["id"], "dry_run": True},
    )
    assert cli_doc.status_code == 200
    doc_data = cli_doc.json()
    assert doc_data["ok"] is True
    assert "lark-cli docs +create" in doc_data["command"]
    assert "--as user" in doc_data["command"]
    assert "--dry-run" in doc_data["command"]
    assert "Q10." in doc_data["markdown_preview"]

    cli_ag = client.post(
        "/api/feishu/cli/calendar-agenda",
        json={"dry_run": True, "interviewer_name": "陈锋"},
    )
    assert cli_ag.status_code == 200
    slots = cli_ag.json()["recommended_slots"]
    assert len(slots) == 3
    assert "lark-cli calendar +agenda" in cli_ag.json()["command"]

    cli_sched = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": cands[1]["id"],
            "slot_start": slots[0]["start"],
            "slot_end": slots[0]["end"],
            "interviewer_name": "陈锋",
            "doc_url": doc_data["doc_url"],
            "dry_run": False,
        },
    )
    assert cli_sched.status_code == 200
    assert cli_sched.json()["pipeline_status"] == "advance_interview"
    assert "/open-apis/calendar/v4/calendars/primary/events" in cli_sched.json()["command"]

    cli_im = client.post(
        "/api/feishu/cli/send-im",
        json={"candidate_id": top_cand["id"], "doc_url": doc_data["doc_url"], "dry_run": True},
    )
    assert cli_im.status_code == 200
    assert "lark-cli im +messages-send" in cli_im.json()["command"]
    assert "--as bot" in cli_im.json()["command"]
