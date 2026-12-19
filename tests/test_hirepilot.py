"""Comprehensive automated test suite for HirePilot AI.

Covers:
1. Real-world document extraction (6 real-derived PDF/DOCX resumes, watermark stripping,
   visual coordinate ordering, invalid/empty/tiny file guardrails)
2. Agent Harness Governance (JSON extraction, Evidence Grounding, Deterministic 0-10 Calibration)
3. Scenario 1: 4 real enterprise JDs + 6 reference resumes on 0-10 scale, >=10 customized questions,
   Critic reflection trace, cross-domain discrimination (DingTalk Harness JD vs Design PM JD)
4. Vector Store semantic search & RAG recall
5. Scenario 2: Multi-turn adaptive Mock Interviewer + 0-10 evaluation report
6. P0 Security: default 127.0.0.1 loopback host, API_ACCESS_TOKEN auth enforcement,
   server-side ENABLE_LIVE_FEISHU_CLI_WRITES live-write gate, Feishu Verification Token checks
7. P1 Real Calendar Parsing & Conflict Protection: JSON/text CLI agenda parsing into Asia/Shanghai,
   15-min buffer avoidance, explicit `real_calendar` vs `demo_sample` tagging, past/invalid/conflict 400/409 checks
8. P1 CLI Outcome Semantics & Idempotency: live success with real event_id + status advance +
   idempotent replay, dry-run non-mutation, non-zero exit failure, timeout, unauthenticated
9. P1 Cross-Surface 0-10 Score Consistency across API JSON, Markdown export, Feishu Cards, Bitable & Cloud Doc
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from backend.core.database import SessionLocal
from backend.core.document_parser import DocumentParseError, _normalize_text, extract_document
from backend.harness.grounding import calibrate_evaluation, verify_quote_against_source
from backend.harness.llm_gateway import extract_json_payload
from backend.main import app
from backend.models.orm import Candidate, FeishuEventLog
from backend.models.schemas import DimensionScore, RawMatchingEvaluation, RedFlagItem
from backend.services import lark_cli
from backend.services.sample_data import SAMPLE_JDS, ensure_sample_files_generated


@pytest.fixture(scope="module")
def client():
    prev_demo = settings.demo_mode
    prev_token = settings.api_access_token
    prev_live_writes = settings.enable_live_feishu_cli_writes
    prev_feishu_vt = settings.feishu_verification_token

    settings.demo_mode = True
    settings.api_access_token = ""
    settings.enable_live_feishu_cli_writes = False
    settings.feishu_verification_token = ""
    try:
        with TestClient(app) as c:
            yield c
    finally:
        settings.demo_mode = prev_demo
        settings.api_access_token = prev_token
        settings.enable_live_feishu_cli_writes = prev_live_writes
        settings.feishu_verification_token = prev_feishu_vt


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
    fenced = "好的，结果如下：\n```json\n{\"score\": 9.2, \"ok\": true}\n```\n祝好！"
    parsed = json.loads(extract_json_payload(fenced))
    assert parsed == {"score": 9.2, "ok": True}

    source = "确立语义判断交给模型，切块、计算、校验与写回全部由确定性代码完成的架构原则，单份标书制作缩短至 1 小时以内。"
    assert verify_quote_against_source("语义判断交给模型，切块、计算、校验与写回全部由确定性代码完成", source) == "verified"
    assert verify_quote_against_source("完全捏造的一段不存在于简历的经历", source) == "unverified"

    raw = RawMatchingEvaluation(
        dimensions=[
            DimensionScore(dimension="核心技能匹配", weight=0.30, score=9.2, reasoning="好", evidence_quote="语义判断交给模型"),
            DimensionScore(dimension="项目深度与含金量", weight=0.25, score=9.0, reasoning="好", evidence_quote="单份标书制作缩短至 1 小时以内"),
            DimensionScore(dimension="工作经验契合度", weight=0.20, score=8.6, reasoning="好", evidence_quote="校验与写回全部由确定性代码完成"),
            DimensionScore(dimension="教育与基础素质", weight=0.10, score=8.8, reasoning="好", evidence_quote="确立语义判断交给模型"),
            DimensionScore(dimension="加分项与成长潜力", weight=0.15, score=8.5, reasoning="好", evidence_quote="切块、计算、校验与写回"),
        ],
        matched_skills=["LangGraph", "Harness"],
        missing_skills=[],
        strengths=["确定性工程架构突出"],
        red_flags=[RedFlagItem(severity="low", category="测试项", description="低风险", evidence_quote="语义判断交给模型")],
        detailed_rationale="综合表现优秀。",
    )
    cal, meta = calibrate_evaluation(raw, source, semantic_similarity=86.0)
    assert 0.0 <= cal.overall_score <= 10.0
    assert cal.overall_score >= 8.2
    assert cal.overall_score_100 >= 82.0
    assert cal.should_advance is True
    assert cal.grounding_rate == 1.0
    assert meta["bias_guardrail_passed"] is True

    # Backward compatibility: >10 scores auto-normalize onto 0-10
    d_legacy = DimensionScore(dimension="核心技能匹配", weight=0.30, score=88, reasoning="legacy", evidence_quote="语义判断交给模型")
    assert d_legacy.score == 8.8


def test_full_end_to_end_real_jds_resumes_interview_and_feishu(client: TestClient):
    # 1. Health check & default host safety check
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert settings.app_host == "127.0.0.1"

    # 2. Load 4 real JDs + screen 6 real reference resumes on primary DingTalk Harness JD
    r_seed = client.post("/api/demo/load-samples")
    assert r_seed.status_code == 200
    seed_data = r_seed.json()
    assert seed_data["ok"] is True
    assert seed_data["jds_loaded"] == len(SAMPLE_JDS) == 4
    cands = seed_data["candidates"]
    assert len(cands) == 6

    top_cand = cands[0]
    assert 7.8 <= top_cand["overall_score"] <= 10.0
    assert top_cand["score_scale"] == "0-10"
    assert len(top_cand["questions"]) >= 10
    assert top_cand["grounding_rate"] >= 0.8
    trace_nodes = [t["node"] for t in top_cand["harness_trace"]]
    assert any("critic_reflect" in n for n in trace_nodes)
    assert any("grounding_calibrator" in n for n in trace_nodes)

    # 3. Cross-domain discrimination test: re-screen same 6 engineers against Design-Industry AI Agent PM JD
    all_jds = client.get("/api/jds").json()["items"]
    design_pm_jd = next(j for j in all_jds if "产品经理" in j["title"])
    rescreen_pm = client.post("/api/screening/rescreen-samples", data={"jd_id": design_pm_jd["id"]})
    assert rescreen_pm.status_code == 200
    pm_cands = rescreen_pm.json()["candidates"]
    assert len(pm_cands) == 6
    assert pm_cands[0]["overall_score"] < top_cand["overall_score"] - 1.5
    assert any("错配" in rf["category"] for rf in pm_cands[0]["evaluation"]["red_flags"])

    # Verify Markdown question export contains 0-10 score & >= 10 questions
    exp = client.get(f"/api/candidates/{top_cand['id']}/questions/export")
    assert exp.status_code == 200
    assert "Q10." in exp.text
    assert f"{top_cand['overall_score']:.1f} / 10" in exp.text

    # 4. Verify SQLite Structured Talent Search + NL2Filter + Zero-Noise + Cross-JD Deduplication
    ts = client.post(
        "/api/talent/search",
        json={"query": "标书 确定性校验 溯源 LangGraph", "top_k": 5},
    )
    assert ts.status_code == 200
    ts_data = ts.json()
    assert ts_data["backend"] == "sqlite_structured_index"
    assert ts_data["results"][0]["name"] == "黄骥峥"
    assert ts_data["results"][0]["match_rate"] >= 85.0
    assert len(ts_data["results"][0]["matched_terms"]) >= 3
    # Same candidate evaluated on both DingTalk Harness JD & Design PM JD must be deduplicated!
    names = [r["name"] for r in ts_data["results"]]
    assert len(names) == len(set(names))

    # NL2Filter extracts hard numeric & categorical constraints transparently
    nl_ts = client.post(
        "/api/talent/search",
        json={"query": "7.5分以上 硕士 LangGraph", "top_k": 5},
    )
    assert nl_ts.status_code == 200
    nl_data = nl_ts.json()
    filter_fields = {f["field"] for f in nl_data["parsed_filters"]}
    assert "overall_score" in filter_fields
    assert "education_level" in filter_fields
    assert all(r["overall_score"] >= 7.5 for r in nl_data["results"])

    # Strict zero-noise filtering: unmatched gibberish returns 0 candidates (no fake vector scores)
    noise_ts = client.post(
        "/api/talent/search",
        json={"query": "量子区块链火星移民不存在技能XYZ", "top_k": 5},
    )
    assert noise_ts.status_code == 200
    assert noise_ts.json()["total_matched"] == 0
    assert noise_ts.json()["results"] == []

    # Pure structured facet search without free-text query
    facet_ts = client.post(
        "/api/talent/search",
        json={"query": "", "min_score": 7.5, "skills": ["Python"], "top_k": 10},
    )
    assert facet_ts.status_code == 200
    assert facet_ts.json()["total_matched"] >= 1
    assert all(r["overall_score"] >= 7.5 for r in facet_ts.json()["results"])

    # Legacy /api/vector/search route remains backward compatible via structured index
    vs = client.post("/api/vector/search", json={"query": "标书 确定性代码 溯源 LangGraph", "top_k": 3})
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

    # End interview & verify comprehensive 0-10 report
    end_res = client.post(f"/api/interview/sessions/{sess['id']}/end")
    assert end_res.status_code == 200
    ended = end_res.json()["session"]
    assert ended["status"] == "completed"
    assert 0.0 <= ended["overall_score"] <= 10.0
    assert len(ended["report"]["dimensions"]) == 5
    assert all(0.0 <= d["score"] <= 10.0 for d in ended["report"]["dimensions"])
    assert len(ended["report"]["next_round_suggestions"]) >= 2

    # 6. Bonus: Feishu Integration (Push Card, Bitable Sync, Authenticated Sandbox Callback, ChatOps)
    fp = client.post(
        "/api/feishu/push-interview",
        json={"candidate_id": top_cand["id"], "session_id": sess["id"], "sync_bitable": True},
    )
    assert fp.status_code == 200
    assert fp.json()["ok"] is True

    sb = client.post(
        "/api/feishu/sandbox/card-action",
        json={"operator": "测试审批官", "action": "offer", "candidate_id": top_cand["id"]},
    )
    assert sb.status_code == 200
    assert sb.json()["new_status"] == "offer"

    detail = client.get(f"/api/candidates/{top_cand['id']}").json()["candidate"]
    assert detail["pipeline_status"] == "offer"

    co = client.post("/api/feishu/chatops/simulate", json={"text": "@HirePilot /统计"})
    assert co.status_code == 200
    assert "实时招聘漏斗播报" in co.json()["reply"]

    # 7. Official lark-cli Dry-Run Suite: preview only, NEVER fabricates real IDs or mutates status
    cli_st = client.get("/api/feishu/cli/status")
    assert cli_st.status_code == 200
    assert cli_st.json()["allow_live_cli_writes"] is False
    assert "install_guide" in cli_st.json()

    cli_doc = client.post(
        "/api/feishu/cli/create-doc",
        json={"candidate_id": top_cand["id"], "dry_run": True},
    )
    assert cli_doc.status_code == 200
    doc_data = cli_doc.json()
    assert doc_data["ok"] is True
    assert doc_data["executed_live"] is False
    assert doc_data["doc_url"] is None
    assert doc_data["doc_token"] is None
    assert "lark-cli docs +create" in doc_data["command"]
    assert "--as user" in doc_data["command"]
    assert "--dry-run" in doc_data["command"]
    assert "Q10." in doc_data["markdown_preview"]

    cli_ag = client.post(
        "/api/feishu/cli/calendar-agenda",
        json={"dry_run": True, "interviewer_name": "陈锋", "buffer_minutes": 15},
    )
    assert cli_ag.status_code == 200
    ag_data = cli_ag.json()
    assert ag_data["data_source"] == "demo_sample"
    assert len(ag_data["recommended_slots"]) >= 3
    assert "lark-cli calendar +agenda" in ag_data["command"]

    cand2_before = client.get(f"/api/candidates/{cands[1]['id']}").json()["candidate"]["pipeline_status"]
    cli_sched_dry = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": cands[1]["id"],
            "slot_start": ag_data["recommended_slots"][0]["start"],
            "slot_end": ag_data["recommended_slots"][0]["end"],
            "interviewer_name": "陈锋",
            "doc_url": "",
            "dry_run": True,
        },
    )
    assert cli_sched_dry.status_code == 200
    dry_sched = cli_sched_dry.json()
    assert dry_sched["ok"] is True
    assert dry_sched["executed_live"] is False
    assert dry_sched["event_id"] is None
    # Dry-run MUST NOT mutate candidate pipeline status!
    cand2_after = client.get(f"/api/candidates/{cands[1]['id']}").json()["candidate"]["pipeline_status"]
    assert cand2_after == cand2_before

    cli_im = client.post(
        "/api/feishu/cli/send-im",
        json={"candidate_id": top_cand["id"], "dry_run": True},
    )
    assert cli_im.status_code == 200
    assert cli_im.json()["message_id"] is None
    assert "lark-cli im +messages-send" in cli_im.json()["command"]
    assert "--as bot" in cli_im.json()["command"]


def test_p0_security_api_auth_live_write_gate_and_feishu_verification(client: TestClient, monkeypatch):
    # Ensure we have at least one candidate
    cands = client.get("/api/candidates").json()["items"]
    if not cands:
        cands = client.post("/api/demo/load-samples").json()["candidates"]
    cand_id = cands[0]["id"]

    # 1. Server-side Live Write Gate: dry_run=False MUST return 403 when ENABLE_LIVE_FEISHU_CLI_WRITES=False
    monkeypatch.setattr(settings, "enable_live_feishu_cli_writes", False)
    r_doc_live = client.post("/api/feishu/cli/create-doc", json={"candidate_id": cand_id, "dry_run": False})
    assert r_doc_live.status_code == 403

    future_day = (datetime.now(lark_cli.CN_TZ) + timedelta(days=2)).strftime("%Y-%m-%d")
    r_cal_live = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": cand_id,
            "slot_start": f"{future_day} 10:00",
            "slot_end": f"{future_day} 11:00",
            "dry_run": False,
        },
    )
    assert r_cal_live.status_code == 403

    r_im_live = client.post("/api/feishu/cli/send-im", json={"candidate_id": cand_id, "dry_run": False})
    assert r_im_live.status_code == 403

    # 2. API Access Token Enforcement across settings, candidates, and CLI endpoints
    monkeypatch.setattr(settings, "api_access_token", "hp_test_secret_token_9876")
    for path in ("/api/settings", "/api/candidates", "/api/feishu/cli/status"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong_token"}).status_code == 401
        assert client.get(path, headers={"X-API-Key": "hp_test_secret_token_9876"}).status_code == 200
        assert client.get(path, headers={"Authorization": "Bearer hp_test_secret_token_9876"}).status_code == 200
    # Health probe remains accessible
    assert client.get("/api/health").status_code == 200

    # 3. Feishu Verification Token enforcement on card & event webhooks
    monkeypatch.setattr(settings, "feishu_verification_token", "lark_vt_secret_555")
    # Missing or wrong token MUST be rejected with 401
    assert client.post("/api/feishu/webhook/card", json={"challenge": "ch_1"}).status_code == 401
    assert client.post("/api/feishu/webhook/card", json={"token": "bad", "challenge": "ch_1"}).status_code == 401
    assert client.post("/api/feishu/webhook/event", json={"challenge": "ch_2"}).status_code == 401

    # Valid v1 token accepted
    ok_v1 = client.post(
        "/api/feishu/webhook/card",
        json={"token": "lark_vt_secret_555", "challenge": "ch_v1_ok"},
    )
    assert ok_v1.status_code == 200
    assert ok_v1.json() == {"challenge": "ch_v1_ok"}

    # Valid v2 header.token accepted
    ok_v2 = client.post(
        "/api/feishu/webhook/event",
        json={"header": {"token": "lark_vt_secret_555"}, "challenge": "ch_v2_ok"},
    )
    assert ok_v2.status_code == 200
    assert ok_v2.json() == {"challenge": "ch_v2_ok"}

    # When deployed on non-loopback without FEISHU_VERIFICATION_TOKEN or API_ACCESS_TOKEN, MUST fail closed (403)
    monkeypatch.setattr(settings, "feishu_verification_token", "")
    monkeypatch.setattr(settings, "api_access_token", "")
    monkeypatch.setattr(settings, "app_host", "0.0.0.0")
    assert client.post("/api/feishu/webhook/card", json={"challenge": "blocked"}).status_code == 403
    assert client.get("/api/settings").status_code == 403


def test_p1_real_calendar_parsing_buffers_and_conflict_validation(client: TestClient, monkeypatch):
    # Pick a clean future weekday (next Tuesday/Wednesday) to avoid weekend skipping
    base = datetime.now(lark_cli.CN_TZ).replace(hour=8, minute=0, second=0, microsecond=0) + timedelta(days=2)
    while base.weekday() >= 5:
        base += timedelta(days=1)
    day_str = base.strftime("%Y-%m-%d")

    # Real agenda returned in mixed UTC ISO + CN timestamps:
    # Meeting 1: 09:30 - 11:00 CN (01:30Z - 03:00Z)
    # Meeting 2: 14:00 - 16:00 CN
    mock_agenda_json = json.dumps(
        {
            "data": {
                "items": [
                    {
                        "summary": "真实架构评审会",
                        "start_time": f"{day_str}T01:30:00Z",
                        "end_time": f"{day_str}T03:00:00Z",
                    },
                    {
                        "summary": "真实项目复盘会",
                        "start_time": f"{day_str} 14:00",
                        "end_time": f"{day_str} 16:00",
                    },
                ]
            }
        },
        ensure_ascii=False,
    )

    # Unit check text parsing as well
    text_events = lark_cli.parse_cli_agenda_events(
        f"{day_str} 10:00 - 11:00 | 晨会\n{day_str} 15:00~16:30 评审",
        reference_now=base - timedelta(days=1),
    )
    assert len(text_events) == 2
    assert text_events[0].start.strftime("%Y-%m-%d %H:%M") == f"{day_str} 10:00"

    monkeypatch.setattr(
        lark_cli,
        "get_lark_cli_status",
        lambda: {
            "installed": True,
            "authenticated": True,
            "allow_live_cli_writes": True,
            "executable": "/usr/local/bin/lark-cli",
            "version": "1.2.0",
            "auth_summary": "logged in",
            "mode": "live_cli",
            "install_guide": [],
        },
    )
    monkeypatch.setattr(
        lark_cli,
        "_run_cli_argv",
        lambda argv, timeout=20: {
            "ok": True,
            "error_code": "",
            "returncode": 0,
            "stdout": mock_agenda_json,
            "stderr": "",
        },
    )

    # Live agenda query MUST parse real events & tag data_source="real_calendar"
    ag = client.post(
        "/api/feishu/cli/calendar-agenda",
        json={"dry_run": False, "interviewer_name": "真实面试官", "buffer_minutes": 15},
    )
    assert ag.status_code == 200
    data = ag.json()
    assert data["ok"] is True
    assert data["data_source"] == "real_calendar"
    assert len(data["busy_events"]) == 2
    assert data["busy_events"][0]["start"] == f"{day_str} 09:30"
    assert data["busy_events"][0]["end"] == f"{day_str} 11:00"

    # Every recommended slot on day_str MUST respect the 15-min buffer around [09:30-11:00] and [14:00-16:00]
    for slot in data["recommended_slots"]:
        if slot["start"].startswith(day_str):
            s_dt = lark_cli._parse_dt_cn(slot["start"])
            e_dt = lark_cli._parse_dt_cn(slot["end"])
            assert s_dt is not None and e_dt is not None
            # Must not overlap [09:15, 11:15] or [13:45, 16:15]
            m1_s = lark_cli._parse_dt_cn(f"{day_str} 09:15")
            m1_e = lark_cli._parse_dt_cn(f"{day_str} 11:15")
            m2_s = lark_cli._parse_dt_cn(f"{day_str} 13:45")
            m2_e = lark_cli._parse_dt_cn(f"{day_str} 16:15")
            assert not (s_dt < m1_e and e_dt > m1_s)
            assert not (s_dt < m2_e and e_dt > m2_s)

    # Validation checks on schedule endpoint (enabled live writes)
    monkeypatch.setattr(settings, "enable_live_feishu_cli_writes", True)
    cands = client.get("/api/candidates").json()["items"]
    target_cand = cands[-1]
    prev_status = target_cand["pipeline_status"]

    # 1. Past time -> 400
    past_day = (datetime.now(lark_cli.CN_TZ) - timedelta(days=2)).strftime("%Y-%m-%d")
    r_past = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": f"{past_day} 10:00",
            "slot_end": f"{past_day} 11:00",
            "dry_run": False,
        },
    )
    assert r_past.status_code == 400
    assert r_past.json()["error_code"] == "invalid_time_past"

    # 2. End <= start -> 400
    r_range = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": f"{day_str} 17:00",
            "slot_end": f"{day_str} 16:30",
            "dry_run": False,
        },
    )
    assert r_range.status_code == 400
    assert r_range.json()["error_code"] == "invalid_time_range"

    # 3. Buffer conflict (11:05 overlaps 11:00 + 15m buffer = 11:15) -> 409 Conflict!
    r_conf = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": f"{day_str} 11:05",
            "slot_end": f"{day_str} 12:00",
            "buffer_minutes": 15,
            "dry_run": False,
        },
    )
    assert r_conf.status_code == 409
    assert r_conf.json()["ok"] is False
    assert r_conf.json()["error_code"] == "schedule_conflict"
    assert client.get(f"/api/candidates/{target_cand['id']}").json()["candidate"]["pipeline_status"] == prev_status


def test_p1_cli_live_success_idempotency_failure_timeout_and_unauthenticated(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "enable_live_feishu_cli_writes", True)

    cands = client.get("/api/candidates").json()["items"]
    if not cands:
        cands = client.post("/api/demo/load-samples").json()["candidates"]
    target_cand = cands[-1]
    # Reset target candidate status to screened so we can observe status transitions cleanly
    client.patch(f"/api/candidates/{target_cand['id']}/status", json={"pipeline_status": "screened"})

    future_day = (datetime.now(lark_cli.CN_TZ) + timedelta(days=5)).strftime("%Y-%m-%d")
    slot_start = f"{future_day} 16:30"
    slot_end = f"{future_day} 17:30"

    # Case A: Unauthenticated -> 401, ok=False, audit log failed, status unchanged
    monkeypatch.setattr(
        lark_cli,
        "get_lark_cli_status",
        lambda: {
            "installed": True,
            "authenticated": False,
            "allow_live_cli_writes": True,
            "executable": "/usr/local/bin/lark-cli",
            "version": "1.2.0",
            "auth_summary": "not logged in",
            "mode": "dry_run_only",
            "install_guide": [],
        },
    )
    r_unauth = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": slot_start,
            "slot_end": slot_end,
            "dry_run": False,
            "idempotency_key": "idem_unauth_case",
        },
    )
    assert r_unauth.status_code == 401
    assert r_unauth.json()["ok"] is False
    assert r_unauth.json()["error_code"] == "unauthenticated"
    assert client.get(f"/api/candidates/{target_cand['id']}").json()["candidate"]["pipeline_status"] == "screened"

    # From here on, simulate installed + authenticated CLI
    monkeypatch.setattr(
        lark_cli,
        "get_lark_cli_status",
        lambda: {
            "installed": True,
            "authenticated": True,
            "allow_live_cli_writes": True,
            "executable": "/usr/local/bin/lark-cli",
            "version": "1.2.0",
            "auth_summary": "logged in",
            "mode": "live_cli",
            "install_guide": [],
        },
    )

    # Case B: Non-zero CLI exit code on event creation -> 502, ok=False, status unchanged
    def _mock_fail_create(argv, timeout=20):
        if "+agenda" in argv:
            return {"ok": True, "error_code": "", "returncode": 0, "stdout": '{"data": {"items": []}}', "stderr": ""}
        return {"ok": False, "error_code": "cli_failed", "returncode": 1, "stdout": "", "stderr": "permission denied"}

    monkeypatch.setattr(lark_cli, "_run_cli_argv", _mock_fail_create)
    r_fail = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": slot_start,
            "slot_end": slot_end,
            "dry_run": False,
            "idempotency_key": "idem_fail_case",
        },
    )
    assert r_fail.status_code == 502
    assert r_fail.json()["ok"] is False
    assert r_fail.json()["event_id"] is None
    assert client.get(f"/api/candidates/{target_cand['id']}").json()["candidate"]["pipeline_status"] == "screened"

    # Case C: CLI timeout -> 504, ok=False, status unchanged
    def _mock_timeout_create(argv, timeout=20):
        if "+agenda" in argv:
            return {"ok": True, "error_code": "", "returncode": 0, "stdout": '{"data": {"items": []}}', "stderr": ""}
        return {"ok": False, "error_code": "cli_timeout", "returncode": -2, "stdout": "", "stderr": "timeout"}

    monkeypatch.setattr(lark_cli, "_run_cli_argv", _mock_timeout_create)
    r_to = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": slot_start,
            "slot_end": slot_end,
            "dry_run": False,
            "idempotency_key": "idem_timeout_case",
        },
    )
    assert r_to.status_code == 504
    assert r_to.json()["ok"] is False
    assert r_to.json()["error_code"] == "cli_timeout"
    assert client.get(f"/api/candidates/{target_cand['id']}").json()["candidate"]["pipeline_status"] == "screened"

    # Verify failed audit logs were persisted accurately
    with SessionLocal() as db:
        failed_logs = (
            db.query(FeishuEventLog)
            .filter(FeishuEventLog.idempotency_key.in_(["idem_unauth_case", "idem_fail_case", "idem_timeout_case"]))
            .all()
        )
        assert len(failed_logs) == 3
        assert all(l.status == "failed" for l in failed_logs)

    # Case D: Live Success -> parses REAL event_id, advances status, AND second retry replays idempotently!
    create_calls = {"count": 0}

    def _mock_live_success(argv, timeout=20):
        if "+agenda" in argv:
            return {"ok": True, "error_code": "", "returncode": 0, "stdout": '{"data": {"items": []}}', "stderr": ""}
        create_calls["count"] += 1
        return {
            "ok": True,
            "error_code": "",
            "returncode": 0,
            "stdout": json.dumps({"code": 0, "data": {"event": {"event_id": "evt_real_feishu_998877"}}}),
            "stderr": "",
        }

    monkeypatch.setattr(lark_cli, "_run_cli_argv", _mock_live_success)
    idem_key = f"idem_live_success_{target_cand['id']}"
    r_ok1 = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": slot_start,
            "slot_end": slot_end,
            "dry_run": False,
            "idempotency_key": idem_key,
        },
    )
    assert r_ok1.status_code == 200
    d1 = r_ok1.json()
    assert d1["ok"] is True
    assert d1["executed_live"] is True
    assert d1["idempotent_replay"] is False
    assert d1["event_id"] == "evt_real_feishu_998877"
    assert d1["pipeline_status"] == "advance_interview"
    assert create_calls["count"] == 1

    # Retry with the same idempotency_key -> MUST replay cached real event_id WITHOUT calling CLI create again!
    r_ok2 = client.post(
        "/api/feishu/cli/schedule-interview",
        json={
            "candidate_id": target_cand["id"],
            "slot_start": slot_start,
            "slot_end": slot_end,
            "dry_run": False,
            "idempotency_key": idem_key,
        },
    )
    assert r_ok2.status_code == 200
    d2 = r_ok2.json()
    assert d2["ok"] is True
    assert d2["idempotent_replay"] is True
    assert d2["event_id"] == "evt_real_feishu_998877"
    assert create_calls["count"] == 1

    # Case E: Live `create-doc` returns ok=True only when real document_id/URL is parsed, else 502 failure
    monkeypatch.setattr(
        lark_cli,
        "_run_cli_argv",
        lambda argv, timeout=30: {"ok": True, "error_code": "", "returncode": 0, "stdout": "ok without id", "stderr": ""},
    )
    r_doc_noid = client.post(
        "/api/feishu/cli/create-doc",
        json={"candidate_id": target_cand["id"], "dry_run": False, "idempotency_key": "doc_missing_id"},
    )
    assert r_doc_noid.status_code == 502
    assert r_doc_noid.json()["ok"] is False
    assert r_doc_noid.json()["error_code"] == "missing_doc_id"

    monkeypatch.setattr(
        lark_cli,
        "_run_cli_argv",
        lambda argv, timeout=30: {
            "ok": True,
            "error_code": "",
            "returncode": 0,
            "stdout": '{"data": {"document": {"document_id": "doxcnRealDoc12345"}}}',
            "stderr": "",
        },
    )
    r_doc_ok = client.post(
        "/api/feishu/cli/create-doc",
        json={"candidate_id": target_cand["id"], "dry_run": False, "idempotency_key": "doc_live_ok_1"},
    )
    assert r_doc_ok.status_code == 200
    assert r_doc_ok.json()["ok"] is True
    assert r_doc_ok.json()["doc_token"] == "doxcnRealDoc12345"
    assert r_doc_ok.json()["doc_url"] == "https://feishu.cn/docx/doxcnRealDoc12345"


def test_p1_score_0_to_10_cross_surface_consistency(client: TestClient):
    """Verify the exact same 0-10 score appears across API, Markdown export, Feishu Card, Bitable & Cloud Doc."""
    cands = client.get("/api/candidates").json()["items"]
    if not cands:
        cands = client.post("/api/demo/load-samples").json()["candidates"]
    cand = cands[0]
    score = float(cand["overall_score"])
    assert 0.0 <= score <= 10.0
    expected_str = f"{score:.1f} / 10"

    # 1. Candidate API JSON & Dimensions
    assert cand["score_scale"] == "0-10"
    assert all(0.0 <= d["score"] <= 10.0 for d in cand["evaluation"]["dimensions"])

    # 2. Markdown Question Export
    exp = client.get(f"/api/candidates/{cand['id']}/questions/export")
    assert exp.status_code == 200
    assert expected_str in exp.text

    # 3. Feishu Screening Approval Card & Bitable Sync
    pushed = client.post(
        "/api/feishu/push-screening",
        json={"candidate_id": cand["id"], "sync_bitable": True},
    )
    assert pushed.status_code == 200
    pushed_json = pushed.json()
    card_blob = json.dumps(pushed_json["card_log"]["payload"], ensure_ascii=False)
    bitable_blob = json.dumps(pushed_json["bitable_log"]["payload"], ensure_ascii=False)
    assert expected_str in card_blob
    assert expected_str in bitable_blob
    assert pushed_json["bitable_log"]["payload"]["fields"]["简历匹配分(0-10)"] == round(score, 1)

    # 4. Feishu Cloud Doc Markdown (`lark-cli docs +create --dry-run`)
    doc_res = client.post(
        "/api/feishu/cli/create-doc",
        json={"candidate_id": cand["id"], "dry_run": True},
    )
    assert doc_res.status_code == 200
    assert expected_str in doc_res.json()["markdown_preview"]
