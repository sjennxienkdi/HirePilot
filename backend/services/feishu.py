"""Feishu (Lark) Deep Enterprise Integration Service.

Implements four production-grade touchpoints for enterprise HR & hiring workflows:
1. Interactive Approval Cards (群机器人交互式审批卡片): Screening scorecards & Interview reports
   with one-click action buttons ("推进正式面试" / "放入人才库" / "暂不合适").
2. Bitable (飞书多维表格) Sync: Structured candidate profiles, scores, grounding rates, and
   interview decisions synced via Feishu Open API v3.
3. Interactive Card Callback Endpoint: Official `url_verification` challenge + real-time button
   callback updating local SQLite candidate pipeline status within Feishu's 3-second SLA.
4. ChatOps Bot Commands: `@HirePilot /统计 | /高分候选人 | /推进 <姓名> | /淘汰 <姓名>`.

Supports both Live Feishu Enterprise APIs (when `.env` credentials are provided) and a
high-fidelity Interactive Dry-Run Sandbox so reviewers can verify the full loop without
provisioning a corporate Feishu tenant.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import httpx
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.models.orm import Candidate, FeishuEventLog, InterviewSession, JobDescription


PIPELINE_STATUS_LABELS = {
    "screened": "待评审",
    "advance_interview": "已推进正式面试",
    "interviewing": "AI/人工面试中",
    "talent_pool": "已放入人才库",
    "rejected": "已淘汰归档",
    "offer": "建议录用 / 终面通过",
}


def _sign_webhook(timestamp: str, secret: str) -> str:
    """Official Feishu Custom Bot Webhook HMAC-SHA256 signature."""
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _header_template_for_score(score: float) -> str:
    if score >= 8.2:
        return "green"
    if score >= 6.8:
        return "blue"
    if score >= 5.5:
        return "orange"
    return "red"


def build_screening_card(
    candidate: Candidate,
    jd: JobDescription,
    evaluation: dict[str, Any],
    question_count: int,
) -> dict[str, Any]:
    """Build authentic Feishu Interactive Card JSON for Scenario 1 screening output."""
    score = float(evaluation.get("overall_score", candidate.overall_score))
    rec = evaluation.get("recommendation", candidate.recommendation)
    grounding_pct = int(round(float(evaluation.get("grounding_rate", candidate.grounding_rate)) * 100))
    matched = " / ".join(evaluation.get("matched_skills", [])[:6]) or "暂无"
    missing = " / ".join(evaluation.get("missing_skills", [])[:4]) or "无核心缺口"
    strengths = "\n".join(f"• {s}" for s in evaluation.get("strengths", [])[:3])
    red_flags = evaluation.get("red_flags", [])
    risk_md = (
        "\n".join(f"• [{r.get('severity', 'medium').upper()}] {r.get('category', '')}：{r.get('description', '')}" for r in red_flags[:2])
        if red_flags
        else "• 未检测到高危风险项"
    )
    status_label = PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status)

    card = {
        "config": {"wide_screen_mode": True, "enable_forward": True},
        "header": {
            "template": _header_template_for_score(score),
            "title": {
                "tag": "plain_text",
                "content": f"📋 简历初筛审批卡片 · {candidate.name}（{score:.1f} / 10）",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"应聘岗位：{jd.title} | 当前状态：{status_label}",
            },
        },
        "elements": [
            {
                "tag": "div",
                "fields": [
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**AI 匹配度评分**\n**{score:.1f} / 10**"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**推进结论**\n{rec}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**原文证据核验率**\n{grounding_pct}% (Harness Audited)"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**定制面试题库**\n已生成 {question_count} 道（含评分标准）"}},
                ],
            },
            {"tag": "hr"},
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": f"**命中核心技能**：{matched}\n**待补齐/核验**：{missing}\n\n**核心亮点**\n{strengths}\n\n**风险提示**\n{risk_md}",
                },
            },
            {"tag": "hr"},
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "✅ 推进正式面试"},
                        "type": "primary",
                        "value": {"action": "advance_interview", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "🗂 放入人才库"},
                        "type": "default",
                        "value": {"action": "talent_pool", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "❌ 暂不合适"},
                        "type": "danger",
                        "value": {"action": "rejected", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                ],
            },
            {
                "tag": "note",
                "elements": [
                    {"tag": "plain_text", "content": f"由 HirePilot AI 智能招聘助手推送 · 候选人ID: {candidate.id}"}
                ],
            },
        ],
    }
    return {"msg_type": "interactive", "card": card}


def build_interview_report_card(
    session: InterviewSession,
    candidate: Candidate,
    jd: JobDescription,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Build authentic Feishu Interactive Card JSON for Scenario 2 post-interview report."""
    score = float(report.get("overall_score", session.overall_score))
    rec = report.get("hiring_recommendation", session.recommendation)
    dims_md = "  |  ".join(f"{d.get('dimension')}: **{d.get('score')}**" for d in report.get("dimensions", []))
    highlights_md = "\n".join(f"• {h}" for h in report.get("highlights", [])[:2])
    risks_md = "\n".join(f"• {r}" for r in report.get("potential_risks", [])[:2]) or "• 无显著风险"
    next_md = "\n".join(f"• {n}" for n in report.get("next_round_suggestions", [])[:2])

    card = {
        "config": {"wide_screen_mode": True, "enable_forward": True},
        "header": {
            "template": _header_template_for_score(score),
            "title": {
                "tag": "plain_text",
                "content": f"🎙️ AI 模拟面试评估报告 · {candidate.name}（{score:.1f} / 10）",
            },
            "subtitle": {
                "tag": "plain_text",
                "content": f"岗位：{jd.title} | 面试官：{session.persona_name} | 轮次：{session.current_turn}轮",
            },
        },
        "elements": [
            {
                "tag": "div",
                "fields": [
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**面试综合分**\n**{score:.1f} / 10**"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**评审结论**\n{rec}"}},
                ],
            },
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        f"**五维表现**：{dims_md}\n\n"
                        f"**核心总结**：{report.get('executive_summary', '')}\n\n"
                        f"**对话亮点**\n{highlights_md}\n\n"
                        f"**潜在风险**\n{risks_md}\n\n"
                        f"**下一轮考察建议**\n{next_md}"
                    ),
                },
            },
            {"tag": "hr"},
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "🏆 推进终面 / 录用"},
                        "type": "primary",
                        "value": {"action": "offer", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "📅 安排加面复核"},
                        "type": "default",
                        "value": {"action": "advance_interview", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "❌ 淘汰归档"},
                        "type": "danger",
                        "value": {"action": "rejected", "candidate_id": candidate.id, "candidate_name": candidate.name},
                    },
                ],
            },
        ],
    }
    return {"msg_type": "interactive", "card": card}


def push_interactive_card(
    db: Session,
    *,
    event_type: str,
    title: str,
    candidate_id: str,
    payload: dict[str, Any],
    session_id: str = "",
) -> FeishuEventLog:
    """Push interactive card to live Feishu Webhook or record in Dry-Run Sandbox."""
    mode = "live" if settings.is_feishu_webhook_configured else "simulated"
    status = "success"
    resp_data: dict[str, Any] = {}

    if mode == "live":
        outbound = dict(payload)
        if settings.feishu_webhook_secret.strip():
            ts = str(int(time.time()))
            outbound["timestamp"] = ts
            outbound["sign"] = _sign_webhook(ts, settings.feishu_webhook_secret.strip())
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.post(settings.feishu_webhook_url.strip(), json=outbound)
                resp_data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
                if r.status_code >= 400 or resp_data.get("code", 0) != 0:
                    status = "failed"
        except Exception as exc:
            status = "failed"
            resp_data = {"error": str(exc)}
    else:
        resp_data = {
            "code": 0,
            "msg": "Simulated Feishu Interactive Card delivered (configure FEISHU_WEBHOOK_URL in .env for live push)",
            "sandbox_interactive": True,
        }

    log = FeishuEventLog(
        event_type=event_type,
        direction="outbound",
        mode=mode,
        candidate_id=candidate_id,
        session_id=session_id,
        title=title,
        status=status,
        payload_json=json.dumps(payload, ensure_ascii=False),
        response_json=json.dumps(resp_data, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def _get_tenant_access_token() -> str:
    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    with httpx.Client(timeout=10.0) as client:
        r = client.post(
            url,
            json={"app_id": settings.feishu_app_id.strip(), "app_secret": settings.feishu_app_secret.strip()},
        )
        data = r.json()
        if data.get("code") == 0 and data.get("tenant_access_token"):
            return str(data["tenant_access_token"])
        raise RuntimeError(f"获取飞书 tenant_access_token 失败: {data}")


def sync_candidate_to_bitable(
    db: Session,
    candidate: Candidate,
    jd: JobDescription,
    interview_score: float | None = None,
) -> FeishuEventLog:
    """Sync structured candidate record into Feishu Bitable (多维表格)."""
    eval_data = json.loads(candidate.evaluation_json or "{}")
    fields = {
        "候选人姓名": candidate.name,
        "应聘岗位": jd.title,
        "工作年限": candidate.years_experience,
        "最高学历": candidate.education_level,
        "简历匹配分(0-10)": round(candidate.overall_score, 1),
        "简历匹配分展示": f"{candidate.overall_score:.1f} / 10",
        "证据核验率": f"{int(round(candidate.grounding_rate * 100))}%",
        "AI初筛建议": candidate.recommendation,
        "当前流程状态": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
        "核心命中技能": ", ".join(eval_data.get("matched_skills", [])[:8]),
        "核心风险提示": "；".join(r.get("category", "") for r in eval_data.get("red_flags", [])[:3]) or "无",
        "AI模拟面试分(0-10)": f"{interview_score:.1f} / 10" if interview_score is not None else "待面试",
        "联系方式": f"{candidate.phone} / {candidate.email}".strip(" /"),
    }
    payload = {"fields": fields}

    mode = "live" if settings.is_feishu_bitable_configured else "simulated"
    status = "success"
    resp_data: dict[str, Any] = {}

    if mode == "live":
        try:
            token = _get_tenant_access_token()
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            base_url = (
                f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
                f"{settings.feishu_bitable_app_token.strip()}/tables/{settings.feishu_bitable_table_id.strip()}/records"
            )
            with httpx.Client(timeout=10.0) as client:
                if candidate.feishu_record_id and not candidate.feishu_record_id.startswith("sim_"):
                    r = client.put(f"{base_url}/{candidate.feishu_record_id}", headers=headers, json=payload)
                else:
                    r = client.post(base_url, headers=headers, json=payload)
                resp_data = r.json()
                rec_id = resp_data.get("data", {}).get("record", {}).get("record_id")
                if rec_id:
                    candidate.feishu_record_id = rec_id
                elif resp_data.get("code", 0) != 0:
                    status = "failed"
        except Exception as exc:
            status = "failed"
            resp_data = {"error": str(exc)}
    else:
        sim_rec_id = candidate.feishu_record_id or f"sim_rec_{candidate.id[-6:]}"
        candidate.feishu_record_id = sim_rec_id
        resp_data = {
            "code": 0,
            "msg": "Simulated Feishu Bitable record synced",
            "data": {"record": {"record_id": sim_rec_id, "fields": fields}},
        }

    log = FeishuEventLog(
        event_type="bitable_sync",
        direction="outbound",
        mode=mode,
        candidate_id=candidate.id,
        title=f"同步飞书多维表格 · {candidate.name}",
        status=status,
        payload_json=json.dumps(payload, ensure_ascii=False),
        response_json=json.dumps(resp_data, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def handle_card_callback(db: Session, body: dict[str, Any]) -> dict[str, Any]:
    """Handle Feishu Interactive Card button click callbacks (v1 & v2 schema)."""
    # 1. URL Verification handshake
    if "challenge" in body:
        return {"challenge": body["challenge"]}

    # Extract button action value across Feishu v1 & v2 callback envelopes
    action_value = (
        body.get("event", {}).get("action", {}).get("value")
        or body.get("action", {}).get("value")
        or body.get("value")
        or {}
    )
    action = str(action_value.get("action", ""))
    candidate_id = str(action_value.get("candidate_id", ""))
    operator = str(body.get("operator", "飞书群审批人"))

    if action not in PIPELINE_STATUS_LABELS or not candidate_id:
        return {"toast": {"type": "warning", "content": "无效的审批指令或候选人 ID"}}

    cand = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not cand:
        return {"toast": {"type": "error", "content": f"未找到候选人 {candidate_id}"}}

    old_status = cand.pipeline_status
    cand.pipeline_status = action
    db.commit()
    db.refresh(cand)

    status_label = PIPELINE_STATUS_LABELS[action]
    log = FeishuEventLog(
        event_type="card_callback",
        direction="inbound",
        mode="live" if body.get("header") else "simulated",
        candidate_id=cand.id,
        title=f"飞书卡片审批回调 · {cand.name} → {status_label}",
        status="success",
        payload_json=json.dumps(body, ensure_ascii=False),
        response_json=json.dumps(
            {"old_status": old_status, "new_status": action, "operator": operator},
            ensure_ascii=False,
        ),
    )
    db.add(log)
    db.commit()

    return {
        "ok": True,
        "candidate_id": cand.id,
        "new_status": action,
        "status_label": status_label,
        "toast": {
            "type": "success",
            "content": f"已将「{cand.name}」状态更新为：{status_label}（操作人：{operator}）",
        },
    }


def handle_chatops_command(db: Session, text: str, operator: str = "飞书用户") -> dict[str, Any]:
    """Process Feishu group @HirePilot ChatOps natural/slash commands."""
    cmd = text.replace("@HirePilot", "").replace("@招聘助手", "").strip()
    candidates = db.query(Candidate).order_by(Candidate.overall_score.desc()).all()
    sessions = db.query(InterviewSession).all()

    if cmd in ("", "/帮助", "帮助", "help", "/help"):
        reply = (
            "🤖 **HirePilot 飞书招聘机器人指令集**\n"
            "• `/统计` — 查看当前招聘漏斗与候选人分布\n"
            "• `/高分候选人` — 列出 Top 5 高匹配度候选人及推荐结论\n"
            "• `/推进 <姓名>` — 一键将候选人状态流转为『已推进正式面试』\n"
            "• `/淘汰 <姓名>` — 一键将候选人归档为『已淘汰归档』"
        )
    elif cmd.startswith(("/统计", "统计", "漏斗", "概况")):
        total = len(candidates)
        adv = sum(1 for c in candidates if c.pipeline_status in ("advance_interview", "interviewing", "offer"))
        avg = round(sum(c.overall_score for c in candidates) / max(1, total), 1)
        reply = (
            f"📊 **实时招聘漏斗播报**\n"
            f"• 累计解析简历：**{total}** 份（平均匹配分 **{avg:.1f} / 10**）\n"
            f"• 已推进/面试中/录用：**{adv}** 人\n"
            f"• 已开展 AI 模拟面试：**{len(sessions)}** 场\n"
            f"• 状态分布："
            + "，".join(
                f"{PIPELINE_STATUS_LABELS[k]} {sum(1 for c in candidates if c.pipeline_status == k)}人"
                for k in ("screened", "advance_interview", "interviewing", "talent_pool", "offer", "rejected")
                if any(c.pipeline_status == k for c in candidates)
            )
        )
    elif cmd.startswith(("/高分", "高分", "/top", "推荐")):
        top = candidates[:5]
        if not top:
            reply = "当前人才库暂无候选人，请先在场景一上传 JD 与简历或加载演示包。"
        else:
            lines = [
                f"{i}. **{c.name}** — **{c.overall_score:.1f} / 10** | {c.recommendation} | 状态：{PIPELINE_STATUS_LABELS.get(c.pipeline_status, c.pipeline_status)}"
                for i, c in enumerate(top, start=1)
            ]
            reply = "🏆 **Top 高匹配候选人榜单**\n" + "\n".join(lines)
    elif cmd.startswith(("/推进", "推进")):
        target = cmd.replace("/推进", "").replace("推进", "").strip()
        matched = next((c for c in candidates if target and target in c.name), None)
        if not matched:
            reply = f"⚠️ 未找到姓名包含「{target}」的候选人，可先发送 `/高分候选人` 查看名单。"
        else:
            matched.pipeline_status = "advance_interview"
            db.commit()
            reply = f"✅ 操作成功！已由 {operator} 将候选人 **{matched.name}**（{matched.overall_score:.1f} / 10）推进至「已推进正式面试」，并可同步至飞书多维表格。"
    elif cmd.startswith(("/淘汰", "淘汰")):
        target = cmd.replace("/淘汰", "").replace("淘汰", "").strip()
        matched = next((c for c in candidates if target and target in c.name), None)
        if not matched:
            reply = f"⚠️ 未找到姓名包含「{target}」的候选人。"
        else:
            matched.pipeline_status = "rejected"
            db.commit()
            reply = f"🗂 操作成功！已将候选人 **{matched.name}** 更新为「已淘汰归档」。"
    else:
        reply = (
            f"收到指令「{cmd}」。当前支持 `/统计`、`/高分候选人`、`/推进 姓名`、`/淘汰 姓名`、` /帮助`。"
        )

    log = FeishuEventLog(
        event_type="chatops",
        direction="inbound",
        mode="simulated",
        title=f"飞书群聊 ChatOps · {cmd[:40]}",
        status="success",
        payload_json=json.dumps({"operator": operator, "text": text}, ensure_ascii=False),
        response_json=json.dumps({"reply": reply}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    return {"ok": True, "command": cmd, "reply": reply, "log_id": log.id}
