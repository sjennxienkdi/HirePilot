"""Feishu (Lark) Official WebSocket Long Connection & Group Resume Pipeline Bridge.

Enables ZERO-public-IP, ZERO-ngrok real-time bidirectional Feishu integration from a local machine:
1. Official `lark-oapi` WebSocket Client (`lark.ws.Client`) running in a dedicated daemon thread
   with an isolated Python 3.12 `asyncio` event loop (prevents conflict with FastAPI/Uvicorn's loop).
2. `im.message.receive_v1` handler:
   - Drop a `.pdf` / `.docx` / `.txt` resume directly in a Feishu recruiting group or bot DM:
     Downloads via `im/v1/messages/{message_id}/resources/{file_key}` -> runs full Scenario-1
     LangGraph screening + Harness grounding + Critic 12-question loop -> replies in Feishu
     with an interactive Card JSON 2.0 approval card + syncs Bitable!
   - Send `@HirePilot /统计 | /高分候选人 | /岗位列表 | /切换岗位 | /搜人 | /题本 | /推进 | /淘汰`:
     Executes ChatOps and actively replies inside Feishu via `im/v1/messages/{message_id}/reply`.
3. `card.action.trigger` handler:
   - Executes `handle_card_callback` within <200ms (well under Feishu's 3s SLA).
   - Returns `P2CardActionTriggerResponse` with BOTH `toast` AND inline updated Card JSON 2.0
     (`card: {"type": "raw", "data": ...}`), then kicks off non-blocking Bitable sync +
     auto Feishu Cloud Doc workbook creation in the background.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.feishu_agent import remember_chat_context, run_feishu_copilot_agent
from backend.agents.screening_graph import run_screening_pipeline
from backend.core import database as db_module
from backend.core.config import persist_env_values, settings
from backend.core.document_parser import DocumentParseError, extract_document
from backend.models.orm import Candidate, FeishuEventLog, JobDescription
from backend.services.feishu import (
    build_screening_card,
    download_im_file,
    handle_card_callback,
    handle_chatops_command,
    is_duplicate_feishu_event,
    push_interactive_card,
    reply_im_message,
    resolve_feishu_active_jd,
    send_im_message,
    sync_candidate_to_bitable,
)
from backend.services.flywheel import build_calibration_memory_xml

logger = logging.getLogger("hirepilot.feishu_ws")

RESUME_EXTS = {".pdf", ".docx", ".txt", ".md"}
_EVENT_DEDUP_LOCK = threading.Lock()
_SEEN_EVENT_IDS: list[str] = []
_SEEN_EVENT_SET: set[str] = set()
_BG_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="feishu-worker")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mark_event_seen(event_id: str) -> bool:
    """Return False if event_id was already seen in memory; otherwise record and return True."""
    clean = (event_id or "").strip()
    if not clean:
        return True
    with _EVENT_DEDUP_LOCK:
        if clean in _SEEN_EVENT_SET:
            return False
        _SEEN_EVENT_SET.add(clean)
        _SEEN_EVENT_IDS.append(clean)
        if len(_SEEN_EVENT_IDS) > 500:
            oldest = _SEEN_EVENT_IDS.pop(0)
            _SEEN_EVENT_SET.discard(oldest)
        return True


def _save_resume_bytes(candidate_id: str, filename: str, raw_bytes: bytes) -> None:
    if not raw_bytes:
        return
    base = Path(filename or "resume.pdf").name
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", base).strip()[:160] or "resume.pdf"
    upload_root = Path(settings.upload_dir)
    upload_root.mkdir(parents=True, exist_ok=True)
    try:
        (upload_root / f"{candidate_id}__{cleaned}").write_bytes(raw_bytes)
    except Exception:
        pass


def process_incoming_feishu_resume_file(
    db: Session,
    *,
    filename: str,
    raw_bytes: bytes,
    jd_id: str = "",
    chat_id: str = "",
    reply_message_id: str = "",
    operator: str = "飞书群成员",
    mode: str = "live",
    event_id: str = "",
) -> dict[str, Any]:
    """Run full Scenario-1 LangGraph screening on a resume dropped into Feishu, then push Card 2.0."""
    jd = resolve_feishu_active_jd(db, jd_id_override=jd_id)
    if not jd:
        err = "当前系统尚未创建任何岗位 JD，请先在 HirePilot Web 端创建或一键加载示范岗位后再发简历。"
        if mode == "live" and reply_message_id:
            reply_im_message(reply_message_id, text=f"⚠️ {err}")
        return {"ok": False, "error": err}

    try:
        doc = extract_document(filename, raw_bytes)
    except DocumentParseError as exc:
        err = f"简历「{filename}」解析失败：{exc}"
        if mode == "live" and reply_message_id:
            reply_im_message(reply_message_id, text=f"⚠️ {err}")
        return {"ok": False, "error": err}

    candidate_id = f"cand_{uuid.uuid4().hex[:10]}"
    _save_resume_bytes(candidate_id, doc.filename, raw_bytes)

    parsed_jd = json.loads(jd.parsed_json or "{}")
    calibration_memory, custom_weights, flywheel_meta = build_calibration_memory_xml(db, jd.id)

    result = run_screening_pipeline(
        candidate_id=candidate_id,
        jd_id=jd.id,
        filename=doc.filename,
        raw_jd_text=jd.raw_text,
        parsed_jd=parsed_jd,
        raw_resume_text=doc.text,
        calibration_memory=calibration_memory,
        custom_weights=custom_weights,
        flywheel_meta=flywheel_meta,
        generate_questions_mode="all",
    )

    parsed_resume = result["parsed_resume"]
    evaluation = result["evaluation"]
    questions = result["questions"]
    traces = result.get("traces", [])

    cand = Candidate(
        id=candidate_id,
        jd_id=jd.id,
        name=parsed_resume.get("name", "未命名候选人"),
        email=parsed_resume.get("email", ""),
        phone=parsed_resume.get("phone", ""),
        location=parsed_resume.get("location", ""),
        years_experience=float(parsed_resume.get("years_experience", 0.0)),
        education_level=parsed_resume.get("education_level", ""),
        source_filename=doc.filename,
        raw_text=doc.text,
        parsed_json=json.dumps(parsed_resume, ensure_ascii=False),
        evaluation_json=json.dumps(evaluation, ensure_ascii=False),
        questions_json=json.dumps(questions, ensure_ascii=False),
        harness_trace_json=json.dumps(traces, ensure_ascii=False),
        overall_score=float(evaluation.get("overall_score", 0.0)),
        semantic_similarity=float(evaluation.get("semantic_similarity", 0.0)),
        grounding_rate=float(evaluation.get("grounding_rate", 1.0)),
        recommendation=evaluation.get("recommendation", "待评估"),
        pipeline_status="screened",
    )
    db.add(cand)
    db.commit()
    db.refresh(cand)

    # Inject uploaded candidate into chat memory so HR can immediately say "把他推进面试 / 给他约一面 / 出个评审单"
    if chat_id or operator:
        remember_chat_context(
            chat_id or f"op:{operator}",
            candidate_id=cand.id,
            candidate_name=cand.name,
            jd_id=jd.id,
            system_note=(
                f"刚才已完成简历文件「{doc.filename}」的智能分析：候选人 {cand.name}（ID: {cand.id}），"
                f"岗位「{jd.title}」，匹配分 {cand.overall_score:.1f}/10，结论：{cand.recommendation}。"
            ),
        )

    # Record inbound resume drop audit event
    inbound_log = FeishuEventLog(
        event_type="feishu_resume_drop",
        direction="inbound",
        mode=mode,
        candidate_id=cand.id,
        idempotency_key=f"evt:{event_id}" if event_id else "",
        external_id=reply_message_id or chat_id,
        title=f"飞书群接收简历自动初筛 · {cand.name}（{cand.overall_score:.1f}/10）",
        status="success",
        payload_json=json.dumps(
            {"filename": doc.filename, "jd_id": jd.id, "jd_title": jd.title, "operator": operator, "chat_id": chat_id},
            ensure_ascii=False,
        ),
        response_json=json.dumps(
            {"candidate_id": cand.id, "overall_score": cand.overall_score, "recommendation": cand.recommendation},
            ensure_ascii=False,
        ),
    )
    db.add(inbound_log)
    db.commit()

    # Auto-sync to Feishu Bitable
    bitable_log = None
    if settings.feishu_auto_sync_bitable:
        try:
            bitable_log = sync_candidate_to_bitable(db, cand, jd, reason="飞书群收件初筛入库")
        except Exception:
            bitable_log = None

    # Build Card JSON 2.0 approval card and deliver directly to the originating Feishu chat!
    card_payload = build_screening_card(cand, jd, evaluation, len(questions))
    card_title = f"飞书群收件初筛审批卡片 · {cand.name}（{cand.overall_score:.1f} / 10）"

    if mode == "live" and settings.is_feishu_app_configured:
        if reply_message_id:
            send_res = reply_im_message(reply_message_id, card=card_payload)
        elif chat_id or settings.feishu_default_chat_id:
            send_res = send_im_message(chat_id or settings.feishu_default_chat_id, card=card_payload)
        else:
            send_res = {"ok": False, "message_id": "", "response": {"error": "无可用回复目标会话"}}

        card_log = FeishuEventLog(
            event_type="screening_card",
            direction="outbound",
            mode="live",
            candidate_id=cand.id,
            external_id=str(send_res.get("message_id") or ""),
            title=f"{card_title} [应用机器人]",
            status="success" if send_res.get("ok") else "failed",
            payload_json=json.dumps(card_payload, ensure_ascii=False),
            response_json=json.dumps(send_res.get("response") or {}, ensure_ascii=False),
        )
        db.add(card_log)
        db.commit()
    else:
        card_log = push_interactive_card(
            db,
            event_type="screening_card",
            title=card_title,
            candidate_id=cand.id,
            payload=card_payload,
            chat_id=chat_id,
        )

    return {
        "ok": True,
        "candidate_id": cand.id,
        "candidate_name": cand.name,
        "jd_id": jd.id,
        "jd_title": jd.title,
        "overall_score": cand.overall_score,
        "recommendation": cand.recommendation,
        "question_count": len(questions),
        "card_log_id": card_log.id,
        "bitable_log_id": bitable_log.id if bitable_log else None,
    }


def dispatch_feishu_im_message_payload(
    body: dict[str, Any],
    *,
    mode: str = "live",
) -> dict[str, Any]:
    """Process a normalized `im.message.receive_v1` event from either WebSocket or HTTP Webhook."""
    header = body.get("header") if isinstance(body.get("header"), dict) else {}
    event = body.get("event") if isinstance(body.get("event"), dict) else {}
    sender = event.get("sender") if isinstance(event.get("sender"), dict) else {}
    message = event.get("message") if isinstance(event.get("message"), dict) else {}

    # Ignore bot's own outbound messages to prevent echo loops
    if sender.get("sender_type") == "app":
        return {"ok": True, "ignored": "bot_self_message"}

    message_id = str(message.get("message_id") or "")
    event_id = str(header.get("event_id") or message_id or "")
    if event_id and not _mark_event_seen(event_id):
        return {"ok": True, "duplicate": True}

    chat_id = str(message.get("chat_id") or "")
    chat_type = str(message.get("chat_type") or "group")
    msg_type = str(message.get("message_type") or "text")
    raw_content = message.get("content") or ""
    mentions = message.get("mentions") or []
    sender_id_obj = sender.get("sender_id") if isinstance(sender.get("sender_id"), dict) else {}
    operator = str(sender_id_obj.get("open_id") or sender_id_obj.get("user_id") or "飞书用户")

    # Zero-config HR UX: auto-bind the first DM (`p2p`) or group chat_id when no default chat is bound yet,
    # so Web UI "推送飞书审批卡片" works immediately in 1-on-1 DM without creating any group!
    auto_bound_chat = False
    if mode == "live" and chat_id and not settings.feishu_default_chat_id.strip():
        settings.feishu_default_chat_id = chat_id
        auto_bound_chat = True
        try:
            persist_env_values({"FEISHU_DEFAULT_CHAT_ID": chat_id})
        except Exception:
            pass

    parsed_content: dict[str, Any] = {}
    if isinstance(raw_content, dict):
        parsed_content = raw_content
    elif isinstance(raw_content, str) and raw_content.strip():
        try:
            parsed_content = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed_content = {"text": raw_content}

    with db_module.SessionLocal() as db:
        if event_id and is_duplicate_feishu_event(db, event_id):
            return {"ok": True, "duplicate": True}

        # Case 1: Resume File Dropped Directly into Feishu Group / Bot DM!
        if msg_type == "file":
            file_key = str(parsed_content.get("file_key") or "")
            file_name = str(parsed_content.get("file_name") or "resume.pdf")
            ext = Path(file_name).suffix.lower()
            if ext not in RESUME_EXTS:
                if chat_type == "p2p" and mode == "live" and message_id:
                    reply_im_message(
                        message_id,
                        text=f"收到文件「{file_name}」，目前仅支持自动筛选 PDF / DOCX / TXT 简历文件。",
                    )
                return {"ok": True, "ignored": f"unsupported_ext:{ext}"}
            if not file_key or not message_id:
                return {"ok": False, "error": "缺少 file_key 或 message_id"}

            active_jd = resolve_feishu_active_jd(db)
            jd_hint = f"「{active_jd.title}」" if active_jd else "当前岗位"
            if mode == "live" and settings.is_feishu_app_configured:
                reply_im_message(
                    message_id,
                    text=(
                        f"📄 已收到简历「{file_name}」，正在对照岗位 {jd_hint} 执行 "
                        f"LangGraph 结构化解析、原文证据链打分与 12 道自反思定制出题，请稍候..."
                    ),
                )
                try:
                    raw_bytes = download_im_file(message_id, file_key)
                except Exception as exc:
                    reply_im_message(message_id, text=f"❌ 下载简历文件失败：{exc}")
                    return {"ok": False, "error": str(exc)}
            else:
                return {"ok": False, "error": "非 Live 模式下无法从飞书服务器拉取 file_key"}

            return process_incoming_feishu_resume_file(
                db,
                filename=file_name,
                raw_bytes=raw_bytes,
                chat_id=chat_id,
                reply_message_id=message_id,
                operator=operator,
                mode=mode,
                event_id=event_id,
            )

        # Case 2: Text Message (@HirePilot ChatOps / DM)
        text = str(parsed_content.get("text") or body.get("text") or "").strip()
        if not text:
            return {"ok": True, "ignored": "empty_text"}

        # In group chats, only respond when bot is mentioned or user typed an explicit `/` command
        if chat_type == "group":
            has_trigger = (
                bool(mentions)
                or "@HirePilot" in text
                or "@招聘助手" in text
                or text.startswith("/")
            )
            if not has_trigger:
                return {"ok": True, "ignored": "group_non_mention_chatter"}

        # Fast path for explicit slash commands & simple greetings; natural language routes to ReAct Copilot Agent!
        stripped_text = re.sub(r"<at\b[^>]*>.*?</at>", " ", text, flags=re.IGNORECASE)
        stripped_text = re.sub(r"@_user_\d+", " ", stripped_text).replace("@HirePilot", " ").replace("@招聘助手", " ").strip()
        is_legacy_slash = stripped_text.startswith("/") or stripped_text.lower() in (
            "", "帮助", "help", "你好", "您好", "hi", "hello", "在吗", "开始", "菜单"
        )
        if is_legacy_slash:
            res = handle_chatops_command(
                db,
                text,
                operator=operator,
                mode=mode,
                event_id=event_id,
                chat_id=chat_id,
            )
        else:
            res = run_feishu_copilot_agent(
                db,
                text,
                operator=operator,
                chat_id=chat_id,
                mode=mode,
                event_id=event_id,
            )
            tools_used = res.get("tools_used") or []
            if tools_used and res.get("reply"):
                chain = " → ".join(t["tool"] for t in tools_used[:6])
                res["reply"] = f"{res['reply']}\n\n⚡ Agent 执行链：{chain}"

        if auto_bound_chat and res.get("reply"):
            channel_label = "当前私聊会话" if chat_type == "p2p" else "当前飞书群"
            res["reply"] = (
                f"{res['reply']}\n\n"
                f"🔗 已自动绑定{channel_label}（`{chat_id}`）作为审批卡片推送通道，Web 端点击推送也将直达这里！"
            )
        if mode == "live" and settings.is_feishu_app_configured and message_id and res.get("reply"):
            reply_res = reply_im_message(message_id, text=res["reply"])
            res["im_reply_ok"] = reply_res.get("ok", False)
            res["im_reply_message_id"] = reply_res.get("message_id", "")
        return res


class FeishuWebSocketManager:
    """Thread-safe lifecycle manager for official `lark-oapi` WebSocket Long Connection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any = None
        self._stop_requested = False

        self.state: str = "disabled"  # disabled | starting | connected | reconnecting | error | stopped
        self.last_error: str = ""
        self.connected_at: str = ""
        self.last_event_at: str = ""
        self.events_received: int = 0
        self.app_id_active: str = ""

    @property
    def sdk_available(self) -> bool:
        try:
            import lark_oapi  # noqa: F401
            return True
        except Exception:
            return False

    def get_status(self) -> dict[str, Any]:
        return {
            "sdk_available": self.sdk_available,
            "enabled": bool(settings.feishu_enable_ws),
            "app_configured": settings.is_feishu_app_configured,
            "state": self.state,
            "connected": self.state == "connected",
            "app_id_active": self.app_id_active,
            "connected_at": self.connected_at,
            "last_event_at": self.last_event_at,
            "events_received": self.events_received,
            "last_error": self.last_error,
        }

    def start_if_configured(self) -> dict[str, Any]:
        if not settings.feishu_enable_ws:
            self.state = "disabled"
            self.last_error = "FEISHU_ENABLE_WS=false"
            return self.get_status()
        if not settings.is_feishu_app_configured:
            self.state = "disabled"
            self.last_error = "未配置 FEISHU_APP_ID / FEISHU_APP_SECRET"
            return self.get_status()
        if not self.sdk_available:
            self.state = "error"
            self.last_error = "未安装 lark-oapi SDK（请执行 uv sync 或 pip install lark-oapi）"
            return self.get_status()

        with self._lock:
            if self._thread and self._thread.is_alive() and self.app_id_active == settings.feishu_app_id.strip():
                return self.get_status()

        self.stop()
        with self._lock:
            self._stop_requested = False
            self.state = "starting"
            self.last_error = ""
            self.app_id_active = settings.feishu_app_id.strip()
            app_id = settings.feishu_app_id.strip()
            app_secret = settings.feishu_app_secret.strip()
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(app_id, app_secret),
                name="feishu-ws-longconn",
                daemon=True,
            )
            self._thread.start()
        return self.get_status()

    def restart(self) -> dict[str, Any]:
        self.stop()
        return self.start_if_configured()

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            loop = self._loop
            client = self._client
            thread = self._thread
            self._loop = None
            self._client = None
            self._thread = None

        if client is not None:
            try:
                client._auto_reconnect = False
            except Exception:
                pass

        if loop and not loop.is_closed():
            try:
                async def _shutdown():
                    if client is not None and getattr(client, "_conn", None) is not None:
                        try:
                            await client._conn.close()
                        except Exception:
                            pass
                    loop.stop()

                asyncio.run_coroutine_threadsafe(_shutdown(), loop)
            except Exception:
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except Exception:
                    pass

        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

        if self.state != "disabled":
            self.state = "stopped"

    def _run_worker(self, app_id: str, app_secret: str) -> None:
        """Run `lark_oapi.ws.Client` inside an isolated asyncio event loop thread with resilient auto-retry."""
        import time as _time

        try:
            import lark_oapi as lark
            from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
            from lark_oapi.event.callback.model.p2_card_action_trigger import (
                P2CardActionTrigger,
                P2CardActionTriggerResponse,
            )
            from lark_oapi.ws import client as ws_mod
        except Exception as exc:
            self.state = "error"
            self.last_error = f"加载 lark-oapi 失败: {exc}"
            return

        attempt = 0
        while not self._stop_requested:
            attempt += 1
            worker_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(worker_loop)
            ws_mod.loop = worker_loop
            with self._lock:
                if self._stop_requested:
                    worker_loop.close()
                    return
                self._loop = worker_loop

            def _on_im_message(data: P2ImMessageReceiveV1) -> None:
                self.events_received += 1
                self.last_event_at = _utc_iso()
                try:
                    raw_dict = json.loads(lark.JSON.marshal(data))
                except Exception as exc:
                    logger.warning("Failed to serialize P2ImMessageReceiveV1: %s", exc)
                    return
                logger.info(
                    "Feishu WS received im.message.receive_v1 (total=%d)",
                    self.events_received,
                )
                _BG_EXECUTOR.submit(self._safe_dispatch_im, raw_dict)

            def _on_card_action(data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
                self.events_received += 1
                self.last_event_at = _utc_iso()
                logger.info(
                    "Feishu WS received card.action.trigger (total=%d)",
                    self.events_received,
                )
                try:
                    raw_dict = json.loads(lark.JSON.marshal(data))
                except Exception as exc:
                    return P2CardActionTriggerResponse(
                        {"toast": {"type": "error", "content": f"解析卡片回调失败: {exc}"}}
                    )

                with db_module.SessionLocal() as db:
                    result = handle_card_callback(db, raw_dict, mode="live", run_background_post_actions=True)

                resp_dict: dict[str, Any] = {}
                if result.get("toast"):
                    resp_dict["toast"] = result["toast"]
                if result.get("card"):
                    resp_dict["card"] = result["card"]
                return P2CardActionTriggerResponse(resp_dict)

            event_handler = (
                lark.EventDispatcherHandler.builder("", "")
                .register_p2_im_message_receive_v1(_on_im_message)
                .register_p2_card_action_trigger(_on_card_action)
                .build()
            )

            ws_client = ws_mod.Client(
                app_id=app_id,
                app_secret=app_secret,
                event_handler=event_handler,
                log_level=lark.LogLevel.INFO,
                auto_reconnect=True,
            )

            def _on_reconnecting() -> None:
                if not self._stop_requested:
                    self.state = "reconnecting"

            def _on_reconnected() -> None:
                if not self._stop_requested:
                    self.state = "connected"
                    self.connected_at = _utc_iso()
                    self.last_error = ""

            ws_client.on_reconnecting = _on_reconnecting
            ws_client.on_reconnected = _on_reconnected
            with self._lock:
                self._client = ws_client

            try:
                worker_loop.run_until_complete(ws_client._connect())
                if self._stop_requested:
                    break
                attempt = 0
                self.state = "connected"
                self.connected_at = _utc_iso()
                self.last_error = ""
                worker_loop.create_task(ws_client._ping_loop())
                worker_loop.run_forever()
            except Exception as exc:
                if self._stop_requested:
                    break
                self.state = "reconnecting"
                self.last_error = str(exc)[:300]
                logger.warning("Feishu WebSocket handshake/run error (attempt %d): %s", attempt, exc)
                backoff = min(2 * attempt, 15)
                for _ in range(backoff * 2):
                    if self._stop_requested:
                        break
                    _time.sleep(0.5)
            finally:
                try:
                    ws_client._auto_reconnect = False
                    if not worker_loop.is_closed():
                        pending = asyncio.all_tasks(worker_loop)
                        for t in pending:
                            t.cancel()
                        if pending:
                            worker_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                        worker_loop.close()
                except Exception:
                    pass

    @staticmethod
    def _safe_dispatch_im(raw_dict: dict[str, Any]) -> None:
        try:
            dispatch_feishu_im_message_payload(raw_dict, mode="live")
        except Exception as exc:
            logger.exception("Error dispatching Feishu IM event: %s", exc)


feishu_ws_manager = FeishuWebSocketManager()
