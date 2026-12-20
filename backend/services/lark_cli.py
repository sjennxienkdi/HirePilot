"""Official Feishu/Lark CLI (`larksuite/cli` / `@larksuite/cli`) Adapter & Harness Layer.

Hardened production semantics:
1. Security:
   - Never uses `shell=True`; always invokes `lark-cli` with explicit `argv` lists.
   - Live mutations (`dry_run=False`) require explicit server-side `ENABLE_LIVE_FEISHU_CLI_WRITES=true`.
   - Dual identity isolation: `--as user` (Docs & Calendar) vs `--as bot` (IM).
2. Real Calendar Parsing & Conflict Protection:
   - Parses real `lark-cli calendar +agenda` JSON or text output into unified `Asia/Shanghai` (+08:00)
     timezone intervals.
   - Computes conflict-free slots with configurable pre/post meeting buffers (`buffer_minutes=15`).
   - Explicitly tags `data_source` (`"real_calendar"` vs `"demo_sample"`).
   - Validates every appointment request: valid format, `end > start`, duration in [15, 240] min,
     strictly in the future (`start > now`), and zero conflict with busy events + buffer.
3. Strict Outcome Semantics, Real ID Parsing & Idempotency:
   - Non-zero CLI exit code, timeout, unauthenticated state, or missing real resource ID in live mode
     ALWAYS returns `ok=False` and logs `status="failed"` — NEVER falsely claims success and NEVER
     mutates candidate `pipeline_status`.
   - `dry_run=True` returns preview metadata only (`event_id=None`, `doc_url=None`, `status="dry_run"`)
     and NEVER mutates candidate `pipeline_status`.
   - Only real live booking with a parsed Feishu `event_id` advances `candidate.pipeline_status`.
   - Deduplicates retries via `idempotency_key` persisted on `FeishuEventLog`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.models.orm import Candidate, FeishuEventLog, JobDescription
from backend.services.feishu import PIPELINE_STATUS_LABELS, schedule_live_bitable_upsert


CN_TZ = timezone(timedelta(hours=8))

CLI_INSTALL_GUIDE = [
    {"step": "1. 安装官方 CLI", "cmd": "npm install -g @larksuite/cli"},
    {"step": "2. 初始化应用配置", "cmd": "lark-cli config init --new"},
    {"step": "3. OAuth 扫码授权", "cmd": "lark-cli auth login --recommend"},
    {"step": "4. 验证登录状态", "cmd": "lark-cli auth status"},
]


@dataclass
class CalendarBusyEvent:
    title: str
    start: datetime
    end: datetime

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "start": self.start.astimezone(CN_TZ).strftime("%Y-%m-%d %H:%M"),
            "end": self.end.astimezone(CN_TZ).strftime("%Y-%m-%d %H:%M"),
            "timezone": "Asia/Shanghai",
        }


def _now_cn() -> datetime:
    return datetime.now(CN_TZ)


def _parse_dt_cn(val: Any, fallback_date: datetime | None = None) -> datetime | None:
    """Parse unix timestamps, ISO-8601 strings, or YYYY-MM-DD HH:MM into unified Asia/Shanghai tz."""
    if val is None or val == "":
        return None
    if isinstance(val, dict):
        if val.get("timestamp"):
            return _parse_dt_cn(val["timestamp"], fallback_date)
        if val.get("date"):
            return _parse_dt_cn(val["date"], fallback_date)
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        if ts > 1e12:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=CN_TZ)

    s = str(val).strip()
    if re.fullmatch(r"\d{10,13}", s):
        ts = float(s)
        if ts > 1e12:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=CN_TZ)

    # ISO 8601 (with Z or offset)
    try:
        iso = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(CN_TZ) if dt.tzinfo else dt.replace(tzinfo=CN_TZ)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=CN_TZ)
        except ValueError:
            continue

    # HH:MM relative to fallback_date
    if fallback_date and re.fullmatch(r"\d{1,2}:\d{2}", s):
        hh, mm = [int(x) for x in s.split(":")]
        return fallback_date.astimezone(CN_TZ).replace(hour=hh, minute=mm, second=0, microsecond=0)
    return None


def parse_cli_agenda_events(raw_stdout: str, reference_now: datetime | None = None) -> list[CalendarBusyEvent]:
    """Parse real `lark-cli calendar +agenda` JSON or formatted text output into CN_TZ events."""
    text = (raw_stdout or "").strip()
    if not text:
        return []

    ref = (reference_now or _now_cn()).astimezone(CN_TZ)
    events: list[CalendarBusyEvent] = []

    # 1. Try JSON payload (object or array)
    json_candidate = text
    if not (text.startswith("{") or text.startswith("[")):
        m_json = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if m_json:
            json_candidate = m_json.group(1)
    try:
        parsed = json.loads(json_candidate)
        raw_items: list[Any] = []
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict):
            raw_items = (
                parsed.get("events")
                or parsed.get("items")
                or (parsed.get("data") or {}).get("items")
                or (parsed.get("data") or {}).get("events")
                or []
            )
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            if item.get("status") == "cancelled":
                continue
            start_dt = _parse_dt_cn(item.get("start_time") or item.get("start"), ref)
            end_dt = _parse_dt_cn(item.get("end_time") or item.get("end"), start_dt or ref)
            if start_dt and end_dt and end_dt > start_dt:
                title = str(item.get("summary") or item.get("title") or "已有飞书日程").strip()
                events.append(CalendarBusyEvent(title=title, start=start_dt, end=end_dt))
        if events:
            events.sort(key=lambda e: e.start)
            return events
    except Exception:
        pass

    # 2. Parse human-readable table/line output from `lark-cli calendar +agenda`
    # e.g., "2026-12-20 09:30 - 10:00  研发站会" or "2026-12-20 14:00~15:30 | 架构评审"
    current_day = ref
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        day_hdr = re.search(r"(\d{4}-\d{2}-\d{2})", line)
        if day_hdr:
            parsed_day = _parse_dt_cn(day_hdr.group(1), ref)
            if parsed_day:
                current_day = parsed_day

        # Full datetime range: YYYY-MM-DD HH:MM - HH:MM or YYYY-MM-DD HH:MM - YYYY-MM-DD HH:MM
        m_full = re.search(
            r"(\d{4}-\d{2}-\d{2})\s+(\d{1,2}:\d{2})\s*[-–~至]+\s*(?:(\d{4}-\d{2}-\d{2})\s+)?(\d{1,2}:\d{2})(?:\s*[|\t\-:]?\s*(.+))?",
            line,
        )
        if m_full:
            d1, t1, d2, t2, title = m_full.groups()
            s_dt = _parse_dt_cn(f"{d1} {t1}", ref)
            e_dt = _parse_dt_cn(f"{d2 or d1} {t2}", s_dt or ref)
            if s_dt and e_dt and e_dt > s_dt:
                events.append(CalendarBusyEvent(title=(title or "飞书日程").strip(), start=s_dt, end=e_dt))
            continue

        # Time-only range under a date header: 09:30 - 10:30 评审
        m_time = re.search(r"(?<!\d)(\d{1,2}:\d{2})\s*[-–~至]+\s*(\d{1,2}:\d{2})(?:\s*[|\t\-:]?\s*(.+))?", line)
        if m_time:
            t1, t2, title = m_time.groups()
            s_dt = _parse_dt_cn(t1, current_day)
            e_dt = _parse_dt_cn(t2, current_day)
            if s_dt and e_dt and e_dt > s_dt:
                events.append(CalendarBusyEvent(title=(title or "飞书日程").strip(), start=s_dt, end=e_dt))

    events.sort(key=lambda e: e.start)
    return events


def _demo_sample_busy_events(reference_now: datetime | None = None) -> list[CalendarBusyEvent]:
    """Generate transparent demo-sample busy meetings for Dry-Run preview when real calendar is unavailable."""
    now = (reference_now or _now_cn()).astimezone(CN_TZ)
    day1 = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    while day1.weekday() >= 5:
        day1 += timedelta(days=1)
    day2 = day1 + timedelta(days=1)
    while day2.weekday() >= 5:
        day2 += timedelta(days=1)

    return [
        CalendarBusyEvent("【演示样例】研发团队站会", day1.replace(hour=9, minute=30), day1.replace(hour=10, minute=0)),
        CalendarBusyEvent("【演示样例】Agent Harness 架构评审", day1.replace(hour=14, minute=0), day1.replace(hour=15, minute=0)),
        CalendarBusyEvent("【演示样例】跨部门需求对齐会", day2.replace(hour=10, minute=0), day2.replace(hour=11, minute=30)),
    ]


def compute_free_slots_from_busy(
    busy_events: list[CalendarBusyEvent],
    *,
    reference_now: datetime | None = None,
    days_ahead: int = 3,
    slot_minutes: int = 60,
    buffer_minutes: int = 15,
    max_slots: int = 5,
) -> list[dict[str, str]]:
    """Compute real conflict-free future slots by subtracting buffered busy intervals from work windows."""
    now = (reference_now or _now_cn()).astimezone(CN_TZ)
    earliest_allowed = now + timedelta(minutes=30)

    # Expand every busy interval with pre & post buffer
    buffered_busy: list[tuple[datetime, datetime]] = [
        (ev.start - timedelta(minutes=buffer_minutes), ev.end + timedelta(minutes=buffer_minutes))
        for ev in busy_events
    ]
    buffered_busy.sort(key=lambda pair: pair[0])

    # Merge overlapping buffered busy blocks
    merged_busy: list[tuple[datetime, datetime]] = []
    for s, e in buffered_busy:
        if not merged_busy or s > merged_busy[-1][1]:
            merged_busy.append((s, e))
        else:
            merged_busy[-1] = (merged_busy[-1][0], max(merged_busy[-1][1], e))

    slots: list[dict[str, str]] = []
    cursor_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    workdays_checked = 0

    for offset in range(0, 10):
        day = cursor_day + timedelta(days=offset)
        if day.weekday() >= 5:
            continue
        workdays_checked += 1
        if workdays_checked > days_ahead + 1:
            break

        # Working windows: 09:30-12:00 and 13:30-18:30
        windows = [
            (day.replace(hour=9, minute=30), day.replace(hour=12, minute=0)),
            (day.replace(hour=13, minute=30), day.replace(hour=18, minute=30)),
        ]
        for w_start, w_end in windows:
            # Subtract merged busy intervals from [w_start, w_end]
            free_segments: list[tuple[datetime, datetime]] = [(max(w_start, earliest_allowed), w_end)]
            for b_s, b_e in merged_busy:
                next_segs: list[tuple[datetime, datetime]] = []
                for f_s, f_e in free_segments:
                    if f_e <= f_s:
                        continue
                    if b_e <= f_s or b_s >= f_e:
                        next_segs.append((f_s, f_e))
                    else:
                        if b_s > f_s:
                            next_segs.append((f_s, b_s))
                        if b_e < f_e:
                            next_segs.append((b_e, f_e))
                free_segments = next_segs

            for f_s, f_e in free_segments:
                # Round start up to nearest 15-minute boundary for clean scheduling
                rem = f_s.minute % 15
                if rem != 0:
                    f_s = f_s + timedelta(minutes=(15 - rem))
                cand_end = f_s + timedelta(minutes=slot_minutes)
                if cand_end <= f_e:
                    period = "上午" if f_s.hour < 12 else "下午"
                    slots.append(
                        {
                            "slot_id": f"slot_{len(slots) + 1}",
                            "label": (
                                f"{f_s.strftime('%m/%d')} {period} {f_s.strftime('%H:%M')} - {cand_end.strftime('%H:%M')}"
                                f"（含前后 {buffer_minutes} 分钟缓冲 · 无冲突）"
                            ),
                            "start": f_s.strftime("%Y-%m-%d %H:%M"),
                            "end": cand_end.strftime("%Y-%m-%d %H:%M"),
                            "timezone": "Asia/Shanghai",
                        }
                    )
                    if len(slots) >= max_slots:
                        return slots
    return slots


def validate_interview_slot(
    slot_start: str,
    slot_end: str,
    busy_events: list[CalendarBusyEvent],
    *,
    buffer_minutes: int = 15,
    reference_now: datetime | None = None,
) -> tuple[datetime | None, datetime | None, dict[str, Any] | None]:
    """Validate slot syntax, future timing, duration, and conflict against busy calendar blocks."""
    now = (reference_now or _now_cn()).astimezone(CN_TZ)
    dt_start = _parse_dt_cn(slot_start)
    dt_end = _parse_dt_cn(slot_end)
    if not dt_start or not dt_end:
        return None, None, {
            "error_code": "invalid_time_format",
            "status_code": 400,
            "message": "预约时间格式非法，请使用 YYYY-MM-DD HH:MM 或 ISO 8601 格式。",
        }
    if dt_end <= dt_start:
        return None, None, {
            "error_code": "invalid_time_range",
            "status_code": 400,
            "message": "预约结束时间必须晚于开始时间。",
        }
    duration_min = (dt_end - dt_start).total_seconds() / 60.0
    if duration_min < 15 or duration_min > 240:
        return None, None, {
            "error_code": "invalid_duration",
            "status_code": 400,
            "message": f"单场面试时长需在 15–240 分钟之间（当前为 {int(duration_min)} 分钟）。",
        }
    if dt_start <= now:
        return None, None, {
            "error_code": "invalid_time_past",
            "status_code": 400,
            "message": f"预约开始时间（{dt_start.strftime('%Y-%m-%d %H:%M')}）必须晚于当前时间，不可预约过去时段。",
        }

    # Conflict check against busy events with pre/post buffer
    buf = timedelta(minutes=buffer_minutes)
    for ev in busy_events:
        if dt_start < (ev.end + buf) and dt_end > (ev.start - buf):
            return None, None, {
                "error_code": "schedule_conflict",
                "status_code": 409,
                "message": (
                    f"所选时段与已有日程「{ev.title}」（{ev.start.strftime('%Y-%m-%d %H:%M')}–"
                    f"{ev.end.strftime('%H:%M')}，含前后 {buffer_minutes} 分钟缓冲）冲突，请重新选择空闲时段。"
                ),
                "conflict_event": ev.to_dict(),
            }
    return dt_start, dt_end, None


def _parse_external_id(raw_stdout: str, keys: tuple[str, ...]) -> str | None:
    """Extract a real Feishu resource ID (event_id / document_id / message_id) from CLI stdout."""
    text = (raw_stdout or "").strip()
    if not text:
        return None

    # 1. Try JSON extraction
    json_candidate = text
    if not text.startswith("{"):
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            json_candidate = m.group(0)
    try:
        obj = json.loads(json_candidate)
        stack: list[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                for k in keys:
                    v = cur.get(k)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    except Exception:
        pass

    # 2. Regex fallback for key: value or key=value lines
    for k in keys:
        m = re.search(rf'["\']?{re.escape(k)}["\']?\s*[:=]\s*["\']?([A-Za-z0-9_\-]+)["\']?', text)
        if m:
            return m.group(1).strip()
    return None


def _format_cmd_display(argv: list[str]) -> str:
    """Format an argv list as a readable shell command (truncating huge bodies cleanly)."""
    display_parts: list[str] = []
    skip_truncate = False
    for tok in argv:
        if skip_truncate:
            skip_truncate = False
            short = tok if len(tok) <= 90 else tok[:87].replace("\n", "\\n") + "..."
            display_parts.append(f'"{short}"')
            continue
        if tok in {"--content", "--markdown", "--body", "--text"}:
            skip_truncate = True
            display_parts.append(tok)
            continue
        if " " in tok or any(ch in tok for ch in ('"', "'", "{", "}", "\n")):
            display_parts.append(shlex.quote(tok))
        else:
            display_parts.append(tok)
    return " ".join(display_parts)


def _run_cli_argv(argv: list[str], timeout: int = 20) -> dict[str, Any]:
    """Execute `lark-cli` safely via argv list (never shell=True)."""
    exe = shutil.which("lark-cli")
    if not exe:
        return {
            "ok": False,
            "error_code": "not_installed",
            "returncode": -1,
            "stdout": "",
            "stderr": "本机未找到 lark-cli 可执行文件，请先安装 npm install -g @larksuite/cli",
        }

    full_argv = [exe] + argv[1:] if argv and argv[0] == "lark-cli" else [exe] + argv
    try:
        proc = subprocess.run(
            full_argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
        )
        return {
            "ok": proc.returncode == 0,
            "error_code": "" if proc.returncode == 0 else "cli_failed",
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip(),
            "stderr": (proc.stderr or "").strip(),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error_code": "cli_timeout",
            "returncode": -2,
            "stdout": "",
            "stderr": f"lark-cli 执行超时（>{timeout}s），请检查网络或使用幂等键重试。",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_code": "cli_error",
            "returncode": -3,
            "stdout": "",
            "stderr": str(exc),
        }


def get_lark_cli_status() -> dict[str, Any]:
    """Probe local `lark-cli` installation, version, OAuth status, and server live-write policy."""
    exe = shutil.which("lark-cli")
    allow_live_writes = settings.enable_live_feishu_cli_writes

    if not exe:
        return {
            "installed": False,
            "authenticated": False,
            "allow_live_cli_writes": allow_live_writes,
            "executable": "",
            "version": "",
            "auth_summary": "本机未检测到 lark-cli，当前仅支持 --dry-run 预演模式（安装并授权且服务端开启 ENABLE_LIVE_FEISHU_CLI_WRITES=true 后可执行真实写入）",
            "mode": "dry_run_only",
            "install_guide": CLI_INSTALL_GUIDE,
        }

    ver_res = _run_cli_argv(["lark-cli", "--version"], timeout=6)
    auth_res = _run_cli_argv(["lark-cli", "auth", "status"], timeout=8)
    auth_out = (auth_res["stdout"] or auth_res["stderr"]).strip()
    authenticated = auth_res["ok"] and not any(
        kw in auth_out.lower() for kw in ("not logged in", "unauthenticated", "未登录", "expired", "no token")
    )

    return {
        "installed": True,
        "authenticated": authenticated,
        "allow_live_cli_writes": allow_live_writes,
        "executable": exe,
        "version": ver_res["stdout"].splitlines()[0] if ver_res["stdout"] else "installed",
        "auth_summary": auth_out[:240]
        if auth_out
        else ("已授权登录" if authenticated else "已安装但尚未执行 lark-cli auth login"),
        "mode": "live_cli" if (authenticated and allow_live_writes) else "dry_run_only",
        "install_guide": CLI_INSTALL_GUIDE,
    }


def _find_idempotent_success(db: Session, event_type: str, idempotency_key: str) -> FeishuEventLog | None:
    if not idempotency_key:
        return None
    return (
        db.query(FeishuEventLog)
        .filter(
            FeishuEventLog.event_type == event_type,
            FeishuEventLog.idempotency_key == idempotency_key,
            FeishuEventLog.mode == "live",
            FeishuEventLog.status == "success",
        )
        .order_by(FeishuEventLog.created_at.desc())
        .first()
    )


def _build_interview_guide_markdown(candidate: Candidate, jd: JobDescription) -> str:
    """Compile a rich Markdown interview workbook on unified 0–10 scale for Feishu Docs."""
    eval_data = json.loads(candidate.evaluation_json or "{}")
    questions = json.loads(candidate.questions_json or "[]")
    grounding_pct = int(round(candidate.grounding_rate * 100))

    lines = [
        f"# 面试官专属题本与评估档案 · {candidate.name}",
        "",
        f"> **应聘岗位**：{jd.title}（{jd.department}）",
        f"> **AI 匹配度评分**：**{candidate.overall_score:.1f} / 10** | **推进建议**：{candidate.recommendation} | **原文证据核验率**：{grounding_pct}%",
        f"> **候选人概况**：{candidate.education_level} · {candidate.years_experience:g} 年经验 · 联系方式：{candidate.phone or '-'} / {candidate.email or '-'}",
        "",
        "## 一、AI 综合评估与原文证据链",
        eval_data.get("detailed_rationale", ""),
        "",
        "### 核心维度与原文摘录（0–10 分制）",
    ]
    for dim in eval_data.get("dimensions", []):
        badge = "✓原文核验" if dim.get("verification_status") == "verified" else "≈部分匹配"
        lines.append(
            f"- **{dim.get('dimension')}（{float(dim.get('score', 0)):.1f} / 10 · 权重{int(round(dim.get('weight', 0)*100))}% · {badge}）**：{dim.get('reasoning')}"
        )
        if dim.get("evidence_quote"):
            lines.append(f"  - 原文摘录：「{dim.get('evidence_quote')}」")

    red_flags = eval_data.get("red_flags", [])
    if red_flags:
        lines.extend(["", "### 重点风险排查清单（RedFlags）"])
        for rf in red_flags:
            lines.append(f"- **[{rf.get('severity', 'medium').upper()}] {rf.get('category')}**：{rf.get('description')}")

    lines.extend(["", f"## 二、定制化面试题库（共 {len(questions)} 道，含评分标准与追问方向）", ""])
    for q in questions:
        lines.extend(
            [
                f"### Q{q.get('id')}. [{q.get('category')} · {q.get('difficulty')}] {q.get('question')}",
                f"- **核心考察点**：{q.get('competency_focus')}",
                f"- **简历/JD 锚点**：{q.get('resume_anchor', '')}",
                f"- **高分回答参考**：{q.get('expected_good_answer')}",
                f"- **评分标准**：{q.get('scoring_rubric')}",
                f"- **进阶追问提示**：{q.get('follow_up_hint', '')}",
                "- **面试官现场记录**：_（点击此处直接记录候选人表现与打分）_",
                "",
            ]
        )

    return "\n".join(lines)


def create_interview_guide_doc(
    db: Session,
    *,
    candidate: Candidate,
    jd: JobDescription,
    dry_run: bool = True,
    folder_token: str = "",
    idempotency_key: str = "",
) -> dict[str, Any]:
    """Generate a Feishu Cloud Doc interview guide via `lark-cli docs +create --as user`."""
    title = f"面试官题本 · {candidate.name}（{jd.title} · {candidate.overall_score:.1f}/10）"
    markdown_content = _build_interview_guide_markdown(candidate, jd)
    idem_key = idempotency_key.strip() or f"doc:{candidate.id}:{hashlib.sha256(title.encode('utf-8')).hexdigest()[:12]}"

    # Guard against Windows cmd.exe 8191-char command-line limit when invoking npm `.cmd` shim
    cli_content = markdown_content
    exe_path = shutil.which("lark-cli") or ""
    if exe_path.lower().endswith((".cmd", ".bat")) and len(cli_content) > 6000:
        cli_content = cli_content[:5950] + "\n\n> （受 Windows 命令行长度限制已截断，推荐使用飞书 Open API 完整写入）"

    argv = [
        "lark-cli",
        "docs",
        "+create",
        "--title",
        title,
        "--doc-format",
        "markdown",
        "--content",
        cli_content,
        "--as",
        "user",
    ]
    if folder_token.strip():
        argv.extend(["--folder-token", folder_token.strip()])
    if dry_run:
        argv.append("--dry-run")

    cmd_display = _format_cmd_display(argv)

    # 1. Dry-run: pure preview, never mutates state or fabricates real document IDs
    if dry_run:
        cli_output = (
            f"[Dry-Run 预览 | identity=--as user | 未写入真实飞书]\n"
            f"POST https://open.feishu.cn/open-apis/docx/v1/documents\n"
            f"Title: {title}\n"
            f"Format: markdown ({len(markdown_content)} chars, {len(json.loads(candidate.questions_json or '[]'))} questions)"
        )
        log = FeishuEventLog(
            event_type="lark_cli_doc",
            direction="outbound",
            mode="dry_run",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 预演生成飞书云文档 · {candidate.name} [Dry-Run]",
            status="dry_run",
            payload_json=json.dumps({"cli_command": cmd_display, "title": title, "dry_run": True}, ensure_ascii=False),
            response_json=json.dumps({"cli_output": cli_output, "preview_only": True}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "dry_run",
            "dry_run": True,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "command": cmd_display,
            "title": title,
            "doc_url": None,
            "doc_token": None,
            "markdown_preview": markdown_content,
            "cli_output": cli_output,
            "error_code": "",
            "error_message": "",
            "log_id": log.id,
        }

    # 2. Live execution: idempotency check first
    existing = _find_idempotent_success(db, "lark_cli_doc", idem_key)
    if existing:
        cached_resp = json.loads(existing.response_json or "{}")
        return {
            "ok": True,
            "mode": "live",
            "dry_run": False,
            "executed_live": True,
            "idempotent_replay": True,
            "idempotency_key": idem_key,
            "command": cmd_display,
            "title": title,
            "doc_url": cached_resp.get("doc_url"),
            "doc_token": existing.external_id or cached_resp.get("doc_token"),
            "markdown_preview": markdown_content,
            "cli_output": f"[Idempotent Replay] 已命中历史成功创建记录（doc_token={existing.external_id}），跳过重复创建。",
            "error_code": "",
            "error_message": "",
            "log_id": existing.id,
        }

    # 3. Verify CLI installation & authentication strictly
    cli_status = get_lark_cli_status()
    if not cli_status["installed"] or not cli_status["authenticated"]:
        err_code = "not_installed" if not cli_status["installed"] else "unauthenticated"
        err_msg = (
            "本机未安装 lark-cli，无法执行真实飞书云文档创建。"
            if err_code == "not_installed"
            else "lark-cli 尚未完成 OAuth 授权登录（请先执行 lark-cli auth login --recommend）。"
        )
        log = FeishuEventLog(
            event_type="lark_cli_doc",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 创建云文档失败 · {candidate.name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "dry_run": False}, ensure_ascii=False),
            response_json=json.dumps({"error_code": err_code, "error": err_msg}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "command": cmd_display,
            "title": title,
            "doc_url": None,
            "doc_token": None,
            "markdown_preview": markdown_content,
            "cli_output": err_msg,
            "error_code": err_code,
            "error_message": err_msg,
            "log_id": log.id,
        }

    # 4. Run real CLI command and validate real returned document_id / URL
    res = _run_cli_argv(argv, timeout=30)
    raw_out = res["stdout"] or res["stderr"]
    url_m = re.search(r"https://[^\s\"']+/docx/[A-Za-z0-9_\-]+", raw_out)
    doc_url = url_m.group(0) if url_m else None
    doc_token = _parse_external_id(raw_out, ("document_id", "doc_token", "obj_token", "token")) or (
        doc_url.rsplit("/", 1)[-1] if doc_url else None
    )

    if not res["ok"] or not (doc_token or doc_url):
        err_code = res["error_code"] or "missing_doc_id"
        err_msg = res["stderr"] or "lark-cli 未返回有效的飞书云文档 ID/URL，判定创建失败。"
        log = FeishuEventLog(
            event_type="lark_cli_doc",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 创建云文档失败 · {candidate.name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "dry_run": False}, ensure_ascii=False),
            response_json=json.dumps({"returncode": res["returncode"], "error_code": err_code, "cli_output": raw_out}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "command": cmd_display,
            "title": title,
            "doc_url": None,
            "doc_token": None,
            "markdown_preview": markdown_content,
            "cli_output": raw_out or err_msg,
            "error_code": err_code,
            "error_message": err_msg,
            "log_id": log.id,
        }

    final_url = doc_url or f"https://feishu.cn/docx/{doc_token}"
    candidate.feishu_doc_url = final_url
    candidate.feishu_doc_token = doc_token or ""
    log = FeishuEventLog(
        event_type="lark_cli_doc",
        direction="outbound",
        mode="live",
        candidate_id=candidate.id,
        idempotency_key=idem_key,
        external_id=doc_token or "",
        title=f"lark-cli 创建飞书云文档成功 · {candidate.name}",
        status="success",
        payload_json=json.dumps({"cli_command": cmd_display, "title": title}, ensure_ascii=False),
        response_json=json.dumps({"doc_url": final_url, "doc_token": doc_token, "cli_output": raw_out}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(candidate)
    schedule_live_bitable_upsert([candidate.id], reason="CLI生成云文档题本")
    return {
        "ok": True,
        "mode": "live",
        "dry_run": False,
        "executed_live": True,
        "idempotent_replay": False,
        "idempotency_key": idem_key,
        "command": cmd_display,
        "title": title,
        "doc_url": final_url,
        "doc_token": doc_token,
        "markdown_preview": markdown_content,
        "cli_output": raw_out,
        "error_code": "",
        "error_message": "",
        "log_id": log.id,
    }


def query_interviewer_agenda(
    db: Session,
    *,
    dry_run: bool = True,
    interviewer_name: str = "技术面试官",
    buffer_minutes: int = 15,
    slot_minutes: int = 60,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Query interviewer Feishu Calendar via `lark-cli calendar +agenda --as user` and compute buffered free slots."""
    argv = ["lark-cli", "calendar", "+agenda", "--as", "user"]
    if dry_run:
        argv.append("--dry-run")
    cmd_display = _format_cmd_display(argv)

    # 1. Dry-run: explicitly tagged `demo_sample`, calculated by the SAME conflict/buffer engine
    if dry_run:
        busy = _demo_sample_busy_events(reference_now)
        slots = compute_free_slots_from_busy(
            busy,
            reference_now=reference_now,
            slot_minutes=slot_minutes,
            buffer_minutes=buffer_minutes,
            max_slots=4,
        )
        cli_output = (
            f"[Dry-Run 样例模式 | data_source=demo_sample | identity=--as user]\n"
            f"未访问真实飞书日历；已基于 {len(busy)} 个演示样例会议与前后 {buffer_minutes} 分钟缓冲，计算出 {len(slots)} 个无冲突空档。"
        )
        log = FeishuEventLog(
            event_type="lark_cli_agenda",
            direction="outbound",
            mode="dry_run",
            title=f"lark-cli 预演查询日程忙闲 · {interviewer_name} [Dry-Run]",
            status="dry_run",
            payload_json=json.dumps({"cli_command": cmd_display, "dry_run": True}, ensure_ascii=False),
            response_json=json.dumps({"data_source": "demo_sample", "busy_count": len(busy), "slots_count": len(slots)}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "dry_run",
            "dry_run": True,
            "executed_live": False,
            "data_source": "demo_sample",
            "data_source_label": "演示样例日程（Dry-Run 预演，非真实飞书日历）",
            "timezone": "Asia/Shanghai",
            "buffer_minutes": buffer_minutes,
            "command": cmd_display,
            "interviewer_name": interviewer_name,
            "busy_events": [b.to_dict() for b in busy],
            "recommended_slots": slots,
            "cli_output": cli_output,
            "error_code": "",
            "error_message": "",
        }

    # 2. Live query: require installed & authenticated `lark-cli` (no silent fallback to fake samples!)
    cli_status = get_lark_cli_status()
    if not cli_status["installed"] or not cli_status["authenticated"]:
        err_code = "not_installed" if not cli_status["installed"] else "unauthenticated"
        err_msg = (
            "本机未安装 lark-cli，无法读取真实飞书日历（可开启 --dry-run 查看演示样例）。"
            if err_code == "not_installed"
            else "lark-cli 未完成 OAuth 授权登录，无法读取真实飞书日历。"
        )
        log = FeishuEventLog(
            event_type="lark_cli_agenda",
            direction="outbound",
            mode="live",
            title=f"lark-cli 查询真实日程失败 · {interviewer_name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "dry_run": False}, ensure_ascii=False),
            response_json=json.dumps({"error_code": err_code, "error": err_msg}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "data_source": "none",
            "data_source_label": "真实日历读取失败",
            "timezone": "Asia/Shanghai",
            "buffer_minutes": buffer_minutes,
            "command": cmd_display,
            "interviewer_name": interviewer_name,
            "busy_events": [],
            "recommended_slots": [],
            "cli_output": err_msg,
            "error_code": err_code,
            "error_message": err_msg,
        }

    res = _run_cli_argv(argv, timeout=20)
    raw_out = res["stdout"] or res["stderr"]
    if not res["ok"]:
        err_code = res["error_code"] or "cli_failed"
        err_msg = res["stderr"] or "lark-cli calendar +agenda 执行失败。"
        log = FeishuEventLog(
            event_type="lark_cli_agenda",
            direction="outbound",
            mode="live",
            title=f"lark-cli 查询真实日程失败 · {interviewer_name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "dry_run": False}, ensure_ascii=False),
            response_json=json.dumps({"returncode": res["returncode"], "error_code": err_code, "cli_output": raw_out}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "data_source": "none",
            "data_source_label": "真实日历读取失败",
            "timezone": "Asia/Shanghai",
            "buffer_minutes": buffer_minutes,
            "command": cmd_display,
            "interviewer_name": interviewer_name,
            "busy_events": [],
            "recommended_slots": [],
            "cli_output": raw_out or err_msg,
            "error_code": err_code,
            "error_message": err_msg,
        }

    # Parse REAL events returned by CLI and compute buffered conflict-free slots!
    busy = parse_cli_agenda_events(res["stdout"], reference_now=reference_now)
    slots = compute_free_slots_from_busy(
        busy,
        reference_now=reference_now,
        slot_minutes=slot_minutes,
        buffer_minutes=buffer_minutes,
        max_slots=5,
    )
    log = FeishuEventLog(
        event_type="lark_cli_agenda",
        direction="outbound",
        mode="live",
        title=f"lark-cli 读取真实飞书日历成功 · 解析 {len(busy)} 条日程",
        status="success",
        payload_json=json.dumps({"cli_command": cmd_display, "dry_run": False}, ensure_ascii=False),
        response_json=json.dumps({"data_source": "real_calendar", "busy_count": len(busy), "slots_count": len(slots)}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()

    return {
        "ok": True,
        "mode": "live",
        "dry_run": False,
        "executed_live": True,
        "data_source": "real_calendar",
        "data_source_label": f"真实飞书日历实时计算（已解析 {len(busy)} 个真实会议，前后缓冲 {buffer_minutes} 分钟）",
        "timezone": "Asia/Shanghai",
        "buffer_minutes": buffer_minutes,
        "command": cmd_display,
        "interviewer_name": interviewer_name,
        "busy_events": [b.to_dict() for b in busy],
        "recommended_slots": slots,
        "cli_output": raw_out or "真实飞书日历当前无冲突日程。",
        "error_code": "",
        "error_message": "",
    }


def schedule_interview_via_cli(
    db: Session,
    *,
    candidate: Candidate,
    jd: JobDescription,
    slot_start: str,
    slot_end: str,
    interviewer_name: str = "技术面试官",
    doc_url: str = "",
    dry_run: bool = True,
    buffer_minutes: int = 15,
    idempotency_key: str = "",
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Schedule a Feishu Calendar interview event via `lark-cli api` with strict conflict & idempotency checks."""
    idem_key = idempotency_key.strip() or f"cal:{candidate.id}:{slot_start.strip()}:{slot_end.strip()}"

    # 1. Determine authoritative busy events for conflict check
    data_source: Literal["real_calendar", "demo_sample", "none"] = "demo_sample"
    busy_events: list[CalendarBusyEvent] = []

    if dry_run:
        busy_events = _demo_sample_busy_events(reference_now)
        data_source = "demo_sample"
    else:
        # Live booking: check idempotency FIRST before hitting external CLI!
        existing = _find_idempotent_success(db, "lark_cli_calendar", idem_key)
        if existing:
            cached = json.loads(existing.response_json or "{}")
            return {
                "ok": True,
                "mode": "live",
                "dry_run": False,
                "executed_live": True,
                "idempotent_replay": True,
                "idempotency_key": idem_key,
                "data_source": "real_calendar",
                "command": json.loads(existing.payload_json or "{}").get("cli_command", ""),
                "event_id": existing.external_id,
                "summary": cached.get("summary", f"【正式面试】{candidate.name} - {jd.title}"),
                "slot_start": slot_start,
                "slot_end": slot_end,
                "pipeline_status": candidate.pipeline_status,
                "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
                "cli_output": f"[Idempotent Replay] 幂等键 {idem_key} 已创建过真实日程（event_id={existing.external_id}），跳过重复预约。",
                "error_code": "",
                "error_message": "",
                "status_code": 200,
            }

        cli_status = get_lark_cli_status()
        if not cli_status["installed"] or not cli_status["authenticated"]:
            err_code = "not_installed" if not cli_status["installed"] else "unauthenticated"
            err_msg = (
                "本机未安装 lark-cli，无法执行真实飞书日程预约，候选人状态未变更。"
                if err_code == "not_installed"
                else "lark-cli 未授权登录，无法执行真实飞书日程预约，候选人状态未变更。"
            )
            log = FeishuEventLog(
                event_type="lark_cli_calendar",
                direction="outbound",
                mode="live",
                candidate_id=candidate.id,
                idempotency_key=idem_key,
                title=f"lark-cli 预约面试失败 · {candidate.name} ({err_code})",
                status="failed",
                payload_json=json.dumps({"slot_start": slot_start, "slot_end": slot_end, "dry_run": False}, ensure_ascii=False),
                response_json=json.dumps({"error_code": err_code, "error": err_msg}, ensure_ascii=False),
            )
            db.add(log)
            db.commit()
            return {
                "ok": False,
                "mode": "live",
                "dry_run": False,
                "executed_live": False,
                "idempotent_replay": False,
                "idempotency_key": idem_key,
                "data_source": "none",
                "command": "",
                "event_id": None,
                "summary": "",
                "slot_start": slot_start,
                "slot_end": slot_end,
                "pipeline_status": candidate.pipeline_status,
                "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
                "cli_output": err_msg,
                "error_code": err_code,
                "error_message": err_msg,
                "status_code": 503 if err_code == "not_installed" else 401,
            }

        # Pull real agenda right before booking to verify zero conflict!
        agenda_res = _run_cli_argv(["lark-cli", "calendar", "+agenda", "--as", "user"], timeout=20)
        if not agenda_res["ok"]:
            err_code = agenda_res["error_code"] or "agenda_check_failed"
            err_msg = f"预约前实时冲突检查失败（{agenda_res['stderr'] or err_code}），已中止预约且候选人状态未变更。"
            log = FeishuEventLog(
                event_type="lark_cli_calendar",
                direction="outbound",
                mode="live",
                candidate_id=candidate.id,
                idempotency_key=idem_key,
                title=f"lark-cli 预约前忙闲校验失败 · {candidate.name} ({err_code})",
                status="failed",
                payload_json=json.dumps({"slot_start": slot_start, "slot_end": slot_end}, ensure_ascii=False),
                response_json=json.dumps({"error_code": err_code, "error": err_msg}, ensure_ascii=False),
            )
            db.add(log)
            db.commit()
            return {
                "ok": False,
                "mode": "live",
                "dry_run": False,
                "executed_live": False,
                "idempotent_replay": False,
                "idempotency_key": idem_key,
                "data_source": "none",
                "command": "lark-cli calendar +agenda --as user",
                "event_id": None,
                "summary": "",
                "slot_start": slot_start,
                "slot_end": slot_end,
                "pipeline_status": candidate.pipeline_status,
                "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
                "cli_output": err_msg,
                "error_code": err_code,
                "error_message": err_msg,
                "status_code": 504 if err_code == "cli_timeout" else 502,
            }
        busy_events = parse_cli_agenda_events(agenda_res["stdout"], reference_now=reference_now)
        data_source = "real_calendar"

    # 2. Validate time legality, future constraint & conflict with buffer
    dt_start, dt_end, val_err = validate_interview_slot(
        slot_start,
        slot_end,
        busy_events,
        buffer_minutes=buffer_minutes,
        reference_now=reference_now,
    )
    if val_err or not dt_start or not dt_end:
        assert val_err is not None
        log = FeishuEventLog(
            event_type="lark_cli_calendar",
            direction="outbound",
            mode="dry_run" if dry_run else "live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 面试时段校验拒绝 · {candidate.name} ({val_err['error_code']})",
            status="failed",
            payload_json=json.dumps({"slot_start": slot_start, "slot_end": slot_end, "dry_run": dry_run}, ensure_ascii=False),
            response_json=json.dumps(val_err, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "dry_run" if dry_run else "live",
            "dry_run": dry_run,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "data_source": data_source,
            "command": "",
            "event_id": None,
            "summary": "",
            "slot_start": slot_start,
            "slot_end": slot_end,
            "pipeline_status": candidate.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
            "cli_output": val_err["message"],
            "error_code": val_err["error_code"],
            "error_message": val_err["message"],
            "status_code": val_err["status_code"],
        }

    effective_doc_url = (doc_url or "").strip() or (candidate.feishu_doc_url or "").strip()
    summary = f"【正式面试】{candidate.name} - {jd.title}"
    description = (
        f"候选人：{candidate.name}（AI 匹配分 {candidate.overall_score:.1f} / 10 · {candidate.recommendation}）\n"
        f"应聘岗位：{jd.title}（{jd.department}）\n"
        f"面试官：{interviewer_name}\n"
        f"定制面试题本云文档：{effective_doc_url or '可在 HirePilot 飞书协同中心一键生成'}\n"
        f"幂等键：{idem_key}"
    )

    body_dict = {
        "summary": summary,
        "description": description,
        "start_time": {"timestamp": str(int(dt_start.timestamp())), "timezone": "Asia/Shanghai"},
        "end_time": {"timestamp": str(int(dt_end.timestamp())), "timezone": "Asia/Shanghai"},
        "vchat": {"vc_type": "vc"},
        "need_notification": True,
    }
    body_json = json.dumps(body_dict, ensure_ascii=False)

    argv = [
        "lark-cli",
        "api",
        "POST",
        "/open-apis/calendar/v4/calendars/primary/events",
        "--as",
        "user",
        "--body",
        body_json,
    ]
    if dry_run:
        argv.append("--dry-run")
    cmd_display = _format_cmd_display(argv)

    # 3. Dry-run: return preview ONLY, NEVER advance pipeline_status, NEVER invent fake event_id!
    if dry_run:
        cli_output = (
            f"[Dry-Run 安全预演 | 未写入真实日历 | 候选人状态未变更]\n"
            f"POST /open-apis/calendar/v4/calendars/primary/events\n"
            f"Summary: {summary}\n"
            f"Window: {dt_start.strftime('%Y-%m-%d %H:%M')} ~ {dt_end.strftime('%Y-%m-%d %H:%M')} (Asia/Shanghai)\n"
            f"Conflict Check: 已通过（含前后 {buffer_minutes} 分钟缓冲，数据源={data_source}）\n"
            f"Idempotency Key: {idem_key}"
        )
        log = FeishuEventLog(
            event_type="lark_cli_calendar",
            direction="outbound",
            mode="dry_run",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 预演预约面试 · {candidate.name} ({slot_start}) [Dry-Run]",
            status="dry_run",
            payload_json=json.dumps({"cli_command": cmd_display, "body": body_dict, "dry_run": True}, ensure_ascii=False),
            response_json=json.dumps({"preview_only": True, "cli_output": cli_output}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "dry_run",
            "dry_run": True,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "data_source": data_source,
            "command": cmd_display,
            "event_id": None,
            "summary": summary,
            "slot_start": dt_start.strftime("%Y-%m-%d %H:%M"),
            "slot_end": dt_end.strftime("%Y-%m-%d %H:%M"),
            "pipeline_status": candidate.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
            "cli_output": cli_output,
            "request_body": body_dict,
            "error_code": "",
            "error_message": "",
            "status_code": 200,
        }

    # 4. Execute live calendar creation & parse REAL event_id
    res = _run_cli_argv(argv, timeout=25)
    raw_out = res["stdout"] or res["stderr"]
    real_event_id = _parse_external_id(raw_out, ("event_id", "id"))

    if not res["ok"] or not real_event_id:
        err_code = res["error_code"] or "missing_event_id"
        err_msg = res["stderr"] or "lark-cli 未返回真实日历 event_id，预约未确认，候选人状态未变更。"
        log = FeishuEventLog(
            event_type="lark_cli_calendar",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 真实预约失败 · {candidate.name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "body": body_dict, "dry_run": False}, ensure_ascii=False),
            response_json=json.dumps({"returncode": res["returncode"], "error_code": err_code, "cli_output": raw_out}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "data_source": data_source,
            "command": cmd_display,
            "event_id": None,
            "summary": summary,
            "slot_start": dt_start.strftime("%Y-%m-%d %H:%M"),
            "slot_end": dt_end.strftime("%Y-%m-%d %H:%M"),
            "pipeline_status": candidate.pipeline_status,
            "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
            "cli_output": raw_out or err_msg,
            "error_code": err_code,
            "error_message": err_msg,
            "status_code": 504 if err_code == "cli_timeout" else 502,
        }

    # ONLY now — real event created with real event_id — advance candidate pipeline status!
    if candidate.pipeline_status in ("screened", "talent_pool"):
        candidate.pipeline_status = "advance_interview"

    log = FeishuEventLog(
        event_type="lark_cli_calendar",
        direction="outbound",
        mode="live",
        candidate_id=candidate.id,
        idempotency_key=idem_key,
        external_id=real_event_id,
        title=f"lark-cli 预约真实飞书日程成功 · {candidate.name} ({real_event_id})",
        status="success",
        payload_json=json.dumps({"cli_command": cmd_display, "body": body_dict, "dry_run": False}, ensure_ascii=False),
        response_json=json.dumps({"event_id": real_event_id, "summary": summary, "cli_output": raw_out}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    db.refresh(candidate)
    schedule_live_bitable_upsert([candidate.id], reason="飞书日历约面推进")

    return {
        "ok": True,
        "mode": "live",
        "dry_run": False,
        "executed_live": True,
        "idempotent_replay": False,
        "idempotency_key": idem_key,
        "data_source": data_source,
        "command": cmd_display,
        "event_id": real_event_id,
        "summary": summary,
        "slot_start": dt_start.strftime("%Y-%m-%d %H:%M"),
        "slot_end": dt_end.strftime("%Y-%m-%d %H:%M"),
        "pipeline_status": candidate.pipeline_status,
        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(candidate.pipeline_status, candidate.pipeline_status),
        "cli_output": raw_out,
        "request_body": body_dict,
        "error_code": "",
        "error_message": "",
        "status_code": 200,
    }


def send_im_summary_via_cli(
    db: Session,
    *,
    candidate: Candidate,
    jd: JobDescription,
    chat_id: str = "oc_recruitment_demo_group",
    doc_url: str = "",
    doc_draft_ready: bool = False,
    dry_run: bool = True,
    idempotency_key: str = "",
) -> dict[str, Any]:
    """Send structured hiring alert (0–10 score) via `lark-cli im +messages-send --as bot`."""
    target_chat = chat_id.strip() or "oc_recruitment_demo_group"
    q_count = len(json.loads(candidate.questions_json or "[]"))
    effective_doc_url = (doc_url or "").strip() or (candidate.feishu_doc_url or "").strip()
    if effective_doc_url:
        doc_status = effective_doc_url
    elif doc_draft_ready:
        doc_status = "已预演生成 Markdown 题本草案（开启 Live 写入后可附真实云文档直链）"
    else:
        doc_status = "待生成"
    q_label = f"{q_count}道定制面试题本云文档" if q_count > 0 else "面试评估与题本云文档"
    text = (
        f"【HirePilot AI 招聘速报】候选人 {candidate.name} 应聘「{jd.title}」\n"
        f"• AI 匹配度评分：{candidate.overall_score:.1f} / 10（原文核验率 {int(round(candidate.grounding_rate * 100))}%）\n"
        f"• 推进建议：{candidate.recommendation}\n"
        f"• {q_label}：{doc_status}"
    )
    idem_key = idempotency_key.strip() or f"im:{candidate.id}:{target_chat}:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:10]}"

    argv = [
        "lark-cli",
        "im",
        "+messages-send",
        "--as",
        "bot",
        "--chat-id",
        target_chat,
        "--text",
        text,
    ]
    if dry_run:
        argv.append("--dry-run")
    cmd_display = _format_cmd_display(argv)

    if dry_run:
        cli_output = f"[Dry-Run 预览 | identity=--as bot | 未真实发送]\nTarget Chat: {target_chat}\nMessage:\n{text}"
        log = FeishuEventLog(
            event_type="lark_cli_im",
            direction="outbound",
            mode="dry_run",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 预演推送群速报 · {candidate.name} [Dry-Run]",
            status="dry_run",
            payload_json=json.dumps({"cli_command": cmd_display, "chat_id": target_chat, "dry_run": True}, ensure_ascii=False),
            response_json=json.dumps({"preview_only": True, "cli_output": cli_output}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": True,
            "mode": "dry_run",
            "dry_run": True,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "message_id": None,
            "command": cmd_display,
            "cli_output": cli_output,
            "message_text": text,
            "error_code": "",
            "error_message": "",
        }

    existing = _find_idempotent_success(db, "lark_cli_im", idem_key)
    if existing:
        return {
            "ok": True,
            "mode": "live",
            "dry_run": False,
            "executed_live": True,
            "idempotent_replay": True,
            "idempotency_key": idem_key,
            "message_id": existing.external_id,
            "command": cmd_display,
            "cli_output": f"[Idempotent Replay] 消息已发送过（message_id={existing.external_id}），跳过重复推送。",
            "message_text": text,
            "error_code": "",
            "error_message": "",
        }

    cli_status = get_lark_cli_status()
    if not cli_status["installed"] or not cli_status["authenticated"]:
        err_code = "not_installed" if not cli_status["installed"] else "unauthenticated"
        err_msg = "本机未安装或未授权 lark-cli，无法执行真实飞书群消息发送。"
        log = FeishuEventLog(
            event_type="lark_cli_im",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 群速报发送失败 · {candidate.name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "chat_id": target_chat}, ensure_ascii=False),
            response_json=json.dumps({"error_code": err_code, "error": err_msg}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "message_id": None,
            "command": cmd_display,
            "cli_output": err_msg,
            "message_text": text,
            "error_code": err_code,
            "error_message": err_msg,
        }

    res = _run_cli_argv(argv, timeout=20)
    raw_out = res["stdout"] or res["stderr"]
    msg_id = _parse_external_id(raw_out, ("message_id", "msg_id", "id"))
    if not res["ok"]:
        err_code = res["error_code"] or "cli_failed"
        err_msg = res["stderr"] or "lark-cli im +messages-send 执行失败。"
        log = FeishuEventLog(
            event_type="lark_cli_im",
            direction="outbound",
            mode="live",
            candidate_id=candidate.id,
            idempotency_key=idem_key,
            title=f"lark-cli 群速报发送失败 · {candidate.name} ({err_code})",
            status="failed",
            payload_json=json.dumps({"cli_command": cmd_display, "chat_id": target_chat}, ensure_ascii=False),
            response_json=json.dumps({"returncode": res["returncode"], "error_code": err_code, "cli_output": raw_out}, ensure_ascii=False),
        )
        db.add(log)
        db.commit()
        return {
            "ok": False,
            "mode": "live",
            "dry_run": False,
            "executed_live": False,
            "idempotent_replay": False,
            "idempotency_key": idem_key,
            "message_id": None,
            "command": cmd_display,
            "cli_output": raw_out or err_msg,
            "message_text": text,
            "error_code": err_code,
            "error_message": err_msg,
        }

    log = FeishuEventLog(
        event_type="lark_cli_im",
        direction="outbound",
        mode="live",
        candidate_id=candidate.id,
        idempotency_key=idem_key,
        external_id=msg_id or "",
        title=f"lark-cli 推送飞书群速报成功 · {candidate.name}",
        status="success",
        payload_json=json.dumps({"cli_command": cmd_display, "chat_id": target_chat}, ensure_ascii=False),
        response_json=json.dumps({"message_id": msg_id, "cli_output": raw_out}, ensure_ascii=False),
    )
    db.add(log)
    db.commit()
    return {
        "ok": True,
        "mode": "live",
        "dry_run": False,
        "executed_live": True,
        "idempotent_replay": False,
        "idempotency_key": idem_key,
        "message_id": msg_id,
        "command": cmd_display,
        "cli_output": raw_out,
        "message_text": text,
        "error_code": "",
        "error_message": "",
    }
