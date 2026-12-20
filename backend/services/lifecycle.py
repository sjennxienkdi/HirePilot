"""Active Lifecycle Management for Job Descriptions & Time-Decaying Talent Pool.

Provides production ATS lifecycle hygiene:
1. Job Description Lifecycle (`active` 招聘中 | `paused` 暂停招聘 | `closed` 已招满结束):
   - Only `active` JDs participate in automatic resume routing & multi-JD matching.
   - Closing a JD automatically releases it if it was pinned as `FEISHU_ACTIVE_JD_ID`.
   - Tracks `headcount` vs `hired_count` (offer stage) so the Agent proactively reminds HR to close
     filled positions.
2. Talent Pool Time-Expiry Mechanism (`TALENT_POOL_TTL_DAYS`, default 90 days):
   - Candidates sitting untouched in `talent_pool` or `screened` past `ttl_days` are automatically
     transitioned to `expired` (`超时失效归档`) and synced in-place to Feishu Bitable.
   - Candidates within 14 days of expiry are flagged `expiring_soon` so HR can follow up or let expire.
   - HR can reactivate any candidate at any time (`reactivate_candidate`), refreshing `last_contacted_at`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from backend.core.config import persist_env_values, settings
from backend.models.orm import Candidate, JobDescription


JD_STATUS_LABELS: dict[str, str] = {
    "active": "招聘中",
    "paused": "暂停招聘",
    "closed": "已招满结束",
}

EXPIRING_SOON_WINDOW_DAYS = 14


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_candidate_activity(
    cand: Candidate,
    *,
    ttl_days: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute a candidate's real-time activity state and remaining TTL days."""
    eff_ttl = max(7, int(ttl_days if ttl_days is not None else settings.talent_pool_ttl_days or 90))
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    anchor = _ensure_utc(cand.last_contacted_at) or _ensure_utc(cand.updated_at) or _ensure_utc(cand.created_at) or ref_now
    inactive_days = max(0, int((ref_now - anchor).total_seconds() // 86400))
    remaining_days = max(0, eff_ttl - inactive_days)
    expires_at = anchor + timedelta(days=eff_ttl)

    status = cand.pipeline_status or "screened"
    if status == "offer":
        state = "hired"
        label = "已录用"
    elif status == "expired":
        state = "expired"
        label = f"已超时失效（{inactive_days}天未动）"
    elif status == "rejected":
        state = "archived"
        label = "已淘汰归档"
    elif status in ("advance_interview", "interviewing"):
        state = "active"
        label = "流程活跃"
    else:
        # screened or talent_pool are subject to time decay
        if inactive_days >= eff_ttl:
            state = "expired"
            label = f"已超期待淘汰（{inactive_days}天未动）"
        elif remaining_days <= EXPIRING_SOON_WINDOW_DAYS:
            state = "expiring_soon"
            label = f"即将失效（剩{remaining_days}天）"
        else:
            state = "active"
            label = f"活跃（剩{remaining_days}天）"

    return {
        "activity_state": state,  # active | expiring_soon | expired | hired | archived
        "activity_label": label,
        "inactive_days": inactive_days,
        "remaining_days": remaining_days,
        "ttl_days": eff_ttl,
        "expires_at": expires_at.isoformat(),
        "is_active_talent": state in ("active", "expiring_soon"),
    }


def update_jd_lifecycle_status(
    db: Session,
    jd: JobDescription,
    *,
    status: str,
    close_reason: str = "",
    headcount: int | None = None,
) -> dict[str, Any]:
    """Update a JobDescription's active/paused/closed status and release active-JD lock if closed."""
    clean_status = status if status in JD_STATUS_LABELS else "active"
    old_status = jd.status or "active"
    jd.status = clean_status
    if headcount is not None and headcount >= 1:
        jd.headcount = int(headcount)

    if clean_status == "closed":
        jd.closed_at = datetime.now(timezone.utc)
        if close_reason.strip():
            jd.close_reason = close_reason.strip()
        elif not jd.close_reason:
            jd.close_reason = "已招满结束"
    elif clean_status == "paused":
        if close_reason.strip():
            jd.close_reason = close_reason.strip()
    else:
        jd.closed_at = None
        if close_reason.strip():
            jd.close_reason = close_reason.strip()
        else:
            jd.close_reason = ""

    # Never keep a closed/paused JD pinned as the Feishu default screening JD!
    released_active_lock = False
    if clean_status != "active" and settings.feishu_active_jd_id.strip() == jd.id:
        settings.feishu_active_jd_id = ""
        released_active_lock = True
        try:
            persist_env_values({"FEISHU_ACTIVE_JD_ID": ""})
        except Exception:
            pass

    # Live Feishu Bitable reflects ONLY currently open/active JDs:
    # - Pausing/closing a JD withdraws its rows from the active Bitable (SQLite retains 100% history).
    # - Reopening a JD restores its candidates back into the active Bitable automatically.
    jd_cands = db.query(Candidate).filter(Candidate.jd_id == jd.id).all()
    bitable_action = "none"
    bitable_affected_count = 0
    rec_ids_to_delete: list[str] = []
    cand_ids_to_restore: list[str] = []

    if clean_status != "active":
        for c in jd_cands:
            if c.feishu_record_id:
                rec_ids_to_delete.append(c.feishu_record_id)
                c.feishu_record_id = ""
        if rec_ids_to_delete:
            bitable_action = "pruned"
            bitable_affected_count = len(rec_ids_to_delete)
    elif old_status != "active" and jd_cands:
        cand_ids_to_restore = [c.id for c in jd_cands]
        bitable_action = "restored"
        bitable_affected_count = len(cand_ids_to_restore)

    db.commit()
    db.refresh(jd)

    if rec_ids_to_delete or cand_ids_to_restore:
        from backend.services.feishu import schedule_live_bitable_delete, schedule_live_bitable_upsert

        if rec_ids_to_delete:
            schedule_live_bitable_delete(
                rec_ids_to_delete,
                reason=f"岗位{JD_STATUS_LABELS.get(clean_status, clean_status)}撤下:{jd.title}",
            )
        if cand_ids_to_restore:
            schedule_live_bitable_upsert(
                cand_ids_to_restore,
                reason=f"岗位重新开启恢复:{jd.title}",
            )

    hired_count = sum(1 for c in jd_cands if c.pipeline_status == "offer")
    return {
        "ok": True,
        "jd_id": jd.id,
        "title": jd.title,
        "old_status": old_status,
        "status": jd.status,
        "status_label": JD_STATUS_LABELS.get(jd.status, jd.status),
        "headcount": jd.headcount or 1,
        "hired_count": hired_count,
        "close_reason": jd.close_reason or "",
        "released_active_lock": released_active_lock,
        "bitable_action": bitable_action,
        "bitable_affected_count": bitable_affected_count,
    }


def check_jd_fill_status(db: Session, jd: JobDescription | None) -> dict[str, Any]:
    """Check whether a JD has reached its target headcount after an Offer decision."""
    if not jd:
        return {"headcount_reached": False, "hired_count": 0, "headcount": 1, "jd_status": "active"}
    hired_count = (
        db.query(Candidate)
        .filter(Candidate.jd_id == jd.id, Candidate.pipeline_status == "offer")
        .count()
    )
    hc = max(1, int(jd.headcount or 1))
    jd_status = jd.status or "active"
    return {
        "jd_id": jd.id,
        "jd_title": jd.title,
        "jd_status": jd_status,
        "headcount": hc,
        "hired_count": hired_count,
        "headcount_reached": jd_status == "active" and hired_count >= hc,
    }


def sweep_expired_talent_pool(
    db: Session,
    *,
    ttl_days: int | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Inspect or archive stale candidates past `ttl_days` in `talent_pool` / `screened`."""
    from backend.services.feishu import schedule_live_bitable_upsert

    eff_ttl = max(7, int(ttl_days if ttl_days is not None else settings.talent_pool_ttl_days or 90))
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    jds_map = {j.id: j.title for j in db.query(JobDescription).all()}

    rows = (
        db.query(Candidate)
        .filter(Candidate.pipeline_status.in_(["talent_pool", "screened"]))
        .all()
    )
    expired_targets: list[dict[str, Any]] = []
    expiring_soon: list[dict[str, Any]] = []
    mutated_ids: list[str] = []

    for c in rows:
        act = compute_candidate_activity(c, ttl_days=eff_ttl, now=ref_now)
        item = {
            "candidate_id": c.id,
            "name": c.name,
            "jd_title": jds_map.get(c.jd_id, ""),
            "overall_score": round(c.overall_score, 1),
            "pipeline_status": c.pipeline_status,
            "inactive_days": act["inactive_days"],
            "remaining_days": act["remaining_days"],
            "activity_label": act["activity_label"],
        }
        if act["activity_state"] == "expired":
            expired_targets.append(item)
            if not dry_run:
                c.pipeline_status = "expired"
                c.archived_reason = f"超过 {eff_ttl} 天未活跃自动淘汰（已静默 {act['inactive_days']} 天）"
                mutated_ids.append(c.id)
        elif act["activity_state"] == "expiring_soon":
            expiring_soon.append(item)

    if mutated_ids and not dry_run:
        db.commit()
        schedule_live_bitable_upsert(mutated_ids, reason=f"人才库超{eff_ttl}天自动淘汰")

    return {
        "ok": True,
        "dry_run": dry_run,
        "ttl_days": eff_ttl,
        "expired_count": len(expired_targets),
        "archived_now_count": len(mutated_ids),
        "expiring_soon_count": len(expiring_soon),
        "expired_candidates": expired_targets[:20],
        "expiring_soon_candidates": expiring_soon[:20],
        "message": (
            f"人才库巡检完成（活跃有效期 {eff_ttl} 天）："
            + (
                f"发现 {len(expired_targets)} 位超期候选人（预演模式未改动）、{len(expiring_soon)} 位即将过期。"
                if dry_run
                else f"已将 {len(mutated_ids)} 位超期候选人自动归档为「超时失效归档」（并同步飞书多维表格），另有 {len(expiring_soon)} 位即将于 14 天内过期。"
            )
        ),
    }


def reactivate_candidate_talent(
    db: Session,
    cand: Candidate,
    *,
    target_status: str = "talent_pool",
    note: str = "",
) -> dict[str, Any]:
    """Refresh a candidate's activity timestamp and optionally restore them from `expired`."""
    from backend.services.feishu import PIPELINE_STATUS_LABELS, schedule_live_bitable_upsert

    now = datetime.now(timezone.utc)
    cand.last_contacted_at = now
    cand.archived_reason = ""
    if cand.pipeline_status == "expired":
        cand.pipeline_status = target_status if target_status in ("screened", "talent_pool", "advance_interview") else "talent_pool"
    if note.strip():
        cand.hr_note = f"{cand.hr_note}；{note.strip()}".strip("；") if cand.hr_note else note.strip()
    db.commit()
    db.refresh(cand)
    schedule_live_bitable_upsert([cand.id], reason="重新激活人才活跃期")
    act = compute_candidate_activity(cand)
    return {
        "ok": True,
        "candidate_id": cand.id,
        "name": cand.name,
        "pipeline_status": cand.pipeline_status,
        "pipeline_status_label": PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status),
        "activity_label": act["activity_label"],
        "remaining_days": act["remaining_days"],
        "message": f"已重新激活「{cand.name}」，活跃有效期已重置为 {act['remaining_days']} 天（当前状态：{PIPELINE_STATUS_LABELS.get(cand.pipeline_status, cand.pipeline_status)}）。",
    }
