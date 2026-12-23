"""Anti-Hallucination Evidence Grounding & Deterministic Score Calibrator (0–10 Unified Scale).

Key Harness Engineering capabilities:
1. Deterministic Quote Grounding: Verifies every LLM-cited `evidence_quote` against raw resume text
   using exact normalization + character n-gram containment overlap.
2. Deterministic Weighted Scoring (Internal 0–100 Precision -> External 0–10 Unified Scale):
   Prevents LLM arithmetic drift by computing weighted internal score (0–100) minus severity-capped
   red-flag penalties, then publishing exact unified `overall_score` on `0–10` (1 decimal place)
   aligned with the task specification ("给出匹配度评分 0-10").
3. Anti-Bias Guardrail: Scans evaluation rationales for non-job-related demographic bias keywords.
"""

from __future__ import annotations

import re
from typing import Literal

from backend.models.schemas import (
    CalibratedMatchingEvaluation,
    RawMatchingEvaluation,
)

_SPACE_RE = re.compile(r"\s+")

BIAS_KEYWORDS = ("已婚未育", "未婚女性", "年龄偏大", "大龄", "性别不符", "属相", "星座", "户籍限制")
ABSENCE_MARKERS = ("缺口", "缺少", "缺失", "未提供", "未提及", "未列", "未注明", "不足", "断层", "空白", "未展示", "无相关", "缺少证据")
SEVERE_MISMATCH_MARKERS = (
    "错配",
    "严重不符",
    "跨界",
    "造假",
    "虚假",
    "伪造",
    "完全不匹配",
    "岗位职责不符",
    "学历不达标",
    "低于最低学历",
)

# Strip LLM self-reported total score prefixes to prevent score/rationale contradiction
_SELF_REPORTED_SCORE_PREFIX_RE = re.compile(
    r"^\s*(?:综合匹配度|综合评分|总分|总体评分|总体匹配度|AI\s*评分)\s*[：:为]?\s*\d+(?:\.\d+)?\s*(?:/\s*(?:10|100)|分)?(?:\s*[（(][^）)]{1,24}[）)])?[。：:，,\s]*",
    re.IGNORECASE,
)


def _compact(text: str) -> str:
    # Keep signs and decimal separators significant (e.g. 1.5% and 15%).
    return _SPACE_RE.sub("", (text or "").lower())


def _is_absence_red_flag(category: str, description: str) -> bool:
    combined = f"{category} {description}"
    return any(m in combined for m in ABSENCE_MARKERS)


def _is_severe_mismatch_flag(category: str, description: str) -> bool:
    combined = f"{category} {description}"
    return any(m in combined for m in SEVERE_MISMATCH_MARKERS)


def _sanitize_rationale_body(raw_rationale: str) -> str:
    """Remove conflicting LLM-invented total scores while keeping substantive HR analysis."""
    text = (raw_rationale or "").strip()
    cleaned = _SELF_REPORTED_SCORE_PREFIX_RE.sub("", text).strip()
    # Also neutralize inline "综合评分 X.X/10" phrases inside the body
    cleaned = re.sub(
        r"(?:综合匹配度|综合评分|总体评分)\s*[：:为]?\s*\d+(?:\.\d+)?\s*/\s*(?:10|100)(?:\s*[（(][^）)]{1,18}[）)])?[：:，,。]?\s*",
        "",
        cleaned,
    ).strip()
    return cleaned or text


def verify_quote_against_source(
    quote: str,
    source_text: str,
) -> Literal["verified", "partial", "unverified"]:
    """Verify whether an LLM-cited evidence quote actually exists in the source resume."""
    q_clean = _compact(quote)
    s_clean = _compact(source_text)

    if not q_clean or len(q_clean) < 4:
        return "unverified"

    if q_clean in s_clean:
        return "verified"

    n = 4 if len(q_clean) >= 6 else 2
    q_grams = {q_clean[i : i + n] for i in range(len(q_clean) - n + 1)}
    if not q_grams:
        return "unverified"
    matched = sum(1 for g in q_grams if g in s_clean)
    ratio = matched / len(q_grams)

    if ratio >= 0.42:
        return "partial"
    return "unverified"


def calibrate_evaluation(
    raw: RawMatchingEvaluation,
    raw_resume_text: str,
    semantic_similarity: float,
    custom_weights: dict[str, float] | None = None,
) -> tuple[CalibratedMatchingEvaluation, dict[str, object]]:
    """Apply Harness grounding checks, deterministic 0–100->0–10 calibration, and anti-bias guardrails."""
    calibrated_dims = []

    # Resolve dimension weights: honor JD-level Flywheel custom weights when configured
    raw_weights: list[float] = []
    for dim in raw.dimensions:
        if custom_weights and dim.dimension in custom_weights and custom_weights[dim.dimension] > 0:
            raw_weights.append(float(custom_weights[dim.dimension]))
        else:
            raw_weights.append(float(dim.weight))
    weight_sum = sum(raw_weights) or 1.0

    for dim, eff_w in zip(raw.dimensions, raw_weights):
        status = verify_quote_against_source(dim.evidence_quote, raw_resume_text)

        # Work internally on 0–100 precision to prevent intermediate rounding drift
        base_100 = float(dim.score_100) if dim.score_100 > 0 else float(dim.score) * 10.0
        if status == "unverified" and base_100 > 85.0:
            base_100 = round(base_100 - 5.0, 1)
        base_100 = max(0.0, min(100.0, round(base_100, 1)))
        score_10 = round(base_100 / 10.0, 1)

        calibrated_dims.append(
            dim.model_copy(
                update={
                    "weight": round(eff_w / weight_sum, 4),
                    "score": score_10,
                    "score_100": base_100,
                    "verification_status": status,
                }
            )
        )

    calibrated_flags = []
    for flag in raw.red_flags:
        f_status = verify_quote_against_source(flag.evidence_quote, raw_resume_text)
        # Absence-type RedFlags (missing skill/domain not present in resume) cannot cite a verbatim quote of absence;
        # avoid falsely labelling valid gap warnings as "unverified" hallucination when no contradiction exists.
        if f_status == "unverified" and _is_absence_red_flag(flag.category, flag.description):
            f_status = "partial"
        calibrated_flags.append(flag.model_copy(update={"verification_status": f_status}))

    verified_dims = sum(d.verification_status == "verified" for d in calibrated_dims)
    grounding_rate = round(verified_dims / len(calibrated_dims), 3)

    # Deterministic weighted total on internal 0–100 precision.
    # Avoid dragging down strong candidates whose verbose JDs yield low lexical overlap (~40%):
    # only apply a bounded positive alignment boost when structured overlap exceeds the 5-dim base.
    weighted_base_100 = sum(d.score_100 * d.weight for d in calibrated_dims)
    overlap_bonus_100 = max(0.0, (semantic_similarity - weighted_base_100) * 0.08)
    blended_100 = min(100.0, weighted_base_100 + overlap_bonus_100)

    # Avoid double-counting ordinary skill/experience gaps already priced into the 5 dimension scores.
    # Only deduct extra penalty for severe cross-domain mismatch, integrity risks, or hard blockers.
    penalty_100 = 0.0
    for f in calibrated_flags:
        if _is_severe_mismatch_flag(f.category, f.description):
            if f.severity == "high":
                penalty_100 += 3.5
            elif f.severity == "medium":
                penalty_100 += 1.5
    penalty_100 = min(8.0, round(penalty_100, 1))

    final_100 = round(max(0.0, min(100.0, blended_100 - penalty_100)), 1)
    final_10 = round(final_100 / 10.0, 1)
    penalty_10 = round(penalty_100 / 10.0, 2)

    # Deterministic recommendation mapping on unified 0–10 scale (>=7.0 recommends interview & auto-pushes Feishu)
    if final_10 >= 8.2:
        recommendation = "强烈推荐推进面试"
        should_advance = True
    elif final_10 >= 7.0:
        recommendation = "建议安排一面"
        should_advance = True
    elif final_10 >= 5.5:
        recommendation = "待人工复核"
        should_advance = False
    else:
        recommendation = "暂不推进"
        should_advance = False

    combined_rationale = " ".join([
        raw.detailed_rationale, *raw.strengths,
        *(d.reasoning for d in calibrated_dims),
        *(f"{f.category} {f.description}" for f in calibrated_flags),
    ])
    bias_hits = [kw for kw in BIAS_KEYWORDS if kw in combined_rationale]
    review_reasons = []
    if grounding_rate < 0.6:
        review_reasons.append("原文依据不足")
    if bias_hits:
        review_reasons.append("评语含岗位无关因素")
    if review_reasons:
        recommendation = "待人工复核"
        should_advance = False

    rationale_body = _sanitize_rationale_body(raw.detailed_rationale)
    calibration_prefix = (
        f"【Harness 确定性校准】综合匹配度 {final_10:.1f} / 10（{recommendation}；"
        f"五维加权 {weighted_base_100 / 10.0:.1f} · 结构化契合 {semantic_similarity:.0f}% · 风险校准 -{penalty_10:.2f}）。"
    )
    if review_reasons:
        calibration_prefix += " " + "、".join(review_reasons) + "，请人工核对。"
    aligned_rationale = f"{calibration_prefix} {rationale_body}".strip()

    result = CalibratedMatchingEvaluation(
        score_scale="0-10",
        dimensions=calibrated_dims,
        matched_skills=raw.matched_skills,
        missing_skills=raw.missing_skills,
        strengths=raw.strengths,
        red_flags=calibrated_flags,
        detailed_rationale=aligned_rationale,
        overall_score=final_10,
        overall_score_100=final_100,
        risk_penalty=penalty_10,
        semantic_similarity=round(semantic_similarity, 1),
        grounding_rate=grounding_rate,
        should_advance=should_advance,
        recommendation=recommendation,
    )

    audit_meta = {
        "grounding_rate": grounding_rate,
        "verified_dims": verified_dims,
        "total_dims": len(calibrated_dims),
        "risk_penalty": penalty_10,
        "weighted_base_10": round(weighted_base_100 / 10.0, 2),
        "overall_score_10": final_10,
        "overall_score_100": final_100,
        "custom_weights_applied": bool(custom_weights),
        "bias_guardrail_passed": len(bias_hits) == 0,
        "bias_hits": bias_hits,
    }
    return result, audit_meta


_HARNESS_PREFIX_RE = re.compile(
    r"^【Harness 确定性校准】[^。]*。(?:\s*[^。]*请人工核对。)?\s*",
)


def recalculate_evaluation_with_weights(
    evaluation_dict: dict[str, object],
    custom_weights: dict[str, float] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Deterministically recalculate an already-evaluated candidate's scores when HR updates JD weights.

    Zero LLM calls required: re-applies the exact weighted formula, risk penalty, recommendation
    thresholds, and Harness rationale prefix in <1ms so HR sees instant re-ranking.
    """
    dims = list(evaluation_dict.get("dimensions") or [])  # type: ignore[arg-type]
    if not dims:
        return dict(evaluation_dict), {"updated": False}

    raw_weights: list[float] = []
    for d in dims:
        dim_name = str(d.get("dimension", ""))
        if custom_weights and dim_name in custom_weights and float(custom_weights[dim_name]) > 0:
            raw_weights.append(float(custom_weights[dim_name]))
        else:
            raw_weights.append(float(d.get("weight", 0.2)))
    weight_sum = sum(raw_weights) or 1.0

    updated_dims: list[dict[str, object]] = []
    for d, eff_w in zip(dims, raw_weights):
        score_10 = float(d.get("score", 0.0))
        score_100 = float(d.get("score_100") or 0.0)
        if score_100 <= 0.0 and score_10 > 0.0:
            score_100 = round(score_10 * 10.0, 1)
        updated_dim = dict(d)
        updated_dim["weight"] = round(eff_w / weight_sum, 4)
        updated_dim["score"] = round(score_10, 1)
        updated_dim["score_100"] = round(score_100, 1)
        updated_dims.append(updated_dim)

    verified_dims = sum(1 for d in updated_dims if d.get("verification_status") == "verified")
    grounding_rate = round(verified_dims / max(1, len(updated_dims)), 3)
    semantic_similarity = float(evaluation_dict.get("semantic_similarity") or 0.0)
    penalty_10 = float(evaluation_dict.get("risk_penalty") or 0.0)
    penalty_100 = round(penalty_10 * 10.0, 1)

    weighted_base_100 = sum(float(d["score_100"]) * float(d["weight"]) for d in updated_dims)
    overlap_bonus_100 = max(0.0, (semantic_similarity - weighted_base_100) * 0.08)
    blended_100 = min(100.0, weighted_base_100 + overlap_bonus_100)
    final_100 = round(max(0.0, min(100.0, blended_100 - penalty_100)), 1)
    final_10 = round(final_100 / 10.0, 1)

    if final_10 >= 8.2:
        recommendation = "强烈推荐推进面试"
        should_advance = True
    elif final_10 >= 7.0:
        recommendation = "建议安排一面"
        should_advance = True
    elif final_10 >= 5.5:
        recommendation = "待人工复核"
        should_advance = False
    else:
        recommendation = "暂不推进"
        should_advance = False

    # Preserve existing guardrail review triggers (low grounding or bias keywords)
    raw_rationale = str(evaluation_dict.get("detailed_rationale") or "")
    body_only = _HARNESS_PREFIX_RE.sub("", raw_rationale).strip()
    body_only = _sanitize_rationale_body(body_only)
    combined = " ".join(
        [
            body_only,
            *(str(s) for s in (evaluation_dict.get("strengths") or [])),  # type: ignore[union-attr]
            *(str(d.get("reasoning", "")) for d in updated_dims),
            *(
                f"{f.get('category', '')} {f.get('description', '')}"
                for f in (evaluation_dict.get("red_flags") or [])  # type: ignore[union-attr]
                if isinstance(f, dict)
            ),
        ]
    )
    bias_hits = [kw for kw in BIAS_KEYWORDS if kw in combined]
    review_reasons: list[str] = []
    if grounding_rate < 0.6:
        review_reasons.append("原文依据不足")
    if bias_hits:
        review_reasons.append("评语含岗位无关因素")
    if review_reasons:
        recommendation = "待人工复核"
        should_advance = False

    calibration_prefix = (
        f"【Harness 确定性校准】综合匹配度 {final_10:.1f} / 10（{recommendation}；"
        f"五维加权 {weighted_base_100 / 10.0:.1f} · 结构化契合 {semantic_similarity:.0f}% · 风险校准 -{penalty_10:.2f}）。"
    )
    if review_reasons:
        calibration_prefix += " " + "、".join(review_reasons) + "，请人工核对。"
    aligned_rationale = f"{calibration_prefix} {body_only}".strip()

    updated_eval = dict(evaluation_dict)
    updated_eval.update(
        {
            "dimensions": updated_dims,
            "overall_score": final_10,
            "overall_score_100": final_100,
            "grounding_rate": grounding_rate,
            "should_advance": should_advance,
            "recommendation": recommendation,
            "detailed_rationale": aligned_rationale,
        }
    )
    return updated_eval, {
        "updated": True,
        "overall_score": final_10,
        "recommendation": recommendation,
        "should_advance": should_advance,
    }
