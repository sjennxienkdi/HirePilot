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

_PUNCT_SPACE_RE = re.compile(r"[\s\.,;:!?，。；：！？、\(\)\[\]（）【】\"'“”‘’\-_/|]+")

BIAS_KEYWORDS = ("已婚未育", "未婚女性", "年龄偏大", "大龄", "性别不符", "属相", "星座", "户籍限制")


def _compact(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", (text or "").lower())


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

    if ratio >= 0.72:
        return "verified"
    if ratio >= 0.42:
        return "partial"
    return "unverified"


def calibrate_evaluation(
    raw: RawMatchingEvaluation,
    raw_resume_text: str,
    semantic_similarity: float,
) -> tuple[CalibratedMatchingEvaluation, dict[str, object]]:
    """Apply Harness grounding checks, deterministic 0–100->0–10 calibration, and anti-bias guardrails."""
    total_quotes = 0
    verified_points = 0.0

    calibrated_dims = []
    weight_sum = sum(d.weight for d in raw.dimensions) or 1.0

    for dim in raw.dimensions:
        status = verify_quote_against_source(dim.evidence_quote, raw_resume_text)
        total_quotes += 1
        if status == "verified":
            verified_points += 1.0
        elif status == "partial":
            verified_points += 0.6

        # Work internally on 0–100 precision to prevent intermediate rounding drift
        base_100 = float(dim.score_100) if dim.score_100 > 0 else float(dim.score) * 10.0
        if status == "unverified" and base_100 > 85.0:
            base_100 = round(base_100 - 5.0, 1)
        base_100 = max(0.0, min(100.0, round(base_100, 1)))
        score_10 = round(base_100 / 10.0, 1)

        calibrated_dims.append(
            dim.model_copy(
                update={
                    "weight": round(dim.weight / weight_sum, 4),
                    "score": score_10,
                    "score_100": base_100,
                    "verification_status": status,
                }
            )
        )

    calibrated_flags = []
    for flag in raw.red_flags:
        if flag.evidence_quote and ("缺失" in flag.category or "未提及" in flag.evidence_quote or "缺少" in flag.evidence_quote):
            f_status: Literal["verified", "partial", "unverified"] = "verified"
        else:
            f_status = verify_quote_against_source(flag.evidence_quote, raw_resume_text) if flag.evidence_quote else "partial"
        calibrated_flags.append(flag.model_copy(update={"verification_status": f_status}))

    grounding_rate = round(verified_points / max(1, total_quotes), 3)

    # Deterministic weighted total on internal 0–100 precision
    weighted_base_100 = sum(d.score_100 * d.weight for d in calibrated_dims)
    blended_100 = weighted_base_100 * 0.92 + semantic_similarity * 0.08

    # Severity-capped risk penalty (internal 0–100 points, converted to 0–10 externally)
    penalty_100 = 0.0
    for f in calibrated_flags:
        if f.severity == "high":
            penalty_100 += 4.0
        elif f.severity == "medium":
            penalty_100 += 1.5
    penalty_100 = min(12.0, round(penalty_100, 1))

    final_100 = round(max(0.0, min(100.0, blended_100 - penalty_100)), 1)
    final_10 = round(final_100 / 10.0, 1)
    penalty_10 = round(penalty_100 / 10.0, 2)

    # Deterministic recommendation mapping on unified 0–10 scale
    if final_10 >= 8.2:
        recommendation = "强烈推荐推进面试"
        should_advance = True
    elif final_10 >= 6.8:
        recommendation = "建议安排一面"
        should_advance = True
    elif final_10 >= 5.5:
        recommendation = "待人工复核"
        should_advance = False
    else:
        recommendation = "暂不推进"
        should_advance = False

    combined_rationale = raw.detailed_rationale + " " + " ".join(d.reasoning for d in calibrated_dims)
    bias_hits = [kw for kw in BIAS_KEYWORDS if kw in combined_rationale]

    result = CalibratedMatchingEvaluation(
        score_scale="0-10",
        dimensions=calibrated_dims,
        matched_skills=raw.matched_skills,
        missing_skills=raw.missing_skills,
        strengths=raw.strengths,
        red_flags=calibrated_flags,
        detailed_rationale=raw.detailed_rationale,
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
        "verified_dims": sum(1 for d in calibrated_dims if d.verification_status == "verified"),
        "total_dims": len(calibrated_dims),
        "risk_penalty": penalty_10,
        "overall_score_10": final_10,
        "overall_score_100": final_100,
        "bias_guardrail_passed": len(bias_hits) == 0,
        "bias_hits": bias_hits,
    }
    return result, audit_meta
