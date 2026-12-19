"""Anti-Hallucination Evidence Grounding & Deterministic Score Calibrator.

Key Harness Engineering capabilities:
1. Deterministic Quote Grounding: Verifies every LLM-cited `evidence_quote` against raw resume text
   using exact normalization + character n-gram containment overlap.
2. Deterministic Weighted Scoring: Prevents LLM arithmetic drift by computing overall_score via code
   from the 5 normalized dimension scores minus severity-capped red-flag penalties.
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

# Prohibited demographic bias terms in hiring rationale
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

    # 1. Exact normalized substring match
    if q_clean in s_clean:
        return "verified"

    # 2. Check character 4-gram containment ratio (handles minor PDF line-break artifacts)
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
    """Apply Harness grounding checks, deterministic weighted scoring, and anti-bias guardrails."""
    # 1. Ground every dimension quote & red flag quote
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

        # If a quote is unverified, slightly dampen extreme scores toward conservative midpoint
        adjusted_score = float(dim.score)
        if status == "unverified" and adjusted_score > 85:
            adjusted_score = round(adjusted_score - 5.0, 1)

        calibrated_dims.append(
            dim.model_copy(
                update={
                    "weight": round(dim.weight / weight_sum, 4),
                    "score": max(0.0, min(100.0, round(adjusted_score, 1))),
                    "verification_status": status,
                }
            )
        )

    calibrated_flags = []
    for flag in raw.red_flags:
        # Missing-skill flags might cite JD requirements rather than resume text
        if flag.evidence_quote and ("缺失" in flag.category or "未提及" in flag.evidence_quote or "缺少" in flag.evidence_quote):
            f_status: Literal["verified", "partial", "unverified"] = "verified"
        else:
            f_status = verify_quote_against_source(flag.evidence_quote, raw_resume_text) if flag.evidence_quote else "partial"
        calibrated_flags.append(flag.model_copy(update={"verification_status": f_status}))

    grounding_rate = round(verified_points / max(1, total_quotes), 3)

    # 2. Deterministic weighted total score (eliminates LLM arithmetic hallucination)
    weighted_base = sum(d.score * d.weight for d in calibrated_dims)

    # Subtle semantic anchor blend (92% structured rubric + 8% vector similarity)
    blended = weighted_base * 0.92 + semantic_similarity * 0.08

    # Severity-capped risk penalty
    penalty = 0.0
    for f in calibrated_flags:
        if f.severity == "high":
            penalty += 4.0
        elif f.severity == "medium":
            penalty += 1.5
    penalty = min(12.0, round(penalty, 1))

    final_score = round(max(0.0, min(100.0, blended - penalty)), 1)

    # 3. Deterministic recommendation mapping
    if final_score >= 82.0:
        recommendation = "强烈推荐推进面试"
        should_advance = True
    elif final_score >= 68.0:
        recommendation = "建议安排一面"
        should_advance = True
    elif final_score >= 55.0:
        recommendation = "待人工复核"
        should_advance = False
    else:
        recommendation = "暂不推进"
        should_advance = False

    # 4. Anti-bias audit
    combined_rationale = raw.detailed_rationale + " " + " ".join(d.reasoning for d in calibrated_dims)
    bias_hits = [kw for kw in BIAS_KEYWORDS if kw in combined_rationale]

    result = CalibratedMatchingEvaluation(
        dimensions=calibrated_dims,
        matched_skills=raw.matched_skills,
        missing_skills=raw.missing_skills,
        strengths=raw.strengths,
        red_flags=calibrated_flags,
        detailed_rationale=raw.detailed_rationale,
        overall_score=final_score,
        risk_penalty=penalty,
        semantic_similarity=round(semantic_similarity, 1),
        grounding_rate=grounding_rate,
        should_advance=should_advance,
        recommendation=recommendation,
    )

    audit_meta = {
        "grounding_rate": grounding_rate,
        "verified_dims": sum(1 for d in calibrated_dims if d.verification_status == "verified"),
        "total_dims": len(calibrated_dims),
        "risk_penalty": penalty,
        "bias_guardrail_passed": len(bias_hits) == 0,
        "bias_hits": bias_hits,
    }
    return result, audit_meta
