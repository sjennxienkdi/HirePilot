"""Strict Pydantic V2 schemas for Agent Harness outputs and API contracts.

Score scale alignment:
- External match scores & interview scores follow the task specification's `0–10` scale
  (1 decimal place, e.g. 8.2 / 10), while internal calculations retain 0–100 precision
  (`overall_score_100`) to avoid intermediate rounding drift.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


def _normalize_score_to_10(v: Any) -> float:
    """Normalize a numeric score onto 0–10 (gracefully scales 0–100 inputs by /10)."""
    val = float(v)
    if val > 10.0:
        val = val / 10.0
    return round(max(0.0, min(10.0, val)), 2)


# ============================================================
# 1. Structured Parsing Contracts (JD & Resume)
# ============================================================

class ParsedJD(BaseModel):
    """Structured Job Description extracted by the JD Parser Agent."""

    title: str = Field(..., description="岗位名称")
    department: str = Field(default="", description="所属部门")
    level: str = Field(default="", description="职级要求")
    min_years: float = Field(default=0.0, ge=0, le=30, description="明确要求的最低年限，未注明填 0")
    education_requirement: str = Field(default="", description="学历要求")
    must_have_skills: list[str] = Field(default_factory=list, description="核心必备技能（硬性要求）")
    nice_to_have_skills: list[str] = Field(default_factory=list, description="加分项技能")
    core_responsibilities: list[str] = Field(default_factory=list, description="核心岗位职责")
    domain_keywords: list[str] = Field(default_factory=list, description="业务领域关键词")
    summary: str = Field(default="", description="一句话岗位画像总结")


class WorkExperienceItem(BaseModel):
    company: str = Field(..., description="公司名称")
    department: str = Field(default="", description="所属部门或业务线，未注明留空")
    role: str = Field(..., description="担任职位")
    duration: str = Field(default="", description="起止时间（如 2023.07-2026.02）")
    tech_stack: list[str] = Field(default_factory=list, description="该段工作中使用的核心技术栈")
    highlights: list[str] = Field(default_factory=list, description="核心职责与可量化成果亮点")


class ProjectExperienceItem(BaseModel):
    name: str = Field(..., description="项目名称")
    role: str = Field(default="", description="项目角色")
    duration: str = Field(default="", description="项目起止时间（如 2025.06-2025.12），未注明留空")
    tech_stack: list[str] = Field(default_factory=list, description="项目使用的核心技术栈")
    description: str = Field(default="", description="项目背景、技术方案与本人核心贡献")
    quantified_impact: str = Field(default="", description="可量化成果（如性能提升/效率提升/准确率等）")


class EducationItem(BaseModel):
    school: str = Field(..., description="毕业院校")
    degree: str = Field(default="", description="学历（如本科/硕士/博士）")
    major: str = Field(default="", description="专业名称")
    period: str = Field(default="", description="就读时间（如 2019.09-2023.06）")
    degree_type: str = Field(default="", description="学历性质/备注（如全日制/统招/海外等，未注明留空）")
    gpa_or_honors: str = Field(default="", description="GPA、专业排名或校内荣誉，未注明留空")


class ParsedResume(BaseModel):
    """Structured Candidate Profile extracted by the Resume Extractor Agent."""

    name: str = Field(..., description="候选人姓名")
    email: str = Field(default="", description="电子邮箱")
    phone: str = Field(default="", description="联系电话")
    location: str = Field(default="", description="所在或期望工作城市")
    current_title: str = Field(default="", description="当前/最近职位")
    target_role: str = Field(default="", description="求职意向/目标岗位，未注明留空")
    expected_salary: str = Field(default="", description="期望薪资，未注明留空")
    availability: str = Field(default="", description="到岗时间或在职状态，未注明留空")
    years_experience: float = Field(default=0.0, ge=0, le=50, description="总工作年限（年）")
    education_level: str = Field(default="", description="最高学历，未注明留空")
    skills: list[str] = Field(default_factory=list, description="完整去重技能清单（覆盖简历提及的所有技术栈与工具）")
    skill_categories: dict[str, list[str]] = Field(
        default_factory=dict,
        description="按技术领域归类的结构化技能字典（如 编程语言/AI与大模型/后端与数据/工程与部署/前端与工具）",
    )
    education: list[EducationItem] = Field(default_factory=list, description="完整教育背景列表")
    work_experience: list[WorkExperienceItem] = Field(default_factory=list, description="完整工作/实习经历列表")
    projects: list[ProjectExperienceItem] = Field(default_factory=list, description="核心项目经历列表")
    languages: list[str] = Field(default_factory=list, description="外语能力与等级（如 英语 CET-6 / IELTS 7.0）")
    links: list[str] = Field(default_factory=list, description="GitHub、个人博客、论文主页或作品集链接")
    certifications_and_awards: list[str] = Field(default_factory=list, description="资格证书、开源贡献、论文专利或获奖荣誉")
    summary: str = Field(default="", description="候选人核心画像总结（2-3句）")


# ============================================================
# 2. Evidence-Based Matching & Scoring Contracts (0–10 Unified Scale)
# ============================================================

class DimensionScore(BaseModel):
    """Single evaluation dimension (0–10 external scale) with raw-resume evidence grounding."""

    dimension: str = Field(..., description="评估维度名称")
    weight: float = Field(..., ge=0.0, le=1.0, description="权重（所有维度权重之和为 1.0）")
    score: float = Field(..., ge=0, le=10, description="该维度得分（0-10，支持一位小数）")
    score_100: float = Field(default=0.0, ge=0, le=100, description="内部高精度百分制换算值（0-100）")
    reasoning: str = Field(..., description="详细的匹配度打分理由")
    evidence_quote: str = Field(
        default="",
        description="从候选人简历原文中精确摘录的证据原句（严禁编造）",
    )
    verification_status: Literal["verified", "partial", "unverified"] = Field(
        default="verified",
        description="Harness 确定性原文核验状态（由系统算法计算）",
    )

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score_to_10(cls, v: Any) -> float:
        return _normalize_score_to_10(v)

    @field_validator("verification_status", mode="before")
    @classmethod
    def coerce_verification_status(cls, v: Any) -> str:
        raw = str(v or "").strip().lower()
        if raw in ("verified", "partial", "unverified"):
            return raw
        if any(k in raw for k in ("part", "部分")):
            return "partial"
        if any(k in raw for k in ("unver", "未", "fail")):
            return "unverified"
        return "verified"


class RedFlagItem(BaseModel):
    """Risk or discrepancy detected by the RedFlag Critic Agent."""

    severity: Literal["high", "medium", "low"] = Field(..., description="风险等级")
    category: str = Field(..., description="风险类型（如技能缺口/履历断层/指标缺失/高频跳槽等）")
    description: str = Field(..., description="具体风险描述与核验建议")
    evidence_quote: str = Field(default="", description="对应简历原文片段或缺失项说明")
    verification_status: Literal["verified", "partial", "unverified"] = Field(default="verified")

    @field_validator("severity", mode="before")
    @classmethod
    def coerce_severity(cls, v: Any) -> str:
        raw = str(v or "").strip().lower()
        if raw in ("high", "medium", "low"):
            return raw
        if any(k in raw for k in ("high", "crit", "sev", "高", "严重")):
            return "high"
        if any(k in raw for k in ("low", "minor", "低", "轻")):
            return "low"
        return "medium"

    @field_validator("verification_status", mode="before")
    @classmethod
    def coerce_rf_verification_status(cls, v: Any) -> str:
        raw = str(v or "").strip().lower()
        if raw in ("verified", "partial", "unverified"):
            return raw
        if any(k in raw for k in ("part", "部分")):
            return "partial"
        if any(k in raw for k in ("unver", "未", "fail")):
            return "unverified"
        return "verified"


class RawMatchingEvaluation(BaseModel):
    """LLM output contract prior to deterministic Score Calibration & Grounding Audit."""

    dimensions: list[DimensionScore] = Field(..., min_length=5, max_length=5)
    matched_skills: list[str] = Field(default_factory=list, description="命中的岗位核心技能")
    missing_skills: list[str] = Field(default_factory=list, description="缺失的岗位核心技能")
    strengths: list[str] = Field(..., description="有简历依据的核心优势，证据不足时返回空数组")
    red_flags: list[RedFlagItem] = Field(default_factory=list, description="潜在风险点列表")
    detailed_rationale: str = Field(..., description="综合匹配度深度评语（面向用人经理）")


class CalibratedMatchingEvaluation(RawMatchingEvaluation):
    """Final Harness-calibrated evaluation on unified 0–10 scale with internal 0–100 precision."""

    score_scale: Literal["0-10"] = Field(default="0-10", description="对外统一评分量纲")
    overall_score: float = Field(..., ge=0, le=10, description="经 Harness 权重公式确定性校准后的总分（0-10）")
    overall_score_100: float = Field(..., ge=0, le=100, description="内部高精度百分制校准分（0-100）")
    risk_penalty: float = Field(default=0.0, ge=0, le=2.0, description="高/中风险扣分项（0-10 量纲）")
    semantic_similarity: float = Field(default=0.0, ge=0, le=100, description="基于技能和领域关键词覆盖的 JD-简历相关度参考值（0-100）")
    grounding_rate: float = Field(default=1.0, ge=0, le=1.0, description="原文证据链核验通过率（0-1）")
    should_advance: bool = Field(..., description="是否建议推进正式面试")
    recommendation: str = Field(..., description="明确录用/推进结论")


# ============================================================
# 3. Customized Interview Question Generation & Critic Reflection
# ============================================================

class InterviewQuestion(BaseModel):
    """Single tailored interview question with rubric and resume anchor."""

    id: int = Field(..., ge=1)
    category: Literal["技术深挖", "项目核验", "系统设计", "行为与STAR", "风险排查", "业务场景"] = Field(
        ..., description="题目考察分类"
    )
    difficulty: Literal["基础", "进阶", "专家"] = Field(..., description="题目难度")
    question: str = Field(..., min_length=8, description="面试问题正文")
    competency_focus: str = Field(..., description="核心考察点")
    resume_anchor: str = Field(default="", description="关联的简历项目/经历或JD缺口")
    expected_good_answer: str = Field(..., description="高分回答要点参考")
    scoring_rubric: str = Field(..., description="可量化的评分标准（如 1-5 分或 优/良/差 界定）")
    follow_up_hint: str = Field(default="", description="面试官进阶追问方向")
    stage: str = Field(default="", description="五段式初面所属阶段（intro/project_intro/project_probe/jd_skill/closing_fit）")
    source: Literal["ai", "custom"] = Field(default="ai", description="题目来源：ai 生成或 custom（HR/技术补充）")
    added_by: str = Field(default="", description="补充人角色（如 技术面试官 / HR）")
    must_ask: bool = Field(default=False, description="是否标记为 AI 面试必问加题")

    @field_validator("category", mode="before")
    @classmethod
    def coerce_category(cls, v: Any) -> str:
        raw = str(v or "").strip()
        valid = ("技术深挖", "项目核验", "系统设计", "行为与STAR", "风险排查", "业务场景")
        if raw in valid:
            return raw
        low = raw.lower()
        if any(k in low for k in ("项目", "经历", "履历", "project")):
            return "项目核验"
        if any(k in low for k in ("设计", "架构", "system", "design")):
            return "系统设计"
        if any(k in low for k in ("行为", "star", "沟通", "协作", "意向", "文化", "破冰", "自我介绍", "behavior")):
            return "行为与STAR"
        if any(k in low for k in ("风险", "缺口", "短板", "排查", "核验", "risk", "gap")):
            return "风险排查"
        if any(k in low for k in ("业务", "场景", "行业", "产品", "business", "domain", "scenario")):
            return "业务场景"
        return "技术深挖"

    @field_validator("difficulty", mode="before")
    @classmethod
    def coerce_difficulty(cls, v: Any) -> str:
        raw = str(v or "").strip()
        if raw in ("基础", "进阶", "专家"):
            return raw
        low = raw.lower()
        if any(k in low for k in ("基础", "简单", "入门", "低", "easy", "basic", "junior")):
            return "基础"
        if any(k in low for k in ("专家", "困难", "高", "难", "hard", "expert", "senior", "staff")):
            return "专家"
        return "进阶"

    @field_validator("source", mode="before")
    @classmethod
    def coerce_source(cls, v: Any) -> str:
        raw = str(v or "").strip().lower()
        if raw in ("custom", "hr", "human", "manual", "interviewer"):
            return "custom"
        return "ai"


class QuestionSetOutput(BaseModel):
    """Strict output enforcing at least 10 customized interview questions."""

    questions: list[InterviewQuestion] = Field(..., min_length=10, max_length=15)

    @field_validator("questions")
    @classmethod
    def ensure_sequential_ids(cls, v: list[InterviewQuestion]) -> list[InterviewQuestion]:
        for idx, q in enumerate(v, start=1):
            q.id = idx
        return v


class QuestionCritiqueResult(BaseModel):
    """Critic/Reflection Agent audit result for generated interview questions."""

    approved: bool = Field(..., description="是否通过质量审查")
    quality_score: int = Field(..., ge=1, le=10, description="题库质量综合评分（1-10）")
    resume_grounding_ratio: float = Field(..., ge=0.0, le=1.0, description="与候选人真实经历挂钩的题目占比")
    issues: list[str] = Field(default_factory=list, description="发现的问题列表")
    improvement_instructions: str = Field(default="", description="给生成 Agent 的具体修改指令")

    @field_validator("quality_score", mode="before")
    @classmethod
    def coerce_quality_score(cls, v: Any) -> int:
        if isinstance(v, str):
            v = v.strip().split("/")[0].replace("分", "").strip()
        val = float(v)
        if val > 10.0:
            val = val / 10.0
        return max(1, min(10, int(round(val))))

    @field_validator("resume_grounding_ratio", mode="before")
    @classmethod
    def coerce_grounding_ratio(cls, v: Any) -> float:
        if isinstance(v, str):
            s = v.strip()
            if s.endswith("%"):
                val = float(s[:-1].strip()) / 100.0
            else:
                val = float(s)
        else:
            val = float(v)
        if val > 1.0:
            val = val / 100.0
        return round(max(0.0, min(1.0, val)), 4)


# ============================================================
# 4. Scenario 2: AI Mock Interviewer Agent Contracts (0–10 Unified Scale)
# ============================================================

class AnswerAnalysis(BaseModel):
    """Internal real-time evaluation of candidate's latest response (response-focused, no rigid STAR mandate)."""

    relevance_score: int = Field(default=7, ge=1, le=10, description="回应切题度与完整度（是否正面、靠谱地回应了当前问题）")
    clarity_score: int = Field(..., ge=1, le=10, description="表达清晰度与条理性")
    depth_score: int = Field(..., ge=1, le=10, description="内容扎实度与理解深度")
    star_completeness: int = Field(default=7, ge=1, le=10, description="兼容字段，自动对齐 relevance_score")
    detected_gaps: list[str] = Field(default_factory=list, description="回答中确实没说清的地方（若已答到点子上应留空）")
    key_takeaway: str = Field(..., description="本轮回答核心亮点/信号摘要")
    recommended_action: Literal[
        "follow_up_probe",
        "pressure_verify",
        "clarify_anomaly",
        "next_topic",
        "tech_basics",
        "wrap_up",
    ] = Field(
        ..., description="下一步面试策略路由决策"
    )
    strategy_reason: str = Field(..., description="选择该策略的简短原因")
    anomaly_detected: bool = Field(
        default=False,
        description="是否检测到非常明显的自我矛盾、简历冲突或明显事实/概念错误（轻微口误或诚实说不熟必须为 false）",
    )
    anomaly_type: Literal["none", "resume_conflict", "self_contradiction", "factual_error"] = Field(
        default="none",
        description="明显异常类型：resume_conflict(口述与简历明显冲突) / self_contradiction(前后对话明显自相矛盾) / factual_error(明显基础事实或概念错误)",
    )
    anomaly_severity: Literal["none", "minor", "clear"] = Field(
        default="none",
        description="异常显著程度：仅当客观确凿、明显影响判断时才填 clear；存疑或轻微口误填 minor 或 none",
    )
    anomaly_evidence: str = Field(
        default="",
        description="用一句话指明冲突双方原话或明显错误点（如「简历写毕业于A校，口述称毕业于B校」）；无明显异常留空",
    )
    clarification_hint: str = Field(
        default="",
        description="温和礼貌核实该问题的切入角度建议（非审讯口吻）",
    )

    @model_validator(mode="after")
    def sync_relevance_compat(self) -> "AnswerAnalysis":
        # Keep legacy `star_completeness` aligned with `relevance_score` for older callers/reports
        if "relevance_score" in self.model_fields_set and "star_completeness" not in self.model_fields_set:
            self.star_completeness = self.relevance_score
        elif "star_completeness" in self.model_fields_set and "relevance_score" not in self.model_fields_set:
            self.relevance_score = self.star_completeness
        return self


class InterviewTurnResponse(BaseModel):
    """Interviewer Agent response alongside structured internal telemetry."""

    reply_text: str = Field(..., min_length=5, description="面试官对候选人说的话（自然、符合人设）")
    strategy_used: Literal[
        "opening",
        "follow_up_probe",
        "pressure_verify",
        "clarify_anomaly",
        "next_topic",
        "tech_basics",
        "wrap_up",
    ] = Field(...)
    strategy_label: str = Field(..., description="前端展示的策略标签")
    strategy_reason: str = Field(default="", description="本轮提问/追问意图说明")
    topic_covered: str = Field(default="", description="当前考察的主题维度")
    suggested_candidate_hints: list[str] = Field(
        default_factory=list,
        description="（仅演示辅助）可选的候选人快速示例回答思路",
    )
    workbook_question_id: Optional[int] = Field(default=None, description="本轮关联执行的定制题本编号")
    workbook_question_source: str = Field(default="", description="题本来源：ai 或 custom")
    workbook_question_added_by: str = Field(default="", description="若为自定义加题，记录补充角色（技术面试官/HR）")
    workbook_question_text: str = Field(default="", description="关联题本原题摘要")
    anomaly_type: str = Field(default="", description="若本轮为明显矛盾/错误核实追问，记录异常类型")
    anomaly_evidence: str = Field(default="", description="若本轮为明显矛盾/错误核实追问，记录冲突或错误依据")


class InterviewCompetencyDimension(BaseModel):
    dimension: str = Field(..., description="评估维度")
    score: float = Field(..., ge=0, le=10, description="得分 0-10")
    comment: str = Field(..., description="基于真实对话表现的评语")
    turn_reference: str = Field(default="", description="引用的对话轮次（如 Turn 2）")

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score_to_10(cls, v: Any) -> float:
        return _normalize_score_to_10(v)


class InterviewEvaluationReport(BaseModel):
    """Comprehensive post-interview assessment report on unified 0–10 scale."""

    score_scale: Literal["0-10"] = Field(default="0-10", description="对外统一评分量纲")
    overall_score: float = Field(..., ge=0, le=10, description="面试综合得分（0-10）")
    hiring_recommendation: Literal["强烈推荐进入终面", "推荐推进下一轮", "建议加面复核", "暂不推荐"] = Field(...)
    coverage_status: Literal["complete", "partial", "insufficient"] = Field(
        default="complete", description="对话证据覆盖程度，由确定性护栏校正"
    )
    evidence_note: str = Field(default="", description="证据覆盖提示，供 HR 判断报告是否可用于决策")
    executive_summary: str = Field(..., description="面试官核心结论总结（3-4句）")
    dimensions: list[InterviewCompetencyDimension] = Field(..., min_length=5, max_length=5)
    communication_assessment: str = Field(..., description="沟通表达与结构化思维专项评价")
    job_fit_assessment: str = Field(..., description="岗位核心匹配度复核结论")
    highlights: list[str] = Field(..., description="面试亮点（附对话轮次证据），证据不足时返回空数组")
    potential_risks: list[str] = Field(default_factory=list, description="潜在风险与存疑点")
    next_round_suggestions: list[str] = Field(..., min_length=2, description="下一轮面试重点考察建议")

    @field_validator("overall_score", mode="before")
    @classmethod
    def coerce_overall_to_10(cls, v: Any) -> float:
        return round(_normalize_score_to_10(v), 1)


# ============================================================
# 5. Harness Telemetry & API DTOs
# ============================================================

class HarnessStepTrace(BaseModel):
    """Single node execution trace recorded by the Harness Governance Engine."""

    node: str
    status: Literal["success", "repaired", "reflected", "fallback", "error"]
    latency_ms: int
    retries: int = 0
    detail: str = ""
    timestamp: str = ""


class JDHardCriteriaConfig(BaseModel):
    """Per-JD persisted structured hard-criteria thresholds (optional at creation, editable anytime)."""

    min_years: Optional[float] = Field(default=None, ge=0.0, le=40.0)
    max_years: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    min_education: Literal["any", "college", "bachelor", "master", "phd"] = "any"
    school_tier: Literal["any", "985", "211", "top_global"] = "any"
    required_skills: list[str] = Field(default_factory=list)
    skill_match_mode: Literal["all", "any"] = "all"
    min_score: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    location: str = Field(default="", max_length=100)


class JDCreateRequest(BaseModel):
    title: Optional[str] = None
    department: Optional[str] = None
    headcount: int = Field(default=1, ge=1, le=500)
    raw_text: str = Field(..., min_length=20)
    hard_criteria: Optional[JDHardCriteriaConfig] = None


class JDUpdateRequest(BaseModel):
    title: Optional[str] = None
    department: Optional[str] = None
    headcount: Optional[int] = Field(default=None, ge=1, le=500)
    raw_text: str = Field(..., min_length=20)
    hard_criteria: Optional[JDHardCriteriaConfig] = None


class JDStatusUpdateRequest(BaseModel):
    status: Literal["active", "paused", "closed"]
    headcount: Optional[int] = Field(default=None, ge=1, le=500)
    close_reason: str = Field(default="", max_length=200)


class TalentSweepRequest(BaseModel):
    ttl_days: Optional[int] = Field(default=None, ge=7, le=365)
    dry_run: bool = False


class CandidateReactivateRequest(BaseModel):
    target_status: Literal["screened", "talent_pool", "advance_interview"] = "talent_pool"
    note: str = Field(default="", max_length=300)


class CandidateStatusUpdate(BaseModel):
    pipeline_status: Literal["screened", "advance_interview", "interviewing", "talent_pool", "expired", "rejected", "offer"]
    note: Optional[str] = ""


class CandidateBatchStatusUpdate(BaseModel):
    candidate_ids: list[str] = Field(..., min_length=1, max_length=100)
    pipeline_status: Literal["screened", "advance_interview", "interviewing", "talent_pool", "expired", "rejected", "offer"]


class CustomQuestionCreateRequest(BaseModel):
    question: str = Field(..., min_length=4, max_length=800)
    stage: Literal["intro", "project_intro", "project_probe", "jd_skill", "closing_fit"] = "jd_skill"
    added_by: str = Field(default="技术面试官", max_length=60)
    difficulty: Literal["基础", "进阶", "专家"] = "进阶"
    competency_focus: str = Field(default="", max_length=300)
    expected_good_answer: str = Field(default="", max_length=600)
    scoring_rubric: str = Field(default="", max_length=400)
    resume_anchor: str = Field(default="", max_length=200)
    must_ask: bool = True
    sync_feishu_doc: bool = False


class CustomQuestionUpdateRequest(BaseModel):
    question: Optional[str] = Field(default=None, min_length=4, max_length=800)
    stage: Optional[Literal["intro", "project_intro", "project_probe", "jd_skill", "closing_fit"]] = None
    added_by: Optional[str] = Field(default=None, max_length=60)
    difficulty: Optional[Literal["基础", "进阶", "专家"]] = None
    competency_focus: Optional[str] = Field(default=None, max_length=300)
    expected_good_answer: Optional[str] = Field(default=None, max_length=600)
    scoring_rubric: Optional[str] = Field(default=None, max_length=400)
    must_ask: Optional[bool] = None
    sync_feishu_doc: bool = False


class InterviewStartRequest(BaseModel):
    jd_id: str
    candidate_id: str
    persona_id: Literal["warm_hr", "strict_cto", "sharp_architect", "product_vp", "fusion_lead"] = "warm_hr"
    max_turns: int = Field(default=11, ge=3, le=14)


class InterviewInviteCreateRequest(BaseModel):
    candidate_id: str
    persona_id: Literal["warm_hr", "strict_cto", "sharp_architect", "product_vp", "fusion_lead"] = "warm_hr"
    max_turns: int = Field(default=11, ge=3, le=14)
    force_new: bool = False
    notify_feishu_chat: bool = True
    chat_id: str = ""
    public_base_url: str = ""


class InterviewMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def validate_answer(cls, message: str) -> str:
        if not message.strip():
            raise ValueError("请输入面试回答")
        return message.strip()


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)
    persona_id: str = "warm_hr"


class FeishuPushRequest(BaseModel):
    candidate_id: str
    session_id: Optional[str] = None
    sync_bitable: bool = True
    chat_id: str = ""


class FeishuChatOpsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)
    operator: str = "招聘负责人(演示)"
    chat_id: str = ""
    reset_memory: bool = False


class FeishuAgentChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)
    operator: str = "招聘负责人(演示)"
    chat_id: str = ""
    reset_memory: bool = False


class FeishuSandboxActionRequest(BaseModel):
    action: Literal[
        "advance_interview",
        "talent_pool",
        "rejected",
        "offer",
        "generate_doc",
        "select_pending_jd",
        "set_active_jd",
    ]
    candidate_id: str = ""
    session_id: str = ""
    pending_id: str = ""
    jd_id: str = ""
    decision_stage: Literal["screening", "interview"] = "screening"
    operator: str = "技术负责人(飞书卡片沙盒点击)"


class FeishuDocCreateRequest(BaseModel):
    candidate_id: str
    folder_token: str = ""
    sync_bitable: bool = True
    notify_chat: bool = False
    chat_id: str = ""


class FeishuBookMeetingRequest(BaseModel):
    candidate_id: str
    start_time: str = Field(..., min_length=8, max_length=64)
    end_time: str = Field(default="", max_length=64)
    duration_minutes: int = Field(default=60, ge=15, le=240)
    interviewer_name: str = Field(default="面试官", max_length=80)
    notes: str = Field(default="", max_length=500)
    notify_feishu_chat: bool = True
    chat_id: str = ""
    check_conflict: bool = True


class FeishuBitableBootstrapRequest(BaseModel):
    app_token: str = ""
    table_id: str = ""
    name: str = "HirePilot AI · 智能招聘候选人中枢"
    folder_token: str = ""


class FeishuActiveJDRequest(BaseModel):
    jd_id: str = ""


class FeishuSandboxResumeDropRequest(BaseModel):
    jd_id: str = ""
    sample_filename: str = ""
    operator: str = "招聘负责人(飞书群丢简历演练)"


class LarkCLIDocRequest(BaseModel):
    candidate_id: str
    dry_run: bool = True
    folder_token: str = ""
    idempotency_key: str = ""


class LarkCLIAgendaRequest(BaseModel):
    dry_run: bool = True
    interviewer_name: str = "技术面试官"
    buffer_minutes: int = Field(default=15, ge=0, le=60)
    slot_minutes: int = Field(default=60, ge=15, le=180)


class LarkCLIScheduleRequest(BaseModel):
    candidate_id: str
    slot_start: str
    slot_end: str
    interviewer_name: str = "技术面试官"
    doc_url: str = ""
    dry_run: bool = True
    buffer_minutes: int = Field(default=15, ge=0, le=60)
    idempotency_key: str = ""


class LarkCLIIMRequest(BaseModel):
    candidate_id: str
    chat_id: str = "oc_recruitment_demo_group"
    doc_url: str = ""
    doc_draft_ready: bool = False
    dry_run: bool = True
    idempotency_key: str = ""


class TalentSearchRequest(BaseModel):
    query: str = Field(default="", max_length=500)
    top_k: int = Field(default=10, ge=1, le=50)
    jd_id: Optional[str] = None
    min_years: Optional[float] = Field(default=None, ge=0, le=50)
    min_education: Optional[str] = None
    min_score: Optional[float] = Field(default=None, ge=0, le=10)
    pipeline_status: Optional[str] = None
    location: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    deduplicate_by_person: bool = True


class VectorSearchRequest(BaseModel):
    """Backward-compatible alias payload for legacy /api/vector/search callers."""

    query: str = Field(default="", max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    jd_id: Optional[str] = None


class CandidateCalibrationRequest(BaseModel):
    """HR score/decision calibration input feeding the self-improving Flywheel."""

    hr_score: float = Field(..., ge=0.0, le=10.0, description="HR 校准评分（0-10）")
    hr_decision: Literal["强烈推荐推进面试", "建议安排一面", "待人工复核", "暂不推进"] = Field(
        default="建议安排一面", description="HR 复核结论"
    )
    note: str = Field(default="", max_length=600, description="业务偏好与校准理由")
    sync_pipeline_status: bool = Field(default=False, description="是否联动更新候选人流程状态")


class QuestionFeedbackRequest(BaseModel):
    """HR thumbs-up / thumbs-down curation feedback for an interview question."""

    rating: Literal["up", "down"]
    note: str = Field(default="", max_length=300)


class JDWeightsUpdateRequest(BaseModel):
    """Custom 5-dimension evaluation weights tuned via the Calibration Flywheel."""

    weights: dict[str, float] = Field(..., description="五维评估权重映射（自动归一化求和为 1.0）")
    recalculate_existing: bool = Field(
        default=True,
        description="保存新权重后是否立即以确定性公式重算该岗位已有候选人总分与排序（零 LLM 消耗）",
    )


class HardFilterRequest(BaseModel):
    """Structured hard-criteria resume filter (preview or one-click bulk eliminate/archive)."""

    jd_id: Optional[str] = Field(default=None, description="限定岗位 ID（留空则检查全部候选人）")
    min_years: Optional[float] = Field(default=None, ge=0.0, le=40.0, description="最低工作年限")
    max_years: Optional[float] = Field(default=None, ge=0.0, le=50.0, description="最高工作年限（可选）")
    min_education: Literal["any", "college", "bachelor", "master", "phd"] = Field(
        default="any", description="最低学历要求：any/college/bachelor/master/phd"
    )
    school_tier: Literal["any", "985", "211", "top_global"] = Field(
        default="any", description="院校层级要求：any/985/211/top_global(985/211/海外名校)"
    )
    required_skills: list[str] = Field(default_factory=list, description="必备技能关键词列表")
    skill_match_mode: Literal["all", "any"] = Field(default="all", description="all=全部命中 / any=任一命中")
    min_score: Optional[float] = Field(default=None, ge=0.0, le=10.0, description="最低 AI 匹配分(0-10)")
    location: str = Field(default="", max_length=120, description="所在/意向城市关键词")
    action: Literal["preview", "reject", "talent_pool"] = Field(
        default="preview",
        description="preview=仅预览不改库 / reject=一键淘汰未达标 / talent_pool=批量转入人才库",
    )
    exclude_statuses: list[str] = Field(
        default_factory=lambda: ["rejected", "offer", "expired"],
        description="执行淘汰/归档时跳过哪些已有终态的候选人",
    )


class GenericAPIResponse(BaseModel):
    ok: bool = True
    message: str = "success"
    data: Any = None
