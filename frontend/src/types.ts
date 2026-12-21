export interface ParsedJD {
  title: string;
  department: string;
  level: string;
  min_years: number;
  education_requirement: string;
  must_have_skills: string[];
  nice_to_have_skills: string[];
  core_responsibilities: string[];
  domain_keywords: string[];
  summary: string;
}

export interface JDHardCriteria {
  min_years?: number | null;
  max_years?: number | null;
  min_education?: 'any' | 'college' | 'bachelor' | 'master' | 'phd';
  school_tier?: 'any' | '985' | '211' | 'top_global';
  required_skills?: string[];
  skill_match_mode?: 'all' | 'any';
  min_score?: number | null;
  location?: string;
}

export interface JobDescriptionItem {
  id: string;
  title: string;
  department: string;
  status?: 'active' | 'paused' | 'closed' | string;
  status_label?: string;
  headcount?: number;
  hired_count?: number;
  close_reason?: string;
  closed_at?: string;
  raw_text: string;
  parsed: ParsedJD;
  custom_weights?: Record<string, number>;
  has_custom_weights?: boolean;
  hard_criteria?: JDHardCriteria;
  has_hard_criteria?: boolean;
  hard_criteria_summary?: string;
  source_filename: string;
  candidate_count: number;
  created_at: string;
}

export interface DimensionScore {
  dimension: string;
  weight: number;
  score: number;
  reasoning: string;
  evidence_quote: string;
  verification_status: 'verified' | 'partial' | 'unverified';
}

export interface RedFlagItem {
  severity: 'high' | 'medium' | 'low';
  category: string;
  description: string;
  evidence_quote: string;
  verification_status: 'verified' | 'partial' | 'unverified';
}

export interface MatchingEvaluation {
  dimensions: DimensionScore[];
  matched_skills: string[];
  missing_skills: string[];
  strengths: string[];
  red_flags: RedFlagItem[];
  detailed_rationale: string;
  overall_score: number;
  risk_penalty: number;
  semantic_similarity: number;
  grounding_rate: number;
  should_advance: boolean;
  recommendation: string;
}

export interface InterviewQuestion {
  id: number;
  category: string;
  difficulty: '基础' | '进阶' | '专家';
  question: string;
  competency_focus: string;
  resume_anchor: string;
  expected_good_answer: string;
  scoring_rubric: string;
  follow_up_hint: string;
  stage?: string;
  stage_label?: string;
  source?: 'ai' | 'custom' | string;
  added_by?: string;
  must_ask?: boolean;
  hr_rating?: 'up' | 'down';
  hr_feedback_note?: string;
}

export interface HarnessStepTrace {
  node: string;
  status: 'success' | 'repaired' | 'reflected' | 'fallback' | 'error';
  latency_ms: number;
  retries: number;
  detail: string;
  timestamp: string;
}

export interface ParsedResume {
  name: string;
  email: string;
  phone: string;
  location: string;
  current_title: string;
  target_role?: string;
  expected_salary?: string;
  availability?: string;
  years_experience: number;
  education_level: string;
  skills: string[];
  skill_categories?: Record<string, string[]>;
  education: {
    school: string;
    degree: string;
    major: string;
    period: string;
    degree_type?: string;
    gpa_or_honors?: string;
  }[];
  work_experience: {
    company: string;
    department?: string;
    role: string;
    duration: string;
    tech_stack?: string[];
    highlights: string[];
  }[];
  projects: {
    name: string;
    role: string;
    duration?: string;
    tech_stack: string[];
    description: string;
    quantified_impact: string;
  }[];
  languages?: string[];
  links?: string[];
  certifications_and_awards: string[];
  summary: string;
}

export interface CandidateItem {
  id: string;
  jd_id: string;
  name: string;
  email: string;
  phone: string;
  location: string;
  years_experience: number;
  education_level: string;
  education_rank?: number;
  school_name?: string;
  school_tier?: '985' | '211' | '海外名校' | '普通院校' | '未识别' | string;
  source_filename: string;
  has_original_file?: boolean;
  jd_title?: string;
  parsed: ParsedResume;
  evaluation: MatchingEvaluation;
  questions: InterviewQuestion[];
  harness_trace: HarnessStepTrace[];
  overall_score: number;
  hr_calibrated_score?: number | null;
  hr_decision?: string;
  hr_note?: string;
  semantic_similarity: number;
  grounding_rate: number;
  recommendation: string;
  pipeline_status: string;
  pipeline_status_label: string;
  activity_state?: 'active' | 'expiring_soon' | 'expired' | 'hired' | 'archived' | string;
  activity_label?: string;
  inactive_days?: number;
  remaining_days?: number;
  ttl_days?: number;
  archived_reason?: string;
  last_contacted_at?: string;
  feishu_record_id: string;
  feishu_doc_url?: string;
  feishu_doc_token?: string;
  raw_text?: string;
  created_at: string;
}

export interface InterviewerPersona {
  id: 'strict_cto' | 'warm_hr' | 'sharp_architect' | 'product_vp' | 'fusion_lead';
  name: string;
  title: string;
  badge: string;
  style_summary: string;
  voice_edge_tts: string;
  avatar_accent: string;
  focus_areas: string[];
}

export interface TranscriptMessage {
  role: 'interviewer' | 'candidate';
  turn: number;
  content: string;
  strategy_used?: string;
  strategy_label?: string;
  strategy_reason?: string;
  topic_covered?: string;
  suggested_candidate_hints?: string[];
  workbook_question_id?: number | null;
  workbook_question_source?: string;
  workbook_question_added_by?: string;
  workbook_question_text?: string;
  anomaly_type?: string;
  anomaly_evidence?: string;
  analysis_snapshot?: {
    relevance_score?: number;
    clarity_score: number;
    depth_score: number;
    star_completeness?: number;
    detected_gaps: string[];
    key_takeaway: string;
    recommended_action: string;
    strategy_reason: string;
    anomaly_detected?: boolean;
    anomaly_type?: string;
    anomaly_severity?: string;
    anomaly_evidence?: string;
  };
  timestamp: string;
}

export interface InterviewEvaluationReport {
  overall_score: number;
  hiring_recommendation: string;
  coverage_status?: 'complete' | 'partial' | 'insufficient';
  evidence_note?: string;
  executive_summary: string;
  dimensions: {
    dimension: string;
    score: number;
    comment: string;
    turn_reference: string;
  }[];
  communication_assessment: string;
  job_fit_assessment: string;
  highlights: string[];
  potential_risks: string[];
  next_round_suggestions: string[];
}

export interface InterviewSessionItem {
  id: string;
  jd_id: string;
  jd_title?: string;
  candidate_id: string;
  candidate_name: string;
  persona_id: string;
  persona_name: string;
  status: 'active' | 'completed';
  current_turn: number;
  max_turns: number;
  invite_token?: string;
  invite_url?: string;
  invitation_text?: string;
  transcript: TranscriptMessage[];
  state?: {
    flywheel_active?: boolean;
    flywheel_signals?: number;
    [key: string]: any;
  };
  report: InterviewEvaluationReport | null;
  second_round_questions?: InterviewQuestion[];
  harness_trace: HarnessStepTrace[];
  overall_score: number;
  recommendation: string;
  transcript_doc_url?: string;
  transcript_doc_token?: string;
  created_at: string;
  completed_at: string | null;
}

export interface FeishuWsStatus {
  sdk_available: boolean;
  enabled: boolean;
  app_configured: boolean;
  state: 'disabled' | 'starting' | 'connected' | 'reconnecting' | 'error' | 'stopped' | string;
  connected: boolean;
  app_id_active: string;
  connected_at: string;
  last_event_at: string;
  events_received: number;
  last_error: string;
}

export interface FeishuChatItem {
  chat_id: string;
  name: string;
  description?: string;
  chat_status?: string;
}

export interface FeishuEventLogItem {
  id: string;
  event_type: string;
  direction: string;
  mode: string;
  candidate_id: string;
  session_id: string;
  idempotency_key?: string;
  external_id?: string;
  title: string;
  status: string;
  payload: any;
  response: any;
  created_at: string;
}

export interface TalentIndexStats {
  backend: string;
  indexed_candidates: number;
  total_evaluations?: number;
  indexed_projects?: number;
  indexed_chunks: number;
  embedding_mode: string;
  top_skills?: { skill: string; count: number }[];
  educations?: { label: string; count: number }[];
  locations?: { label: string; count: number }[];
}

export interface FlywheelInsights {
  jd_id: string | null;
  jd_title: string;
  flywheel_active: boolean;
  flywheel_stage: string;
  total_signals: number;
  total_calibrations: number;
  total_question_ratings: number;
  question_upvotes: number;
  question_downvotes: number;
  ai_hr_agreement_rate: number | null;
  avg_score_delta: number;
  has_custom_weights: boolean;
  active_weights: Record<string, number>;
  recommended_weights: Record<string, number>;
  weight_rationale: string;
  preference_rules: {
    candidate_name: string;
    ai_score: number;
    hr_score: number | null;
    hr_decision: string;
    note: string;
    created_at: string;
  }[];
  liked_questions: { question_text: string; note: string; candidate_name: string }[];
  disliked_questions: { question_text: string; note: string; candidate_name: string }[];
}

export interface ScreeningStreamEvent {
  type: 'init' | 'file_start' | 'stage' | 'candidate_done' | 'file_error' | 'complete';
  total_files?: number;
  filenames?: string[];
  flywheel_active?: boolean;
  index?: number;
  total?: number;
  filename?: string;
  node?: string;
  label?: string;
  step?: number;
  candidate?: CandidateItem;
  error?: string;
  jd_id?: string;
  processed_count?: number;
  error_count?: number;
  candidates?: CandidateItem[];
  errors?: { filename: string; error: string }[];
}

export interface DashboardData {
  metrics: {
    total_jds: number;
    total_candidates: number;
    recommended_candidates: number;
    advanced_candidates: number;
    total_interviews: number;
    completed_interviews: number;
    avg_match_score: number;
    avg_grounding_rate: number;
    feishu_events_count: number;
    flywheel_signals?: number;
  };
  pipeline_distribution: { status: string; label: string; count: number }[];
  top_candidates: CandidateItem[];
  recent_sessions: InterviewSessionItem[];
  recent_feishu_logs: FeishuEventLogItem[];
  talent_index?: TalentIndexStats;
  vector_store: TalentIndexStats;
  flywheel?: FlywheelInsights;
  demo_mode: boolean;
}

export interface TalentSearchMatchedTerm {
  term: string;
  field: string;
  matched: string;
}

export interface TalentSearchHit {
  candidate_id: string;
  name: string;
  jd_id: string;
  jd_title?: string;
  source_filename?: string;
  created_at?: string;
  current_title?: string;
  education_level?: string;
  years_experience?: number;
  location?: string;
  pipeline_status?: string;
  pipeline_status_label?: string;
  skills: string;
  skills_list?: string[];
  overall_score: number;
  similarity: number;
  match_rate: number;
  matched_terms: TalentSearchMatchedTerm[];
  missed_terms: string[];
  match_reasons: string[];
  snippet: string;
}

export interface TalentSearchResponse {
  query: string;
  backend: string;
  parsed_filters: { field: string; label: string }[];
  query_terms: string[];
  total_matched: number;
  results: TalentSearchHit[];
}

export type VectorSearchHit = TalentSearchHit;

export type NavTab = 'dashboard' | 'screening' | 'interview' | 'feishu' | 'settings';
