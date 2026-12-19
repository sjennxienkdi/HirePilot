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

export interface JobDescriptionItem {
  id: string;
  title: string;
  department: string;
  raw_text: string;
  parsed: ParsedJD;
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
  years_experience: number;
  education_level: string;
  skills: string[];
  education: { school: string; degree: string; major: string; period: string }[];
  work_experience: { company: string; role: string; duration: string; highlights: string[] }[];
  projects: {
    name: string;
    role: string;
    tech_stack: string[];
    description: string;
    quantified_impact: string;
  }[];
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
  source_filename: string;
  parsed: ParsedResume;
  evaluation: MatchingEvaluation;
  questions: InterviewQuestion[];
  harness_trace: HarnessStepTrace[];
  overall_score: number;
  semantic_similarity: number;
  grounding_rate: number;
  recommendation: string;
  pipeline_status: string;
  pipeline_status_label: string;
  feishu_record_id: string;
  raw_text?: string;
  created_at: string;
}

export interface InterviewerPersona {
  id: 'strict_cto' | 'warm_hr' | 'sharp_architect' | 'product_vp';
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
  analysis_snapshot?: {
    clarity_score: number;
    depth_score: number;
    star_completeness: number;
    detected_gaps: string[];
    key_takeaway: string;
    recommended_action: string;
    strategy_reason: string;
  };
  timestamp: string;
}

export interface InterviewEvaluationReport {
  overall_score: number;
  hiring_recommendation: string;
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
  candidate_id: string;
  candidate_name: string;
  persona_id: string;
  persona_name: string;
  status: 'active' | 'completed';
  current_turn: number;
  max_turns: number;
  transcript: TranscriptMessage[];
  report: InterviewEvaluationReport | null;
  harness_trace: HarnessStepTrace[];
  overall_score: number;
  recommendation: string;
  created_at: string;
  completed_at: string | null;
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
  };
  pipeline_distribution: { status: string; label: string; count: number }[];
  top_candidates: CandidateItem[];
  recent_sessions: InterviewSessionItem[];
  recent_feishu_logs: FeishuEventLogItem[];
  talent_index?: TalentIndexStats;
  vector_store: TalentIndexStats;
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
