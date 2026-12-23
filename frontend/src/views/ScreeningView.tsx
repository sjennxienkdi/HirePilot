import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Upload,
  Plus,
  FileText,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  ShieldCheck,
  Download,
  Mic,
  Send,
  Table2,
  Cpu,
  ChevronDown,
  ChevronUp,
  Loader2,
  Quote,
  Trash2,
  ThumbsUp,
  ThumbsDown,
  RefreshCw,
  SlidersHorizontal,
  X,
  Scale,
  Eye,
  Pencil,
  Search,
  FileCheck2,
  ExternalLink,
  Video,
  Bot,
} from 'lucide-react';
import { api } from '../api';
import type { CandidateItem, FlywheelInsights, JobDescriptionItem, ScreeningStreamEvent } from '../types';
import {
  CompetencyRadar,
  PipelineStatusPill,
  ScoreRing,
  VerificationBadge,
} from '../components/ScoreBadge';
import { ScheduleMeetingModal } from '../components/ScheduleMeetingModal';
import { AiInviteModal } from '../components/AiInviteModal';

interface StructuredRationaleBrief {
  calibrationFormula: string;
  headline: string;
  strengths: string[];
  risks: { tag?: string; text: string }[];
  interviewFocus: string[];
  fullSections: { label: string; tone: 'slate' | 'emerald' | 'amber' | 'indigo'; paragraphs: string[] }[];
  rawLength: number;
}

function trimSentence(text: string, maxLen = 110): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxLen) return clean;
  const cut = clean.slice(0, maxLen);
  const lastStop = Math.max(cut.lastIndexOf('。'), cut.lastIndexOf('；'), cut.lastIndexOf('，'));
  return (lastStop > maxLen * 0.55 ? cut.slice(0, lastStop) : cut) + '…';
}

function buildStructuredRationaleBrief(candidate: CandidateItem): StructuredRationaleBrief {
  const ev = candidate.evaluation;
  const raw = (ev?.detailed_rationale || '').trim();

  // 1. Peel leading deterministic calibration prefix into a subtle metric note
  let calibrationFormula = '';
  let body = raw;
  const calMatch = body.match(/^【Harness[^】]*】[^。]*。?/);
  if (calMatch) {
    const inner = calMatch[0].match(/（([^）]+)）/);
    calibrationFormula = inner ? inner[1] : calMatch[0].replace(/^【[^】]*】\s*/, '').replace(/。$/, '');
    body = body.slice(calMatch[0].length).trim();
  }

  // 2. Parse semantic sections from prose (handles both dense legacy essays & structured v3.3 output)
  const sectionRegex =
    /(优势侧[：:]|核心优势[：:]|主要优势[：:]|【核心优势】|风险侧(?:集中在[^：:]*)?[：:]|短板与风险[：:]|核心风险[：:]|【风险短板】|建议面试重点考察[^：:。]*[：:]|面试考察重点[：:]|面试重点[：:]|【面试重点】|综合结论[：:]|【综合定位】)/g;
  const matches = Array.from(body.matchAll(sectionRegex));

  const parsedMap: { intro: string; strengthsText: string; risksText: string; focusText: string } = {
    intro: '',
    strengthsText: '',
    risksText: '',
    focusText: '',
  };

  if (matches.length === 0) {
    parsedMap.intro = body;
  } else {
    parsedMap.intro = body.slice(0, matches[0].index ?? 0).trim();
    for (let i = 0; i < matches.length; i++) {
      const m = matches[i];
      const label = m[0];
      const start = (m.index ?? 0) + label.length;
      const end = i + 1 < matches.length ? (matches[i + 1].index ?? body.length) : body.length;
      const seg = body.slice(start, end).trim();
      if (/优势/.test(label)) parsedMap.strengthsText += (parsedMap.strengthsText ? '\n' : '') + seg;
      else if (/风险|短板/.test(label)) parsedMap.risksText += (parsedMap.risksText ? '\n' : '') + seg;
      else if (/面试|考察/.test(label)) parsedMap.focusText += (parsedMap.focusText ? '\n' : '') + seg;
      else parsedMap.intro += (parsedMap.intro ? ' ' : '') + seg;
    }
  }

  // Extract trailing hiring verdict from focusText if present (e.g. "若候选人在面试中...")
  let closingVerdict = '';
  if (parsedMap.focusText) {
    const verdictIdx = parsedMap.focusText.search(/(?:若候选人|综合来看|总体而言|综上)/);
    if (verdictIdx > 15) {
      closingVerdict = parsedMap.focusText.slice(verdictIdx).trim();
      parsedMap.focusText = parsedMap.focusText.slice(0, verdictIdx).trim();
    }
  }

  // 3. Headline: crisp 1-sentence positioning takeaway
  const firstSentence =
    parsedMap.intro.split(/(?<=[。！？])/).map((s) => s.trim()).filter(Boolean)[0] ||
    ev?.recommendation ||
    '已完成多维度简历初筛与原文证据链核验。';
  const headline = trimSentence(firstSentence, 120);

  // 4. Concise strengths (prefer structured evaluation.strengths)
  const structuredStrengths = (ev?.strengths || [])
    .map((s) => trimSentence(s, 72))
    .filter(Boolean)
    .slice(0, 3);
  const proseStrengths = parsedMap.strengthsText
    .split(/[；;\n]+/)
    .map((s) => trimSentence(s.replace(/^[•·\-\d.、]+\s*/, ''), 72))
    .filter((s) => s.length >= 6)
    .slice(0, 3);
  const strengths = structuredStrengths.length > 0 ? structuredStrengths : proseStrengths;

  // 5. Concise risks / gaps (prefer structured red_flags, supplement with missing_skills)
  const risks: { tag?: string; text: string }[] = [];
  for (const rf of (ev?.red_flags || []).slice(0, 2)) {
    const sevLabel = rf.severity === 'high' ? '高风险' : rf.severity === 'medium' ? '待核验' : '提示';
    risks.push({
      tag: sevLabel,
      text: `${rf.category}：${trimSentence(rf.description, 58)}`,
    });
  }
  if (risks.length === 0 && parsedMap.risksText) {
    parsedMap.risksText
      .split(/[；;\n]+/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 6)
      .slice(0, 2)
      .forEach((s) => risks.push({ tag: '缺口', text: trimSentence(s, 68) }));
  }
  if (risks.length < 2 && (ev?.missing_skills || []).length > 0) {
    risks.push({
      tag: '待补齐',
      text: `未直接提及：${ev.missing_skills.slice(0, 4).join(' / ')}`,
    });
  }

  // 6. Numbered interview focus points
  let interviewFocus: string[] = [];
  if (parsedMap.focusText) {
    const parts = parsedMap.focusText
      .split(/(?:^|[；;。\n]\s*)(?:一是|二是|三是|四是|\d+[.、)）]\s*)/)
      .map((s) => s.replace(/^[：:\s]+/, '').replace(/[；;。\s]+$/, '').trim())
      .filter((s) => s.length >= 8);
    interviewFocus = parts.slice(0, 3).map((s) => trimSentence(s, 78));
  }
  if (interviewFocus.length === 0 && (candidate.questions || []).length > 0) {
    interviewFocus = candidate.questions
      .filter((q) => q.competency_focus || q.question)
      .slice(1, 4)
      .map((q) => trimSentence(q.competency_focus || q.question, 68));
  }

  // 7. Full cleanly-paragraphed sections for optional expand
  const fullSections: StructuredRationaleBrief['fullSections'] = [];
  if (parsedMap.intro) {
    fullSections.push({ label: '综合定位', tone: 'slate', paragraphs: [parsedMap.intro] });
  }
  if (parsedMap.strengthsText) {
    fullSections.push({
      label: '核心优势',
      tone: 'emerald',
      paragraphs: parsedMap.strengthsText
        .split(/[；;\n]+/)
        .map((s) => s.trim())
        .filter(Boolean),
    });
  }
  if (parsedMap.risksText) {
    fullSections.push({
      label: '风险与缺口',
      tone: 'amber',
      paragraphs: parsedMap.risksText
        .split(/[；;\n]+/)
        .map((s) => s.trim())
        .filter(Boolean),
    });
  }
  if (parsedMap.focusText || closingVerdict) {
    const items = parsedMap.focusText
      .split(/(?:^|[；;。\n]\s*)(?:一是|二是|三是|四是)/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (closingVerdict) items.push(closingVerdict);
    fullSections.push({ label: '面试考察建议', tone: 'indigo', paragraphs: items });
  }
  if (fullSections.length === 0 && body) {
    fullSections.push({ label: 'AI 综合评语', tone: 'slate', paragraphs: [body] });
  }

  return {
    calibrationFormula,
    headline,
    strengths,
    risks,
    interviewFocus,
    fullSections,
    rawLength: raw.length,
  };
}

interface Props {
  jds: JobDescriptionItem[];
  candidates: CandidateItem[];
  selectedJdId: string;
  selectedCandidateId: string;
  onSelectJd: (id: string) => void;
  onSelectCandidate: (id: string) => void;
  onRefresh: () => Promise<void>;
  onLoadSamples: () => Promise<void>;
  onStartInterview: (c: CandidateItem) => void;
  onGoFeishu: () => void;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

export function ScreeningView({
  jds,
  candidates,
  selectedJdId,
  selectedCandidateId,
  onSelectJd,
  onSelectCandidate,
  onRefresh,
  onLoadSamples,
  onStartInterview,
  onGoFeishu,
  onToast,
}: Props) {
  const [showNewJdModal, setShowNewJdModal] = useState(false);
  const [editingJdId, setEditingJdId] = useState<string | null>(null);
  const [jdTitle, setJdTitle] = useState('');
  const [jdDept, setJdDept] = useState('');
  const [jdText, setJdText] = useState('');
  const [jdHfMinYears, setJdHfMinYears] = useState('');
  const [jdHfMinEdu, setJdHfMinEdu] = useState<'any' | 'college' | 'bachelor' | 'master' | 'phd'>('any');
  const [jdHfSchoolTier, setJdHfSchoolTier] = useState<'any' | '985' | '211' | 'top_global'>('any');
  const [jdHfSkills, setJdHfSkills] = useState('');
  const [jdHfMinScore, setJdHfMinScore] = useState('');
  const [jdHfLocation, setJdHfLocation] = useState('');
  const [savingJdHardCriteria, setSavingJdHardCriteria] = useState(false);
  const [creatingJd, setCreatingJd] = useState(false);
  const [confirmDeleteJd, setConfirmDeleteJd] = useState<JobDescriptionItem | null>(null);
  const [deletingJd, setDeletingJd] = useState(false);

  const [confirmDeleteCandidate, setConfirmDeleteCandidate] = useState<CandidateItem | null>(null);
  const [meetingTarget, setMeetingTarget] = useState<CandidateItem | null>(null);
  const [aiInviteTarget, setAiInviteTarget] = useState<CandidateItem | null>(null);
  const [deletingCandidate, setDeletingCandidate] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [generateQuestionsMode, setGenerateQuestionsMode] = useState<'all' | 'recommended_only' | 'skip'>('skip');
  const [uploadProgress, setUploadProgress] = useState<{
    currentIndex: number;
    totalFiles: number;
    filename: string;
    stageLabel: string;
    stageNode: string;
    completedCount: number;
    elapsedSec: number;
    flywheelActive: boolean;
  } | null>(null);
  const [rescreening, setRescreening] = useState(false);
  const [rescreeningOne, setRescreeningOne] = useState(false);
  const [generatingQuestions, setGeneratingQuestions] = useState(false);
  const [exportingMd, setExportingMd] = useState(false);
  const [exportingPacket, setExportingPacket] = useState(false);
  const [autoPushFeishu, setAutoPushFeishu] = useState(true);
  const [detailTab, setDetailTab] = useState<'evaluation' | 'questions' | 'profile' | 'harness'>('evaluation');
  const [showFullRationale, setShowFullRationale] = useState(false);
  const [showRawParsedJson, setShowRawParsedJson] = useState(false);
  const [qCategory, setQCategory] = useState('全部');
  const [qDifficulty, setQDifficulty] = useState('全部');
  const [expandedQ, setExpandedQ] = useState<number | null>(1);
  const [pushingFeishu, setPushingFeishu] = useState(false);
  const [creatingDoc, setCreatingDoc] = useState(false);
  const [updatingJdStatus, setUpdatingJdStatus] = useState(false);
  const [sweepingTalent, setSweepingTalent] = useState(false);
  const [reactivatingCandId, setReactivatingCandId] = useState('');

  // Candidate list search/filter & batch ops
  const [candSearch, setCandSearch] = useState('');
  const [candStatusFilter, setCandStatusFilter] = useState('all');
  const [batchUpdating, setBatchUpdating] = useState(false);

  // Structured Hard-Criteria Filter state (years / degree / 985·211 / skills / score / city)
  const [hardFilterOpen, setHardFilterOpen] = useState(true);
  const [hfMinYears, setHfMinYears] = useState<string>('');
  const [hfMinEdu, setHfMinEdu] = useState<'any' | 'college' | 'bachelor' | 'master' | 'phd'>('any');
  const [hfSchoolTier, setHfSchoolTier] = useState<'any' | '985' | '211' | 'top_global'>('any');
  const [hfSkillsText, setHfSkillsText] = useState<string>('');
  const [hfMinScore, setHfMinScore] = useState<string>('');
  const [hfLocation, setHfLocation] = useState<string>('');
  const [hfViewMode, setHfViewMode] = useState<'all' | 'passed' | 'failed'>('all');
  const [hfPreview, setHfPreview] = useState<{
    passedIds: Set<string>;
    failedMap: Map<string, string[]>;
    passedCount: number;
    failedCount: number;
    failedItems: Array<{
      id: string;
      name: string;
      pipeline_status: string;
      pipeline_status_label: string;
      overall_score: number;
      years_experience: number;
      education_level: string;
      school_name: string;
      school_tier: string;
      failed_reasons: string[];
    }>;
  } | null>(null);
  const [hfLoading, setHfLoading] = useState(false);
  const [showHardRejectModal, setShowHardRejectModal] = useState(false);
  const [executingHardAction, setExecutingHardAction] = useState<'reject' | 'talent_pool' | null>(null);

  // Original resume preview modal state
  const [resumeDrawerOpen, setResumeDrawerOpen] = useState(false);
  const [resumePreviewTab, setResumePreviewTab] = useState<'text' | 'file'>('text');
  const [resumeRawText, setResumeRawText] = useState('');
  const [resumeOriginalUrl, setResumeOriginalUrl] = useState('');
  const [resumeOriginalType, setResumeOriginalType] = useState('');
  const [loadingResumePreview, setLoadingResumePreview] = useState(false);
  const [resumeSearchTerm, setResumeSearchTerm] = useState('');

  // Side-by-side comparison state
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [showCompareModal, setShowCompareModal] = useState(false);

  // HR Calibration Flywheel state
  const [flywheel, setFlywheel] = useState<FlywheelInsights | null>(null);
  const [hrScoreInput, setHrScoreInput] = useState<number>(7.5);
  const [hrDecisionInput, setHrDecisionInput] = useState<string>('建议安排一面');
  const [hrNoteInput, setHrNoteInput] = useState<string>('');
  const [syncPipelineOnCal, setSyncPipelineOnCal] = useState<boolean>(false);
  const [savingFeedback, setSavingFeedback] = useState(false);
  const [applyingWeights, setApplyingWeights] = useState(false);
  const [weightEditorOpen, setWeightEditorOpen] = useState(false);
  const [weightDraft, setWeightDraft] = useState<Record<string, number>>({});
  const [ratingQId, setRatingQId] = useState<number | null>(null);

  // HR / Tech Custom Must-Ask Question composer state
  const [showCustomQForm, setShowCustomQForm] = useState(false);
  const [customQText, setCustomQText] = useState('');
  const [customQStage, setCustomQStage] = useState<'jd_skill' | 'project_probe' | 'closing_fit' | 'project_intro' | 'intro'>('jd_skill');
  const [customQAddedBy, setCustomQAddedBy] = useState('技术面试官');
  const [customQDifficulty, setCustomQDifficulty] = useState<'基础' | '进阶' | '专家'>('进阶');
  const [customQFocus, setCustomQFocus] = useState('');
  const [customQExpected, setCustomQExpected] = useState('');
  const [customQSyncDoc, setCustomQSyncDoc] = useState(true);
  const [savingCustomQ, setSavingCustomQ] = useState(false);
  const [deletingQId, setDeletingQId] = useState<number | null>(null);

  const resumeInputRef = useRef<HTMLInputElement>(null);
  const jdFileInputRef = useRef<HTMLInputElement>(null);

  const filteredCandidates = useMemo(
    () => (selectedJdId ? candidates.filter((c) => c.jd_id === selectedJdId) : candidates),
    [candidates, selectedJdId],
  );

  const hfSkillsList = useMemo(
    () =>
      hfSkillsText
        .split(/[,，、;/\n]+/)
        .map((s) => s.trim())
        .filter(Boolean),
    [hfSkillsText],
  );

  const hasActiveHardFilter = Boolean(
    (hfMinYears.trim() && Number(hfMinYears) > 0) ||
      hfMinEdu !== 'any' ||
      hfSchoolTier !== 'any' ||
      hfSkillsList.length > 0 ||
      (hfMinScore.trim() && Number(hfMinScore) > 0) ||
      hfLocation.trim(),
  );

  const buildHardFilterPayload = (action: 'preview' | 'reject' | 'talent_pool' = 'preview') => ({
    jd_id: selectedJdId || undefined,
    min_years: hfMinYears.trim() && Number(hfMinYears) > 0 ? Number(hfMinYears) : null,
    min_education: hfMinEdu,
    school_tier: hfSchoolTier,
    required_skills: hfSkillsList,
    skill_match_mode: 'all' as const,
    min_score: hfMinScore.trim() && Number(hfMinScore) > 0 ? Number(hfMinScore) : null,
    location: hfLocation.trim(),
    action,
  });

  useEffect(() => {
    if (!hasActiveHardFilter) {
      setHfPreview(null);
      setHfViewMode('all');
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setHfLoading(true);
      try {
        const res = await api.hardFilterCandidates(buildHardFilterPayload('preview'));
        if (cancelled) return;
        const failedMap = new Map<string, string[]>();
        res.failed_items.forEach((it) => failedMap.set(it.id, it.failed_reasons));
        setHfPreview({
          passedIds: new Set(res.passed_ids),
          failedMap,
          passedCount: res.passed_count,
          failedCount: res.failed_count,
          failedItems: res.failed_items,
        });
      } catch {
        // ignore transient preview error
      } finally {
        if (!cancelled) setHfLoading(false);
      }
    }, 220);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    hasActiveHardFilter,
    selectedJdId,
    hfMinYears,
    hfMinEdu,
    hfSchoolTier,
    hfSkillsText,
    hfMinScore,
    hfLocation,
    candidates.length,
  ]);

  const actionableHardFailedItems = useMemo(() => {
    if (!hfPreview) return [];
    const terminal = new Set(['rejected', 'offer', 'expired']);
    return hfPreview.failedItems.filter((it) => !terminal.has(it.pipeline_status));
  }, [hfPreview]);

  const resetHardFilters = () => {
    setHfMinYears('');
    setHfMinEdu('any');
    setHfSchoolTier('any');
    setHfSkillsText('');
    setHfMinScore('');
    setHfLocation('');
    setHfViewMode('all');
    setHfPreview(null);
  };

  const applyJdHardDefaults = () => {
    if (!activeJd) return;
    setHardFilterOpen(true);
    const minY = Number(activeJd.parsed?.min_years || 0);
    if (minY > 0) setHfMinYears(String(minY));
    const eduRaw = (activeJd.parsed?.education_requirement || '').toLowerCase();
    if (eduRaw.includes('博士') || eduRaw.includes('phd')) setHfMinEdu('phd');
    else if (eduRaw.includes('硕士') || eduRaw.includes('研究生')) setHfMinEdu('master');
    else if (eduRaw.includes('本科') || eduRaw.includes('学士')) setHfMinEdu('bachelor');
    else if (eduRaw.includes('大专') || eduRaw.includes('专科')) setHfMinEdu('college');
    const rawJd = (activeJd.raw_text || '') + ' ' + (activeJd.parsed?.education_requirement || '');
    if (/985/.test(rawJd) && !/211/.test(rawJd)) setHfSchoolTier('985');
    else if (/985|211|双一流/.test(rawJd)) setHfSchoolTier('211');
    onToast(`已按岗位「${activeJd.title}」要求自动填入硬性门槛`, 'info');
  };

  const handleExecuteHardAction = async (action: 'reject' | 'talent_pool') => {
    setExecutingHardAction(action);
    try {
      const res = await api.hardFilterCandidates(buildHardFilterPayload(action));
      setShowHardRejectModal(false);
      await onRefresh();
      onToast(res.message, 'success');
    } catch (err: any) {
      onToast(err.message || '执行一键硬筛失败', 'error');
    } finally {
      setExecutingHardAction(null);
    }
  };

  const handleSaveJdHardCriteria = async (clearAll = false) => {
    if (!activeJd) return;
    setSavingJdHardCriteria(true);
    try {
      const payload = clearAll
        ? {
            min_years: null,
            min_education: 'any' as const,
            school_tier: 'any' as const,
            required_skills: [],
            min_score: null,
            location: '',
          }
        : {
            min_years: hfMinYears.trim() && Number(hfMinYears) > 0 ? Number(hfMinYears) : null,
            min_education: hfMinEdu,
            school_tier: hfSchoolTier,
            required_skills: hfSkillsList,
            skill_match_mode: 'all' as const,
            min_score: hfMinScore.trim() && Number(hfMinScore) > 0 ? Number(hfMinScore) : null,
            location: hfLocation.trim(),
          };
      const res = await api.updateJdHardCriteria(activeJd.id, payload);
      if (clearAll) resetHardFilters();
      await onRefresh();
      onToast(res.message, 'success');
    } catch (err: any) {
      onToast(err.message || '保存岗位硬性门槛失败', 'error');
    } finally {
      setSavingJdHardCriteria(false);
    }
  };

  const visibleCandidates = useMemo(() => {
    const q = candSearch.trim().toLowerCase();
    return filteredCandidates.filter((c) => {
      if (candStatusFilter === 'recommended') {
        if (!c.evaluation?.should_advance) return false;
      } else if (candStatusFilter !== 'all' && c.pipeline_status !== candStatusFilter) {
        return false;
      }
      if (hasActiveHardFilter && hfPreview) {
        if (hfViewMode === 'passed' && !hfPreview.passedIds.has(c.id)) return false;
        if (hfViewMode === 'failed' && !hfPreview.failedMap.has(c.id)) return false;
      }
      if (!q) return true;
      const hay = [
        c.name,
        c.source_filename,
        c.parsed?.current_title || '',
        c.education_level,
        c.school_name || '',
        c.school_tier || '',
        ...(c.parsed?.skills || []),
      ]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [filteredCandidates, candSearch, candStatusFilter, hasActiveHardFilter, hfPreview, hfViewMode]);

  const activeCandidate = useMemo(
    () =>
      filteredCandidates.find((c) => c.id === selectedCandidateId) ||
      visibleCandidates[0] ||
      filteredCandidates[0] ||
      null,
    [filteredCandidates, visibleCandidates, selectedCandidateId],
  );

  const activeJd = useMemo(
    () => jds.find((j) => j.id === (selectedJdId || activeCandidate?.jd_id)) || jds[0] || null,
    [jds, selectedJdId, activeCandidate],
  );
  const rationaleBrief = useMemo(
    () => (activeCandidate ? buildStructuredRationaleBrief(activeCandidate) : null),
    [activeCandidate],
  );
  const weightDraftTotal = Object.values(weightDraft).reduce((sum, value) => sum + value, 0);
  const weightDraftIsValid =
    Object.keys(weightDraft).length === 5 &&
    Math.abs(weightDraftTotal - 100) < 0.01 &&
    Object.values(weightDraft).every((value) => value >= 5 && value <= 50);

  // Auto-load the active JD's persisted hard criteria whenever switching JDs
  useEffect(() => {
    const hc = activeJd?.hard_criteria;
    if (!hc) {
      resetHardFilters();
      return;
    }
    setHfMinYears(hc.min_years ? String(hc.min_years) : '');
    setHfMinEdu((hc.min_education as any) || 'any');
    setHfSchoolTier((hc.school_tier as any) || 'any');
    setHfSkillsText((hc.required_skills || []).join(', '));
    setHfMinScore(hc.min_score ? String(hc.min_score) : '');
    setHfLocation(hc.location || '');
    setHfViewMode('all');
  }, [activeJd?.id, activeJd?.hard_criteria_summary]);

  // Keep compare selection scoped to the active JD
  useEffect(() => {
    setCompareIds((prev) => prev.filter((id) => filteredCandidates.some((c) => c.id === id)));
  }, [filteredCandidates]);

  // Sync HR calibration form when switching active candidate
  useEffect(() => {
    setShowFullRationale(false);
    if (!activeCandidate) return;
    setHrScoreInput(
      activeCandidate.hr_calibrated_score !== null && activeCandidate.hr_calibrated_score !== undefined
        ? activeCandidate.hr_calibrated_score
        : activeCandidate.overall_score,
    );
    setHrDecisionInput(activeCandidate.hr_decision || '建议安排一面');
    setHrNoteInput(activeCandidate.hr_note || '');
  }, [activeCandidate?.id, activeCandidate?.overall_score, activeCandidate?.hr_calibrated_score, activeCandidate?.hr_decision, activeCandidate?.hr_note]);

  // Load JD-scoped Flywheel insights
  useEffect(() => {
    let cancelled = false;
    const loadFlywheel = async () => {
      try {
        const res = await api.getFlywheelInsights(activeJd?.id);
        if (!cancelled) setFlywheel(res);
      } catch {
        // ignore non-blocking flywheel fetch failure
      }
    };
    loadFlywheel();
    return () => {
      cancelled = true;
    };
  }, [activeJd?.id, candidates.length]);

  // Escape key closes open modals cleanly for keyboard accessibility
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (showCompareModal) setShowCompareModal(false);
      else if (resumeDrawerOpen) setResumeDrawerOpen(false);
      else if (confirmDeleteCandidate) setConfirmDeleteCandidate(null);
      else if (confirmDeleteJd) setConfirmDeleteJd(null);
      else if (showNewJdModal) setShowNewJdModal(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showCompareModal, resumeDrawerOpen, confirmDeleteCandidate, confirmDeleteJd, showNewJdModal]);

  // Revoke object URL when closing resume preview or switching candidates
  useEffect(() => {
    return () => {
      if (resumeOriginalUrl) URL.revokeObjectURL(resumeOriginalUrl);
    };
  }, [resumeOriginalUrl]);

  // Tick elapsed timer while SSE upload is running
  useEffect(() => {
    if (!uploading) return;
    const timer = window.setInterval(() => {
      setUploadProgress((prev) => (prev ? { ...prev, elapsedSec: prev.elapsedSec + 1 } : prev));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [uploading]);

  const buildModalHardCriteria = () => ({
    min_years: jdHfMinYears.trim() && Number(jdHfMinYears) > 0 ? Number(jdHfMinYears) : null,
    min_education: jdHfMinEdu,
    school_tier: jdHfSchoolTier,
    required_skills: jdHfSkills
      .split(/[,，、;/\n]+/)
      .map((s) => s.trim())
      .filter(Boolean),
    skill_match_mode: 'all' as const,
    min_score: jdHfMinScore.trim() && Number(jdHfMinScore) > 0 ? Number(jdHfMinScore) : null,
    location: jdHfLocation.trim(),
  });

  const openCreateJdModal = () => {
    setEditingJdId(null);
    setJdTitle('');
    setJdDept('');
    setJdText('');
    setJdHfMinYears('');
    setJdHfMinEdu('any');
    setJdHfSchoolTier('any');
    setJdHfSkills('');
    setJdHfMinScore('');
    setJdHfLocation('');
    setShowNewJdModal(true);
  };

  const openEditJdModal = (jd: JobDescriptionItem) => {
    setEditingJdId(jd.id);
    setJdTitle(jd.title);
    setJdDept(jd.department || '');
    setJdText(jd.raw_text || '');
    const hc = jd.hard_criteria;
    setJdHfMinYears(hc?.min_years ? String(hc.min_years) : '');
    setJdHfMinEdu((hc?.min_education as any) || 'any');
    setJdHfSchoolTier((hc?.school_tier as any) || 'any');
    setJdHfSkills((hc?.required_skills || []).join(', '));
    setJdHfMinScore(hc?.min_score ? String(hc.min_score) : '');
    setJdHfLocation(hc?.location || '');
    setShowNewJdModal(true);
  };

  const handleCreateOrUpdateJD = async (e: React.FormEvent) => {
    e.preventDefault();
    if (jdText.trim().length < 20) {
      onToast('岗位 JD 内容至少需要 20 个字', 'error');
      return;
    }
    setCreatingJd(true);
    try {
      const hardCriteriaPayload = buildModalHardCriteria();
      if (editingJdId) {
        const res = await api.updateJD(editingJdId, {
          title: jdTitle.trim() || undefined,
          department: jdDept.trim() || undefined,
          raw_text: jdText.trim(),
          hard_criteria: hardCriteriaPayload,
        });
        await onRefresh();
        onSelectJd(res.jd.id);
        setShowNewJdModal(false);
        setEditingJdId(null);
        onToast(
          `已更新岗位「${res.jd.title}」` +
            (res.jd.hard_criteria_summary ? `（硬门槛：${res.jd.hard_criteria_summary}）` : ''),
          'success',
        );
      } else {
        const res = await api.createJD({
          title: jdTitle.trim() || undefined,
          department: jdDept.trim() || undefined,
          raw_text: jdText.trim(),
          hard_criteria: hardCriteriaPayload,
        });
        await onRefresh();
        onSelectJd(res.jd.id);
        setShowNewJdModal(false);
        setJdTitle('');
        setJdText('');
        onToast(
          `已解析并创建岗位「${res.jd.title}」` +
            (res.jd.hard_criteria_summary ? `（已启用硬门槛：${res.jd.hard_criteria_summary}）` : ''),
          'success',
        );
      }
    } catch (err: any) {
      onToast(err.message || (editingJdId ? '更新 JD 失败' : '创建 JD 失败'), 'error');
    } finally {
      setCreatingJd(false);
    }
  };

  const handleConfirmDeleteJd = async () => {
    if (!confirmDeleteJd) return;
    setDeletingJd(true);
    try {
      const res = await api.deleteJD(confirmDeleteJd.id);
      setConfirmDeleteJd(null);
      await onRefresh();
      onToast(
        `已删除岗位「${confirmDeleteJd.title}」` +
          (res.removed_candidates > 0 ? `及关联的 ${res.removed_candidates} 份简历档案` : ''),
        'info',
      );
    } catch (err: any) {
      onToast(err.message || '删除岗位失败', 'error');
    } finally {
      setDeletingJd(false);
    }
  };

  const handleUploadJdFile = async (files: FileList | null) => {
    if (!files || !files[0]) return;
    setCreatingJd(true);
    try {
      const res = await api.uploadJDFile(files[0], jdDept, buildModalHardCriteria());
      await onRefresh();
      onSelectJd(res.jd.id);
      setShowNewJdModal(false);
      onToast(
        `已解析 JD 文件「${res.jd.title}」` +
          (res.jd.hard_criteria_summary ? `（硬门槛：${res.jd.hard_criteria_summary}）` : ''),
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '上传 JD 文件失败', 'error');
    } finally {
      setCreatingJd(false);
    }
  };

  const handleResumeFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (!activeJd) {
      onToast('请先创建或选择一个岗位 JD，或点击「一键加载示范包」', 'error');
      return;
    }
    const files = Array.from(fileList);
    setUploading(true);
    setUploadProgress({
      currentIndex: 1,
      totalFiles: files.length,
      filename: files[0].name,
      stageLabel: '正在连接 Multi-Agent 筛选流水线...',
      stageNode: 'init',
      completedCount: 0,
      elapsedSec: 0,
      flywheelActive: Boolean(flywheel?.flywheel_active),
    });
    try {
      const res = await api.uploadResumesStream(
        activeJd.id,
        files,
        autoPushFeishu,
        (ev: ScreeningStreamEvent) => {
          setUploadProgress((prev) => {
            const base = prev || {
              currentIndex: 1,
              totalFiles: files.length,
              filename: files[0].name,
              stageLabel: '处理中...',
              stageNode: 'init',
              completedCount: 0,
              elapsedSec: 0,
              flywheelActive: false,
            };
            if (ev.type === 'init') {
              return {
                ...base,
                totalFiles: ev.total_files || files.length,
                flywheelActive: Boolean(ev.flywheel_active),
              };
            }
            if (ev.type === 'file_start') {
              return {
                ...base,
                currentIndex: ev.index || base.currentIndex,
                filename: ev.filename || base.filename,
                stageNode: 'document_parse',
                stageLabel: ev.label || '正在解析文档...',
              };
            }
            if (ev.type === 'stage') {
              return {
                ...base,
                currentIndex: ev.index || base.currentIndex,
                filename: ev.filename || base.filename,
                stageNode: ev.node || base.stageNode,
                stageLabel: ev.label || base.stageLabel,
              };
            }
            if (ev.type === 'candidate_done' || ev.type === 'file_error') {
              return {
                ...base,
                completedCount: base.completedCount + 1,
                stageLabel:
                  ev.type === 'candidate_done'
                    ? `已完成「${ev.candidate?.name || ev.filename}」入库`
                    : `文件解析失败：${ev.filename}`,
              };
            }
            return base;
          });
        },
        generateQuestionsMode,
      );
      await onRefresh();
      if (res.candidates.length > 0) {
        onSelectCandidate(res.candidates[0].id);
      }
      if (res.errors.length > 0) {
        onToast(
          `成功解析 ${res.processed_count} 份，${res.error_count} 份失败：${res.errors[0].error}`,
          'info',
        );
      } else {
        onToast(
          generateQuestionsMode === 'skip'
            ? `已完成 ${res.processed_count} 份简历解析与证据链打分（按需出题模式：可直接发起 AI 初面，或跳过 AI 面点击按需生成真人面试题）`
            : `LangGraph 多智能体流水线已完成 ${res.processed_count} 份简历解析、证据核验与定制出题！`,
          'success',
        );
      }
    } catch (err: any) {
      onToast(err.message || '批量解析简历失败', 'error');
    } finally {
      setUploading(false);
      setUploadProgress(null);
      if (resumeInputRef.current) resumeInputRef.current.value = '';
    }
  };

  const handleExportMarkdown = async (cand: CandidateItem) => {
    setExportingMd(true);
    try {
      await api.exportQuestionsMarkdown(cand.id, cand.name);
      onToast(`已导出「${cand.name}_定制面试题库.md」`, 'success');
    } catch (err: any) {
      onToast(err.message || '导出 Markdown 题本失败', 'error');
    } finally {
      setExportingMd(false);
    }
  };

  const handleExportDecisionPacket = async (cand: CandidateItem) => {
    setExportingPacket(true);
    try {
      await api.exportDecisionPacket(cand.id, cand.name);
      onToast(`已导出「${cand.name}_综合录用评审单.md」`, 'success');
    } catch (err: any) {
      onToast(err.message || '导出综合录用评审单失败', 'error');
    } finally {
      setExportingPacket(false);
    }
  };

  const handleOpenResumePreview = async (cand: CandidateItem) => {
    setResumeDrawerOpen(true);
    setResumePreviewTab('text');
    setResumeSearchTerm('');
    setLoadingResumePreview(true);
    if (resumeOriginalUrl) {
      URL.revokeObjectURL(resumeOriginalUrl);
      setResumeOriginalUrl('');
      setResumeOriginalType('');
    }
    try {
      const detail = await api.getCandidateDetail(cand.id);
      setResumeRawText(detail.candidate.raw_text || '暂无简历原文内容');
      if (detail.candidate.has_original_file) {
        try {
          const fileRes = await api.fetchOriginalResumeBlobUrl(cand.id);
          setResumeOriginalUrl(fileRes.url);
          setResumeOriginalType(fileRes.contentType);
        } catch {
          // Non-blocking: raw text view still works cleanly
        }
      }
    } catch (err: any) {
      setResumeRawText('加载简历原文失败：' + (err.message || '未知错误'));
    } finally {
      setLoadingResumePreview(false);
    }
  };

  const handleGenerateQuestionsOnDemand = async (cand: CandidateItem) => {
    setGeneratingQuestions(true);
    try {
      const res = await api.generateCandidateQuestions(cand.id);
      await onRefresh();
      onToast(`已为「${cand.name}」按需生成 ${res.question_count} 道定制面试题并完成质量审校！`, 'success');
    } catch (err: any) {
      onToast(err.message || '生成定制面试题失败', 'error');
    } finally {
      setGeneratingQuestions(false);
    }
  };

  const handleAddCustomQuestion = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeCandidate || !customQText.trim()) return;
    setSavingCustomQ(true);
    try {
      const res = await api.addCustomCandidateQuestion(activeCandidate.id, {
        question: customQText.trim(),
        stage: customQStage,
        added_by: customQAddedBy.trim() || '技术面试官',
        difficulty: customQDifficulty,
        competency_focus: customQFocus.trim(),
        expected_good_answer: customQExpected.trim(),
        must_ask: true,
        sync_feishu_doc: Boolean(customQSyncDoc && activeCandidate.feishu_doc_url),
      });
      setCustomQText('');
      setCustomQFocus('');
      setCustomQExpected('');
      setShowCustomQForm(false);
      await onRefresh();
      onToast(
        res.doc_refreshed
          ? `已加入必问题 Q${res.question.id}，AI 面试官将 100% 优先发问，并已同步刷新飞书云文档题本！`
          : `已加入必问题 Q${res.question.id}，后续发起 AI 初面时面试官将 100% 优先问到该题！`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '添加自定义必问题失败', 'error');
    } finally {
      setSavingCustomQ(false);
    }
  };

  const handleDeleteCustomQuestion = async (e: React.MouseEvent, questionId: number) => {
    e.stopPropagation();
    if (!activeCandidate || deletingQId !== null) return;
    setDeletingQId(questionId);
    try {
      await api.deleteCandidateQuestion(activeCandidate.id, questionId);
      await onRefresh();
      onToast(`已从题本移除 Q${questionId}`, 'info');
    } catch (err: any) {
      onToast(err.message || '删除题目失败', 'error');
    } finally {
      setDeletingQId(null);
    }
  };

  const handleBatchStatusUpdate = async (pipeline_status: string) => {
    if (compareIds.length === 0) return;
    setBatchUpdating(true);
    try {
      const res = await api.batchUpdateCandidateStatus(compareIds, pipeline_status);
      setCompareIds([]);
      await onRefresh();
      onToast(`已将选中的 ${res.updated_count} 位候选人批量流转为「${res.pipeline_status_label}」`, 'success');
    } catch (err: any) {
      onToast(err.message || '批量更新状态失败', 'error');
    } finally {
      setBatchUpdating(false);
    }
  };

  const handleSaveCalibration = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeCandidate) return;
    setSavingFeedback(true);
    try {
      const res = await api.submitCandidateFeedback(activeCandidate.id, {
        hr_score: hrScoreInput,
        hr_decision: hrDecisionInput,
        note: hrNoteInput,
        sync_pipeline_status: syncPipelineOnCal,
      });
      setFlywheel(res.flywheel);
      await onRefresh();
      onToast(`已将「${activeCandidate.name}」的 HR 校准喂入数据飞轮，后续评估与出题将自动学习该偏好！`, 'success');
    } catch (err: any) {
      onToast(err.message || '保存 HR 校准失败', 'error');
    } finally {
      setSavingFeedback(false);
    }
  };

  const handleRateQuestion = async (e: React.MouseEvent, questionId: number, rating: 'up' | 'down') => {
    e.stopPropagation();
    if (!activeCandidate) return;
    setRatingQId(questionId);
    try {
      const res = await api.submitQuestionFeedback(activeCandidate.id, questionId, rating);
      setFlywheel(res.flywheel);
      await onRefresh();
      onToast(
        rating === 'up'
          ? `已将 Q${questionId} 标记为好题并沉淀入飞轮偏好库！`
          : `已记录 Q${questionId} 避坑反馈，下次生成题库将自动规避此类问法。`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '记录题目反馈失败', 'error');
    } finally {
      setRatingQId(null);
    }
  };

  const handleOpenWeightEditor = () => {
    if (!flywheel?.active_weights) return;
    setWeightDraft(
      Object.fromEntries(
        Object.entries(flywheel.active_weights).map(([dimension, weight]) => [dimension, weight * 100]),
      ),
    );
    setWeightEditorOpen(true);
  };

  const handleSaveWeights = async () => {
    if (!activeJd || !flywheel || !weightDraftIsValid) return;
    setApplyingWeights(true);
    try {
      const weights = Object.fromEntries(
        Object.entries(weightDraft).map(([dimension, percentage]) => [dimension, percentage / 100]),
      );
      const res = await api.updateJdWeights(activeJd.id, weights, true);
      setFlywheel(res.flywheel);
      setWeightDraft(
        Object.fromEntries(
          Object.entries(res.flywheel.active_weights).map(([dimension, weight]) => [
            dimension,
            Math.round(weight * 1000) / 10,
          ]),
        ),
      );
      setWeightEditorOpen(false);
      await onRefresh();
      const rec = res.recalculated_count || 0;
      onToast(
        rec > 0
          ? `已保存岗位五维权重，并即时重算本岗位 ${rec} 位候选人分数与排序！`
          : '已保存 HR 确认的岗位五维权重',
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '更新岗位权重失败', 'error');
    } finally {
      setApplyingWeights(false);
    }
  };

  const handleResetWeights = async () => {
    if (!activeJd) return;
    setApplyingWeights(true);
    try {
      const res = await api.resetJdWeights(activeJd.id);
      setFlywheel(res.flywheel);
      setWeightDraft(
        Object.fromEntries(
          Object.entries(res.flywheel.active_weights).map(([dimension, weight]) => [
            dimension,
            Math.round(weight * 1000) / 10,
          ]),
        ),
      );
      await onRefresh();
      const rec = res.recalculated_count || 0;
      onToast(
        rec > 0
          ? `已恢复默认五维权重，并即时重算本岗位 ${rec} 位候选人分数与排序`
          : '已恢复默认五维评估权重',
        'info',
      );
    } catch (err: any) {
      onToast(err.message || '重置权重失败', 'error');
    } finally {
      setApplyingWeights(false);
    }
  };

  const handleRescreenSingle = async (cand: CandidateItem) => {
    setRescreeningOne(true);
    try {
      const res = await api.rescreenCandidate(cand.id);
      await onRefresh();
      onToast(
        res.flywheel_meta?.active
          ? `已结合最新 HR 校准飞轮记忆重新评估「${cand.name}」（最新分 ${res.candidate.overall_score.toFixed(1)}/10）！`
          : `已重新评估「${cand.name}」（${res.candidate.overall_score.toFixed(1)}/10）`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '重评候选人失败', 'error');
    } finally {
      setRescreeningOne(false);
    }
  };

  const toggleCompareCandidate = (e: React.MouseEvent, candId: string) => {
    e.stopPropagation();
    setCompareIds((prev) => {
      if (prev.includes(candId)) return prev.filter((id) => id !== candId);
      if (prev.length >= 3) {
        onToast('最多同时横向对比 3 位候选人', 'info');
        return prev;
      }
      return [...prev, candId];
    });
  };

  const compareCandidates = useMemo(
    () => filteredCandidates.filter((c) => compareIds.includes(c.id)),
    [filteredCandidates, compareIds],
  );

  const handleRescreenSamples = async () => {
    if (!activeJd) {
      await onLoadSamples();
      return;
    }
    setRescreening(true);
    try {
      const res = await api.rescreenSamplesForJD(activeJd.id);
      await onRefresh();
      if (res.candidates.length > 0) {
        onSelectCandidate(res.candidates[0].id);
      }
      onToast(
        res.newly_created > 0
          ? `已用「${activeJd.title}」完成 ${res.newly_created} 份参考简历的跨岗位匹配、证据核验与定制出题！`
          : `当前岗位「${activeJd.title}」已包含全部参考简历评估结果！`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '跨岗位批量匹配失败', 'error');
    } finally {
      setRescreening(false);
    }
  };

  const handleStatusChange = async (cand: CandidateItem, status: string) => {
    try {
      const res: any = await api.updateCandidateStatus(cand.id, status);
      await onRefresh();
      if (res?.jd_fill_status?.headcount_reached) {
        onToast(
          `已更新「${cand.name}」为录用！岗位「${res.jd_fill_status.jd_title}」已招满（${res.jd_fill_status.hired_count}/${res.jd_fill_status.headcount}），可点击上方「结束招聘」关闭岗位`,
          'success',
        );
      } else if (status === 'advance_interview') {
        onToast(`已将「${cand.name}」推进正式面试，可直接选时间预定飞书视频会议！`, 'success');
        setMeetingTarget(cand);
      } else {
        onToast(`已更新「${cand.name}」的招聘流程状态`, 'success');
      }
    } catch (err: any) {
      onToast(err.message, 'error');
    }
  };

  const handleUpdateJdStatus = async (status: 'active' | 'paused' | 'closed') => {
    if (!activeJd) return;
    setUpdatingJdStatus(true);
    try {
      const reason = status === 'closed' ? '已招满结束' : status === 'paused' ? '暂缓招聘' : '';
      const res = await api.updateJdStatus(activeJd.id, { status, close_reason: reason });
      await onRefresh();
      onToast(
        `已将岗位「${activeJd.title}」设为「${res.status_label}」${
          res.released_active_lock ? '（已自动解除飞书默认筛岗锁定）' : ''
        }`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '更新岗位状态失败', 'error');
    } finally {
      setUpdatingJdStatus(false);
    }
  };

  const handleSweepExpiredTalent = async () => {
    setSweepingTalent(true);
    try {
      const res = await api.sweepExpiredTalent({ dry_run: false });
      await onRefresh();
      onToast(res.message, res.archived_now_count > 0 ? 'success' : 'info');
    } catch (err: any) {
      onToast(err.message || '人才库活跃度巡检失败', 'error');
    } finally {
      setSweepingTalent(false);
    }
  };

  const handleReactivateCandidate = async (cand: CandidateItem) => {
    setReactivatingCandId(cand.id);
    try {
      const res = await api.reactivateCandidate(cand.id, { target_status: 'talent_pool' });
      await onRefresh();
      onToast(res.message || `已重新激活「${cand.name}」并重置活跃期`, 'success');
    } catch (err: any) {
      onToast(err.message || '重新激活候选人失败', 'error');
    } finally {
      setReactivatingCandId('');
    }
  };

  const handlePushFeishu = async (cand: CandidateItem) => {
    setPushingFeishu(true);
    try {
      const res = await api.pushScreeningCard(cand.id, true);
      await onRefresh();
      onToast(
        res.mode === 'live'
          ? `已真实推送「${cand.name}」飞书审批卡片并同步多维表格！`
          : `已生成「${cand.name}」飞书审批卡片并同步至多维表格沙盒，可前往飞书协同中心交互审批`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message, 'error');
    } finally {
      setPushingFeishu(false);
    }
  };

  const handleSyncBitable = async (cand: CandidateItem) => {
    try {
      await api.syncBitable(cand.id);
      await onRefresh();
      onToast(`已将「${cand.name}」同步至飞书多维表格`, 'success');
    } catch (err: any) {
      onToast(err.message, 'error');
    }
  };

  const handleCreateFeishuDoc = async (cand: CandidateItem) => {
    setCreatingDoc(true);
    try {
      const res = await api.createFeishuDocOpenAPI(cand.id, true, false);
      await onRefresh();
      onToast(
        res.executed_live && res.doc_url
          ? `已通过飞书 Open API 创建真实云文档题本（组织内可编辑）：${res.doc_url}`
          : res.message || `已生成「${cand.name}」飞书云文档题本预览（配置企业应用凭证后将直接创建真实云文档）`,
        res.ok ? 'success' : 'error',
      );
    } catch (err: any) {
      onToast(err.message || '生成飞书云文档失败', 'error');
    } finally {
      setCreatingDoc(false);
    }
  };

  const handleConfirmDeleteCandidate = async () => {
    if (!confirmDeleteCandidate) return;
    setDeletingCandidate(true);
    try {
      await api.deleteCandidate(confirmDeleteCandidate.id);
      setCompareIds((prev) => prev.filter((id) => id !== confirmDeleteCandidate.id));
      setConfirmDeleteCandidate(null);
      await onRefresh();
      onToast(`已安全移除候选人「${confirmDeleteCandidate.name}」及其关联记录`, 'info');
    } catch (err: any) {
      onToast(err.message || '移除候选人失败', 'error');
    } finally {
      setDeletingCandidate(false);
    }
  };

  const filteredQuestions = useMemo(() => {
    if (!activeCandidate) return [];
    return activeCandidate.questions.filter(
      (q) =>
        (qCategory === '全部' || q.category === qCategory) &&
        (qDifficulty === '全部' || q.difficulty === qDifficulty),
    );
  }, [activeCandidate, qCategory, qDifficulty]);

  return (
    <div className="space-y-5">
      {/* Top Bar: JD Selector & Batch Upload */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-1 flex-wrap items-center gap-3">
            <div className="min-w-[260px] flex-1">
              <label className="mb-1 block text-xs font-semibold text-slate-500">当前筛选岗位（JD）</label>
              <select
                value={activeJd?.id || ''}
                onChange={(e) => onSelectJd(e.target.value)}
                className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-medium text-slate-800 outline-none focus:border-brand-400 focus:bg-white"
              >
                {jds.length === 0 && <option value="">暂无岗位 JD（请新建或加载演示包）</option>}
                {jds.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.status === 'closed' ? '[已招满结束] ' : j.status === 'paused' ? '[暂停] ' : '[招聘中] '}
                    {j.title}（{j.candidate_count} 份简历）
                  </option>
                ))}
              </select>
            </div>
            <div className="flex flex-wrap items-end gap-2 pt-4">
              <button
                type="button"
                onClick={openCreateJdModal}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
              >
                <Plus className="h-4 w-4" />
                新建 / 上传 JD
              </button>
              {activeJd && (
                <>
                  <button
                    type="button"
                    onClick={() => openEditJdModal(activeJd)}
                    title="查看或编辑当前岗位 JD"
                    className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-50"
                  >
                    <Pencil className="h-3.5 w-3.5" />
                    编辑 JD
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteJd(activeJd)}
                    title="删除当前岗位 JD"
                    aria-label="删除当前岗位 JD"
                    className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-500 transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={handleRescreenSamples}
                disabled={rescreening}
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-50 px-3.5 py-2 text-xs font-semibold text-brand-700 transition hover:bg-brand-100 disabled:opacity-50"
              >
                {rescreening ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                {activeJd && filteredCandidates.length === 0 ? '一键用本岗位评估全部参考简历' : '加载 / 评估参考简历'}
              </button>
            </div>
          </div>

          {/* Batch Resume Drop Button */}
          <div className="flex flex-wrap items-center gap-2.5 border-t border-slate-100 pt-3 lg:border-t-0 lg:pt-0">
            <select
              value={generateQuestionsMode}
              onChange={(e) => setGenerateQuestionsMode(e.target.value as 'all' | 'recommended_only' | 'skip')}
              title="控制批量上传时的出题策略（选择仅高潜自动出题可显著节省低分简历耗时与算力）"
              className="rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-2 text-xs font-medium text-slate-700 outline-none focus:border-brand-400"
            >
              <option value="skip">出题策略：极速初筛（默认 · 真人直面时按需生成）</option>
              <option value="recommended_only">出题策略：仅高潜自动出题</option>
              <option value="all">出题策略：初筛即生成 12 题</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={autoPushFeishu}
                onChange={(e) => setAutoPushFeishu(e.target.checked)}
                className="rounded border-slate-300 text-brand-600 focus:ring-brand-500"
              />
              ≥7.0 自动推飞书
            </label>
            <input
              ref={resumeInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md"
              className="hidden"
              onChange={(e) => handleResumeFiles(e.target.files)}
            />
            <button
              onClick={() => resumeInputRef.current?.click()}
              disabled={uploading || !activeJd}
              className="inline-flex items-center gap-2 rounded-xl bg-brand-500 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
            >
              {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
              {uploading ? '智能解析与评估中...' : '批量上传简历（PDF / Word）'}
            </button>
          </div>
        </div>

        {/* Parsed JD Requirements Ribbon */}
        {activeJd && (
          <div className="mt-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50/90 px-3.5 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-slate-700">岗位活跃状态：</span>
                <span
                  className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ${
                    activeJd.status === 'closed'
                      ? 'bg-zinc-100 text-zinc-700 ring-zinc-300'
                      : activeJd.status === 'paused'
                      ? 'bg-amber-50 text-amber-800 ring-amber-200'
                      : 'bg-emerald-50 text-emerald-700 ring-emerald-200'
                  }`}
                >
                  {activeJd.status_label || (activeJd.status === 'closed' ? '已招满结束' : activeJd.status === 'paused' ? '暂停招聘' : '招聘中')}
                </span>
                <span className="text-[11px] text-slate-500">
                  录用进度 {activeJd.hired_count ?? 0} / {activeJd.headcount ?? 1} 人
                  {activeJd.status === 'closed' ? '（已自动退出飞书简历路由与多岗反问）' : ''}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {(activeJd.status || 'active') === 'active' ? (
                  <>
                    <button
                      type="button"
                      disabled={updatingJdStatus}
                      onClick={() => handleUpdateJdStatus('paused')}
                      className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 text-[11px] font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
                    >
                      暂停招聘
                    </button>
                    <button
                      type="button"
                      disabled={updatingJdStatus}
                      onClick={() => handleUpdateJdStatus('closed')}
                      className="rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-slate-900 disabled:opacity-50"
                    >
                      招满结束招聘
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={updatingJdStatus}
                    onClick={() => handleUpdateJdStatus('active')}
                    className="rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    重新开启招聘
                  </button>
                )}
                <button
                  type="button"
                  disabled={sweepingTalent}
                  onClick={handleSweepExpiredTalent}
                  title="清理人才库/待评审中超过活跃有效期（默认90天）的候选人并同步飞书多维表格"
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-100 disabled:opacity-50"
                >
                  {sweepingTalent ? '巡检清理中...' : '清理超时失效人才'}
                </button>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 rounded-xl bg-slate-50/80 px-3.5 py-2.5 text-xs">
              <span className="font-semibold text-slate-700">JD 结构化基线：</span>
              <span className="rounded bg-white px-2 py-0.5 text-slate-600 ring-1 ring-slate-200">
                {activeJd.parsed.level || '级别未注明'} · {activeJd.parsed.min_years > 0 ? `${activeJd.parsed.min_years}年+` : '年限未注明'} · {activeJd.parsed.education_requirement || '学历未注明'}
              </span>
              {(activeJd.parsed.must_have_skills || []).slice(0, 7).map((s) => (
                <span key={s} className="rounded-md bg-brand-50 px-2 py-0.5 font-medium text-brand-700">
                  必备: {s}
                </span>
              ))}
              {(activeJd.parsed.nice_to_have_skills || []).slice(0, 3).map((s) => (
                <span key={s} className="rounded-md bg-violet-50 px-2 py-0.5 font-medium text-violet-700">
                  加分: {s}
                </span>
              ))}
            </div>

            {/* JD Calibration Flywheel Status Ribbon */}
            {flywheel && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-violet-200/70 bg-violet-50/40 px-3.5 py-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 font-semibold text-violet-800">
                    <RefreshCw className="h-3.5 w-3.5" />
                    HR 校准飞轮：
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                      flywheel.flywheel_active ? 'bg-emerald-100 text-emerald-800' : 'bg-white text-slate-600 ring-1 ring-slate-200'
                    }`}
                  >
                    {flywheel.flywheel_stage}
                  </span>
                  <span className="text-[11px] text-slate-600">
                    校准 {flywheel.total_calibrations} 次 · 好题 👍{flywheel.question_upvotes}/👎{flywheel.question_downvotes}
                    {flywheel.ai_hr_agreement_rate !== null ? ` · AI-HR一致率 ${flywheel.ai_hr_agreement_rate}%` : ''}
                  </span>
                  {flywheel.has_custom_weights && (
                    <span className="rounded bg-violet-100 px-1.5 py-0.5 text-[10px] font-semibold text-violet-800">
                      已启用自定义权重
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={weightEditorOpen ? () => setWeightEditorOpen(false) : handleOpenWeightEditor}
                    disabled={applyingWeights}
                    className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-violet-700 disabled:opacity-50"
                  >
                    <SlidersHorizontal className="h-3 w-3" />
                    {weightEditorOpen ? '收起权重设置' : '手动设置五维权重'}
                  </button>
                  {flywheel.has_custom_weights && (
                    <button
                      type="button"
                      onClick={handleResetWeights}
                      disabled={applyingWeights}
                      className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"
                    >
                      恢复默认权重
                    </button>
                  )}
                </div>
                {flywheel.total_calibrations > 0 && (
                  <p className="mt-2 w-full text-[11px] text-violet-800">
                    总分校准无法识别各维度权重，当前权重由 HR 按岗位标准确认。{flywheel.weight_rationale}
                  </p>
                )}
                {weightEditorOpen && (
                  <div className="mt-3 w-full rounded-lg border border-violet-200 bg-white p-3">
                    <p className="mb-2 text-[11px] text-slate-600">请按岗位标准设置，各维度须为 5%–50%，合计 100%。</p>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
                      {Object.entries(weightDraft).map(([dimension, percentage]) => (
                        <label key={dimension} className="text-[11px] font-medium text-slate-600">
                          <span className="mb-1 block truncate" title={dimension}>{dimension}</span>
                          <div className="flex items-center gap-1">
                            <input
                              type="number"
                              min={5}
                              max={50}
                              step={0.1}
                              value={percentage}
                              onChange={(event) => setWeightDraft((current) => ({ ...current, [dimension]: Number(event.target.value) }))}
                              className="w-full rounded-md border border-slate-200 px-2 py-1 text-xs text-slate-800"
                            />
                            <span>%</span>
                          </div>
                        </label>
                      ))}
                    </div>
                    <div className="mt-3 flex items-center justify-between gap-2">
                      <span className={`text-[11px] ${Math.abs(weightDraftTotal - 100) < 0.01 ? 'text-emerald-700' : 'text-rose-700'}`}>
                        合计 {(Math.round(weightDraftTotal * 10) / 10).toFixed(1)}%
                      </span>
                      <button
                        type="button"
                        onClick={handleSaveWeights}
                        disabled={applyingWeights || !weightDraftIsValid}
                        className="rounded-md bg-violet-600 px-3 py-1.5 text-[11px] font-semibold text-white disabled:opacity-50"
                      >
                        {applyingWeights ? '保存中…' : '保存 HR 确认权重'}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Live SSE Multi-Stage Screening Progress Banner */}
        {uploadProgress && (
          <div className="mt-4 rounded-xl border border-brand-200 bg-gradient-to-r from-brand-50/80 via-white to-indigo-50/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin text-brand-600" />
                <span className="font-bold text-slate-900">
                  正在处理第 {uploadProgress.currentIndex}/{uploadProgress.totalFiles} 份简历：{uploadProgress.filename}
                </span>
                {uploadProgress.flywheelActive && (
                  <span className="rounded-full bg-violet-100 px-2 py-0.5 text-[10px] font-semibold text-violet-700">
                    已注入 HR 飞轮记忆
                  </span>
                )}
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                已耗时 {uploadProgress.elapsedSec}s · 已入库 {uploadProgress.completedCount}/{uploadProgress.totalFiles}
              </span>
            </div>
            <p className="mt-1.5 text-xs font-medium text-brand-700">当前 LangGraph 节点：{uploadProgress.stageLabel}</p>
            <div
              className={`mt-2.5 grid gap-1.5 text-[10px] ${
                generateQuestionsMode === 'skip' ? 'grid-cols-3' : 'grid-cols-5'
              }`}
            >
              {(generateQuestionsMode === 'skip'
                ? [
                    { key: 'parse_resume', label: '1. 简历解析' },
                    { key: 'structured_index_recall', label: '2. 结构化建档与召回' },
                    { key: 'match_and_score', label: '3. 证据链防通胀校准' },
                  ]
                : [
                    { key: 'parse_resume', label: '1. 简历解析' },
                    { key: 'structured_index_recall', label: '2. 结构化召回' },
                    { key: 'match_and_score', label: '3. 证据链校准' },
                    { key: 'generate_questions', label: '4. 12道定制题' },
                    { key: 'critic_reflect', label: '5. Critic自反思' },
                  ]
              ).map((st, idx) => {
                const order =
                  generateQuestionsMode === 'skip'
                    ? ['document_parse', 'parse_resume', 'structured_index_recall', 'match_and_score', 'skip_questions_roi']
                    : ['document_parse', 'parse_resume', 'structured_index_recall', 'match_and_score', 'generate_questions', 'critic_reflect'];
                const curIdx = order.indexOf(uploadProgress.stageNode);
                const done = curIdx > idx + 1;
                const active = curIdx === idx + 1;
                return (
                  <div
                    key={st.key}
                    className={`rounded-lg px-2 py-1 text-center font-semibold transition ${
                      done
                        ? 'bg-emerald-100 text-emerald-800'
                        : active
                        ? 'bg-brand-600 text-white shadow-xs'
                        : 'bg-slate-100 text-slate-500'
                    }`}
                  >
                    {st.label}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Structured Hard-Criteria Resume Filter Bar (always available for active JD — configurable before or after resumes!) */}
      {(filteredCandidates.length > 0 || activeJd) && (
        <div className="rounded-2xl border border-slate-200/80 bg-white p-3.5 shadow-soft">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setHardFilterOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-800 hover:text-brand-600"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-brand-600" />
                简历硬性条件筛选
                {hardFilterOpen ? <ChevronUp className="h-3.5 w-3.5 text-slate-400" /> : <ChevronDown className="h-3.5 w-3.5 text-slate-400" />}
              </button>
              {activeJd?.has_hard_criteria && activeJd.hard_criteria_summary ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  <ShieldCheck className="h-3 w-3" />
                  本岗已设：{activeJd.hard_criteria_summary}
                </span>
              ) : (
                <span className="hidden text-[11px] text-slate-400 sm:inline">
                  按条件自由组合：工作年限 · 学历 · 院校层次 · 必备技能 · 匹配分 · 城市
                </span>
              )}
              {activeJd && (
                <button
                  type="button"
                  onClick={applyJdHardDefaults}
                  className="rounded-full bg-violet-50 px-2.5 py-0.5 text-[11px] font-semibold text-violet-700 ring-1 ring-violet-200 transition hover:bg-violet-100"
                >
                  按当前 JD 自动填入门槛
                </button>
              )}
            </div>

            {hasActiveHardFilter && (
              <div className="flex flex-wrap items-center gap-2">
                {hfLoading ? (
                  <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    正在评估...
                  </span>
                ) : (
                  hfPreview && (
                    <>
                      <div className="inline-flex items-center overflow-hidden rounded-lg border border-slate-200 bg-slate-50 text-[11px]">
                        <button
                          type="button"
                          onClick={() => setHfViewMode('all')}
                          className={`px-2 py-1 font-medium ${hfViewMode === 'all' ? 'bg-slate-800 text-white' : 'text-slate-600 hover:bg-slate-100'}`}
                        >
                          全部 ({filteredCandidates.length})
                        </button>
                        <button
                          type="button"
                          onClick={() => setHfViewMode('passed')}
                          className={`px-2 py-1 font-medium ${hfViewMode === 'passed' ? 'bg-emerald-600 text-white' : 'text-emerald-700 hover:bg-emerald-50'}`}
                        >
                          达标 ({hfPreview.passedCount})
                        </button>
                        <button
                          type="button"
                          onClick={() => setHfViewMode('failed')}
                          className={`px-2 py-1 font-medium ${hfViewMode === 'failed' ? 'bg-rose-600 text-white' : 'text-rose-700 hover:bg-rose-50'}`}
                        >
                          未达标 ({hfPreview.failedCount})
                        </button>
                      </div>
                      {actionableHardFailedItems.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setShowHardRejectModal(true)}
                          className="inline-flex items-center gap-1 rounded-xl bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-rose-700"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          一键淘汰未达标 ({actionableHardFailedItems.length}人)
                        </button>
                      )}
                    </>
                  )
                )}
                {activeJd && (
                  <button
                    type="button"
                    disabled={savingJdHardCriteria}
                    onClick={() => handleSaveJdHardCriteria(false)}
                    className="inline-flex items-center gap-1 rounded-xl border border-brand-200 bg-brand-50 px-2.5 py-1.5 text-[11px] font-semibold text-brand-700 transition hover:bg-brand-100 disabled:opacity-50"
                    title="将当前硬筛条件永久保存为本岗位 JD 的默认硬性门槛，飞书初筛卡片也会自动核验"
                  >
                    {savingJdHardCriteria && <Loader2 className="h-3 w-3 animate-spin" />}
                    保存为本岗硬门槛
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => (activeJd?.has_hard_criteria ? handleSaveJdHardCriteria(true) : resetHardFilters())}
                  className="text-[11px] font-medium text-slate-400 hover:text-slate-700"
                >
                  清空
                </button>
              </div>
            )}
          </div>

          {hardFilterOpen && (
            <div className="mt-3 grid grid-cols-2 gap-2.5 border-t border-slate-100 pt-3 md:grid-cols-6">
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">最低工作年限</label>
                <select
                  value={hfMinYears}
                  onChange={(e) => setHfMinYears(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                >
                  <option value="">不限年限</option>
                  <option value="1">≥ 1 年</option>
                  <option value="2">≥ 2 年</option>
                  <option value="3">≥ 3 年</option>
                  <option value="5">≥ 5 年</option>
                  <option value="8">≥ 8 年</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">最低学历</label>
                <select
                  value={hfMinEdu}
                  onChange={(e) => setHfMinEdu(e.target.value as any)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                >
                  <option value="any">不限学历</option>
                  <option value="college">大专及以上</option>
                  <option value="bachelor">本科及以上</option>
                  <option value="master">硕士及以上</option>
                  <option value="phd">仅博士</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">院校层次</label>
                <select
                  value={hfSchoolTier}
                  onChange={(e) => setHfSchoolTier(e.target.value as any)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                >
                  <option value="any">不限院校</option>
                  <option value="985">仅 985 院校</option>
                  <option value="211">985 / 211 院校</option>
                  <option value="top_global">985 / 211 / 海外名校</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">必备硬技能（逗号分隔）</label>
                <input
                  value={hfSkillsText}
                  onChange={(e) => setHfSkillsText(e.target.value)}
                  placeholder="如 Python, LangGraph"
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                />
              </div>
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">最低 AI 匹配分</label>
                <select
                  value={hfMinScore}
                  onChange={(e) => setHfMinScore(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                >
                  <option value="">不限分数</option>
                  <option value="6">≥ 6.0 / 10</option>
                  <option value="6.5">≥ 6.5 / 10</option>
                  <option value="7">≥ 7.0 / 10</option>
                  <option value="7.5">≥ 7.5 / 10</option>
                  <option value="8">≥ 8.0 / 10</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold text-slate-500">所在 / 意向城市</label>
                <input
                  value={hfLocation}
                  onChange={(e) => setHfLocation(e.target.value)}
                  placeholder="如 杭州 / 北京"
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Main Split Workspace: Left Ranked List + Right Detail Panel */}
      <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-12">
        {/* Left Candidate Ranking List */}
        <div className="space-y-3 xl:sticky xl:top-5 xl:col-span-4 xl:max-h-[calc(100vh-2.5rem)] xl:overflow-y-auto xl:pr-1">
          <div className="flex items-center justify-between gap-2 px-1">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              候选人匹配排序（{visibleCandidates.length}/{filteredCandidates.length}）
            </h3>
            {compareIds.length >= 2 ? (
              <button
                type="button"
                onClick={() => setShowCompareModal(true)}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-slate-800"
              >
                <Scale className="h-3 w-3" />
                横向对比 ({compareIds.length})
              </button>
            ) : (
              <span className="text-[11px] text-slate-400">勾选可批量流转或对比</span>
            )}
          </div>

          {/* Search & Status Filter Bar */}
          {filteredCandidates.length > 0 && (
            <div className="flex items-center gap-2">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                <input
                  value={candSearch}
                  onChange={(e) => setCandSearch(e.target.value)}
                  placeholder="搜姓名 / 技能 / 文件名..."
                  className="w-full rounded-xl border border-slate-200 bg-white py-1.5 pl-8 pr-2.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                />
              </div>
              <select
                value={candStatusFilter}
                onChange={(e) => setCandStatusFilter(e.target.value)}
                className="rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
              >
                <option value="all">全部状态</option>
                <option value="recommended">AI 建议推进</option>
                <option value="screened">待评审</option>
                <option value="advance_interview">推进面试</option>
                <option value="interviewing">面试中</option>
                <option value="offer">建议录用</option>
                <option value="talent_pool">人才库</option>
                <option value="expired">超时失效归档</option>
                <option value="rejected">暂不合适</option>
              </select>
            </div>
          )}

          {/* Batch Action Bar when >=1 candidate selected */}
          {compareIds.length > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-1.5 rounded-xl border border-brand-200 bg-brand-50/70 px-3 py-2 text-[11px]">
              <span className="font-semibold text-brand-800">已选 {compareIds.length} 人：</span>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={batchUpdating}
                  onClick={() => handleBatchStatusUpdate('advance_interview')}
                  className="rounded-md bg-emerald-600 px-2 py-0.5 font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                >
                  批量推进
                </button>
                <button
                  type="button"
                  disabled={batchUpdating}
                  onClick={() => handleBatchStatusUpdate('talent_pool')}
                  className="rounded-md bg-white px-2 py-0.5 font-medium text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50 disabled:opacity-50"
                >
                  放人才库
                </button>
                <button
                  type="button"
                  disabled={batchUpdating}
                  onClick={() => handleBatchStatusUpdate('rejected')}
                  className="rounded-md bg-rose-50 px-2 py-0.5 font-medium text-rose-700 ring-1 ring-rose-200 hover:bg-rose-100 disabled:opacity-50"
                >
                  暂不合适
                </button>
                <button
                  type="button"
                  onClick={() => setCompareIds([])}
                  className="text-slate-500 hover:text-slate-800"
                >
                  清空
                </button>
              </div>
            </div>
          )}

          {filteredCandidates.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center">
              <FileText className="mx-auto h-9 w-9 text-slate-300" />
              <p className="mt-3 text-sm font-semibold text-slate-700">暂无已筛选简历</p>
              <p className="mt-1 text-xs text-slate-500">
                当前岗位尚未匹配简历：支持批量上传本地 PDF/Word 简历，或点击上方「一键用本岗位评估全部参考简历」对比跨岗位匹配差异！
              </p>
            </div>
          ) : visibleCandidates.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-200 bg-white p-6 text-center text-xs text-slate-500">
              当前筛选条件下暂无匹配候选人，请清空搜索词或切换状态筛选。
            </div>
          ) : (
            <div className="space-y-2.5">
              {visibleCandidates.map((cand) => {
                const selected = activeCandidate?.id === cand.id;
                const checked = compareIds.includes(cand.id);
                const shortTime = cand.created_at
                  ? new Date(cand.created_at).toLocaleString('zh-CN', {
                      month: '2-digit',
                      day: '2-digit',
                      hour: '2-digit',
                      minute: '2-digit',
                      hour12: false,
                    })
                  : '';
                return (
                  <div
                    key={cand.id}
                    onClick={() => onSelectCandidate(cand.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') onSelectCandidate(cand.id);
                    }}
                    className={`w-full cursor-pointer rounded-2xl border p-4 text-left transition ${
                      selected
                        ? 'border-brand-400 bg-white shadow-card ring-2 ring-brand-100'
                        : 'border-slate-200/80 bg-white hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-start gap-3">
                      <div className="flex flex-col items-center gap-2">
                        <ScoreRing score={cand.overall_score} size={52} />
                        <label
                          onClick={(e) => toggleCompareCandidate(e, cand.id)}
                          className="inline-flex cursor-pointer items-center gap-1 text-[10px] text-slate-500 hover:text-brand-600"
                          title="勾选参与批量流转或横向对比"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => {}}
                            className="h-3.5 w-3.5 rounded border-slate-300 text-brand-600"
                          />
                          勾选
                        </label>
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-sm font-bold text-slate-900">{cand.name}</p>
                          <PipelineStatusPill status={cand.pipeline_status} label={cand.pipeline_status_label} />
                        </div>
                        <p className="mt-0.5 truncate text-xs text-slate-500">
                          {cand.parsed.current_title || '候选人'} · {cand.years_experience > 0 ? cand.years_experience + '年' : '年限待核实'} · {cand.education_level || '学历待核实'}
                          {cand.school_name ? ` · ${cand.school_name}` : ''}
                        </p>
                        {(cand.source_filename || shortTime) && (
                          <p className="mt-0.5 truncate text-[10px] text-slate-400" title={cand.source_filename}>
                            {[cand.source_filename, shortTime].filter(Boolean).join(' · ')}
                          </p>
                        )}
                        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                          {cand.school_tier && ['985', '211', '海外名校'].includes(cand.school_tier) && (
                            <span
                              className={`rounded-md px-1.5 py-0.5 font-bold ${
                                cand.school_tier === '985'
                                  ? 'bg-amber-100 text-amber-800'
                                  : cand.school_tier === '211'
                                  ? 'bg-sky-100 text-sky-800'
                                  : 'bg-purple-100 text-purple-800'
                              }`}
                            >
                              {cand.school_tier}
                            </span>
                          )}
                          <span
                            className={`rounded-md px-2 py-0.5 font-semibold ${
                              cand.evaluation.should_advance
                                ? 'bg-emerald-50 text-emerald-700'
                                : 'bg-rose-50 text-rose-700'
                            }`}
                          >
                            {cand.recommendation}
                          </span>
                          {cand.hr_calibrated_score !== null && cand.hr_calibrated_score !== undefined && (
                            <span className="rounded-md bg-violet-100 px-1.5 py-0.5 font-semibold text-violet-800">
                              HR校准 {cand.hr_calibrated_score.toFixed(1)}
                            </span>
                          )}
                          <span className="rounded-md bg-slate-100 px-1.5 py-0.5 text-slate-600">
                            引文核验 {Math.round(cand.grounding_rate * 100)}%
                          </span>
                          <span className="rounded-md bg-indigo-50 px-1.5 py-0.5 text-indigo-700">
                            {cand.questions.length > 0 ? `${cand.questions.length} 题` : '按需出题'}
                          </span>
                          {cand.activity_label && (
                            <span
                              className={`rounded-md px-1.5 py-0.5 font-medium ${
                                cand.activity_state === 'expired'
                                  ? 'bg-zinc-100 text-zinc-600'
                                  : cand.activity_state === 'expiring_soon'
                                  ? 'bg-amber-100 text-amber-800'
                                  : 'bg-emerald-50 text-emerald-700'
                              }`}
                            >
                              {cand.activity_label}
                            </span>
                          )}
                        </div>
                        {hasActiveHardFilter && hfPreview?.failedMap.has(cand.id) && (
                          <div className="mt-2 rounded-lg border border-rose-200 bg-rose-50/80 px-2 py-1 text-[10px] leading-snug text-rose-700">
                            <span className="font-semibold">未达硬筛：</span>
                            {(hfPreview.failedMap.get(cand.id) || []).join('；')}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Right Deep Detail Panel */}
        <div className="xl:col-span-8">
          {!activeCandidate ? (
            <div className="flex h-96 items-center justify-center rounded-2xl border border-slate-200/80 bg-white text-sm text-slate-400">
              请在左侧选择一位候选人查看深度评估报告与定制面试题库
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200/80 bg-white shadow-soft">
              {/* Candidate Header & Actions */}
              <div className="border-b border-slate-100 p-5">
                {/* Identity Row */}
                <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                  <div className="flex items-center gap-4">
                    <ScoreRing score={activeCandidate.overall_score} size={64} />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-lg font-bold text-slate-900">{activeCandidate.name}</h2>
                        {activeCandidate.recommendation && (
                          <span className="inline-flex items-center rounded-full bg-brand-50 px-2.5 py-0.5 text-xs font-semibold text-brand-700 ring-1 ring-brand-200">
                            {activeCandidate.recommendation}
                          </span>
                        )}
                        <PipelineStatusPill
                          status={activeCandidate.pipeline_status}
                          label={activeCandidate.pipeline_status_label}
                        />
                        {activeCandidate.activity_label && (
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${
                              activeCandidate.activity_state === 'expired'
                                ? 'bg-zinc-100 text-zinc-600 ring-zinc-300'
                                : activeCandidate.activity_state === 'expiring_soon'
                                ? 'bg-amber-50 text-amber-800 ring-amber-200'
                                : 'bg-emerald-50 text-emerald-700 ring-emerald-200'
                            }`}
                          >
                            {activeCandidate.activity_label}
                          </span>
                        )}
                        {(activeCandidate.pipeline_status === 'expired' || activeCandidate.activity_state === 'expiring_soon') && (
                          <button
                            type="button"
                            disabled={reactivatingCandId === activeCandidate.id}
                            onClick={() => handleReactivateCandidate(activeCandidate)}
                            className="rounded-full bg-brand-50 px-2.5 py-0.5 text-xs font-semibold text-brand-700 ring-1 ring-brand-200 hover:bg-brand-100 disabled:opacity-50"
                          >
                            {reactivatingCandId === activeCandidate.id ? '激活中...' : '🔄 重新激活'}
                          </button>
                        )}
                        <span className="inline-flex items-center gap-1 rounded-full bg-violet-50 px-2.5 py-0.5 text-xs font-medium text-violet-700">
                          <ShieldCheck className="h-3.5 w-3.5" />
                          引文核验 {Math.round(activeCandidate.grounding_rate * 100)}%
                        </span>
                      </div>
                      <p className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-slate-500">
                        {activeCandidate.parsed?.current_title && (
                          <span className="font-medium text-slate-700">{activeCandidate.parsed.current_title}</span>
                        )}
                        {activeCandidate.years_experience > 0 && <span>· {activeCandidate.years_experience}年经验</span>}
                        {activeCandidate.education_level && <span>· {activeCandidate.education_level}</span>}
                        <span>· {activeCandidate.source_filename}</span>
                        <span>· 相关度 {activeCandidate.semantic_similarity}%</span>
                        <span>· 风险校准 -{activeCandidate.evaluation.risk_penalty ?? 0}</span>
                      </p>
                    </div>
                  </div>
                </div>

                {/* Structured Executive Summary (30-second scannable, zero text wall!) */}
                {rationaleBrief && (
                <div className="mt-4 rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                  {/* One-line Verdict */}
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-start gap-2">
                      <span className="mt-0.5 shrink-0 rounded-md bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                        核心结论
                      </span>
                      <p className="text-sm font-medium leading-relaxed text-slate-800">{rationaleBrief.headline}</p>
                    </div>
                    {rationaleBrief.calibrationFormula && (
                      <span className="shrink-0 rounded-md bg-white px-2 py-0.5 text-[10px] text-slate-500 ring-1 ring-slate-200/80">
                        {rationaleBrief.calibrationFormula}
                      </span>
                    )}
                  </div>

                  {/* 2-Column Scannable Highlights & Risks */}
                  {(rationaleBrief.strengths.length > 0 || rationaleBrief.risks.length > 0) && (
                    <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
                      {rationaleBrief.strengths.length > 0 && (
                        <div className="rounded-lg border border-emerald-200/60 bg-white/90 p-2.5">
                          <p className="text-[11px] font-semibold text-emerald-800">✅ 核心亮点</p>
                          <ul className="mt-1.5 space-y-1">
                            {rationaleBrief.strengths.map((s, idx) => (
                              <li key={idx} className="flex items-start gap-1.5 text-xs leading-relaxed text-slate-700">
                                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
                                <span>{s}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {rationaleBrief.risks.length > 0 && (
                        <div className="rounded-lg border border-amber-200/60 bg-white/90 p-2.5">
                          <p className="text-[11px] font-semibold text-amber-800">⚠️ 风险与待核验</p>
                          <ul className="mt-1.5 space-y-1">
                            {rationaleBrief.risks.map((r, idx) => (
                              <li key={idx} className="flex items-start gap-1.5 text-xs leading-relaxed text-slate-700">
                                {r.tag && (
                                  <span className="mt-0.5 shrink-0 rounded bg-amber-100 px-1 py-0.5 text-[10px] font-semibold text-amber-800">
                                    {r.tag}
                                  </span>
                                )}
                                <span>{r.text}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Interview Focus Strip */}
                  {rationaleBrief.interviewFocus.length > 0 && (
                    <div className="mt-2.5 rounded-lg border border-indigo-200/60 bg-white/90 px-3 py-2">
                      <p className="text-[11px] font-semibold text-indigo-800">🎯 面试重点考察</p>
                      <ol className="mt-1 space-y-1">
                        {rationaleBrief.interviewFocus.map((item, idx) => (
                          <li key={idx} className="flex items-start gap-1.5 text-xs leading-relaxed text-slate-700">
                            <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-[10px] font-bold text-indigo-700">
                              {idx + 1}
                            </span>
                            <span>{item}</span>
                          </li>
                        ))}
                      </ol>
                    </div>
                  )}

                  {/* Optional Expandable Full Structured Rationale */}
                  {rationaleBrief.rawLength > 120 && (
                    <div className="mt-2.5 border-t border-slate-200/70 pt-2">
                      <button
                        type="button"
                        onClick={() => setShowFullRationale((v) => !v)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 transition hover:text-brand-600"
                      >
                        {showFullRationale ? (
                          <>
                            <ChevronUp className="h-3.5 w-3.5" />
                            收起完整 AI 评估原稿
                          </>
                        ) : (
                          <>
                            <ChevronDown className="h-3.5 w-3.5" />
                            展开完整 AI 评估原稿（已按要点分段）
                          </>
                        )}
                      </button>
                      {showFullRationale && (
                        <div className="mt-2.5 space-y-2.5 rounded-lg bg-white p-3 ring-1 ring-slate-200/70">
                          {rationaleBrief.fullSections.map((sec, idx) => (
                            <div key={idx} className="space-y-1">
                              <span
                                className={`inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                  sec.tone === 'emerald'
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : sec.tone === 'amber'
                                    ? 'bg-amber-50 text-amber-800'
                                    : sec.tone === 'indigo'
                                    ? 'bg-indigo-50 text-indigo-700'
                                    : 'bg-slate-100 text-slate-700'
                                }`}
                              >
                                {sec.label}
                              </span>
                              <div className="space-y-1 pl-1">
                                {sec.paragraphs.map((p, pIdx) => (
                                  <p key={pIdx} className="text-xs leading-relaxed text-slate-600">
                                    {sec.paragraphs.length > 1 ? `• ${p}` : p}
                                  </p>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
                )}

                {/* Action Toolbar */}
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  <button
                    onClick={() => onStartInterview(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-600"
                  >
                    <Mic className="h-3.5 w-3.5" />
                    本地模拟面试
                  </button>
                  <button
                    onClick={() => handlePushFeishu(activeCandidate)}
                    disabled={pushingFeishu}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100"
                  >
                    {pushingFeishu ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                    推送飞书审批卡片
                  </button>
                  <button
                    onClick={() => handleSyncBitable(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
                  >
                    <Table2 className="h-3.5 w-3.5" />
                    同步飞书多维表格
                  </button>
                  {activeCandidate.feishu_doc_url ? (
                    <a
                      href={activeCandidate.feishu_doc_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100"
                    >
                      <FileText className="h-3.5 w-3.5" />
                      打开飞书云文档题本 ↗
                    </a>
                  ) : (
                    <button
                      onClick={() => handleCreateFeishuDoc(activeCandidate)}
                      disabled={creatingDoc}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs font-semibold text-emerald-700 transition hover:bg-emerald-100 disabled:opacity-50"
                    >
                      {creatingDoc ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileText className="h-3.5 w-3.5" />}
                      生成飞书云文档题本
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setAiInviteTarget(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-violet-200 bg-violet-50 px-3 py-2 text-xs font-semibold text-violet-700 transition hover:bg-violet-100"
                    title="生成候选人专属 AI 初面独立链接，候选人免登录在线完成初面，完成后报告自动回推飞书"
                  >
                    <Bot className="h-3.5 w-3.5" />
                    发候选人 AI 初面链接
                  </button>
                  <button
                    type="button"
                    onClick={() => setMeetingTarget(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-indigo-700"
                  >
                    <Video className="h-3.5 w-3.5" />
                    预约飞书会议
                  </button>
                  <button
                    type="button"
                    onClick={() => handleOpenResumePreview(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                  >
                    <Eye className="h-3.5 w-3.5 text-brand-600" />
                    查看简历原文
                  </button>
                  <button
                    type="button"
                    onClick={() => handleExportDecisionPacket(activeCandidate)}
                    disabled={exportingPacket}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                  >
                    {exportingPacket ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileCheck2 className="h-3.5 w-3.5 text-emerald-600" />}
                    导出录用评审单
                  </button>
                  <select
                    value={activeCandidate.pipeline_status}
                    onChange={(e) => handleStatusChange(activeCandidate, e.target.value)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700"
                  >
                    <option value="screened">状态：待评审</option>
                    <option value="advance_interview">状态：推进正式面试</option>
                    <option value="interviewing">状态：面试中</option>
                    <option value="talent_pool">状态：放入人才库</option>
                    <option value="offer">状态：建议录用</option>
                    <option value="rejected">状态：暂不合适</option>
                  </select>
                  <button
                    onClick={onGoFeishu}
                    className="text-xs font-medium text-brand-600 hover:underline"
                  >
                    打开飞书中心 →
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteCandidate(activeCandidate)}
                    title="移除该候选人"
                    aria-label={`移除候选人 ${activeCandidate.name}`}
                    className="ml-auto rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>

                {/* Inner Tabs */}
                <div className="mt-4 flex flex-wrap gap-1 border-t border-slate-100 pt-3">
                  {[
                    { id: 'evaluation', label: '匹配评估与原文证据链' },
                    { id: 'questions', label: `定制面试题库（${activeCandidate.questions.length}道）` },
                    { id: 'profile', label: '结构化简历档案' },
                    { id: 'harness', label: `AI 透明审计（${activeCandidate.harness_trace.length}步）` },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      onClick={() => setDetailTab(tab.id as any)}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        detailTab === tab.id
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:bg-slate-100'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Tab Content */}
              <div className="p-5">
                {detailTab === 'evaluation' && (
                  <div className="space-y-6">
                    {/* Radar + Skills + Strengths */}
                    <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                      <div className="rounded-xl border border-slate-100 bg-slate-50/50 p-4">
                        <h4 className="text-xs font-semibold text-slate-700">五维能力匹配雷达图</h4>
                        <CompetencyRadar
                          data={(activeCandidate.evaluation.dimensions || []).map((d) => ({
                            dimension: d.dimension,
                            score: d.score,
                          }))}
                        />
                      </div>

                      <div className="space-y-4">
                        <div>
                          <h4 className="text-xs font-semibold text-slate-700">技能命中与缺口对照</h4>
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            {(activeCandidate.evaluation.matched_skills || []).map((s) => (
                              <span
                                key={s}
                                className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200/70"
                              >
                                <CheckCircle2 className="h-3 w-3" />
                                {s}
                              </span>
                            ))}
                            {(activeCandidate.evaluation.missing_skills || []).map((s) => (
                              <span
                                key={s}
                                className="inline-flex items-center gap-1 rounded-md bg-rose-50 px-2 py-1 text-xs font-medium text-rose-700 ring-1 ring-rose-200/70"
                              >
                                缺口: {s}
                              </span>
                            ))}
                          </div>
                        </div>

                        <div>
                          <h4 className="text-xs font-semibold text-slate-700">核心优势摘要</h4>
                          <ul className="mt-2 space-y-1.5">
                            {(activeCandidate.evaluation.strengths || []).map((s, idx) => (
                              <li key={idx} className="flex items-start gap-2 text-xs text-slate-700">
                                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                                <span>{s}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>

                    {/* Red Flags */}
                    {activeCandidate.evaluation.red_flags && activeCandidate.evaluation.red_flags.length > 0 && (
                      <div className="rounded-xl border border-amber-200/80 bg-amber-50/50 p-4">
                        <div className="flex items-center gap-2 text-xs font-semibold text-amber-800">
                          <AlertTriangle className="h-4 w-4" />
                          RedFlag 风险扫描与核验建议（{activeCandidate.evaluation.red_flags.length} 项）
                        </div>
                        <div className="mt-2.5 space-y-2">
                          {activeCandidate.evaluation.red_flags.map((rf, i) => (
                            <div
                              key={i}
                              className="flex flex-col gap-1 rounded-lg bg-white/90 p-3 text-xs ring-1 ring-amber-200/60"
                            >
                              <div className="flex items-center justify-between">
                                <span className="font-semibold text-slate-900">
                                  [{rf.severity.toUpperCase()}] {rf.category}
                                </span>
                                <VerificationBadge status={rf.verification_status} />
                              </div>
                              <p className="text-slate-600">{rf.description}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* 5 Dimensions with Evidence Grounding */}
                    <div className="space-y-3">
                      <h4 className="text-xs font-semibold text-slate-700">
                        分维度评分与简历原文证据链（逐字核验）
                      </h4>
                      {(activeCandidate.evaluation.dimensions || []).map((dim) => (
                        <div
                          key={dim.dimension}
                          className="rounded-xl border border-slate-200/80 bg-white p-4 transition hover:border-slate-300"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="text-sm font-semibold text-slate-900">{dim.dimension}</span>
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-500">
                                权重 {Math.round(dim.weight * 100)}%
                              </span>
                            </div>
                            <div className="flex items-center gap-2">
                              <VerificationBadge status={dim.verification_status} />
                              <span className="text-sm font-bold tabular-nums text-brand-600">{dim.score.toFixed(1)} / 10</span>
                            </div>
                          </div>
                          <p className="mt-2 text-xs leading-relaxed text-slate-600">{dim.reasoning}</p>
                          {dim.evidence_quote && (
                            <div className="mt-2.5 flex items-start gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
                              <Quote className="mt-0.5 h-3.5 w-3.5 shrink-0 text-brand-500" />
                              <span className="italic">原文摘录：「{dim.evidence_quote}」</span>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>

                    {/* HR Human-in-the-Loop Calibration Flywheel Panel */}
                    <form
                      onSubmit={handleSaveCalibration}
                      className="rounded-xl border border-violet-200/80 bg-gradient-to-br from-violet-50/50 via-white to-indigo-50/30 p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <RefreshCw className="h-4 w-4 text-violet-600" />
                          <h4 className="text-xs font-bold text-slate-900">
                            HR 人工校准 & 喂入自进化飞轮（让系统越用越懂团队标准）
                          </h4>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRescreenSingle(activeCandidate)}
                          disabled={rescreeningOne}
                          className="inline-flex items-center gap-1 rounded-lg border border-violet-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-violet-700 transition hover:bg-violet-50 disabled:opacity-50"
                        >
                          {rescreeningOne ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />}
                          用最新飞轮记忆重评该候选人
                        </button>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-500">
                        提交后将自动沉淀为本岗位的团队用人偏好记忆，持续优化后续候选人评估、定制出题与模拟面试追问；五维权重由 HR 按岗位标准确认。
                      </p>
                      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
                        <div>
                          <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                            HR 校准分（AI 原分 {activeCandidate.overall_score.toFixed(1)}）
                          </label>
                          <div className="flex items-center gap-2">
                            <input
                              type="range"
                              min={0}
                              max={10}
                              step={0.1}
                              value={hrScoreInput}
                              onChange={(e) => setHrScoreInput(Number(e.target.value))}
                              className="flex-1 accent-violet-600"
                            />
                            <span className="w-12 rounded bg-white px-1.5 py-1 text-center text-xs font-bold tabular-nums text-violet-700 ring-1 ring-violet-200">
                              {hrScoreInput.toFixed(1)}
                            </span>
                          </div>
                        </div>
                        <div>
                          <label className="mb-1 block text-[11px] font-semibold text-slate-600">HR 复核结论</label>
                          <select
                            value={hrDecisionInput}
                            onChange={(e) => setHrDecisionInput(e.target.value)}
                            className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-violet-400"
                          >
                            <option value="强烈推荐推进面试">强烈推荐推进面试</option>
                            <option value="建议安排一面">建议安排一面</option>
                            <option value="待人工复核">待人工复核</option>
                            <option value="暂不推进">暂不推进</option>
                          </select>
                        </div>
                        <div className="flex items-end">
                          <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                            <input
                              type="checkbox"
                              checked={syncPipelineOnCal}
                              onChange={(e) => setSyncPipelineOnCal(e.target.checked)}
                              className="rounded border-slate-300 text-violet-600"
                            />
                            同步流转候选人流程状态
                          </label>
                        </div>
                      </div>
                      <div className="mt-3">
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">
                          团队用人偏好 / 校准理由（将注入后续筛选上下文）
                        </label>
                        <input
                          value={hrNoteInput}
                          onChange={(e) => setHrNoteInput(e.target.value)}
                          placeholder="例：核聚变研发线优先看重确定性防幻觉工程与复杂文档解析，飞书经验可入职后快速补齐"
                          className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 outline-none focus:border-violet-400"
                        />
                        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap gap-1.5">
                            {[
                              '研发线重确定性防幻觉与文档解析，飞书可入职后补齐',
                              '需强业务落地量化数据，无生产案例不可给高分',
                            ].map((tpl) => (
                              <button
                                key={tpl}
                                type="button"
                                onClick={() => setHrNoteInput(tpl)}
                                className="rounded-full bg-white px-2.5 py-0.5 text-[10px] font-medium text-violet-700 ring-1 ring-violet-200 hover:bg-violet-50"
                              >
                                + 快捷填入：{tpl.slice(0, 18)}...
                              </button>
                            ))}
                          </div>
                          <button
                            type="submit"
                            disabled={savingFeedback}
                            className="inline-flex items-center gap-1.5 rounded-xl bg-violet-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-violet-700 disabled:opacity-50"
                          >
                            {savingFeedback ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
                            提交校准并喂入飞轮
                          </button>
                        </div>
                      </div>
                    </form>
                  </div>
                )}

                {detailTab === 'questions' && (
                  <div className="space-y-4">
                    {/* HR / Tech Interviewer Custom Must-Ask Question Bar */}
                    <div className="rounded-xl border border-amber-200/80 bg-gradient-to-r from-amber-50/70 via-white to-violet-50/50 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-bold text-slate-900">
                              ★ 技术面试官 / HR 补充必问题（与 AI 初面实时联动）
                            </span>
                            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                              AI 模拟初面按五段式动态追问，在此补充的自定义必问题 100% 优先融入必问
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            自我介绍、最近项目概述、岗位技术题与开放问题均可直接在此增补，也可在飞书私聊告诉机器人自动加题。
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => setShowCustomQForm((v) => !v)}
                          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-amber-600"
                        >
                          {showCustomQForm ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                          {showCustomQForm ? '收起表单' : '添加 HR / 技术必问题'}
                        </button>
                      </div>

                      {showCustomQForm && (
                        <form onSubmit={handleAddCustomQuestion} className="mt-3 space-y-3 border-t border-amber-200/70 pt-3">
                          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                            <label className="space-y-1 text-[11px] font-medium text-slate-700">
                              <span>归属初面阶段</span>
                              <select
                                value={customQStage}
                                onChange={(e) => setCustomQStage(e.target.value as any)}
                                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                              >
                                <option value="jd_skill">阶段四 · 岗位技术问题（确定必考）</option>
                                <option value="project_probe">阶段三 · 项目递进追问（定向核验）</option>
                                <option value="closing_fit">阶段五 · 开放问题 / 协作与意向</option>
                                <option value="project_intro">阶段二 · 最近项目概述</option>
                                <option value="intro">阶段一 · 自我介绍</option>
                              </select>
                            </label>
                            <label className="space-y-1 text-[11px] font-medium text-slate-700">
                              <span>出题身份</span>
                              <select
                                value={customQAddedBy}
                                onChange={(e) => setCustomQAddedBy(e.target.value)}
                                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                              >
                                <option value="技术面试官">技术面试官</option>
                                <option value="HR">HR</option>
                                <option value="业务负责人">业务负责人</option>
                              </select>
                            </label>
                            <label className="space-y-1 text-[11px] font-medium text-slate-700">
                              <span>难度层级</span>
                              <select
                                value={customQDifficulty}
                                onChange={(e) => setCustomQDifficulty(e.target.value as any)}
                                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                              >
                                <option value="基础">基础</option>
                                <option value="进阶">进阶</option>
                                <option value="专家">专家</option>
                              </select>
                            </label>
                          </div>

                          <div className="space-y-1">
                            <label className="text-[11px] font-medium text-slate-700">必问问题正文 *</label>
                            <textarea
                              rows={2}
                              required
                              value={customQText}
                              onChange={(e) => setCustomQText(e.target.value)}
                              placeholder="例如：请结合你最近做的 Agent 系统，谈谈在工具调用超时或返回异常时，你怎么设计重试、幂等与兜底降级？"
                              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-amber-400 focus:outline-none focus:ring-2 focus:ring-amber-100"
                            />
                          </div>

                          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                            <input
                              type="text"
                              value={customQFocus}
                              onChange={(e) => setCustomQFocus(e.target.value)}
                              placeholder="选填：希望重点考察什么能力？（如：工程稳定性与故障兜底思路）"
                              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 focus:border-amber-400 focus:outline-none"
                            />
                            <input
                              type="text"
                              value={customQExpected}
                              onChange={(e) => setCustomQExpected(e.target.value)}
                              placeholder="选填：理想回答要点参考（供 AI 面试官评分对齐）"
                              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 focus:border-amber-400 focus:outline-none"
                            />
                          </div>

                          <div className="flex flex-wrap items-center justify-between gap-2">
                            {activeCandidate.feishu_doc_url ? (
                              <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
                                <input
                                  type="checkbox"
                                  checked={customQSyncDoc}
                                  onChange={(e) => setCustomQSyncDoc(e.target.checked)}
                                  className="rounded border-slate-300 text-amber-500 focus:ring-amber-400"
                                />
                                保存后同步生成最新飞书云文档题本
                              </label>
                            ) : (
                              <span className="text-[11px] text-slate-400">
                                保存后发起 AI 初面或生成云文档题本时将自动带入本题
                              </span>
                            )}
                            <button
                              type="submit"
                              disabled={savingCustomQ || customQText.trim().length < 4}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
                            >
                              {savingCustomQ ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
                              确认加入必问题本
                            </button>
                          </div>
                        </form>
                      )}
                    </div>

                    {activeCandidate.questions.length === 0 ? (
                      <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-brand-200 bg-brand-50/30 p-8 text-center">
                        <Sparkles className="h-9 w-9 text-brand-500" />
                        <p className="mt-3 text-sm font-bold text-slate-900">
                          初筛阶段未预生成静态题库（推荐按需触发）
                        </p>
                        <p className="mt-1 max-w-lg text-xs leading-relaxed text-slate-500">
                          若计划先走「AI 模拟初面」，无需提前生成静态题库（AI 初面采用动态五段式 + 真题库 RAG，面完自动生成 10 道真人复试建议题）；若跳过 AI 初面、直接安排真人面试，点击下方按钮即可按需生成 12 道锚定简历细节的定制面试题。
                        </p>
                        <button
                          type="button"
                          onClick={() => handleGenerateQuestionsOnDemand(activeCandidate)}
                          disabled={generatingQuestions}
                          className="mt-4 inline-flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
                        >
                          {generatingQuestions ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            <Sparkles className="h-4 w-4" />
                          )}
                          {generatingQuestions ? 'AI 生成与自反思审校中...' : '✨ 跳过 AI 初面 · 一键 AI 生成 12 道真人面试题'}
                        </button>
                      </div>
                    ) : (
                      <>
                        {!activeCandidate.questions.some((q) => (q.source || 'ai') !== 'custom') && (
                          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-dashed border-brand-200 bg-brand-50/40 px-4 py-3">
                            <p className="text-xs text-slate-600">
                              当前仅包含 HR / 技术面试官手动添加的特别关注问题；若跳过 AI 初面直接真人面，可按需补全 12 道 AI 定制题：
                            </p>
                            <button
                              type="button"
                              onClick={() => handleGenerateQuestionsOnDemand(activeCandidate)}
                              disabled={generatingQuestions}
                              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-brand-500 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
                            >
                              {generatingQuestions ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                              {generatingQuestions ? '生成中...' : 'AI 生成 12 道真人面试题'}
                            </button>
                          </div>
                        )}
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {['全部', '技术深挖', '项目核验', '系统设计', '风险排查', '业务场景', '行为与STAR'].map((cat) => (
                              <button
                                key={cat}
                                onClick={() => setQCategory(cat)}
                                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                                  qCategory === cat
                                    ? 'bg-brand-500 text-white'
                                    : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                                }`}
                              >
                                {cat}
                              </button>
                            ))}
                          </div>
                          <div className="flex items-center gap-2">
                            <select
                              value={qDifficulty}
                              onChange={(e) => setQDifficulty(e.target.value)}
                              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700"
                            >
                              <option value="全部">全部难度</option>
                              <option value="基础">基础</option>
                              <option value="进阶">进阶</option>
                              <option value="专家">专家</option>
                            </select>
                            <button
                              type="button"
                              onClick={() => handleExportMarkdown(activeCandidate)}
                              disabled={exportingMd}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                            >
                              {exportingMd ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                              导出 Markdown 题本
                            </button>
                          </div>
                        </div>

                        <div className="space-y-2.5">
                          {filteredQuestions.map((q) => {
                            const open = expandedQ === q.id;
                            const diffColor =
                              q.difficulty === '专家'
                                ? 'bg-rose-50 text-rose-700'
                                : q.difficulty === '进阶'
                                ? 'bg-amber-50 text-amber-700'
                                : 'bg-emerald-50 text-emerald-700';
                            const isCustomQ = q.source === 'custom' || Boolean(q.must_ask);
                            return (
                              <div
                                key={q.id}
                                className={`overflow-hidden rounded-xl border bg-white ${
                                  isCustomQ
                                    ? 'border-amber-300/90 ring-1 ring-amber-100'
                                    : 'border-slate-200/80'
                                }`}
                              >
                                <div className="flex items-start gap-2 p-4">
                                  <button
                                    type="button"
                                    onClick={() => setExpandedQ(open ? null : q.id)}
                                    aria-expanded={open}
                                    className="flex min-w-0 flex-1 items-start justify-between gap-3 text-left"
                                  >
                                    <div className="space-y-1.5">
                                      <div className="flex flex-wrap items-center gap-2">
                                        <span className={`rounded px-1.5 py-0.5 text-[11px] font-bold text-white ${isCustomQ ? 'bg-amber-600' : 'bg-slate-900'}`}>
                                          Q{q.id}
                                        </span>
                                        {isCustomQ && (
                                          <span className="rounded-md bg-amber-100 px-2 py-0.5 text-[11px] font-bold text-amber-900">
                                            ★ {q.added_by || '技术面试官'}必问
                                          </span>
                                        )}
                                        {q.stage_label && (
                                          <span className="rounded-md bg-violet-50 px-2 py-0.5 text-[11px] font-semibold text-violet-700">
                                            {q.stage_label}
                                          </span>
                                        )}
                                        <span className="rounded-md bg-brand-50 px-2 py-0.5 text-[11px] font-semibold text-brand-700">
                                          {q.category}
                                        </span>
                                        <span className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${diffColor}`}>
                                          {q.difficulty}
                                        </span>
                                        {q.resume_anchor && (
                                          <span className="text-[11px] text-slate-500">锚点：{q.resume_anchor}</span>
                                        )}
                                      </div>
                                      <p className="text-sm font-semibold text-slate-900">{q.question}</p>
                                    </div>
                                    {open ? (
                                      <ChevronUp className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
                                    ) : (
                                      <ChevronDown className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
                                    )}
                                  </button>
                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {isCustomQ && (
                                      <button
                                        type="button"
                                        title="移除这道自定义加题"
                                        disabled={deletingQId === q.id}
                                        onClick={(e) => handleDeleteCustomQuestion(e, q.id)}
                                        className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 text-[11px] font-semibold text-slate-500 transition hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
                                      >
                                        {deletingQId === q.id ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      title="标记为高价值好题（喂入飞轮延续此类风格）"
                                      aria-label={`将 Q${q.id} 标记为好题`}
                                      disabled={ratingQId === q.id}
                                      onClick={(e) => handleRateQuestion(e, q.id, 'up')}
                                      className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-semibold transition disabled:opacity-50 ${
                                        q.hr_rating === 'up'
                                          ? 'bg-emerald-100 text-emerald-800 ring-1 ring-emerald-300'
                                          : 'bg-slate-100 text-slate-500 hover:bg-emerald-50 hover:text-emerald-700'
                                      }`}
                                    >
                                      <ThumbsUp className="h-3 w-3" />
                                      {ratingQId === q.id ? '...' : q.hr_rating === 'up' ? '好题' : ''}
                                    </button>
                                    <button
                                      type="button"
                                      title="标记为过于泛化（喂入飞轮后续规避）"
                                      aria-label={`将 Q${q.id} 标记为避坑题`}
                                      disabled={ratingQId === q.id}
                                      onClick={(e) => handleRateQuestion(e, q.id, 'down')}
                                      className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-semibold transition disabled:opacity-50 ${
                                        q.hr_rating === 'down'
                                          ? 'bg-rose-100 text-rose-800 ring-1 ring-rose-300'
                                          : 'bg-slate-100 text-slate-500 hover:bg-rose-50 hover:text-rose-700'
                                      }`}
                                    >
                                      <ThumbsDown className="h-3 w-3" />
                                      {q.hr_rating === 'down' ? '避坑' : ''}
                                    </button>
                                  </div>
                                </div>
                                {open && (
                                  <div className="space-y-2.5 border-t border-slate-100 bg-slate-50/60 p-4 text-xs">
                                    <div>
                                      <span className="font-semibold text-slate-800">🎯 核心考察点：</span>
                                      <span className="text-slate-600">{q.competency_focus}</span>
                                    </div>
                                    <div>
                                      <span className="font-semibold text-emerald-800">✅ 高分回答参考要点：</span>
                                      <span className="text-slate-600">{q.expected_good_answer}</span>
                                    </div>
                                    <div>
                                      <span className="font-semibold text-brand-800">📏 可量化评分标准：</span>
                                      <span className="text-slate-600">{q.scoring_rubric}</span>
                                    </div>
                                    {q.follow_up_hint && (
                                      <div>
                                        <span className="font-semibold text-violet-800">🔍 面试官进阶追问提示：</span>
                                        <span className="text-slate-600">{q.follow_up_hint}</span>
                                      </div>
                                    )}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </>
                    )}
                  </div>
                )}

                {detailTab === 'profile' && (() => {
                  const p = activeCandidate.parsed || ({} as CandidateItem['parsed']);
                  const eduList = p.education || [];
                  const workList = p.work_experience || [];
                  const projList = p.projects || [];
                  const allSkills = p.skills || [];
                  const skillCats = p.skill_categories && Object.keys(p.skill_categories).length > 0
                    ? Object.entries(p.skill_categories).filter(([, arr]) => Array.isArray(arr) && arr.length > 0)
                    : allSkills.length > 0
                    ? [['全部识别技能', allSkills] as [string, string[]]]
                    : [];
                  const matchedSkillSet = new Set(
                    (activeCandidate.evaluation?.matched_skills || []).map((s) => s.toLowerCase()),
                  );
                  const langList = p.languages || [];
                  const linkList = p.links || [];
                  const certList = p.certifications_and_awards || [];
                  const tierBadge =
                    activeCandidate.school_tier &&
                    !['普通院校', '未识别'].includes(activeCandidate.school_tier)
                      ? activeCandidate.school_tier
                      : '';

                  return (
                    <div className="space-y-5 text-xs">
                      {/* Top Action Strip */}
                      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-brand-200/70 bg-brand-50/40 px-4 py-3">
                        <div>
                          <p className="font-semibold text-slate-900">
                            全维度结构化档案（已入库 SQLite 索引 · {eduList.length} 段学历 · {workList.length} 段工作 · {projList.length} 个项目 · {allSkills.length} 项技能）
                          </p>
                          <p className="mt-0.5 text-[11px] text-slate-600">
                            支持一键对照「{activeCandidate.source_filename || '简历原文'}」全文
                            {activeCandidate.has_original_file ? '或预览原始 PDF/Word 原件' : ''}，也可查看底层结构化 JSON。
                          </p>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setShowRawParsedJson((v) => !v)}
                            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                          >
                            <Cpu className="h-3.5 w-3.5 text-slate-500" />
                            {showRawParsedJson ? '收起结构化 JSON' : '查看结构化 JSON'}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleOpenResumePreview(activeCandidate)}
                            className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-brand-600"
                          >
                            <Eye className="h-3.5 w-3.5" />
                            打开简历原文 / 原件
                          </button>
                        </div>
                      </div>

                      {/* Optional Raw Structured JSON Inspector */}
                      {showRawParsedJson && (
                        <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 text-slate-100">
                          <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2">
                            <span className="font-mono text-[11px] text-slate-300">
                              candidates.parsed_json · {activeCandidate.id}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                navigator.clipboard?.writeText(JSON.stringify(p, null, 2));
                                onToast('已复制结构化档案 JSON', 'success');
                              }}
                              className="rounded-md bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
                            >
                              复制 JSON
                            </button>
                          </div>
                          <pre className="max-h-72 overflow-auto p-3.5 font-mono text-[11px] leading-relaxed text-emerald-300">
                            {JSON.stringify(p, null, 2)}
                          </pre>
                        </div>
                      )}

                      {/* 1. Core Personal & Job-Intent Grid */}
                      <div className="grid grid-cols-2 gap-3 rounded-xl border border-slate-200/70 bg-slate-50/70 p-4 sm:grid-cols-3">
                        <div>
                          <p className="text-[11px] text-slate-400">当前职位 / 意向</p>
                          <p className="mt-0.5 font-semibold text-slate-900">
                            {p.current_title || p.target_role || '未注明'}
                          </p>
                          {p.target_role && p.target_role !== p.current_title && (
                            <p className="mt-0.5 text-[10px] text-brand-700">意向：{p.target_role}</p>
                          )}
                        </div>
                        <div>
                          <p className="text-[11px] text-slate-400">工作年限</p>
                          <p className="mt-0.5 font-semibold text-slate-900">
                            {activeCandidate.years_experience > 0 ? `${activeCandidate.years_experience} 年` : '未注明'}
                          </p>
                          {p.availability && (
                            <p className="mt-0.5 text-[10px] text-slate-500">{p.availability}</p>
                          )}
                        </div>
                        <div>
                          <p className="text-[11px] text-slate-400">最高学历与院校</p>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1">
                            <span className="font-semibold text-slate-900">
                              {activeCandidate.education_level || '未注明'}
                            </span>
                            {tierBadge && (
                              <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-800">
                                {tierBadge}
                              </span>
                            )}
                          </div>
                          {activeCandidate.school_name && (
                            <p className="mt-0.5 truncate text-[10px] text-slate-500" title={activeCandidate.school_name}>
                              {activeCandidate.school_name}
                            </p>
                          )}
                        </div>
                        <div>
                          <p className="text-[11px] text-slate-400">所在城市</p>
                          <p className="mt-0.5 font-semibold text-slate-900">
                            {activeCandidate.location || '未注明'}
                          </p>
                          {p.expected_salary && (
                            <p className="mt-0.5 text-[10px] text-emerald-700">期望：{p.expected_salary}</p>
                          )}
                        </div>
                        <div>
                          <p className="text-[11px] text-slate-400">联系电话</p>
                          <p className="mt-0.5 font-medium text-slate-800">{activeCandidate.phone || '未提供'}</p>
                        </div>
                        <div>
                          <p className="text-[11px] text-slate-400">电子邮箱</p>
                          <p className="mt-0.5 truncate font-medium text-slate-800" title={activeCandidate.email || ''}>
                            {activeCandidate.email || '未提供'}
                          </p>
                        </div>
                      </div>

                      {/* 2. AI Summary */}
                      {p.summary && (
                        <div className="rounded-xl border border-slate-200/70 bg-white p-4">
                          <h4 className="font-bold text-slate-900">AI 结构化画像总结</h4>
                          <p className="mt-1.5 leading-relaxed text-slate-600">{p.summary}</p>
                        </div>
                      )}

                      {/* 3. Education Background */}
                      <div className="rounded-xl border border-slate-200/70 bg-white p-4">
                        <div className="flex items-center justify-between">
                          <h4 className="font-bold text-slate-900">🎓 教育背景（{eduList.length}）</h4>
                        </div>
                        {eduList.length === 0 ? (
                          <p className="mt-2 text-slate-400">简历原文未提取到明确的教育背景条目。</p>
                        ) : (
                          <div className="mt-2.5 space-y-2">
                            {eduList.map((edu, idx) => (
                              <div
                                key={idx}
                                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50/70 px-3.5 py-2.5"
                              >
                                <div className="space-y-0.5">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="font-bold text-slate-900">{edu.school || '院校未注明'}</span>
                                    {edu.degree && (
                                      <span className="rounded bg-brand-50 px-1.5 py-0.5 text-[10px] font-semibold text-brand-700">
                                        {edu.degree}
                                      </span>
                                    )}
                                    {edu.degree_type && (
                                      <span className="rounded bg-slate-200/70 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                                        {edu.degree_type}
                                      </span>
                                    )}
                                    {idx === 0 && tierBadge && (
                                      <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-800">
                                        {tierBadge}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
                                    <span>专业：{edu.major || '未注明'}</span>
                                    {edu.gpa_or_honors && (
                                      <span className="text-emerald-700">· {edu.gpa_or_honors}</span>
                                    )}
                                  </div>
                                </div>
                                {edu.period && (
                                  <span className="rounded-md bg-white px-2 py-0.5 font-mono text-[11px] text-slate-500 ring-1 ring-slate-200">
                                    {edu.period}
                                  </span>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* 4. Categorized Tech Stack */}
                      <div className="rounded-xl border border-slate-200/70 bg-white p-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h4 className="font-bold text-slate-900">🧰 完整技术栈图谱（共 {allSkills.length} 项）</h4>
                          {matchedSkillSet.size > 0 && (
                            <span className="text-[11px] text-emerald-700">
                              ✓ 翠绿标签为命中本岗 JD 核心技能
                            </span>
                          )}
                        </div>
                        {skillCats.length === 0 ? (
                          <p className="mt-2 text-slate-400">暂无提取到的技能标签。</p>
                        ) : (
                          <div className="mt-3 space-y-2.5">
                            {skillCats.map(([catName, items]) => (
                              <div key={catName} className="flex flex-col gap-1.5 sm:flex-row sm:items-start">
                                <span className="w-36 shrink-0 pt-0.5 text-[11px] font-semibold text-slate-500">
                                  {catName}（{items.length}）
                                </span>
                                <div className="flex flex-wrap gap-1.5">
                                  {items.map((sk) => {
                                    const isHit = matchedSkillSet.has(sk.toLowerCase());
                                    return (
                                      <span
                                        key={sk}
                                        className={`rounded-md px-2 py-0.5 text-[11px] font-medium ${
                                          isHit
                                            ? 'bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200'
                                            : 'bg-slate-100 text-slate-700'
                                        }`}
                                      >
                                        {isHit ? `✓ ${sk}` : sk}
                                      </span>
                                    );
                                  })}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* 5. Work / Internship Experience */}
                      <div className="rounded-xl border border-slate-200/70 bg-white p-4">
                        <h4 className="font-bold text-slate-900">💼 工作 / 实习经历（{workList.length}）</h4>
                        {workList.length === 0 ? (
                          <p className="mt-2 text-slate-400">简历原文未提取到明确的工作或实习经历条目。</p>
                        ) : (
                          <div className="mt-2.5 space-y-3">
                            {workList.map((w, idx) => (
                              <div key={idx} className="rounded-xl border border-slate-200/70 bg-slate-50/40 p-3.5">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="font-bold text-slate-900">{w.company}</span>
                                    {w.department && (
                                      <span className="text-[11px] text-slate-500">· {w.department}</span>
                                    )}
                                    {w.role && (
                                      <span className="rounded bg-brand-50 px-2 py-0.5 text-[11px] font-semibold text-brand-700">
                                        {w.role}
                                      </span>
                                    )}
                                  </div>
                                  {w.duration && (
                                    <span className="rounded-md bg-white px-2 py-0.5 font-mono text-[11px] text-slate-500 ring-1 ring-slate-200">
                                      {w.duration}
                                    </span>
                                  )}
                                </div>
                                {w.tech_stack && w.tech_stack.length > 0 && (
                                  <div className="mt-2 flex flex-wrap gap-1.5">
                                    {w.tech_stack.map((t) => (
                                      <span
                                        key={t}
                                        className="rounded bg-white px-2 py-0.5 text-[10px] font-medium text-slate-600 ring-1 ring-slate-200"
                                      >
                                        {t}
                                      </span>
                                    ))}
                                  </div>
                                )}
                                {w.highlights && w.highlights.length > 0 && (
                                  <ul className="mt-2 space-y-1 text-slate-600">
                                    {w.highlights.map((h, hi) => (
                                      <li key={hi} className="flex items-start gap-1.5 leading-relaxed">
                                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-400" />
                                        <span>{h}</span>
                                      </li>
                                    ))}
                                  </ul>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* 6. Core Projects */}
                      <div className="rounded-xl border border-slate-200/70 bg-white p-4">
                        <h4 className="font-bold text-slate-900">🚀 核心项目经历（{projList.length}）</h4>
                        {projList.length === 0 ? (
                          <p className="mt-2 text-slate-400">简历原文未提取到项目经历条目。</p>
                        ) : (
                          <div className="mt-2.5 space-y-2.5">
                            {projList.map((proj, idx) => (
                              <div key={idx} className="rounded-xl border border-slate-200/80 p-3.5">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="font-bold text-slate-900">{proj.name}</span>
                                    {proj.role && (
                                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                                        {proj.role}
                                      </span>
                                    )}
                                  </div>
                                  {proj.duration && (
                                    <span className="rounded-md bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-500 ring-1 ring-slate-200">
                                      {proj.duration}
                                    </span>
                                  )}
                                </div>
                                {proj.tech_stack && proj.tech_stack.length > 0 && (
                                  <div className="mt-2 flex flex-wrap gap-1.5">
                                    {proj.tech_stack.map((t) => (
                                      <span
                                        key={t}
                                        className="rounded bg-indigo-50/80 px-2 py-0.5 text-[10px] font-semibold text-indigo-700"
                                      >
                                        {t}
                                      </span>
                                    ))}
                                  </div>
                                )}
                                <p className="mt-2 leading-relaxed text-slate-600">{proj.description}</p>
                                {proj.quantified_impact && (
                                  <p className="mt-2 rounded-lg bg-emerald-50/70 px-3 py-1.5 font-medium text-emerald-800">
                                    📈 量化成果：{proj.quantified_impact}
                                  </p>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* 7. Certifications, Languages & Links */}
                      {(certList.length > 0 || langList.length > 0 || linkList.length > 0) && (
                        <div className="rounded-xl border border-slate-200/70 bg-white p-4 space-y-3">
                          <h4 className="font-bold text-slate-900">🏅 证书获奖、外语能力与个人链接</h4>
                          {langList.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold text-slate-600">外语能力：</span>
                              {langList.map((lg) => (
                                <span key={lg} className="rounded-md bg-sky-50 px-2 py-0.5 text-[11px] font-medium text-sky-800">
                                  {lg}
                                </span>
                              ))}
                            </div>
                          )}
                          {certList.length > 0 && (
                            <div>
                              <span className="font-semibold text-slate-600">证书 / 论文 / 获奖：</span>
                              <ul className="mt-1 space-y-1 text-slate-600">
                                {certList.map((cItem, ci) => (
                                  <li key={ci}>• {cItem}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {linkList.length > 0 && (
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-semibold text-slate-600">开源 / 主页：</span>
                              {linkList.map((u) => (
                                <a
                                  key={u}
                                  href={u}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="inline-flex items-center gap-1 text-brand-600 underline hover:text-brand-700"
                                >
                                  <ExternalLink className="h-3 w-3" />
                                  {u}
                                </a>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })()}

                {detailTab === 'harness' && (
                  <div className="space-y-3">
                    <div className="flex items-center gap-2 rounded-xl bg-violet-50/70 px-3.5 py-2.5 text-xs text-violet-800">
                      <Cpu className="h-4 w-4 shrink-0" />
                      以下为 LangGraph 多智能体状态机完整执行遥测记录（含 SQLite 结构化建档与精准证据召回、防幻觉证据核验及 Critic 自反思重写闭环）。
                    </div>
                    <div className="space-y-2">
                      {(activeCandidate.harness_trace || []).map((t, idx) => {
                        const badgeColor =
                          t.status === 'reflected'
                            ? 'bg-violet-100 text-violet-800'
                            : t.status === 'repaired'
                            ? 'bg-amber-100 text-amber-800'
                            : t.status === 'fallback'
                            ? 'bg-orange-100 text-orange-800'
                            : 'bg-emerald-100 text-emerald-800';
                        return (
                          <div
                            key={idx}
                            className="flex flex-col gap-1 rounded-xl border border-slate-200/80 bg-white p-3.5 text-xs sm:flex-row sm:items-center sm:justify-between"
                          >
                            <div className="space-y-1">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-[11px] font-bold text-slate-400">#{idx + 1}</span>
                                <span className="font-mono font-semibold text-slate-900">{t.node}</span>
                                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${badgeColor}`}>
                                  {t.status.toUpperCase()}
                                </span>
                                {t.retries > 0 && (
                                  <span className="text-[11px] text-amber-700">重试 {t.retries} 次</span>
                                )}
                              </div>
                              <p className="text-slate-600">{t.detail}</p>
                            </div>
                            <span className="shrink-0 font-mono text-[11px] text-slate-400">{t.latency_ms} ms</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Side-by-Side Candidate Comparison Modal */}
      {showCompareModal && compareCandidates.length >= 2 && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-xs">
          <div className="max-h-[88vh] w-full max-w-5xl overflow-hidden rounded-2xl bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
              <div className="flex items-center gap-2">
                <Scale className="h-5 w-5 text-brand-600" />
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    候选人横向对比矩阵（{compareCandidates.length} 人 · {activeJd?.title || ''}）
                  </h3>
                  <p className="text-xs text-slate-500">同屏对比五维校准得分、技能命中与风险项，辅助用人经理快速拍板</p>
                </div>
              </div>
              <button
                type="button"
                aria-label="关闭对比弹窗"
                title="关闭对比弹窗 (Esc)"
                onClick={() => setShowCompareModal(false)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="max-h-[calc(88vh-76px)] overflow-auto p-6">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200">
                    <th className="w-36 py-3 pr-3 font-semibold text-slate-500">对比维度</th>
                    {compareCandidates.map((c) => (
                      <th key={c.id} className="px-3 py-3 align-top">
                        <div className="flex items-center gap-2.5">
                          <ScoreRing score={c.overall_score} size={44} />
                          <div>
                            <p className="text-sm font-bold text-slate-900">{c.name}</p>
                            <p className="text-[11px] font-normal text-slate-500">
                              {c.years_experience > 0 ? `${c.years_experience}年` : '年限待核实'} · {c.education_level || '学历待核实'}
                            </p>
                          </div>
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="py-3 pr-3 font-semibold text-slate-600">AI 建议 / HR 校准</td>
                    {compareCandidates.map((c) => (
                      <td key={c.id} className="px-3 py-3">
                        <span
                          className={`inline-block rounded-md px-2 py-0.5 font-semibold ${
                            c.evaluation.should_advance ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
                          }`}
                        >
                          {c.recommendation}
                        </span>
                        {c.hr_calibrated_score !== null && c.hr_calibrated_score !== undefined && (
                          <p className="mt-1 text-[11px] font-semibold text-violet-700">
                            HR 校准分：{c.hr_calibrated_score.toFixed(1)} / 10
                          </p>
                        )}
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="py-3 pr-3 font-semibold text-slate-600">原文核验 / 相关度</td>
                    {compareCandidates.map((c) => (
                      <td key={c.id} className="px-3 py-3 text-slate-700">
                        原文核验 <strong>{Math.round(c.grounding_rate * 100)}%</strong> · 契合度{' '}
                        <strong>{c.semantic_similarity}%</strong>
                      </td>
                    ))}
                  </tr>
                  {(compareCandidates[0]?.evaluation.dimensions || []).map((dimRef) => {
                    const scores = compareCandidates.map(
                      (c) => c.evaluation.dimensions?.find((dimension) => dimension.dimension === dimRef.dimension)?.score ?? 0,
                    );
                    const best = Math.max(...scores);
                    return (
                      <tr key={dimRef.dimension}>
                        <td className="py-3 pr-3 font-semibold text-slate-600">{dimRef.dimension}</td>
                        {compareCandidates.map((c) => {
                          const dim = c.evaluation.dimensions?.find((dimension) => dimension.dimension === dimRef.dimension);
                          const s = dim?.score ?? 0;
                          const isTop = s === best && best > 0;
                          return (
                            <td key={c.id} className="px-3 py-3">
                              <span
                                className={`inline-block rounded px-2 py-0.5 font-bold tabular-nums ${
                                  isTop ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-100 text-slate-700'
                                }`}
                              >
                                {s.toFixed(1)} / 10 {isTop ? '★' : ''}
                              </span>
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                  <tr>
                    <td className="py-3 pr-3 font-semibold text-slate-600">核心命中技能</td>
                    {compareCandidates.map((c) => (
                      <td key={c.id} className="px-3 py-3">
                        <div className="flex flex-wrap gap-1">
                          {(c.evaluation.matched_skills || []).slice(0, 6).map((sk) => (
                            <span key={sk} className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] text-emerald-700">
                              {sk}
                            </span>
                          ))}
                        </div>
                      </td>
                    ))}
                  </tr>
                  <tr>
                    <td className="py-3 pr-3 font-semibold text-slate-600">RedFlag 风险项</td>
                    {compareCandidates.map((c) => (
                      <td key={c.id} className="px-3 py-3 text-slate-600">
                        {(c.evaluation.red_flags || []).length === 0 ? (
                          <span className="text-emerald-600">无显著风险</span>
                        ) : (
                          <ul className="space-y-1">
                            {c.evaluation.red_flags.slice(0, 2).map((rf, i) => (
                              <li key={i} className="text-[11px]">
                                • [{rf.severity.toUpperCase()}] {rf.category}
                              </li>
                            ))}
                          </ul>
                        )}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* New / Edit JD Modal */}
      {showNewJdModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-xs">
          <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl bg-white p-6 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-slate-900">
                {editingJdId ? '查看 / 编辑岗位描述（JD）' : '新建 / 上传岗位描述（JD）'}
              </h3>
              <button
                type="button"
                aria-label="关闭岗位编辑弹窗"
                onClick={() => {
                  setShowNewJdModal(false);
                  setEditingJdId(null);
                }}
                className="text-xs text-slate-400 hover:text-slate-700"
              >
                关闭 ✕
              </button>
            </div>
            {!editingJdId && (
              <div className="mt-4 flex items-center justify-between rounded-xl border border-dashed border-brand-200 bg-brand-50/40 px-4 py-3">
                <span className="text-xs text-brand-800">支持直接上传 PDF / Word / TXT 格式 JD 文档自动提取</span>
                <input
                  ref={jdFileInputRef}
                  type="file"
                  accept=".pdf,.docx,.txt,.md"
                  className="hidden"
                  onChange={(e) => handleUploadJdFile(e.target.files)}
                />
                <button
                  type="button"
                  onClick={() => jdFileInputRef.current?.click()}
                  disabled={creatingJd}
                  className="rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-brand-700 shadow-sm ring-1 ring-brand-200 hover:bg-brand-50"
                >
                  选择 JD 文件上传
                </button>
              </div>
            )}

            <form onSubmit={handleCreateOrUpdateJD} className="mt-4 space-y-3">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-600">岗位名称（可选，AI 自动提取）</label>
                  <input
                    value={jdTitle}
                    onChange={(e) => setJdTitle(e.target.value)}
                    placeholder="如：高级 AI Agent 工程师"
                    className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-brand-400"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-600">所属部门</label>
                  <input
                    value={jdDept}
                    onChange={(e) => setJdDept(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-brand-400"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">完整岗位描述（JD 原文）</label>
                <textarea
                  rows={6}
                  value={jdText}
                  onChange={(e) => setJdText(e.target.value)}
                  placeholder="请粘贴岗位职责、任职要求与加分项..."
                  className="w-full rounded-xl border border-slate-200 p-3 text-sm outline-none focus:border-brand-400"
                />
              </div>

              {/* Optional Per-JD Persistent Hard Criteria Configuration */}
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-800">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-brand-600" />
                    岗位硬性初筛门槛（可选，后续可随时调整）
                  </span>
                  <span className="text-[11px] text-slate-400">
                    上传 JD 文件也会自动沿用这里设置的硬门槛
                  </span>
                </div>
                <div className="mt-2.5 grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">最低工作年限</label>
                    <select
                      value={jdHfMinYears}
                      onChange={(e) => setJdHfMinYears(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    >
                      <option value="">不限年限</option>
                      <option value="1">≥ 1 年</option>
                      <option value="2">≥ 2 年</option>
                      <option value="3">≥ 3 年</option>
                      <option value="5">≥ 5 年</option>
                      <option value="8">≥ 8 年</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">最低学历</label>
                    <select
                      value={jdHfMinEdu}
                      onChange={(e) => setJdHfMinEdu(e.target.value as any)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    >
                      <option value="any">不限学历</option>
                      <option value="college">大专及以上</option>
                      <option value="bachelor">本科及以上</option>
                      <option value="master">硕士及以上</option>
                      <option value="phd">仅博士</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">院校层次</label>
                    <select
                      value={jdHfSchoolTier}
                      onChange={(e) => setJdHfSchoolTier(e.target.value as any)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    >
                      <option value="any">不限院校</option>
                      <option value="985">仅 985 院校</option>
                      <option value="211">985 / 211 院校</option>
                      <option value="top_global">985 / 211 / 海外名校</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">必备硬技能（逗号分隔）</label>
                    <input
                      value={jdHfSkills}
                      onChange={(e) => setJdHfSkills(e.target.value)}
                      placeholder="如 Python, LangGraph"
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">最低 AI 匹配分</label>
                    <select
                      value={jdHfMinScore}
                      onChange={(e) => setJdHfMinScore(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    >
                      <option value="">不限分数</option>
                      <option value="6">≥ 6.0 / 10</option>
                      <option value="6.5">≥ 6.5 / 10</option>
                      <option value="7">≥ 7.0 / 10</option>
                      <option value="7.5">≥ 7.5 / 10</option>
                      <option value="8">≥ 8.0 / 10</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-semibold text-slate-500">所在 / 意向城市</label>
                    <input
                      value={jdHfLocation}
                      onChange={(e) => setJdHfLocation(e.target.value)}
                      placeholder="如 杭州 / 北京"
                      className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
                    />
                  </div>
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => {
                    setShowNewJdModal(false);
                    setEditingJdId(null);
                  }}
                  className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={creatingJd}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
                >
                  {creatingJd && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  {editingJdId ? '保存修改并刷新基线' : 'AI 结构化解析并保存'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Original Resume Preview Modal (Full Raw Text + PDF/DOCX Viewer) */}
      {resumeDrawerOpen && activeCandidate && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-xs">
          <div className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl bg-white shadow-2xl">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-6 py-4">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  简历原文与原件核查 · {activeCandidate.name}
                </h3>
                <p className="text-xs text-slate-500">
                  来源文件：{activeCandidate.source_filename || '手动导入'} · 对照原始文本核验项目细节与时间线
                </p>
              </div>
              <div className="flex items-center gap-2">
                {resumeOriginalUrl && (
                  <a
                    href={resumeOriginalUrl}
                    download={activeCandidate.source_filename || `${activeCandidate.name}_简历`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    下载 / 新窗口打开原件
                  </a>
                )}
                <button
                  type="button"
                  aria-label="关闭简历原文弹窗"
                  onClick={() => setResumeDrawerOpen(false)}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-slate-50/70 px-6 py-2.5">
              <div className="flex gap-1 rounded-lg bg-slate-200/70 p-0.5 text-xs font-semibold">
                <button
                  type="button"
                  onClick={() => setResumePreviewTab('text')}
                  className={`rounded-md px-3 py-1 transition ${
                    resumePreviewTab === 'text' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  提取全文对照
                </button>
                {resumeOriginalUrl && resumeOriginalType.includes('pdf') && (
                  <button
                    type="button"
                    onClick={() => setResumePreviewTab('file')}
                    className={`rounded-md px-3 py-1 transition ${
                      resumePreviewTab === 'file' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                    }`}
                  >
                    原版 PDF 预览
                  </button>
                )}
              </div>
              {resumePreviewTab === 'text' && (
                <div className="relative min-w-[200px]">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    value={resumeSearchTerm}
                    onChange={(e) => setResumeSearchTerm(e.target.value)}
                    placeholder="在简历原文中关键词高亮定位..."
                    className="w-full rounded-lg border border-slate-200 bg-white py-1 pl-8 pr-2.5 text-xs outline-none focus:border-brand-400"
                  />
                </div>
              )}
            </div>

            <div className="flex-1 overflow-auto p-6">
              {loadingResumePreview ? (
                <div className="flex items-center justify-center py-16 text-xs text-slate-500">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-brand-500" />
                  正在加载简历原文...
                </div>
              ) : resumePreviewTab === 'file' && resumeOriginalUrl ? (
                <iframe
                  src={resumeOriginalUrl}
                  title={`${activeCandidate.name} 原版简历`}
                  className="h-[65vh] w-full rounded-xl border border-slate-200"
                />
              ) : (
                <pre className="whitespace-pre-wrap break-words rounded-xl border border-slate-200 bg-slate-50/70 p-4 font-sans text-xs leading-relaxed text-slate-700">
                  {resumeSearchTerm.trim()
                    ? resumeRawText
                        .split(new RegExp(`(${resumeSearchTerm.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi'))
                        .map((chunk, i) =>
                          chunk.toLowerCase() === resumeSearchTerm.trim().toLowerCase() ? (
                            <mark key={i} className="rounded bg-amber-200 px-0.5 font-semibold text-slate-900">
                              {chunk}
                            </mark>
                          ) : (
                            <React.Fragment key={i}>{chunk}</React.Fragment>
                          ),
                        )
                    : resumeRawText}
                </pre>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Safe Delete Candidate Confirmation Modal */}
      {confirmDeleteCandidate && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-xs">
          <div className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">确认移除候选人「{confirmDeleteCandidate.name}」？</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                  移除后将同步删除该候选人的匹配评估报告、定制面试题库、HR 校准反馈及关联的模拟面试记录，且无法撤销。
                </p>
                {confirmDeleteCandidate.source_filename && (
                  <p className="mt-1 text-[11px] text-slate-400">来源文件：{confirmDeleteCandidate.source_filename}</p>
                )}
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDeleteCandidate(null)}
                disabled={deletingCandidate}
                className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                取消
              </button>
              <button
                type="button"
                onClick={handleConfirmDeleteCandidate}
                disabled={deletingCandidate}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {deletingCandidate && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                确认永久移除
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Safe Delete JD Confirmation Modal */}
      {confirmDeleteJd && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-xs">
          <div className="w-full max-w-md rounded-2xl bg-white p-6 shadow-2xl">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">确认删除岗位「{confirmDeleteJd.title}」？</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                  删除该岗位将一并清理其下属的 <strong>{confirmDeleteJd.candidate_count} 份候选人评估记录</strong>、模拟面试记录与岗位飞轮反馈，且无法撤销。
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDeleteJd(null)}
                disabled={deletingJd}
                className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                取消
              </button>
              <button
                type="button"
                onClick={handleConfirmDeleteJd}
                disabled={deletingJd}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {deletingJd && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                确认删除岗位
              </button>
            </div>
          </div>
        </div>
      )}
      {/* Hard-Filter One-Click Reject / Talent Pool Confirmation Modal */}
      {showHardRejectModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4 backdrop-blur-xs"
          onClick={() => !executingHardAction && setShowHardRejectModal(false)}
        >
          <div
            className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  确认一键处理未达硬性条件候选人（{actionableHardFailedItems.length} 人）
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  系统已自动保护已录用 / 已淘汰候选人，以下候选人将同步更新状态并原地回写飞书多维表格：
                </p>
              </div>
              <button
                type="button"
                onClick={() => !executingHardAction && setShowHardRejectModal(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="mt-3 max-h-64 space-y-2 overflow-y-auto rounded-xl border border-slate-200/80 bg-slate-50/60 p-3">
              {actionableHardFailedItems.map((it) => (
                <div key={it.id} className="rounded-lg bg-white p-2.5 text-xs ring-1 ring-slate-200/70">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-slate-900">
                      {it.name}
                      <span className="ml-1.5 font-normal text-slate-500">
                        {it.years_experience}年 · {it.education_level}
                        {it.school_name ? ` · ${it.school_name}` : ''}
                      </span>
                    </span>
                    <span className="font-semibold tabular-nums text-slate-600">{it.overall_score.toFixed(1)}/10</span>
                  </div>
                  <p className="mt-1 text-[11px] text-rose-700">{it.failed_reasons.join('；')}</p>
                </div>
              ))}
            </div>
            <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                disabled={Boolean(executingHardAction)}
                onClick={() => setShowHardRejectModal(false)}
                className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
              >
                取消
              </button>
              <button
                type="button"
                disabled={Boolean(executingHardAction)}
                onClick={() => handleExecuteHardAction('talent_pool')}
                className="inline-flex items-center gap-1.5 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
              >
                {executingHardAction === 'talent_pool' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                改为批量转入人才库
              </button>
              <button
                type="button"
                disabled={Boolean(executingHardAction)}
                onClick={() => handleExecuteHardAction('reject')}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {executingHardAction === 'reject' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                确认一键淘汰并同步飞书
              </button>
            </div>
          </div>
        </div>
      )}
      <ScheduleMeetingModal
        candidate={meetingTarget}
        jdTitle={activeJd?.title}
        onClose={() => setMeetingTarget(null)}
        onBooked={onRefresh}
        onToast={onToast}
      />
      <AiInviteModal
        candidate={aiInviteTarget}
        jdTitle={activeJd?.title}
        onClose={() => setAiInviteTarget(null)}
        onCreated={onRefresh}
        onToast={onToast}
      />
    </div>
  );
}
