import React, { useEffect, useRef, useState } from 'react';
import {
  Volume2,
  VolumeX,
  Send,
  Play,
  StopCircle,
  Sparkles,
  UserCheck,
  AlertCircle,
  CheckCircle2,
  Upload,
  Loader2,
  ArrowRight,
  MessageSquare,
  Download,
  ExternalLink,
  FileText,
  ChevronDown,
  ChevronUp,
  Link2,
  Copy,
  Check,
  RefreshCw,
  Eye,
} from 'lucide-react';
import { api } from '../api';
import type {
  CandidateItem,
  InterviewSessionItem,
  InterviewerPersona,
  JobDescriptionItem,
} from '../types';
import { CompetencyRadar, ScoreRing } from '../components/ScoreBadge';

interface Props {
  jds: JobDescriptionItem[];
  candidates: CandidateItem[];
  personas: InterviewerPersona[];
  sessions: InterviewSessionItem[];
  preselectedCandidate: CandidateItem | null;
  onRefresh: () => Promise<void>;
  onGoFeishu: () => void;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

function buildEffectiveInviteUrl(session: InterviewSessionItem | null): string {
  if (!session) return '';
  if (session.invite_url && session.invite_url.startsWith('http')) {
    return session.invite_url;
  }
  if (session.invite_token && typeof window !== 'undefined') {
    return `${window.location.origin}/?invite=${session.invite_token}`;
  }
  return '';
}

export function InterviewView({
  jds,
  candidates,
  personas,
  sessions,
  preselectedCandidate,
  onRefresh,
  onGoFeishu,
  onToast,
}: Props) {
  const [setupMode, setSetupMode] = useState<'existing' | 'upload'>('existing');
  const [selectedCandidateId, setSelectedCandidateId] = useState(
    preselectedCandidate?.id || candidates[0]?.id || '',
  );
  const [selectedPersonaId, setSelectedPersonaId] = useState<string>('warm_hr');
  const [maxTurns, setMaxTurns] = useState(11);

  // Standalone Scenario 2 upload fields
  const [quickJdText, setQuickJdText] = useState('');
  const [quickJdFile, setQuickJdFile] = useState<File | null>(null);
  const [quickResumeFile, setQuickResumeFile] = useState<File | null>(null);
  const [customFocusText, setCustomFocusText] = useState('');
  const [customFocusStage, setCustomFocusStage] = useState<'project_probe' | 'jd_skill' | 'closing_fit'>('jd_skill');
  const [customFocusAuthor, setCustomFocusAuthor] = useState('技术面试官');

  const [activeSession, setActiveSession] = useState<InterviewSessionItem | null>(
    sessions[0] || null,
  );
  const [justCreatedId, setJustCreatedId] = useState<string>('');
  const [starting, setStarting] = useState(false);
  const [refreshingSession, setRefreshingSession] = useState(false);
  const [ending, setEnding] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [pushingFeishu, setPushingFeishu] = useState(false);
  const [exportingTranscript, setExportingTranscript] = useState(false);
  const [creatingTranscriptDoc, setCreatingTranscriptDoc] = useState(false);
  const [generatingRound2, setGeneratingRound2] = useState(false);
  const [showRound2Questions, setShowRound2Questions] = useState(true);
  const [showFullTranscript, setShowFullTranscript] = useState(false);
  const [copiedField, setCopiedField] = useState<'' | 'url' | 'script'>('');

  const hasCompleteInterviewReport =
    !activeSession?.report?.coverage_status || activeSession.report.coverage_status === 'complete';
  const interviewReportNeedsEvidence =
    Boolean(activeSession?.report?.coverage_status) && !hasCompleteInterviewReport;

  // Read-only TTS playback for HR review
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ttsAbortRef = useRef<AbortController | null>(null);
  const speakTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (preselectedCandidate) {
      setSelectedCandidateId(preselectedCandidate.id);
      setSetupMode('existing');
      setActiveSession(null);
      setJustCreatedId('');
    }
  }, [preselectedCandidate]);

  useEffect(() => {
    if (!selectedCandidateId && candidates.length > 0) {
      setSelectedCandidateId(candidates[0].id);
    }
  }, [candidates, selectedCandidateId]);

  // Keep activeSession synced with latest sessions list when parent refreshes
  useEffect(() => {
    if (!activeSession) return;
    const latest = sessions.find((s) => s.id === activeSession.id);
    if (latest && (latest.current_turn !== activeSession.current_turn || latest.status !== activeSession.status || latest.transcript.length !== activeSession.transcript.length)) {
      setActiveSession(latest);
    }
  }, [sessions]);

  const stopSpeaking = () => {
    if (speakTimerRef.current !== null) {
      window.clearTimeout(speakTimerRef.current);
      speakTimerRef.current = null;
    }
    if (ttsAbortRef.current) {
      ttsAbortRef.current.abort();
      ttsAbortRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = '';
      audioRef.current = null;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  };

  useEffect(() => {
    return () => {
      stopSpeaking();
    };
  }, []);

  const speakText = async (text: string, personaId: string) => {
    if (!ttsEnabled || !text.trim()) return;
    stopSpeaking();
    setIsSpeaking(true);

    const estimatedMs = Math.min(35000, Math.max(8000, text.length * 260));
    speakTimerRef.current = window.setTimeout(() => {
      setIsSpeaking(false);
      speakTimerRef.current = null;
    }, estimatedMs);

    const controller = new AbortController();
    ttsAbortRef.current = controller;

    const blob = await api.synthesizeTTS(text, personaId, controller.signal);
    if (controller.signal.aborted) return;
    if (blob) {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audioRef.current = audio;
      const cleanup = () => {
        if (speakTimerRef.current !== null) {
          window.clearTimeout(speakTimerRef.current);
          speakTimerRef.current = null;
        }
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
      };
      audio.onended = cleanup;
      audio.onerror = cleanup;
      try {
        await audio.play();
        return;
      } catch {
        URL.revokeObjectURL(url);
      }
    }

    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = 'zh-CN';
      utter.rate = 1.05;
      utter.onend = () => stopSpeaking();
      utter.onerror = () => stopSpeaking();
      window.speechSynthesis.speak(utter);
    } else {
      stopSpeaking();
    }
  };

  const copyToClipboard = async (text: string, field: 'url' | 'script', label: string) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      onToast(`已复制${label}`, 'success');
      window.setTimeout(() => setCopiedField(''), 2000);
    } catch {
      onToast('复制失败，请手动选中文本复制', 'error');
    }
  };

  const handleCreateInterviewLink = async () => {
    setStarting(true);
    try {
      let res;
      if (setupMode === 'existing') {
        const cand = candidates.find((c) => c.id === selectedCandidateId);
        if (!cand) {
          onToast('请先选择一位候选人（或切换到「独立上传 JD + 简历」）', 'error');
          return;
        }
        // If HR/Tech typed special focus content or must-ask questions, persist them first so the AI interviewer weaves them in!
        const focusLines = customFocusText
          .split('\n')
          .map((line) => line.trim())
          .filter((line) => line.length >= 4);
        for (const qLine of focusLines) {
          await api.addCustomCandidateQuestion(cand.id, {
            question: qLine,
            stage: customFocusStage,
            added_by: customFocusAuthor.trim() || '技术面试官',
            difficulty: '进阶',
            must_ask: true,
            sync_feishu_doc: false,
          });
        }
        res = await api.startInterview({
          jd_id: cand.jd_id,
          candidate_id: cand.id,
          persona_id: selectedPersonaId,
          max_turns: maxTurns,
        });
      } else {
        if (!quickResumeFile) {
          onToast('请上传一份候选人简历（PDF / Word）', 'error');
          return;
        }
        if (!quickJdFile && quickJdText.trim().length < 20) {
          onToast('请上传 JD 文件或粘贴至少 20 字岗位描述', 'error');
          return;
        }
        res = await api.quickUploadStartInterview({
          jdText: quickJdText,
          jdFile: quickJdFile,
          resumeFile: quickResumeFile,
          personaId: selectedPersonaId,
          maxTurns,
        });
      }

      setActiveSession(res.session);
      setJustCreatedId(res.session.id);
      setCustomFocusText('');
      await onRefresh();
      onToast(`已为「${res.session.candidate_name}」生成专属 AI 面试链接，可直接发给候选人！`, 'success');
    } catch (err: any) {
      onToast(err.message || '生成 AI 面试链接失败', 'error');
    } finally {
      setStarting(false);
    }
  };

  const handleRefreshActiveSession = async () => {
    if (!activeSession || refreshingSession) return;
    setRefreshingSession(true);
    try {
      const res = await api.getInterviewSession(activeSession.id);
      setActiveSession(res.session);
      await onRefresh();
      onToast('已同步最新面试进度与对话记录', 'info');
    } catch (err: any) {
      onToast(err.message || '刷新面试记录失败', 'error');
    } finally {
      setRefreshingSession(false);
    }
  };

  const handleEndEarly = async () => {
    if (!activeSession || ending) return;
    setEnding(true);
    stopSpeaking();
    try {
      const res = await api.endInterview(activeSession.id);
      setActiveSession(res.session);
      await onRefresh();
      onToast('面试已结束，实时评估报告生成完成！', 'success');
    } catch (err: any) {
      onToast(err.message || '结束面试失败', 'error');
    } finally {
      setEnding(false);
    }
  };

  const handleResumeIncomplete = async () => {
    if (!activeSession || resuming) return;
    setResuming(true);
    try {
      const res = await api.resumeInterview(activeSession.id);
      setActiveSession(res.session);
      await onRefresh();
      onToast('已重新开放本场 AI 面试链接，候选人可继续打开链接补充问答！', 'success');
    } catch (err: any) {
      onToast(err.message || '重新开放面试失败', 'error');
    } finally {
      setResuming(false);
    }
  };

  const handlePushReportToFeishu = async () => {
    if (!activeSession) return;
    setPushingFeishu(true);
    try {
      const res = await api.pushInterviewCard(activeSession.candidate_id, activeSession.id, true);
      await onRefresh();
      onToast(
        res.mode === 'live'
          ? '面试评估报告卡片已真实推送至飞书，并同步多维表格！'
          : '面试评估报告卡片已推送至飞书审批中心并同步多维表格！',
        'success',
      );
    } catch (err: any) {
      onToast(err.message, 'error');
    } finally {
      setPushingFeishu(false);
    }
  };

  const handleExportTranscriptMd = async () => {
    if (!activeSession || exportingTranscript) return;
    setExportingTranscript(true);
    try {
      await api.exportInterviewTranscriptMarkdown(activeSession.id, activeSession.candidate_name);
      onToast(`已导出「${activeSession.candidate_name}_AI初面完整文字稿.md」`, 'success');
    } catch (err: any) {
      onToast(err.message || '导出面试文字稿失败', 'error');
    } finally {
      setExportingTranscript(false);
    }
  };

  const handleCreateTranscriptDoc = async () => {
    if (!activeSession || creatingTranscriptDoc) return;
    setCreatingTranscriptDoc(true);
    try {
      const res = await api.createInterviewTranscriptFeishuDoc(activeSession.id);
      if (res.session) setActiveSession(res.session);
      await onRefresh();
      onToast(
        res.doc_url
          ? '已生成飞书云文档《AI初面完整文字稿》并同步多维表格！'
          : res.detail || '已生成完整面试文字稿记录',
        res.ok ? 'success' : 'error',
      );
    } catch (err: any) {
      onToast(err.message || '生成飞书文字稿云文档失败', 'error');
    } finally {
      setCreatingTranscriptDoc(false);
    }
  };

  const handleGenerateRound2Questions = async () => {
    if (!activeSession || generatingRound2) return;
    setGeneratingRound2(true);
    try {
      const res = await api.generateSecondRoundQuestions(activeSession.id);
      if (res.session) setActiveSession(res.session);
      setShowRound2Questions(true);
      await onRefresh();
      onToast(`已基于一轮 AI 初面表现定向生成 ${res.question_count} 道真人复试推荐题！`, 'success');
    } catch (err: any) {
      onToast(err.message || '生成复试推荐题失败', 'error');
    } finally {
      setGeneratingRound2(false);
    }
  };

  const currentPersona =
    personas.find((p) => p.id === (activeSession?.persona_id || selectedPersonaId)) || personas[0];
  const activeInviteUrl = buildEffectiveInviteUrl(activeSession);
  const activeInviteScript =
    activeSession?.invitation_text ||
    (activeInviteUrl && activeSession
      ? `【AI 初面邀请】${activeSession.candidate_name} 您好！诚邀您参加线上 AI 初面（由 ${activeSession.persona_name} 主持，共 ${activeSession.max_turns} 轮，支持语音或文字作答）。专属链接：${activeInviteUrl}`
      : '');

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Left Rail: Sessions History & New Interview Link Launcher */}
      <div className="space-y-4 xl:col-span-3">
        <button
          onClick={() => {
            stopSpeaking();
            setActiveSession(null);
            setJustCreatedId('');
          }}
          className="flex w-full items-center justify-center gap-2 rounded-2xl bg-brand-500 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600"
        >
          <Link2 className="h-4 w-4" />
          开启新一场 AI 面试（生成链接）
        </button>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-soft">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            历史面试记录（{sessions.length}）
          </h3>
          {sessions.length === 0 ? (
            <p className="mt-4 text-center text-xs text-slate-400">暂无面试记录，点击上方按钮即可生成候选人专属 AI 面试链接</p>
          ) : (
            <div className="mt-3 space-y-2">
              {sessions.map((s) => {
                const selected = activeSession?.id === s.id;
                return (
                  <button
                    key={s.id}
                    onClick={() => {
                      stopSpeaking();
                      setActiveSession(s);
                      if (s.id !== justCreatedId) setJustCreatedId('');
                    }}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      selected
                        ? 'border-brand-400 bg-brand-50/40 ring-1 ring-brand-200'
                        : 'border-slate-100 bg-slate-50/60 hover:border-slate-200 hover:bg-white'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-bold text-slate-900">{s.candidate_name}</span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          s.status === 'completed'
                            ? 'bg-emerald-50 text-emerald-700'
                            : 'bg-violet-50 text-violet-700'
                        }`}
                      >
                        {s.status === 'completed'
                          ? (s.report?.coverage_status === 'complete' || !s.report?.coverage_status
                              ? `${s.overall_score.toFixed(1)}/10`
                              : '待补充证据')
                          : `第${s.current_turn}/${s.max_turns}轮`}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-[11px] text-slate-500">{s.persona_name}</p>
                    <div className="mt-0.5 flex items-center justify-between gap-2 text-[10px] text-slate-400">
                      <span className="min-w-0 truncate" title={s.jd_title || jds.find((j) => j.id === s.jd_id)?.title || ''}>
                        {s.jd_title || jds.find((j) => j.id === s.jd_id)?.title || '未关联岗位'}
                      </span>
                      {s.created_at && (
                        <span className="shrink-0 font-mono">
                          {new Date(s.created_at).toLocaleString('zh-CN', {
                            month: '2-digit',
                            day: '2-digit',
                            hour: '2-digit',
                            minute: '2-digit',
                            hour12: false,
                          })}
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Main Stage: Either Setup Studio (Generate Invite Link) OR Read-Only History & Report Viewer */}
      <div className="xl:col-span-9">
        {!activeSession ? (
          <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
              <div>
                <h2 className="text-lg font-bold text-slate-900">发起新一场 AI 初面 · 生成候选人专属链接</h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  按五段式（自我介绍 → 项目介绍 → 动态项目追问 → 真题库 RAG 技术问答 → 开放问答）实时自适应追问，并可补充 HR/技术官特别想问的内容
                </p>
              </div>
              <div className="flex rounded-xl bg-slate-100 p-1 text-xs font-medium">
                <button
                  onClick={() => setSetupMode('existing')}
                  className={`rounded-lg px-3 py-1.5 transition ${
                    setupMode === 'existing' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  从候选人库选择
                </button>
                <button
                  onClick={() => setSetupMode('upload')}
                  className={`rounded-lg px-3 py-1.5 transition ${
                    setupMode === 'upload' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  独立上传 JD + 简历
                </button>
              </div>
            </div>

            {/* Step 1: Candidate & JD Selection */}
            <div className="mt-5 space-y-4">
              {setupMode === 'existing' ? (
                <div>
                  <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                    1. 选择要发起 AI 初面的候选人（根据简历与 JD 动态追问 + 检索真题 RAG 题库）
                  </label>
                  <select
                    value={selectedCandidateId}
                    onChange={(e) => setSelectedCandidateId(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm font-medium text-slate-800 outline-none focus:border-brand-400 focus:bg-white"
                  >
                    {candidates.length === 0 && (
                      <option value="">暂无候选人（可先去总览加载演示包，或切换「独立上传 JD + 简历」）</option>
                    )}
                    {candidates.map((c) => {
                      const jd = jds.find((j) => j.id === c.jd_id);
                      return (
                        <option key={c.id} value={c.id}>
                          {c.name}（初筛 {c.overall_score.toFixed(1)}/10 · {c.recommendation}） — 岗位：{jd?.title || c.jd_id}
                        </option>
                      );
                    })}
                  </select>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50/50 p-4">
                    <label className="block text-xs font-semibold text-slate-700">上传或粘贴岗位 JD</label>
                    <input
                      type="file"
                      accept=".pdf,.docx,.txt,.md"
                      onChange={(e) => setQuickJdFile(e.target.files?.[0] || null)}
                      className="block w-full text-xs text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-brand-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-brand-700"
                    />
                    <textarea
                      rows={4}
                      value={quickJdText}
                      onChange={(e) => setQuickJdText(e.target.value)}
                      placeholder="或者直接粘贴岗位描述（JD）..."
                      className="w-full rounded-lg border border-slate-200 bg-white p-2.5 text-xs outline-none focus:border-brand-400"
                    />
                  </div>
                  <div className="flex flex-col justify-between rounded-xl border border-dashed border-brand-200 bg-brand-50/30 p-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700">
                        上传候选人简历（PDF / Word）
                      </label>
                      <p className="mt-1 text-[11px] text-slate-500">
                        系统将自动解析简历并生成五段式题本，随后直接返回候选人专属免登录 AI 初面链接。
                      </p>
                    </div>
                    <label className="mt-4 flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-brand-200 bg-white py-6 text-xs font-semibold text-brand-700 hover:bg-brand-50">
                      <Upload className="h-4 w-4" />
                      {quickResumeFile ? `已选：${quickResumeFile.name}` : '点击选择 PDF / Word 简历'}
                      <input
                        type="file"
                        accept=".pdf,.docx,.txt,.md"
                        className="hidden"
                        onChange={(e) => setQuickResumeFile(e.target.files?.[0] || null)}
                      />
                    </label>
                  </div>
                </div>
              )}

              {/* Step 2: Persona Selector */}
              <div>
                <label className="mb-2 block text-xs font-semibold text-slate-700">
                  2. 选择 AI 面试官性格人设与音色（Edge Neural TTS）
                </label>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {personas.map((p, idx) => {
                    const active = selectedPersonaId === p.id;
                    const isFeaturedFullRow = personas.length % 2 === 1 && idx === personas.length - 1;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => setSelectedPersonaId(p.id)}
                        className={`rounded-2xl border p-4 text-left transition ${
                          isFeaturedFullRow ? 'sm:col-span-2' : ''
                        } ${
                          active
                            ? 'border-brand-500 bg-brand-50/40 ring-2 ring-brand-100'
                            : 'border-slate-200 bg-white hover:border-slate-300'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2.5">
                            <span
                              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-sm font-bold text-white shadow-sm"
                              style={{ backgroundColor: p.avatar_accent }}
                            >
                              {p.name.slice(0, 1)}
                            </span>
                            <div className="min-w-0">
                              <p className="truncate text-sm font-bold text-slate-900">{p.name}</p>
                              <p className="truncate text-[11px] text-slate-500">{p.title}</p>
                            </div>
                          </div>
                          <span className="shrink-0 whitespace-nowrap rounded-full bg-slate-900 px-2.5 py-0.5 text-[10px] font-semibold text-white">
                            {p.badge}
                          </span>
                        </div>
                        <p className="mt-2.5 text-xs leading-relaxed text-slate-600">{p.style_summary}</p>
                        <div className="mt-2.5 flex flex-wrap gap-1">
                          {p.focus_areas.map((f) => (
                            <span key={f} className="rounded bg-white px-2 py-0.5 text-[10px] text-slate-600 ring-1 ring-slate-200">
                              {f}
                            </span>
                          ))}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Optional HR / Tech Special Focus Questions */}
              {setupMode === 'existing' && (
                <div className="rounded-2xl border border-amber-200/80 bg-amber-50/40 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label className="text-xs font-semibold text-amber-900">
                      3. HR / 技术官特别想问的内容或问题（选填 · 每行一条，AI 面试官会自然融入对话发问）
                    </label>
                    <div className="flex items-center gap-2 text-[11px]">
                      <select
                        value={customFocusStage}
                        onChange={(e) => setCustomFocusStage(e.target.value as any)}
                        className="rounded-lg border border-amber-200 bg-white px-2 py-1 text-slate-700 outline-none focus:border-brand-400"
                      >
                        <option value="project_probe">融入：项目追问阶段</option>
                        <option value="jd_skill">融入：技术问答阶段</option>
                        <option value="closing_fit">融入：开放问答阶段</option>
                      </select>
                      <input
                        type="text"
                        value={customFocusAuthor}
                        onChange={(e) => setCustomFocusAuthor(e.target.value)}
                        placeholder="提问人（如技术主管）"
                        className="w-28 rounded-lg border border-amber-200 bg-white px-2 py-1 text-slate-700 outline-none focus:border-brand-400"
                      />
                    </div>
                  </div>
                  <textarea
                    rows={2}
                    value={customFocusText}
                    onChange={(e) => setCustomFocusText(e.target.value)}
                    placeholder="例如：重点了解候选人在多 Agent 工具调用超时与幂等重试方面的实战经验；或者确认期望薪资与最快到岗时间（留空则完全按五段式动态追问 + 真题 RAG 进行）"
                    className="mt-2 w-full rounded-xl border border-amber-200/80 bg-white px-3 py-2 text-xs text-slate-800 outline-none focus:border-brand-400"
                  />
                </div>
              )}

              {/* Step 4: Turn depth + Generate Link */}
              <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl bg-slate-50 p-4">
                <div className="flex flex-wrap items-center gap-4">
                  <label className="text-xs font-semibold text-slate-700">
                    规划对话轮次：<span className="text-brand-600">{maxTurns} 轮</span>
                    <span className="ml-1.5 font-normal text-slate-500">
                      {(() => {
                        const bp =
                          maxTurns === 11
                            ? { probes: 4, skills: 4, fit: 1 }
                            : maxTurns === 10
                              ? { probes: 3, skills: 4, fit: 1 }
                              : maxTurns === 12
                                ? { probes: 4, skills: 5, fit: 1 }
                                : maxTurns >= 13
                                  ? {
                                      probes: 4 + Math.floor((maxTurns - 12) / 2),
                                      skills: 5 + (maxTurns - 12 - Math.floor((maxTurns - 12) / 2)),
                                      fit: 1,
                                    }
                                  : maxTurns === 9
                                    ? { probes: 3, skills: 3, fit: 1 }
                                    : maxTurns === 8
                                      ? { probes: 2, skills: 3, fit: 1 }
                                      : maxTurns === 7
                                        ? { probes: 2, skills: 2, fit: 1 }
                                        : maxTurns === 6
                                          ? { probes: 2, skills: 1, fit: 1 }
                                          : maxTurns === 5
                                            ? { probes: 1, skills: 1, fit: 1 }
                                            : { probes: 1, skills: 1, fit: 0 };
                        return `（1 自我介绍 → 1 最近项目 → ${bp.probes} 项目追问 → ${bp.skills} JD必备技能${bp.fit ? ` → ${bp.fit} 协作/意向` : ''}）`;
                      })()}
                    </span>
                  </label>
                  <input
                    type="range"
                    min={4}
                    max={14}
                    value={maxTurns}
                    onChange={(e) => setMaxTurns(Number(e.target.value))}
                    className="w-32 accent-brand-500"
                  />
                </div>

                <button
                  onClick={handleCreateInterviewLink}
                  disabled={starting}
                  className="inline-flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
                >
                  {starting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  生成 AI 面试专属链接
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-5">
            {/* Read-Only HR Session Header */}
            <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-soft">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-3.5">
                  <div className="relative">
                    <div
                      className={`flex h-12 w-12 items-center justify-center rounded-2xl text-base font-bold text-white shadow-sm transition ${
                        isSpeaking ? 'ring-4 ring-brand-200' : ''
                      }`}
                      style={{ backgroundColor: currentPersona?.avatar_accent || '#2563eb' }}
                    >
                      {activeSession.persona_name.slice(0, 1)}
                    </div>
                    <span
                      className={`absolute -bottom-0.5 -right-0.5 h-3.5 w-3.5 rounded-full border-2 border-white ${
                        activeSession.status === 'completed' ? 'bg-slate-400' : 'bg-emerald-500'
                      }`}
                    />
                  </div>
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-sm font-bold text-slate-900">{activeSession.persona_name}</h2>
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                        面试候选人：{activeSession.candidate_name}
                      </span>
                      <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[11px] font-semibold text-brand-700">
                        进度 {activeSession.current_turn} / {activeSession.max_turns} 轮
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                        <Eye className="h-3 w-3" />
                        HR 只读记录视角
                      </span>
                      {activeSession.state?.flywheel_active && (
                        <span className="rounded-full bg-violet-50 px-2 py-0.5 text-[11px] font-semibold text-violet-700 ring-1 ring-violet-200/70">
                          已融入本岗位团队偏好记忆
                        </span>
                      )}
                    </div>
                    <div className="mt-1 flex items-center gap-2 text-xs text-slate-500">
                      {isSpeaking ? (
                        <span className="inline-flex items-center gap-1.5 font-medium text-brand-600">
                          <span className="inline-flex h-3.5 items-center gap-0.5">
                            {[1, 2, 3, 4, 5, 6, 7].map((i) => (
                              <span key={i} className="wave-bar h-full w-0.5 rounded-full bg-brand-500" />
                            ))}
                          </span>
                          正在回放面试官语音...
                        </span>
                      ) : (
                        <span>
                          {activeSession.status === 'completed'
                            ? (hasCompleteInterviewReport
                                ? '面试已结束 · 下方已生成完整评估报告与逐字文字稿'
                                : '面试已结束 · 当前为待补充证据的初步记录')
                            : activeSession.current_turn === 0
                              ? '面试链接已就绪 · 等待候选人通过下方专属链接进入作答'
                              : '候选人正在独立面试间作答 · 点击右侧「刷新记录」可同步最新问答'}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleRefreshActiveSession}
                    disabled={refreshingSession}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${refreshingSession ? 'animate-spin' : ''}`} />
                    刷新记录
                  </button>
                  <button
                    onClick={() => {
                      if (ttsEnabled) stopSpeaking();
                      setTtsEnabled(!ttsEnabled);
                    }}
                    className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                      ttsEnabled
                        ? 'border-brand-200 bg-brand-50 text-brand-700'
                        : 'border-slate-200 bg-white text-slate-600'
                    }`}
                  >
                    {ttsEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
                    {ttsEnabled ? '回放语音开' : '已静音'}
                  </button>
                  {activeSession.status === 'active' && activeSession.current_turn > 0 && (
                    <button
                      onClick={handleEndEarly}
                      disabled={ending}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
                    >
                      {ending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <StopCircle className="h-3.5 w-3.5" />}
                      结束并生成评估报告
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Candidate Exclusive AI Interview Link Card (Active Sessions) */}
            {activeSession.status === 'active' && activeInviteUrl && (
              <div
                className={`rounded-2xl border p-4 shadow-soft ${
                  justCreatedId === activeSession.id
                    ? 'border-emerald-300 bg-emerald-50/70'
                    : 'border-brand-200/80 bg-brand-50/40'
                }`}
              >
                <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                          justCreatedId === activeSession.id
                            ? 'bg-emerald-600 text-white'
                            : 'bg-brand-600 text-white'
                        }`}
                      >
                        <Link2 className="h-3 w-3" />
                        {justCreatedId === activeSession.id ? '新一场 AI 面试链接已生成' : '候选人专属 AI 初面链接'}
                      </span>
                      <span className="text-[11px] text-slate-600">
                        免登录直达候选人独立面试间（支持语音转文字 / 文字作答，严格隔离 HR 内部评分）
                      </span>
                    </div>
                    <div className="mt-2 flex items-center gap-2 rounded-xl border border-slate-200/90 bg-white px-3 py-2 font-mono text-xs text-slate-800">
                      <span className="min-w-0 flex-1 truncate select-all">{activeInviteUrl}</span>
                    </div>
                  </div>
                  <div className="flex shrink-0 flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => copyToClipboard(activeInviteUrl, 'url', 'AI 面试专属链接')}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-700"
                    >
                      {copiedField === 'url' ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                      复制面试链接
                    </button>
                    {activeInviteScript && (
                      <button
                        type="button"
                        onClick={() => copyToClipboard(activeInviteScript, 'script', '完整邀请话术')}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                      >
                        {copiedField === 'script' ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <FileText className="h-3.5 w-3.5" />}
                        复制邀请话术
                      </button>
                    )}
                    <a
                      href={activeInviteUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-xl border border-brand-200 bg-white px-3.5 py-2 text-xs font-semibold text-brand-700 transition hover:bg-brand-50"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      打开候选人面试间
                    </a>
                  </div>
                </div>
              </div>
            )}

            {/* Read-Only Interview Conversation History */}
            <div className="flex flex-col rounded-2xl border border-slate-200/80 bg-white shadow-soft">
              <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-700">
                  <MessageSquare className="h-3.5 w-3.5 text-brand-600" />
                  面试历史对话记录（只读回放 · 共 {activeSession.current_turn} 轮候选人作答）
                </div>
                <span className="text-[11px] text-slate-400">
                  含题本关联、明显异常核实标记与 AI 实时路由记录
                </span>
              </div>

              <div className="max-h-[480px] space-y-4 overflow-y-auto p-5">
                {activeSession.transcript.map((m, idx) => {
                  const isInterviewer = m.role === 'interviewer';
                  return (
                    <div
                      key={idx}
                      className={`flex flex-col ${isInterviewer ? 'items-start' : 'items-end'}`}
                    >
                      <div
                        className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                          isInterviewer
                            ? m.strategy_used === 'clarify_anomaly'
                              ? 'rounded-tl-sm border border-rose-300/90 bg-rose-50/70 text-slate-800'
                              : 'rounded-tl-sm border border-slate-200/80 bg-slate-50/90 text-slate-800'
                            : 'rounded-tr-sm bg-brand-500 text-white shadow-sm'
                        }`}
                      >
                        {isInterviewer && m.strategy_label && (
                          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/70 pb-1.5 text-[11px]">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span
                                className={`font-semibold ${
                                  m.strategy_used === 'clarify_anomaly' ? 'text-rose-700' : 'text-brand-700'
                                }`}
                              >
                                {m.strategy_label}
                              </span>
                              {m.strategy_used === 'clarify_anomaly' && (
                                <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-semibold text-rose-800">
                                  {m.anomaly_type === 'resume_conflict'
                                    ? '简历冲突核实'
                                    : m.anomaly_type === 'factual_error'
                                    ? '明显事实错误核实'
                                    : '前后矛盾核实'}
                                </span>
                              )}
                              {m.workbook_question_id != null && (
                                <span
                                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                    m.workbook_question_source === 'custom'
                                      ? 'bg-amber-100 text-amber-800'
                                      : 'bg-slate-200/70 text-slate-600'
                                  }`}
                                  title={m.workbook_question_text || ''}
                                >
                                  {m.workbook_question_source === 'custom'
                                    ? `★ ${m.workbook_question_added_by || '技术面试官'}必问 Q${m.workbook_question_id}`
                                    : `📖 题本 Q${m.workbook_question_id}`}
                                </span>
                              )}
                            </div>
                            <button
                              onClick={() => speakText(m.content, activeSession.persona_id)}
                              className="inline-flex items-center gap-1 text-slate-400 hover:text-brand-600"
                              title="重播语音"
                            >
                              <Volume2 className="h-3 w-3" />
                              朗读
                            </button>
                          </div>
                        )}
                        <p className="whitespace-pre-wrap">
                          {m.content.split(/(\*\*[^*]+\*\*)/g).map((part, pi) =>
                            part.startsWith('**') && part.endsWith('**') ? (
                              <strong key={pi} className="font-semibold">
                                {part.slice(2, -2)}
                              </strong>
                            ) : (
                              <React.Fragment key={pi}>{part}</React.Fragment>
                            ),
                          )}
                        </p>
                      </div>

                      {/* Real-time Cognitive Analysis & Strategy Telemetry Pill */}
                      {isInterviewer && (m.strategy_reason || m.analysis_snapshot || m.anomaly_evidence) && (
                        <div className="mt-1.5 flex flex-wrap items-center gap-2 px-1 text-[11px] text-slate-500">
                          {m.strategy_used === 'clarify_anomaly' && m.anomaly_evidence && (
                            <span className="rounded bg-rose-50 px-2 py-0.5 font-medium text-rose-700 ring-1 ring-rose-200">
                              🔎 触发依据：{m.anomaly_evidence}
                            </span>
                          )}
                          {m.analysis_snapshot && (
                            <span className="rounded bg-violet-50 px-2 py-0.5 font-medium text-violet-700">
                              上轮回应：切题度{' '}
                              {m.analysis_snapshot.relevance_score ?? m.analysis_snapshot.clarity_score}/10 · 表达清晰{' '}
                              {m.analysis_snapshot.clarity_score}/10 · 内容扎实 {m.analysis_snapshot.depth_score}/10
                            </span>
                          )}
                          {m.strategy_reason && (
                            <span className="text-slate-400">路由逻辑：{m.strategy_reason}</span>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {activeSession.status === 'active' && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 bg-slate-50/70 px-5 py-3 text-xs text-slate-500">
                  <span>
                    {activeSession.current_turn === 0
                      ? '候选人尚未开始作答；请将上方专属链接发给候选人，或在独立标签页打开体验。'
                      : '候选人作答中，面试完成后将自动生成五维评估报告与完整逐字文字稿并推送至飞书。'}
                  </span>
                  {activeInviteUrl && (
                    <a
                      href={activeInviteUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 font-semibold text-brand-600 hover:underline"
                    >
                      前往候选人面试间
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              )}
            </div>

            {/* Real-Time Post-Interview Evaluation Report */}
            {activeSession.report && (
              <div className="rounded-2xl border border-emerald-200/80 bg-white p-6 shadow-card">
                <div className="flex flex-col gap-4 border-b border-slate-100 pb-5 md:flex-row md:items-center md:justify-between">
                  <div className="flex items-center gap-4">
                    {hasCompleteInterviewReport ? (
                      <ScoreRing score={activeSession.report.overall_score} size={68} />
                    ) : (
                      <div className="flex h-[68px] w-[68px] shrink-0 items-center justify-center rounded-full border-2 border-amber-200 bg-amber-50 px-2 text-center text-[10px] font-semibold leading-tight text-amber-800">
                        证据不足<br />暂不评分
                      </div>
                    )}
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className={hasCompleteInterviewReport ? 'inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700' : 'inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-800'}>
                          <UserCheck className="h-3.5 w-3.5" />
                          {hasCompleteInterviewReport ? '完整面试评估报告' : '初步面试记录 · 待补充证据'}
                        </span>
                        <span className={hasCompleteInterviewReport ? 'rounded-full bg-brand-500 px-3 py-0.5 text-xs font-bold text-white' : 'rounded-full bg-amber-500 px-3 py-0.5 text-xs font-bold text-amber-950'}>
                          {activeSession.report.hiring_recommendation}
                        </span>
                      </div>
                      <h3 className="mt-1.5 text-base font-bold text-slate-900">
                        {activeSession.candidate_name} · {interviewReportNeedsEvidence ? '面试初步观察' : '面试综合评估'}（面试官：{activeSession.persona_name}）
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-slate-600">
                        {activeSession.report.executive_summary}
                      </p>
                    </div>
                  </div>

                  <div className="flex shrink-0 flex-wrap items-center gap-2">
                    {interviewReportNeedsEvidence && (
                      <button
                        type="button"
                        onClick={handleResumeIncomplete}
                        disabled={resuming}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-amber-600 disabled:opacity-50"
                      >
                        {resuming ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                        重新开放面试链接（补足轮次）
                      </button>
                    )}
                    {activeSession.transcript_doc_url ? (
                      <a
                        href={activeSession.transcript_doc_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-700"
                      >
                        <ExternalLink className="h-3.5 w-3.5" />
                        打开飞书面试文字稿
                      </a>
                    ) : (
                      <button
                        type="button"
                        onClick={handleCreateTranscriptDoc}
                        disabled={creatingTranscriptDoc}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100 disabled:opacity-50"
                      >
                        {creatingTranscriptDoc ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileText className="h-3.5 w-3.5" />}
                        生成飞书文字稿云文档
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={handleExportTranscriptMd}
                      disabled={exportingTranscript}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                    >
                      {exportingTranscript ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                      导出完整文字稿 (.md)
                    </button>
                    <button
                      onClick={handlePushReportToFeishu}
                      disabled={pushingFeishu}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                    >
                      {pushingFeishu ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                      {interviewReportNeedsEvidence ? '推送初步观察卡片至飞书' : '推送评估卡片至飞书'}
                    </button>
                    <button
                      onClick={onGoFeishu}
                      className="inline-flex items-center gap-1 rounded-xl border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      查看飞书审批
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {interviewReportNeedsEvidence && (
                  <div className="mt-4 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-3 text-xs text-amber-900">
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    <span>{activeSession.report.evidence_note || '当前对话证据不足，请完成后续追问后再作推进决定。'}</span>
                  </div>
                )}

                {/* Radar & Dimensions */}
                <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
                  <div className="rounded-xl border border-slate-100 bg-slate-50/50 p-4 lg:col-span-5">
                    {hasCompleteInterviewReport ? (
                      <>
                        <h4 className="text-xs font-semibold text-slate-700">五维面试表现雷达</h4>
                        <CompetencyRadar
                          data={activeSession.report.dimensions.map((d) => ({
                            dimension: d.dimension,
                            score: d.score,
                          }))}
                          color="#059669"
                        />
                        <div className="mt-3 space-y-2 text-xs text-slate-600">
                          <p>
                            <strong className="text-slate-800">岗位匹配复核：</strong>
                            {activeSession.report.job_fit_assessment}
                          </p>
                          <p>
                            <strong className="text-slate-800">沟通能力专评：</strong>
                            {activeSession.report.communication_assessment}
                          </p>
                        </div>
                      </>
                    ) : (
                      <div className="flex h-full min-h-48 flex-col justify-center rounded-lg bg-amber-50 px-5 py-6 text-center">
                        <h4 className="text-sm font-semibold text-amber-900">暂不展示五维分数</h4>
                        <p className="mt-2 text-xs leading-relaxed text-amber-800">
                          完成后续技术、行为与业务追问后，再生成可供复核的维度评分。
                        </p>
                      </div>
                    )}
                  </div>

                  <div className="space-y-4 lg:col-span-7">
                    <div className="space-y-2">
                      {activeSession.report.dimensions.map((d) => (
                        <div key={d.dimension} className="rounded-xl border border-slate-100 bg-slate-50/60 p-3 text-xs">
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-slate-900">{d.dimension}</span>
                            <div className="flex items-center gap-2">
                              {d.turn_reference && (
                                <span className="rounded bg-white px-1.5 py-0.5 text-[10px] text-slate-500 ring-1 ring-slate-200">
                                  证据：{d.turn_reference}
                                </span>
                              )}
                              {hasCompleteInterviewReport ? (
                                <span className="font-bold tabular-nums text-emerald-700">{d.score.toFixed(1)} / 10</span>
                              ) : (
                                <span className="font-semibold text-amber-700">待补充证据</span>
                              )}
                            </div>
                          </div>
                          <p className="mt-1 text-slate-600">{d.comment}</p>
                        </div>
                      ))}
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="rounded-xl border border-emerald-200/70 bg-emerald-50/40 p-3.5 text-xs">
                        <h5 className="flex items-center gap-1.5 font-semibold text-emerald-800">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          面试亮点（对话引用）
                        </h5>
                        {interviewReportNeedsEvidence ? (
                          <p className="mt-2 text-slate-700">完成后续面试后，再展示由实际回答支持的亮点。</p>
                        ) : (
                          <ul className="mt-2 space-y-1.5 text-slate-700">
                            {activeSession.report.highlights.map((h, i) => (
                              <li key={i}>• {h}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                      <div className="rounded-xl border border-amber-200/70 bg-amber-50/40 p-3.5 text-xs">
                        <h5 className="flex items-center gap-1.5 font-semibold text-amber-800">
                          <AlertCircle className="h-3.5 w-3.5" />
                          潜在风险与待核实点
                        </h5>
                        <ul className="mt-2 space-y-1.5 text-slate-700">
                          {activeSession.report.potential_risks.map((r, i) => (
                            <li key={i}>• {r}</li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    <div className="rounded-xl border border-brand-200/70 bg-brand-50/40 p-3.5 text-xs">
                      <h5 className="flex items-center gap-1.5 font-semibold text-brand-800">
                        <MessageSquare className="h-3.5 w-3.5" />
                        下一轮面试重点考察建议
                      </h5>
                      <ol className="mt-2 list-decimal space-y-1 pl-4 text-slate-700">
                        {activeSession.report.next_round_suggestions.map((s, i) => (
                          <li key={i}>{s}</li>
                        ))}
                      </ol>
                    </div>
                  </div>
                </div>

                {/* AI-Generated 2nd-Round Human Interview Questions tailored to Round-1 AI Interview */}
                <div className="mt-5 overflow-hidden rounded-2xl border border-indigo-200/80 bg-gradient-to-br from-indigo-50/50 via-white to-brand-50/30">
                  <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5">
                    <button
                      type="button"
                      onClick={() => setShowRound2Questions((v) => !v)}
                      className="flex flex-wrap items-center gap-2 text-left"
                    >
                      <Sparkles className="h-4 w-4 text-indigo-600" />
                      <span className="text-xs font-bold text-slate-900">
                        AI 基于一轮初面生成的真人复试建议面试题（{activeSession.second_round_questions?.length || 0} 道）
                      </span>
                      <span className="rounded-full bg-indigo-100/80 px-2 py-0.5 text-[10px] font-semibold text-indigo-700">
                        避开一轮已问基础题 · 直击短板与进阶深挖
                      </span>
                    </button>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleGenerateRound2Questions}
                        disabled={generatingRound2}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {generatingRound2 ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="h-3.5 w-3.5" />
                        )}
                        {activeSession.second_round_questions && activeSession.second_round_questions.length > 0
                          ? '重新生成复试题'
                          : '生成 10 道真人复试推荐题'}
                      </button>
                      {activeSession.second_round_questions && activeSession.second_round_questions.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setShowRound2Questions((v) => !v)}
                          className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-700 hover:underline"
                        >
                          {showRound2Questions ? '收起' : '展开'}
                          {showRound2Questions ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                        </button>
                      )}
                    </div>
                  </div>

                  {activeSession.second_round_questions && activeSession.second_round_questions.length > 0 ? (
                    showRound2Questions && (
                      <div className="max-h-[460px] space-y-2.5 overflow-y-auto border-t border-indigo-100 bg-white/90 p-4 text-xs">
                        {activeSession.second_round_questions.map((q) => (
                          <div
                            key={q.id}
                            className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3.5 transition hover:border-indigo-200 hover:bg-white"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="rounded-md bg-indigo-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                                  复试 Q{q.id}
                                </span>
                                <span className="rounded-md bg-slate-200/80 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                                  {q.category}
                                </span>
                                <span
                                  className={`rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                                    q.difficulty === '专家'
                                      ? 'bg-rose-100 text-rose-700'
                                      : q.difficulty === '进阶'
                                      ? 'bg-amber-100 text-amber-800'
                                      : 'bg-emerald-100 text-emerald-700'
                                  }`}
                                >
                                  {q.difficulty}
                                </span>
                              </div>
                              {q.resume_anchor && (
                                <span className="rounded-md bg-indigo-50 px-2 py-0.5 text-[10px] font-medium text-indigo-700">
                                  📌 {q.resume_anchor}
                                </span>
                              )}
                            </div>
                            <p className="mt-2 text-[13px] font-semibold leading-relaxed text-slate-900">
                              {q.question}
                            </p>
                            <div className="mt-2 grid grid-cols-1 gap-1.5 text-[11px] text-slate-600 sm:grid-cols-2">
                              <p>
                                <strong className="text-slate-800">核心考察点：</strong>
                                {q.competency_focus}
                              </p>
                              <p>
                                <strong className="text-slate-800">顺势追问：</strong>
                                {q.follow_up_hint}
                              </p>
                              <p className="sm:col-span-2">
                                <strong className="text-slate-800">高分回答要点：</strong>
                                {q.expected_good_answer}
                              </p>
                              <p className="sm:col-span-2 rounded-lg bg-slate-100/80 px-2.5 py-1.5 text-slate-700">
                                <strong className="text-slate-900">复试评分标准：</strong>
                                {q.scoring_rubric}
                              </p>
                            </div>
                          </div>
                        ))}
                      </div>
                    )
                  ) : (
                    <div className="border-t border-indigo-100 bg-white/70 px-4 py-3 text-xs text-slate-500">
                      {hasCompleteInterviewReport
                        ? '当一轮 AI 初面推荐进入真人复试时，系统会自动结合初面暴露短板与 RAG 真题库生成 10 道复试深挖题；也可随时点击右上角按钮立即生成。'
                        : '待完成完整轮次初面并推荐进入复试后，将自动生成 10 道面向真人复试官的定向深挖题。'}
                    </div>
                  )}
                </div>

                {/* Complete Verbatim Interview Transcript Accordion */}
                <div className="mt-5 overflow-hidden rounded-xl border border-slate-200/80 bg-slate-50/50">
                  <button
                    type="button"
                    onClick={() => setShowFullTranscript((v) => !v)}
                    className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-slate-100/60"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <FileText className="h-4 w-4 text-brand-600" />
                      <span className="text-xs font-bold text-slate-900">
                        完整面试逐字文字稿（共 {activeSession.current_turn} 轮问答）
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-slate-500 ring-1 ring-slate-200">
                        含题本关联与 AI 当轮记录
                      </span>
                    </div>
                    <span className="inline-flex items-center gap-1 text-xs font-semibold text-brand-700">
                      {showFullTranscript ? '收起文字稿' : '展开全文'}
                      {showFullTranscript ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                    </span>
                  </button>
                  {showFullTranscript && (
                    <div className="max-h-[460px] space-y-3 overflow-y-auto border-t border-slate-200/70 bg-white p-4 text-xs">
                      {activeSession.transcript.map((m, i) => {
                        const isAi = m.role === 'interviewer';
                        return (
                          <div
                            key={i}
                            className={`rounded-xl border p-3 ${
                              isAi
                                ? 'border-slate-200/80 bg-slate-50/70'
                                : 'border-brand-100 bg-brand-50/30'
                            }`}
                          >
                            <div className="mb-1 flex flex-wrap items-center gap-2">
                              <span className={`font-bold ${isAi ? 'text-slate-800' : 'text-brand-700'}`}>
                                {isAi
                                  ? `🎙️ 面试官（${activeSession.persona_name}）· 第 ${m.turn === 0 ? 1 : m.turn + (m.strategy_used === 'wrap_up' ? 0 : 1)} 轮`
                                  : `💬 候选人（${activeSession.candidate_name}）· 第 ${m.turn} 轮回答`}
                              </span>
                              {isAi && m.strategy_label && (
                                <span className="rounded bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-600 ring-1 ring-slate-200">
                                  {m.strategy_label}
                                </span>
                              )}
                              {isAi && m.strategy_used === 'clarify_anomaly' && (
                                <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-semibold text-rose-800">
                                  🔎 异常核实
                                </span>
                              )}
                              {isAi && m.workbook_question_id != null && (
                                <span
                                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                    m.workbook_question_source === 'custom'
                                      ? 'bg-amber-100 text-amber-800'
                                      : 'bg-indigo-50 text-indigo-700'
                                  }`}
                                >
                                  {m.workbook_question_source === 'custom'
                                    ? `★ ${m.workbook_question_added_by || '技术面试官'}必问 Q${m.workbook_question_id}`
                                    : `题本 Q${m.workbook_question_id}`}
                                </span>
                              )}
                            </div>
                            <p className="whitespace-pre-wrap leading-relaxed text-slate-700">{m.content}</p>
                            {isAi && m.strategy_used === 'clarify_anomaly' && m.anomaly_evidence && (
                              <p className="mt-1.5 rounded bg-rose-50 px-2 py-1 text-[11px] font-medium text-rose-700">
                                🔎 触发核实依据：{m.anomaly_evidence}
                              </p>
                            )}
                            {isAi && m.analysis_snapshot && (
                              <p className="mt-1.5 text-[11px] text-slate-500">
                                📊 AI 记录：回应质量 {m.analysis_snapshot.relevance_score ?? m.analysis_snapshot.clarity_score}/10 · 沟通清晰 {m.analysis_snapshot.clarity_score}/10 · 内容扎实 {m.analysis_snapshot.depth_score}/10
                                {m.analysis_snapshot.key_takeaway ? ` · ${m.analysis_snapshot.key_takeaway}` : ''}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
