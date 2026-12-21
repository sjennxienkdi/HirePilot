import React, { useEffect, useRef, useState } from 'react';
import {
  Mic,
  MicOff,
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
  Brain,
  ArrowRight,
  MessageSquare,
  Download,
  ExternalLink,
  FileText,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { api } from '../api';
import { startWavMicRecording, type WavRecorderHandle } from '../utils/audioRecorder';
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

  const [activeSession, setActiveSession] = useState<InterviewSessionItem | null>(
    sessions[0] || null,
  );
  const [starting, setStarting] = useState(false);
  const [sending, setSending] = useState(false);
  const [ending, setEnding] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [pushingFeishu, setPushingFeishu] = useState(false);
  const [exportingTranscript, setExportingTranscript] = useState(false);
  const [creatingTranscriptDoc, setCreatingTranscriptDoc] = useState(false);
  const [showFullTranscript, setShowFullTranscript] = useState(false);
  const [inputMsg, setInputMsg] = useState('');
  const hasCompleteInterviewReport =
    !activeSession?.report?.coverage_status || activeSession.report.coverage_status === 'complete';
  const interviewReportNeedsEvidence =
    Boolean(activeSession?.report?.coverage_status) && !hasCompleteInterviewReport;

  // Voice & TTS states
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [recordSec, setRecordSec] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ttsAbortRef = useRef<AbortController | null>(null);
  const speakTimerRef = useRef<number | null>(null);
  const recorderRef = useRef<WavRecorderHandle | null>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isListening) {
      setRecordSec(0);
      return;
    }
    const timer = window.setInterval(() => setRecordSec((s) => s + 1), 1000);
    return () => window.clearInterval(timer);
  }, [isListening]);

  useEffect(() => {
    return () => {
      recorderRef.current?.cancel();
      recorderRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (preselectedCandidate) {
      setSelectedCandidateId(preselectedCandidate.id);
      setSetupMode('existing');
      // If no active session matches this candidate, show setup screen ready to start
      const existing = sessions.find(
        (s) => s.candidate_id === preselectedCandidate.id && s.status === 'active',
      );
      if (existing) {
        setActiveSession(existing);
      } else {
        setActiveSession(null);
      }
    }
  }, [preselectedCandidate]);

  useEffect(() => {
    if (!selectedCandidateId && candidates.length > 0) {
      setSelectedCandidateId(candidates[0].id);
    }
  }, [candidates, selectedCandidateId]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeSession?.transcript.length]);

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

    // Safety watchdog so headless/muted browsers never leave "语音播报中..." stuck forever
    const estimatedMs = Math.min(35000, Math.max(8000, text.length * 260));
    speakTimerRef.current = window.setTimeout(() => {
      setIsSpeaking(false);
      speakTimerRef.current = null;
    }, estimatedMs);

    const controller = new AbortController();
    ttsAbortRef.current = controller;

    // 1. Try Edge Neural TTS MP3 from backend
    const blob = await api.synthesizeTTS(text, personaId, controller.signal);
    if (controller.signal.aborted) {
      return;
    }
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
        // Fallback to browser synthesis if autoplay blocked
      }
    }

    // 2. Browser Web Speech API fallback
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

  const stopAndTranscribeVoice = async () => {
    const rec = recorderRef.current;
    if (!rec) {
      setIsListening(false);
      return;
    }
    recorderRef.current = null;
    setIsListening(false);
    setMicLevel(0);
    setTranscribing(true);
    try {
      const wav = await rec.stop();
      if (wav.durationSec < 0.35) {
        onToast('录音时间太短，请说完再点击停止', 'info');
        return;
      }
      if (wav.peakLevel < 0.002) {
        onToast('未检测到麦克风声音输入，请确认麦克风未静音', 'error');
        return;
      }
      const res = await api.transcribeAudio(wav.blob);
      const text = (res.text || '').trim();
      if (text) {
        setInputMsg((prev) => (prev ? `${prev} ${text}` : text));
      } else {
        onToast('未识别到清晰语音，请重试或改用文字输入', 'info');
      }
    } catch (err: any) {
      onToast(err?.message || '语音识别失败，请重试或改用文字输入', 'error');
    } finally {
      setTranscribing(false);
    }
  };

  const cancelVoiceInput = () => {
    recorderRef.current?.cancel();
    recorderRef.current = null;
    setIsListening(false);
    setMicLevel(0);
  };

  const toggleVoiceInput = async () => {
    if (transcribing) return;
    if (isListening) {
      await stopAndTranscribeVoice();
      return;
    }
    stopSpeaking();
    try {
      const handle = await startWavMicRecording({
        onLevel: (lvl) => setMicLevel(lvl),
      });
      recorderRef.current = handle;
      setIsListening(true);
    } catch (err: any) {
      setIsListening(false);
      onToast(err?.message || '无法启动麦克风录音，请检查浏览器权限', 'error');
    }
  };

  const handleStartSession = async () => {
    setStarting(true);
    try {
      let res;
      if (setupMode === 'existing') {
        const cand = candidates.find((c) => c.id === selectedCandidateId);
        if (!cand) {
          onToast('请先选择一位候选人（或切换到「直接上传 JD + 简历」）', 'error');
          return;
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
      await onRefresh();
      const firstMsg = res.session.transcript[0]?.content;
      if (firstMsg && ttsEnabled) {
        speakText(firstMsg, res.session.persona_id);
      }
      onToast(`已初始化面试官「${res.session.persona_name}」，模拟面试开始！`, 'success');
    } catch (err: any) {
      onToast(err.message || '启动模拟面试失败', 'error');
    } finally {
      setStarting(false);
    }
  };

  const handleSend = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!activeSession || !inputMsg.trim() || sending) return;
    const text = inputMsg.trim();
    setInputMsg('');
    setSending(true);
    stopSpeaking();

    try {
      const res = await api.sendInterviewMessage(activeSession.id, text);
      setActiveSession(res.session);
      await onRefresh();
      const last = res.session.transcript[res.session.transcript.length - 1];
      if (last?.role === 'interviewer' && ttsEnabled) {
        speakText(last.content, res.session.persona_id);
      }
      if (res.session.status === 'completed') {
        onToast('面试已完成，已自动生成多维实时评估报告！', 'success');
      }
    } catch (err: any) {
      setInputMsg(text);
      onToast(err.message || '发送回答失败', 'error');
    } finally {
      setSending(false);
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
      onToast('已恢复本次模拟面试，可继续补充问答以形成完整评估报告！', 'success');
    } catch (err: any) {
      onToast(err.message || '恢复面试失败', 'error');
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
          ? '面试评估报告卡片已真实推送至飞书群，并同步多维表格！'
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

  const currentPersona =
    personas.find((p) => p.id === (activeSession?.persona_id || selectedPersonaId)) || personas[0];

  const latestInterviewerMsg = activeSession
    ? [...activeSession.transcript].reverse().find((m) => m.role === 'interviewer')
    : null;

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Left Rail: Sessions History & New Interview Launcher */}
      <div className="space-y-4 xl:col-span-3">
        <button
          onClick={() => {
            stopSpeaking();
            setActiveSession(null);
          }}
          className="flex w-full items-center justify-center gap-2 rounded-2xl bg-brand-500 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600"
        >
          <Play className="h-4 w-4" />
          开启新一场 AI 模拟面试
        </button>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-soft">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            历史面试记录（{sessions.length}）
          </h3>
          {sessions.length === 0 ? (
            <p className="mt-4 text-center text-xs text-slate-400">暂无面试记录，配置右侧人设即可开聊</p>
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

      {/* Main Stage: Either Setup Studio OR Live Interview + Report */}
      <div className="xl:col-span-9">
        {!activeSession ? (
          <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
              <div>
                <h2 className="text-lg font-bold text-slate-900">配置 AI 模拟面试官 Agent</h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  支持选定特定性格面试官，基于简历与岗位 JD 动态记忆追问，并自动产出多维评估报告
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
                    1. 选择要面试的候选人（已关联对应岗位 JD 与初筛风险点）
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
                        系统将自动解析简历结构化信息与短板，并实时注入面试官 Agent 记忆上下文。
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
                  2. 选择面试官性格人设与音色（Edge Neural TTS）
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

              {/* Step 3: Turn depth + Launch */}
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
                  <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
                    <input
                      type="checkbox"
                      checked={ttsEnabled}
                      onChange={(e) => setTtsEnabled(e.target.checked)}
                      className="rounded border-slate-300 text-brand-600"
                    />
                    开启拟人语音播报 (TTS)
                  </label>
                </div>

                <button
                  onClick={handleStartSession}
                  disabled={starting}
                  className="inline-flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
                >
                  {starting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  进入模拟面试间
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-5">
            {/* Live Interview Studio Header with Dynamic Avatar & Voice Waveform */}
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
                          面试官语音播报中...
                        </span>
                      ) : sending ? (
                        <span className="inline-flex items-center gap-1.5 text-violet-600">
                          <Brain className="h-3.5 w-3.5 animate-pulse" />
                          LangGraph 分析回答深度并规划动态追问中...
                        </span>
                      ) : (
                        <span>
                          {activeSession.status === 'completed'
                            ? (hasCompleteInterviewReport
                                ? '面试已结束 · 下方已生成完整评估报告'
                                : '面试已结束 · 当前为待补充证据的初步记录')
                            : '就绪 · 支持文字或点击麦克风语音回答'}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2">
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
                    {ttsEnabled ? '语音播报开' : '已静音'}
                  </button>
                  {activeSession.status === 'active' && (
                    <button
                      onClick={handleEndEarly}
                      disabled={ending || activeSession.current_turn === 0}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
                    >
                      {ending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <StopCircle className="h-3.5 w-3.5" />}
                      {activeSession.current_turn === 0 ? '先回答 1 轮再结束' : '结束并生成评估报告'}
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Chat Transcript Stream */}
            <div className="flex flex-col rounded-2xl border border-slate-200/80 bg-white shadow-soft">
              <div className="max-h-[440px] space-y-4 overflow-y-auto p-5">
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
                <div ref={chatEndRef} />
              </div>

              {/* Candidate Input Dock */}
              {activeSession.status === 'active' && (
                <div className="border-t border-slate-100 bg-slate-50/60 p-4">
                  {/* Demo Quick-Reply Hints */}
                  {latestInterviewerMsg?.suggested_candidate_hints &&
                    latestInterviewerMsg.suggested_candidate_hints.length > 0 && (
                      <div className="mb-3 space-y-1.5">
                        <p className="text-[11px] font-medium text-slate-500">
                          💡 演示快捷回答示例（点击一键填入）：
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {latestInterviewerMsg.suggested_candidate_hints.map((hint, i) => (
                            <button
                              key={i}
                              type="button"
                              onClick={() => setInputMsg(hint)}
                              className="max-w-full truncate rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-left text-[11px] text-slate-600 transition hover:border-brand-300 hover:text-brand-700"
                            >
                              示例 {i + 1}：{hint.slice(0, 62)}...
                            </button>
                          ))}
                          <button
                            type="button"
                            onClick={() => setInputMsg('我主要参与了这个系统的开发，效果还不错。')}
                            className="rounded-lg border border-amber-200 bg-amber-50/70 px-2.5 py-1.5 text-[11px] font-medium text-amber-800 hover:bg-amber-100"
                          >
                            🧪 测试简略回答（触发温和追问）
                          </button>
                        </div>
                      </div>
                    )}

                  {(isListening || transcribing) && (
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50/70 px-3 py-1.5 text-xs">
                      {isListening ? (
                        <>
                          <div className="flex items-center gap-2 text-rose-700">
                            <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" />
                            <span className="font-semibold">
                              录音中 {String(Math.floor(recordSec / 60)).padStart(2, '0')}:
                              {String(recordSec % 60).padStart(2, '0')}
                            </span>
                            <div className="flex h-3.5 items-end gap-0.5">
                              {[0.35, 0.65, 1, 0.75, 0.45].map((scale, i) => {
                                const h = Math.max(3, Math.min(14, Math.round((micLevel / 100) * 14 * scale + 2)));
                                return (
                                  <span
                                    key={i}
                                    style={{ height: `${h}px` }}
                                    className="w-1 rounded-full bg-rose-500 transition-all duration-75"
                                  />
                                );
                              })}
                            </div>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={cancelVoiceInput}
                              className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-50"
                            >
                              取消
                            </button>
                            <button
                              type="button"
                              onClick={stopAndTranscribeVoice}
                              className="rounded-md bg-rose-600 px-2.5 py-0.5 text-[11px] font-semibold text-white hover:bg-rose-700"
                            >
                              说完 · 转文字
                            </button>
                          </div>
                        </>
                      ) : (
                        <div className="flex items-center gap-1.5 text-brand-700">
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          <span>正在识别语音…</span>
                        </div>
                      )}
                    </div>
                  )}
                  <form onSubmit={handleSend} className="flex items-end gap-2">
                    <button
                      type="button"
                      disabled={transcribing || sending}
                      onClick={toggleVoiceInput}
                      title={isListening ? '点击停止并转成文字' : '点击麦克风语音作答（服务端 ASR）'}
                      className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border transition disabled:opacity-50 ${
                        isListening
                          ? 'border-rose-400 bg-rose-50 text-rose-600 ring-2 ring-rose-200'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-100'
                      }`}
                    >
                      {transcribing ? (
                        <Loader2 className="h-4 w-4 animate-spin text-brand-600" />
                      ) : isListening ? (
                        <MicOff className="h-4 w-4" />
                      ) : (
                        <Mic className="h-4 w-4" />
                      )}
                    </button>
                    <textarea
                      rows={2}
                      value={inputMsg}
                      onChange={(e) => setInputMsg(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault();
                          handleSend();
                        }
                      }}
                      placeholder="输入候选人回答（Enter 发送，Shift+Enter 换行，或点击左侧麦克风语音输入）..."
                      className="flex-1 resize-none rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-800 outline-none focus:border-brand-400 focus:ring-2 focus:ring-brand-100"
                    />
                    <button
                      type="submit"
                      disabled={sending || !inputMsg.trim()}
                      className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-brand-500 px-4 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
                    >
                      {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                      发送
                    </button>
                  </form>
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
                        继续补充问答（补足有效轮次）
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
