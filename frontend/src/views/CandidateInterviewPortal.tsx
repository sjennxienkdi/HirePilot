import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Loader2,
  Mic,
  MicOff,
  Send,
  ShieldCheck,
  Sparkles,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { api } from '../api';
import { startWavMicRecording, type WavRecorderHandle } from '../utils/audioRecorder';

interface PublicMessage {
  role: 'interviewer' | 'candidate';
  turn: number;
  content: string;
  stage_label?: string;
  timestamp?: string;
}

interface PublicSession {
  invite_token: string;
  candidate_name: string;
  jd_title: string;
  jd_department: string;
  persona_id: string;
  persona_name: string;
  persona_title: string;
  status: string;
  current_turn: number;
  max_turns: number;
  transcript: PublicMessage[];
}

export function CandidateInterviewPortal({ inviteToken }: { inviteToken: string }) {
  const [session, setSession] = useState<PublicSession | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [started, setStarted] = useState(false);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [finishing, setFinishing] = useState(false);

  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [recordSec, setRecordSec] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const recorderRef = useRef<WavRecorderHandle | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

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
    let cancelled = false;
    setLoading(true);
    api
      .getPublicInterview(inviteToken)
      .then((res) => {
        if (cancelled) return;
        setSession(res.session);
        if (res.session.current_turn > 0 || res.session.status === 'completed') {
          setStarted(true);
        }
      })
      .catch((err: any) => {
        if (!cancelled) setError(err?.message || '面试邀请链接无效或已过期，请联系招聘负责人确认。');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [inviteToken]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [session?.transcript.length, sending, started]);

  const stopSpeech = () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  };

  const speakText = async (text: string, personaId: string) => {
    if (!ttsEnabled || !text.trim()) return;
    stopSpeech();
    setIsSpeaking(true);
    const blob = await api.synthesizePublicTts(inviteToken, text, personaId);
    if (blob) {
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.onended = () => {
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
      };
      audio.onerror = () => {
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
      };
      try {
        await audio.play();
        return;
      } catch {
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
      }
    }
    if ('speechSynthesis' in window) {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'zh-CN';
      u.rate = 1.02;
      u.onend = () => setIsSpeaking(false);
      u.onerror = () => setIsSpeaking(false);
      window.speechSynthesis.speak(u);
    } else {
      setIsSpeaking(false);
    }
  };

  const handleEnterRoom = () => {
    setStarted(true);
    if (session && session.transcript.length > 0 && ttsEnabled) {
      const lastAi = [...session.transcript].reverse().find((m) => m.role === 'interviewer');
      if (lastAi) {
        speakText(lastAi.content, session.persona_id);
      }
    }
  };

  const stopAndTranscribeMic = async () => {
    const rec = recorderRef.current;
    if (!rec) {
      setIsListening(false);
      return;
    }
    recorderRef.current = null;
    setIsListening(false);
    setMicLevel(0);
    setTranscribing(true);
    setError('');
    try {
      const wav = await rec.stop();
      if (wav.durationSec < 0.35) {
        setError('录音时间太短，请点击麦克风说完一句话后再点停止。');
        return;
      }
      if (wav.peakLevel < 0.002) {
        setError('未检测到麦克风声音输入，请确认电脑麦克风未静音并已选中正确输入设备。');
        return;
      }
      const res = await api.transcribePublicAudio(inviteToken, wav.blob);
      const recognized = (res.text || '').trim();
      if (!recognized) {
        setError('未识别到清晰语音，请靠近麦克风重试或直接文字输入。');
        return;
      }
      setInput((prev) => (prev ? `${prev} ${recognized}` : recognized));
    } catch (err: any) {
      setError(err?.message || '语音识别失败，请重试或直接文字作答。');
    } finally {
      setTranscribing(false);
    }
  };

  const cancelMic = () => {
    recorderRef.current?.cancel();
    recorderRef.current = null;
    setIsListening(false);
    setMicLevel(0);
  };

  const toggleMic = async () => {
    if (transcribing) return;
    if (isListening) {
      await stopAndTranscribeMic();
      return;
    }
    stopSpeech();
    setError('');
    try {
      const handle = await startWavMicRecording({
        onLevel: (lvl) => setMicLevel(lvl),
      });
      recorderRef.current = handle;
      setIsListening(true);
    } catch (err: any) {
      setIsListening(false);
      setError(err?.message || '无法启动麦克风，请检查浏览器麦克风权限。');
    }
  };

  const handleSend = async () => {
    if (!session || !input.trim() || sending || transcribing || session.status === 'completed') return;
    if (isListening) {
      cancelMic();
    }
    const text = input.trim();
    setInput('');
    setSending(true);
    setError('');
    try {
      const res = await api.sendPublicInterviewMessage(inviteToken, text);
      setSession(res.session);
      const lastAi = [...res.session.transcript].reverse().find((m) => m.role === 'interviewer');
      if (lastAi && ttsEnabled) {
        speakText(lastAi.content, res.session.persona_id);
      }
    } catch (err: any) {
      setInput(text);
      setError(err?.message || '发送失败，请稍后重试');
    } finally {
      setSending(false);
    }
  };

  const handleFinishEarly = async () => {
    if (!session || finishing || session.current_turn < 1) return;
    setFinishing(true);
    setError('');
    stopSpeech();
    try {
      const res = await api.finishPublicInterview(inviteToken);
      setSession(res.session);
    } catch (err: any) {
      setError(err?.message || '提交结束失败');
    } finally {
      setFinishing(false);
    }
  };

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-gradient-to-br from-slate-50 via-white to-indigo-50/40">
        <div className="flex flex-col items-center gap-3">
          <Loader2 className="h-8 w-8 animate-spin text-brand-600" />
          <p className="text-sm font-medium text-slate-600">正在为您进入专属 AI 初面间…</p>
        </div>
      </div>
    );
  }

  if (!session) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 p-6">
        <div className="max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-rose-50 text-rose-600">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <h2 className="mt-4 text-lg font-bold text-slate-900">面试链接不可用</h2>
          <p className="mt-2 text-sm text-slate-500">{error || '该面试邀请链接无效或已失效，请联系招聘负责人重新获取。'}</p>
        </div>
      </div>
    );
  }

  const progressPct = Math.min(100, Math.round((session.current_turn / Math.max(1, session.max_turns)) * 100));

  // Welcome lobby before candidate clicks "开始初面"
  if (!started && session.status !== 'completed') {
    return (
      <div className="app-canvas flex min-h-screen items-center justify-center p-6">
        <div className="animate-fade-in w-full max-w-lg overflow-hidden rounded-3xl border border-slate-200/80 bg-white shadow-card">
          <div className="hero-mesh relative px-8 py-6 text-white">
            <div className="hero-grid pointer-events-none absolute inset-0 opacity-60" />
            <div className="relative flex items-center gap-3.5">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-white/15 text-white backdrop-blur-md ring-1 ring-white/20">
                <Sparkles className="h-6 w-6 text-sky-300" />
              </div>
              <div>
                <span className="inline-flex items-center rounded-full bg-white/15 px-2.5 py-0.5 text-[11px] font-semibold text-sky-200 ring-1 ring-white/15">
                  HirePilot 线上 AI 初面邀请
                </span>
                <h1 className="mt-1 text-xl font-extrabold tracking-tight text-white">{session.jd_title}</h1>
              </div>
            </div>
          </div>

          <div className="p-8">
            <div className="rounded-2xl border border-slate-200/70 bg-slate-50/70 p-4 text-sm text-slate-700">
              <p className="font-bold text-slate-900">{session.candidate_name}，你好呀！</p>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                本次初面由 <strong>{session.persona_name}</strong>（{session.persona_title}）主持，
                共 <strong>{session.max_turns} 轮轻松问答</strong>，预计耗时 10–15 分钟，支持<strong>语音播报 + 语音/文字作答</strong>。
              </p>
              <div className="mt-3.5 grid grid-cols-2 gap-2 text-[11px] font-medium text-slate-700">
                {['1. 简短自我介绍', '2. 最近项目交流', '3. 岗位相关技能问答', '4. 协作习惯与求职期待'].map((step) => (
                  <div key={step} className="rounded-xl bg-white px-3 py-2 shadow-xs ring-1 ring-slate-200/70">
                    {step}
                  </div>
                ))}
              </div>
            </div>

            <label className="mt-5 flex cursor-pointer items-center justify-between rounded-2xl border border-slate-200/90 bg-white px-4 py-3 text-xs text-slate-700 transition hover:border-brand-300">
              <span className="inline-flex items-center gap-2 font-medium">
                <Volume2 className="h-4 w-4 text-brand-600" />
                开启面试官拟人语音播报（推荐，体验更自然）
              </span>
              <input
                type="checkbox"
                checked={ttsEnabled}
                onChange={(e) => setTtsEnabled(e.target.checked)}
                className="rounded border-slate-300 text-brand-600"
              />
            </label>

            <button
              type="button"
              onClick={handleEnterRoom}
              className="mt-6 flex w-full items-center justify-center gap-2 rounded-2xl bg-gradient-to-r from-brand-600 to-indigo-600 py-3.5 text-sm font-bold text-white shadow-lg shadow-brand-500/25 transition hover:from-brand-700 hover:to-indigo-700"
            >
              <Mic className="h-4 w-4" />
              准备好了，开始 AI 初面
            </button>
            <p className="mt-3.5 text-center text-[11px] text-slate-400">
              本次对话仅用于当前岗位初面评估，您可像平时聊天一样自然作答，无需紧张。
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-canvas flex min-h-screen flex-col">
      {/* Clean Glass Top Bar (Zero HR navigation!) */}
      <header className="sticky top-0 z-10 border-b border-slate-200/70 bg-white/85 px-4 py-3 backdrop-blur-md">
        <div className="mx-auto flex max-w-3xl items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-brand-500 to-indigo-600 text-white shadow-md shadow-brand-500/20">
              <Sparkles className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="truncate text-sm font-bold text-slate-900">{session.persona_name}</h1>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200/70">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  {session.status === 'completed' ? '已完成' : isSpeaking ? '播报中…' : '在线交流'}
                </span>
              </div>
              <p className="truncate text-xs text-slate-500">
                {session.jd_title} · 候选人：{session.candidate_name}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="hidden items-center gap-2 sm:flex">
              <div className="h-2 w-28 overflow-hidden rounded-full bg-slate-200/70">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-brand-500 to-indigo-500 transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="text-xs font-semibold tabular-nums text-slate-600">
                {session.current_turn} / {session.max_turns} 轮
              </span>
            </div>

            <button
              type="button"
              onClick={() => {
                if (ttsEnabled) stopSpeech();
                setTtsEnabled(!ttsEnabled);
              }}
              title={ttsEnabled ? '关闭语音播报' : '开启语音播报'}
              className={`rounded-xl border p-2 transition ${
                ttsEnabled
                  ? 'border-brand-200 bg-brand-50 text-brand-700'
                  : 'border-slate-200 bg-white text-slate-400'
              }`}
            >
              {ttsEnabled ? <Volume2 className="h-4 w-4" /> : <VolumeX className="h-4 w-4" />}
            </button>

            {session.status !== 'completed' && session.current_turn >= 1 && (
              <button
                type="button"
                disabled={finishing || sending}
                onClick={handleFinishEarly}
                className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
              >
                {finishing ? '提交中…' : '提前提交'}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Transcript Stream */}
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 py-6">
        <div className="flex-1 space-y-4">
          {session.transcript.map((m, idx) => {
            const isAi = m.role === 'interviewer';
            return (
              <div key={idx} className={`flex flex-col ${isAi ? 'items-start' : 'items-end'}`}>
                <div className="mb-1 flex items-center gap-2 px-1 text-[11px] text-slate-400">
                  <span className="font-semibold text-slate-600">
                    {isAi ? session.persona_name : session.candidate_name}
                  </span>
                  {isAi && m.stage_label && (
                    <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] font-medium text-brand-700">
                      {m.stage_label}
                    </span>
                  )}
                  {isAi && (
                    <button
                      type="button"
                      onClick={() => speakText(m.content, session.persona_id)}
                      className="inline-flex items-center gap-0.5 text-[10px] text-slate-400 hover:text-brand-600"
                    >
                      <Volume2 className="h-3 w-3" /> 重听
                    </button>
                  )}
                </div>
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3.5 text-sm leading-relaxed ${
                    isAi
                      ? 'rounded-tl-sm border border-slate-200/80 bg-white text-slate-800 shadow-soft'
                      : 'rounded-tr-sm bg-gradient-to-br from-brand-600 to-indigo-600 text-white shadow-md shadow-brand-500/20'
                  }`}
                >
                  {m.content}
                </div>
              </div>
            );
          })}

          {sending && (
            <div className="flex items-start">
              <div className="inline-flex items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-500 shadow-sm">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-brand-600" />
                {session.persona_name} 正在整理下一个问题…
              </div>
            </div>
          )}

          {/* Warm Completion Banner (Zero HR internal score leakage!) */}
          {session.status === 'completed' && (
            <div className="mt-6 rounded-3xl border border-emerald-200 bg-gradient-to-br from-emerald-50/90 to-white p-6 text-center shadow-sm">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-600 text-white shadow-sm">
                <CheckCircle2 className="h-6 w-6" />
              </div>
              <h2 className="mt-3 text-base font-bold text-slate-900">感谢您参加本次 AI 初面！</h2>
              <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-slate-600">
                您的全部 {session.current_turn} 轮交流内容已完整提交并自动同步给招聘团队。
                HR 与技术面试官完成复核后将尽快与您联系后续面试安排，祝您一切顺利！
              </p>
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
              ⚠️ {error}
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </main>

      {/* Input Composer */}
      {session.status !== 'completed' && (
        <footer className="sticky bottom-0 border-t border-slate-200/80 bg-white/90 px-4 py-3.5 backdrop-blur-md">
          <div className="mx-auto max-w-3xl">
            {(isListening || transcribing) && (
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50/70 px-3 py-2 text-xs">
                {isListening ? (
                  <>
                    <div className="flex items-center gap-2.5 text-rose-700">
                      <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-500" />
                      <span className="font-semibold">
                        正在录音 {String(Math.floor(recordSec / 60)).padStart(2, '0')}:
                        {String(recordSec % 60).padStart(2, '0')}
                      </span>
                      <div className="flex h-4 items-end gap-0.5" aria-label="麦克风实时音量">
                        {[0.35, 0.65, 1, 0.75, 0.45].map((scale, i) => {
                          const h = Math.max(3, Math.min(16, Math.round((micLevel / 100) * 16 * scale + 2)));
                          return (
                            <span
                              key={i}
                              style={{ height: `${h}px` }}
                              className="w-1 rounded-full bg-rose-500 transition-all duration-75"
                            />
                          );
                        })}
                      </div>
                      <span className="hidden text-[11px] text-rose-600/80 sm:inline">
                        {micLevel > 4 ? '已检测到声音' : '请靠近麦克风说话…'}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={cancelMic}
                        className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        onClick={stopAndTranscribeMic}
                        className="rounded-lg bg-rose-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-rose-700"
                      >
                        说完 · 转成文字
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="flex items-center gap-2 text-brand-700">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span className="font-medium">正在识别您的语音回答，请稍候…</span>
                  </div>
                )}
              </div>
            )}
            <div className="flex items-end gap-2">
              <button
                type="button"
                disabled={transcribing || sending}
                onClick={toggleMic}
                title={isListening ? '点击停止并转成文字' : '点击麦克风开始语音作答'}
                className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border transition disabled:opacity-50 ${
                  isListening
                    ? 'border-rose-400 bg-rose-50 text-rose-600 ring-2 ring-rose-200'
                    : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100'
                }`}
              >
                {transcribing ? (
                  <Loader2 className="h-5 w-5 animate-spin text-brand-600" />
                ) : isListening ? (
                  <MicOff className="h-5 w-5" />
                ) : (
                  <Mic className="h-5 w-5" />
                )}
              </button>
              <textarea
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                placeholder={
                  isListening
                    ? '正在录音中，说完点击「说完 · 转成文字」或再次点击麦克风按钮…'
                    : transcribing
                    ? '正在将您的语音转为文字…'
                    : '像平时聊天一样自然输入回答，或点击左侧麦克风语音作答（Enter 发送，Shift+Enter 换行）'
                }
                className="flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50/50 px-3.5 py-2.5 text-sm text-slate-800 outline-none focus:border-brand-500 focus:bg-white"
              />
              <button
                type="button"
                disabled={sending || transcribing || !input.trim()}
                onClick={handleSend}
                className="inline-flex h-11 shrink-0 items-center gap-1.5 rounded-xl bg-brand-600 px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:opacity-40"
              >
                {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                发送
              </button>
            </div>
          </div>
        </footer>
      )}
    </div>
  );
}
