import { useEffect, useState } from 'react';
import { Bot, Check, Copy, ExternalLink, Loader2, RefreshCw, Sparkles, X } from 'lucide-react';
import { api } from '../api';
import type { CandidateItem } from '../types';

interface Props {
  candidate: Pick<CandidateItem, 'id' | 'jd_id' | 'name' | 'overall_score'> | null;
  jdTitle?: string;
  onClose: () => void;
  onCreated?: () => Promise<void> | void;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

interface InviteResult {
  reused: boolean;
  session_id: string;
  invite_token: string;
  invite_url: string;
  invitation_text: string;
  persona_name: string;
  max_turns: number;
  feishu_card_sent: boolean;
}

export function AiInviteModal({ candidate, jdTitle, onClose, onCreated, onToast }: Props) {
  const [personaId, setPersonaId] = useState('warm_hr');
  const [maxTurns, setMaxTurns] = useState(11);
  const [notifyFeishu, setNotifyFeishu] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<InviteResult | null>(null);
  const [copied, setCopied] = useState<'url' | 'invite' | null>(null);

  useEffect(() => {
    if (!candidate) return;
    setResult(null);
    setCopied(null);
  }, [candidate?.id]);

  if (!candidate) return null;

  const handleGenerate = async (forceNew = false) => {
    setLoading(true);
    try {
      const res = await api.createInterviewInvite({
        candidate_id: candidate.id,
        persona_id: personaId,
        max_turns: maxTurns,
        force_new: forceNew,
        notify_feishu_chat: notifyFeishu,
        public_base_url: window.location.origin,
      });
      setResult(res);
      onToast(
        res.feishu_card_sent
          ? `已为「${candidate.name}」生成 AI 初面链接并同步推送到飞书私聊！`
          : `已为「${candidate.name}」生成专属 AI 初面链接！`,
        'success',
      );
      if (onCreated) await onCreated();
    } catch (err: any) {
      onToast(err?.message || '生成 AI 初面邀请失败', 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async (text: string, which: 'url' | 'invite') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(which);
      onToast(which === 'url' ? '专属 AI 初面链接已复制' : '候选人 AI 初面邀请话术已复制', 'success');
      setTimeout(() => setCopied(null), 2000);
    } catch {
      onToast('复制失败，请手动选中复制', 'error');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-slate-200 bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between border-b border-slate-100 bg-gradient-to-r from-violet-50/80 via-white to-indigo-50/70 px-6 py-4">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-violet-600 text-white">
              <Bot className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-slate-900">发起独立 AI 初面邀请 · {candidate.name}</h3>
              <p className="mt-0.5 text-xs text-slate-500">
                应聘岗位：{jdTitle || candidate.jd_id} ｜ AI 初筛 {candidate.overall_score.toFixed(1)} / 10
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 px-6 py-5">
          {!result ? (
            <>
              <div className="rounded-xl border border-violet-100 bg-violet-50/50 px-3.5 py-3 text-xs leading-relaxed text-violet-900">
                系统将为候选人生成一条<strong>独立隔离的 AI 初面链接</strong>（含随机安全 Token，候选人仅看到语音/文字面试间，无法访问 HR 后台或内部评分）。
                面完提交后，<strong>5 维评估报告将自动推回你的飞书机器人私聊并同步多维表格</strong>。
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700">AI 初面官人设</label>
                  <select
                    value={personaId}
                    onChange={(e) => setPersonaId(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 outline-none focus:border-violet-500"
                  >
                    <option value="warm_hr">林婉 · 亲和力 HRBP（推荐默认）</option>
                    <option value="fusion_lead">周承宇 · 核聚变研发线负责人</option>
                    <option value="sharp_architect">周明远 · 资深 AI 架构师</option>
                    <option value="product_vp">沈知行 · AI 产品负责人</option>
                    <option value="strict_cto">陈锋 · 严谨技术总监</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700">初面轮次（默认 11 轮五段式）</label>
                  <select
                    value={maxTurns}
                    onChange={(e) => setMaxTurns(Number(e.target.value))}
                    className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 outline-none focus:border-violet-500"
                  >
                    <option value={11}>11 轮标准五段式（1介绍+1项目+4追问+4技能+1意向）</option>
                    <option value={8}>8 轮精简版（1+1+2+3+1）</option>
                    <option value={10}>10 轮均衡版（1+1+3+4+1）</option>
                  </select>
                </div>
              </div>

              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                <input
                  type="checkbox"
                  checked={notifyFeishu}
                  onChange={(e) => setNotifyFeishu(e.target.checked)}
                  className="rounded border-slate-300 text-violet-600"
                />
                同步推送「AI 初面邀请卡片」到我的飞书机器人私聊
              </label>

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  取消
                </button>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => handleGenerate(false)}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-violet-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-violet-700 disabled:opacity-50"
                >
                  {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                  {loading ? '正在初始化 AI 初面间…' : '生成候选人专属 AI 初面链接'}
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-emerald-800">
                    ✅ {result.reused ? '已复用进行中的专属 AI 初面链接' : '专属 AI 初面间已准备就绪'}
                  </span>
                  <span className="text-[11px] text-emerald-700">
                    {result.persona_name} · {result.max_turns} 轮
                  </span>
                </div>
                <div className="mt-2 flex items-center gap-2 rounded-lg border border-emerald-200 bg-white px-3 py-2">
                  <a
                    href={result.invite_url}
                    target="_blank"
                    rel="noreferrer"
                    className="flex-1 truncate font-mono text-xs font-medium text-violet-700 hover:underline"
                  >
                    {result.invite_url}
                  </a>
                  <button
                    type="button"
                    onClick={() => handleCopy(result.invite_url, 'url')}
                    className="inline-flex shrink-0 items-center gap-1 rounded-md bg-violet-50 px-2.5 py-1 text-[11px] font-semibold text-violet-700 hover:bg-violet-100"
                  >
                    {copied === 'url' ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                    {copied === 'url' ? '已复制' : '复制链接'}
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                <a
                  href={result.invite_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-violet-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-violet-700"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  新窗口体验候选人面试间
                </a>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => handleGenerate(true)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
                  重新开一场新初面
                </button>
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-700">📋 可直接复制发给候选人的 AI 初面邀请话术</span>
                  <button
                    type="button"
                    onClick={() => handleCopy(result.invitation_text, 'invite')}
                    className="inline-flex items-center gap-1 rounded-lg bg-white px-2.5 py-1 text-[11px] font-semibold text-violet-700 ring-1 ring-slate-200 hover:bg-violet-50"
                  >
                    {copied === 'invite' ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
                    {copied === 'invite' ? '已复制话术' : '一键复制话术'}
                  </button>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700">
                  {result.invitation_text}
                </pre>
              </div>

              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-slate-400">
                  {result.feishu_card_sent
                    ? '✅ 邀请卡片已同步推到你的飞书机器人私聊，候选人面完后报告将自动回传！'
                    : '✅ 候选人提交后将自动生成 5 维初面报告并推送回飞书与多维表格'}
                </span>
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                >
                  完成
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
