import React, { useEffect, useState } from 'react';
import {
  Send,
  Table2,
  Bot,
  Code2,
  CheckCircle2,
  RefreshCw,
  Terminal,
  Sparkles,
  Loader2,
  ExternalLink,
} from 'lucide-react';
import { api } from '../api';
import type { FeishuEventLogItem } from '../types';
import { PipelineStatusPill } from '../components/ScoreBadge';

interface Props {
  onRefreshGlobal: () => Promise<void>;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

export function FeishuHubView({ onRefreshGlobal, onToast }: Props) {
  const [statusData, setStatusData] = useState<{
    webhook_live: boolean;
    bitable_live: boolean;
    mode: string;
    bitable_rows: any[];
    logs: FeishuEventLogItem[];
  } | null>(null);
  const [loading, setLoading] = useState(true);
  const [selectedCardLogId, setSelectedCardLogId] = useState<string>('');
  const [showRawJson, setShowRawJson] = useState(false);
  const [clickingAction, setClickingAction] = useState<string>('');
  const [syncingAll, setSyncingAll] = useState(false);

  // ChatOps simulator state
  const [chatInput, setChatInput] = useState('');
  const [chatHistory, setChatHistory] = useState<
    { sender: 'user' | 'bot'; text: string; time: string }[]
  >([
    {
      sender: 'bot',
      text: '🤖 你好！我是 **HirePilot 飞书招聘助手机器人**。你可以直接点击下方快捷指令或输入 `@HirePilot /统计`、`@HirePilot /高分候选人`、`@HirePilot /推进 黄骥峥` 实时操控招聘流程！',
      time: '刚刚',
    },
  ]);

  const loadFeishu = async () => {
    setLoading(true);
    try {
      const res = await api.getFeishuStatus();
      setStatusData(res);
      const cardLogs = res.logs.filter(
        (l) => l.event_type === 'screening_card' || l.event_type === 'interview_card',
      );
      if (cardLogs.length > 0 && !selectedCardLogId) {
        setSelectedCardLogId(cardLogs[0].id);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadFeishu();
  }, []);

  const cardLogs = (statusData?.logs || []).filter(
    (l) => l.event_type === 'screening_card' || l.event_type === 'interview_card',
  );
  const activeCardLog = cardLogs.find((l) => l.id === selectedCardLogId) || cardLogs[0] || null;
  const activeCard = activeCardLog?.payload?.card || null;

  const handleCardButtonClick = async (value: { action: string; candidate_id: string }) => {
    if (!value?.action || !value?.candidate_id) return;
    setClickingAction(value.action);
    try {
      const res = await api.triggerFeishuCardCallback(value.action, value.candidate_id);
      onToast(res.toast?.content || '飞书回调审批成功！', 'success');
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
    } catch (err: any) {
      onToast(err.message || '回调失败', 'error');
    } finally {
      setClickingAction('');
    }
  };

  const handleSyncAllBitable = async () => {
    if (!statusData?.bitable_rows.length) return;
    setSyncingAll(true);
    try {
      for (const row of statusData.bitable_rows) {
        await api.syncBitable(row.candidate_id);
      }
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      onToast(`已将全部 ${statusData.bitable_rows.length} 条候选人记录同步至飞书多维表格！`, 'success');
    } catch (err: any) {
      onToast(err.message, 'error');
    } finally {
      setSyncingAll(false);
    }
  };

  const handleChatOps = async (textOverride?: string) => {
    const cmd = (textOverride ?? chatInput).trim();
    if (!cmd) return;
    setChatInput('');
    const now = new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
    setChatHistory((prev) => [...prev, { sender: 'user', text: cmd, time: now }]);
    try {
      const res = await api.simulateChatOps(cmd);
      setChatHistory((prev) => [...prev, { sender: 'bot', text: res.reply, time: now }]);
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
    } catch (err: any) {
      setChatHistory((prev) => [...prev, { sender: 'bot', text: `❌ 指令执行失败: ${err.message}`, time: now }]);
    }
  };

  const headerBgMap: Record<string, string> = {
    green: 'from-emerald-600 to-teal-600',
    blue: 'from-brand-600 to-indigo-600',
    orange: 'from-amber-500 to-orange-500',
    red: 'from-rose-600 to-red-600',
  };

  return (
    <div className="space-y-6">
      {/* Status Banner */}
      <div className="rounded-2xl border border-indigo-200/70 bg-gradient-to-r from-indigo-50/80 via-white to-brand-50/70 p-5 shadow-soft">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-600 px-2.5 py-0.5 text-xs font-semibold text-white">
                <Sparkles className="h-3 w-3" />
                加分项 · 飞书（Lark）企业招聘深度融合
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  statusData?.webhook_live
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-amber-100 text-amber-800'
                }`}
              >
                {statusData?.webhook_live
                  ? 'Webhook 实时模式已接入'
                  : '交互式全真沙盒模式（可在「系统设置」填入真实飞书凭证秒切生产）'}
              </span>
            </div>
            <h2 className="mt-2 text-lg font-bold text-slate-900">
              飞书审批卡片 · 多维表格（Bitable）同步 · 群聊 ChatOps 机器人
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              下方卡片按真实飞书 Card JSON 2.0 协议渲染；点击卡片上的审批按钮将直接请求 FastAPI 真实回调接口 <code className="rounded bg-white px-1.5 py-0.5 text-[11px] text-indigo-700">POST /api/feishu/webhook/card</code> 并实时改写系统招聘状态！
            </p>
          </div>
          <button
            onClick={loadFeishu}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            刷新飞书同步状态
          </button>
        </div>
      </div>

      {/* Main 2-Column Interactive Workspace: Card Preview + ChatOps */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Interactive Feishu Card Simulator */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Send className="h-4 w-4 text-brand-600" />
              <h3 className="text-sm font-bold text-slate-900">飞书交互式审批卡片（可点击实测回调）</h3>
            </div>
            <div className="flex items-center gap-2">
              {cardLogs.length > 0 && (
                <select
                  value={activeCardLog?.id || ''}
                  onChange={(e) => setSelectedCardLogId(e.target.value)}
                  className="max-w-[200px] truncate rounded-lg border border-slate-200 bg-slate-50 py-1 pl-2.5 pr-6 text-xs text-slate-700"
                >
                  {cardLogs.map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.title}
                    </option>
                  ))}
                </select>
              )}
              <button
                onClick={() => setShowRawJson(!showRawJson)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                <Code2 className="h-3.5 w-3.5" />
                {showRawJson ? '卡片视图' : '查看 Card JSON'}
              </button>
            </div>
          </div>

          {!activeCard ? (
            <div className="my-8 rounded-xl border border-dashed border-slate-200 p-8 text-center text-xs text-slate-400">
              尚未推送过飞书审批卡片。请先在「总览」一键加载演示包，或在「场景一 / 场景二」点击「推送飞书审批卡片」。
            </div>
          ) : showRawJson ? (
            <pre className="mt-4 max-h-[420px] overflow-auto rounded-xl bg-slate-900 p-4 text-[11px] leading-relaxed text-emerald-300">
              {JSON.stringify(activeCardLog?.payload, null, 2)}
            </pre>
          ) : (
            <div className="mt-4 overflow-hidden rounded-2xl border border-slate-200 shadow-card">
              {/* Authentic Lark Card Header */}
              <div
                className={`bg-gradient-to-r px-5 py-3.5 text-white ${
                  headerBgMap[activeCard.header?.template] || headerBgMap.blue
                }`}
              >
                <p className="text-sm font-bold">{activeCard.header?.title?.content}</p>
                {activeCard.header?.subtitle?.content && (
                  <p className="mt-0.5 text-xs text-white/85">{activeCard.header.subtitle.content}</p>
                )}
              </div>

              {/* Lark Card Body Elements */}
              <div className="space-y-3.5 bg-white p-5 text-xs">
                {(activeCard.elements || []).map((el: any, idx: number) => {
                  if (el.tag === 'hr') return <hr key={idx} className="border-slate-100" />;
                  if (el.tag === 'div' && el.fields) {
                    return (
                      <div key={idx} className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3">
                        {el.fields.map((f: any, fi: number) => {
                          const [k, ...rest] = String(f.text?.content || '').split('\n');
                          return (
                            <div key={fi}>
                              <p className="text-[11px] text-slate-500">{k.replace(/\*\*/g, '')}</p>
                              <p className="mt-0.5 font-bold text-slate-900">
                                {rest.join(' ').replace(/\*\*/g, '')}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    );
                  }
                  if (el.tag === 'div' && el.text) {
                    return (
                      <div key={idx} className="whitespace-pre-wrap leading-relaxed text-slate-700">
                        {String(el.text.content || '').replace(/\*\*/g, '')}
                      </div>
                    );
                  }
                  if (el.tag === 'action' && el.actions) {
                    return (
                      <div key={idx} className="flex flex-wrap items-center gap-2 pt-1">
                        {el.actions.map((btn: any, bi: number) => {
                          const style =
                            btn.type === 'primary'
                              ? 'bg-brand-500 text-white hover:bg-brand-600'
                              : btn.type === 'danger'
                              ? 'border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100'
                              : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50';
                          const isBusy = clickingAction === btn.value?.action;
                          return (
                            <button
                              key={bi}
                              disabled={Boolean(clickingAction)}
                              onClick={() => handleCardButtonClick(btn.value)}
                              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition disabled:opacity-50 ${style}`}
                            >
                              {isBusy && <Loader2 className="h-3 w-3 animate-spin" />}
                              {btn.text?.content}
                            </button>
                          );
                        })}
                      </div>
                    );
                  }
                  if (el.tag === 'note') {
                    return (
                      <p key={idx} className="text-[11px] text-slate-400">
                        {el.elements?.[0]?.content}
                      </p>
                    );
                  }
                  return null;
                })}
              </div>
            </div>
          )}
        </div>

        {/* Right: Feishu Group ChatOps Bot Simulator */}
        <div className="flex flex-col rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft xl:col-span-5">
          <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div className="flex min-w-0 items-center gap-2">
              <Bot className="h-4 w-4 shrink-0 text-indigo-600" />
              <h3 className="truncate text-sm font-bold text-slate-900">飞书群 ChatOps 机器人</h3>
            </div>
            <span className="shrink-0 rounded bg-indigo-50 px-2 py-0.5 font-mono text-[10px] text-indigo-700">
              /webhook/event
            </span>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {['@HirePilot /统计', '@HirePilot /高分候选人', '@HirePilot /推进 黄骥峥', '@HirePilot /帮助'].map(
              (preset) => (
                <button
                  key={preset}
                  onClick={() => handleChatOps(preset)}
                  className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:bg-indigo-50 hover:text-indigo-700"
                >
                  {preset}
                </button>
              ),
            )}
          </div>

          <div className="mt-3 flex-1 space-y-3 overflow-y-auto rounded-xl bg-slate-50/80 p-3.5" style={{ minHeight: 250, maxHeight: 340 }}>
            {chatHistory.map((m, i) => (
              <div key={i} className={`flex flex-col ${m.sender === 'user' ? 'items-end' : 'items-start'}`}>
                <div
                  className={`max-w-[90%] whitespace-pre-wrap rounded-xl px-3.5 py-2.5 text-xs leading-relaxed ${
                    m.sender === 'user'
                      ? 'bg-brand-500 text-white'
                      : 'border border-slate-200/80 bg-white text-slate-700'
                  }`}
                >
                  {m.text.replace(/\*\*/g, '')}
                </div>
                <span className="mt-0.5 text-[10px] text-slate-400">{m.time}</span>
              </div>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleChatOps();
            }}
            className="mt-3 flex gap-2"
          >
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="输入群聊指令，如 @HirePilot /推进 陈工"
              className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-brand-400 focus:bg-white"
            />
            <button
              type="submit"
              className="inline-flex items-center gap-1 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800"
            >
              <Terminal className="h-3.5 w-3.5" />
              发送
            </button>
          </form>
        </div>
      </div>

      {/* Feishu Bitable Live Sync View */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-emerald-600" />
            <div>
              <h3 className="text-sm font-bold text-slate-900">飞书多维表格（Bitable）候选人数据中枢</h3>
              <p className="text-xs text-slate-500">
                实时映射飞书多维表格字段：候选人、匹配分、证据核验率、AI初筛结论、流程状态与 Bitable Record ID
              </p>
            </div>
          </div>
          <button
            onClick={handleSyncAllBitable}
            disabled={syncingAll || !statusData?.bitable_rows.length}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-50"
          >
            {syncingAll ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
            一键全量同步至飞书多维表格
          </button>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[720px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-y border-slate-200 bg-slate-50/80 text-slate-500">
                <th className="px-3 py-2.5 font-semibold">候选人</th>
                <th className="px-3 py-2.5 font-semibold">应聘岗位</th>
                <th className="px-3 py-2.5 font-semibold">匹配分</th>
                <th className="px-3 py-2.5 font-semibold">证据核验</th>
                <th className="px-3 py-2.5 font-semibold">AI 初筛建议</th>
                <th className="px-3 py-2.5 font-semibold">流程状态</th>
                <th className="px-3 py-2.5 font-semibold">Bitable Record ID</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(statusData?.bitable_rows || []).map((row) => (
                <tr key={row.candidate_id} className="hover:bg-slate-50/70">
                  <td className="px-3 py-3 font-semibold text-slate-900">{row.name}</td>
                  <td className="px-3 py-3 text-slate-600">{row.job_title}</td>
                  <td className="px-3 py-3 font-bold tabular-nums text-brand-600">{row.overall_score}</td>
                  <td className="px-3 py-3 text-emerald-700">{row.grounding_rate}%</td>
                  <td className="px-3 py-3 text-slate-700">{row.recommendation}</td>
                  <td className="px-3 py-3">
                    <PipelineStatusPill status={row.pipeline_status} label={row.pipeline_status_label} />
                  </td>
                  <td className="px-3 py-3 font-mono text-[11px] text-slate-500">
                    {row.synced ? (
                      <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-emerald-700">
                        <ExternalLink className="h-3 w-3" />
                        {row.record_id}
                      </span>
                    ) : (
                      <span className="text-slate-400">未同步</span>
                    )}
                  </td>
                </tr>
              ))}
              {(!statusData || statusData.bitable_rows.length === 0) && (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-400">
                    暂无候选人数据
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit Event Log */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <h3 className="text-sm font-bold text-slate-900">飞书双向集成事件审计日志（最近 {statusData?.logs.length || 0} 条）</h3>
        <div className="mt-3 space-y-2">
          {(statusData?.logs || []).slice(0, 10).map((log) => (
            <div
              key={log.id}
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-slate-50/60 px-3.5 py-2.5 text-xs"
            >
              <div className="flex items-center gap-2">
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                    log.direction === 'inbound'
                      ? 'bg-violet-100 text-violet-800'
                      : 'bg-brand-100 text-brand-800'
                  }`}
                >
                  {log.direction === 'inbound' ? 'INBOUND' : 'OUTBOUND'}
                </span>
                <span className="font-medium text-slate-800">{log.title}</span>
                <span className="rounded bg-white px-1.5 py-0.5 text-[10px] text-slate-500 ring-1 ring-slate-200">
                  {log.mode === 'live' ? 'Live API' : 'Sandbox'}
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                {log.created_at ? new Date(log.created_at).toLocaleString('zh-CN') : ''}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
