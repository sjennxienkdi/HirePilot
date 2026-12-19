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
  FileText,
  Calendar,
  ShieldCheck,
  Copy,
  ChevronDown,
  ChevronUp,
  Clock,
  Lock,
  AlertTriangle,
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
  const [cliStatus, setCliStatus] = useState<{
    installed: boolean;
    authenticated: boolean;
    allow_live_cli_writes: boolean;
    executable: string;
    version: string;
    auth_summary: string;
    mode: string;
    install_guide: { step: string; cmd: string }[];
  } | null>(null);

  const [loading, setLoading] = useState(true);
  const [selectedCardLogId, setSelectedCardLogId] = useState<string>('');
  const [showRawJson, setShowRawJson] = useState(false);
  const [clickingAction, setClickingAction] = useState<string>('');
  const [syncingAll, setSyncingAll] = useState(false);

  // lark-cli Suite Panel states
  const [cliCandidateId, setCliCandidateId] = useState<string>('');
  const [dryRun, setDryRun] = useState<boolean>(true);
  const [showInstallGuide, setShowInstallGuide] = useState<boolean>(false);
  const [chatIdInput, setChatIdInput] = useState<string>('oc_recruitment_demo_group');
  const [busyAction, setBusyAction] = useState<string>('');
  const [docResult, setDocResult] = useState<any>(null);
  const [agendaResult, setAgendaResult] = useState<any>(null);
  const [selectedSlotIdx, setSelectedSlotIdx] = useState<number>(0);
  const [lastCliConsole, setLastCliConsole] = useState<{
    command: string;
    output: string;
    mode: string;
    dry_run: boolean;
  } | null>(null);
  const [showDocMarkdown, setShowDocMarkdown] = useState<boolean>(false);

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
      const [res, cli] = await Promise.all([api.getFeishuStatus(), api.getLarkCliStatus()]);
      setStatusData(res);
      setCliStatus(cli);
      const cardLogs = res.logs.filter(
        (l) => l.event_type === 'screening_card' || l.event_type === 'interview_card',
      );
      if (cardLogs.length > 0 && !selectedCardLogId) {
        setSelectedCardLogId(cardLogs[0].id);
      }
      if (res.bitable_rows.length > 0 && !cliCandidateId) {
        setCliCandidateId(res.bitable_rows[0].candidate_id);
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

  const handleCreateDoc = async () => {
    if (!cliCandidateId) {
      onToast('请先选择一位候选人', 'error');
      return;
    }
    setBusyAction('doc');
    try {
      const res = await api.larkCliCreateDoc(cliCandidateId, dryRun);
      setDocResult(res);
      setLastCliConsole({
        command: res.command,
        output: res.cli_output,
        mode: res.mode,
        dry_run: res.dry_run,
      });
      await loadFeishu();
      onToast(
        res.executed_live
          ? `真实飞书云文档题本创建成功：${res.doc_url}`
          : `已生成飞书云文档题本 --dry-run 预演（未创建真实云文档）`,
        'success',
      );
    } catch (err: any) {
      await loadFeishu();
      onToast(err.message || '生成云文档失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleQueryAgenda = async () => {
    setBusyAction('agenda');
    try {
      const res = await api.larkCliCalendarAgenda(dryRun, '陈锋（技术面试官）', 15);
      setAgendaResult(res);
      setSelectedSlotIdx(0);
      setLastCliConsole({
        command: res.command,
        output: res.cli_output,
        mode: res.mode,
        dry_run: res.dry_run,
      });
      await loadFeishu();
      onToast(
        `${res.data_source_label}：已结合 ±${res.buffer_minutes} 分钟缓冲推荐 ${res.recommended_slots.length} 个无冲突空档`,
        'success',
      );
    } catch (err: any) {
      await loadFeishu();
      onToast(err.message || '查询飞书日程失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleScheduleInterview = async () => {
    if (!cliCandidateId) {
      onToast('请先选择候选人', 'error');
      return;
    }
    const slot = agendaResult?.recommended_slots?.[selectedSlotIdx];
    if (!slot) {
      onToast('请先点击「查日程忙闲」获取推荐空档', 'info');
      return;
    }
    setBusyAction('schedule');
    try {
      const idempotencyKey = `sched_${cliCandidateId}_${slot.start}_${slot.end}`.replace(/[^a-zA-Z0-9_-]/g, '_');
      const res = await api.larkCliScheduleInterview({
        candidate_id: cliCandidateId,
        slot_start: slot.start,
        slot_end: slot.end,
        interviewer_name: '陈锋（技术面试官）',
        doc_url: docResult?.doc_url || '',
        dry_run: dryRun,
        buffer_minutes: agendaResult?.buffer_minutes ?? 15,
        idempotency_key: idempotencyKey,
      });
      setLastCliConsole({
        command: res.command,
        output: res.cli_output,
        mode: res.mode,
        dry_run: res.dry_run,
      });
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      onToast(
        res.dry_run
          ? `已生成面试日程 --dry-run 预演草案（${slot.start}），未创建真实日程且候选人状态保持不变`
          : `${res.idempotent_replay ? '幂等复用' : '真实'}飞书日程预约成功（事件 ID: ${res.event_id}），候选人状态已推进为「${res.pipeline_status_label}」！`,
        'success',
      );
    } catch (err: any) {
      await loadFeishu();
      onToast(err.message || '预约飞书日程失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleSendIMViaCLI = async () => {
    if (!cliCandidateId) {
      onToast('请先选择候选人', 'error');
      return;
    }
    setBusyAction('im');
    try {
      const res = await api.larkCliSendIM({
        candidate_id: cliCandidateId,
        chat_id: chatIdInput,
        doc_url: docResult?.doc_url || '',
        dry_run: dryRun,
      });
      setLastCliConsole({
        command: res.command,
        output: res.cli_output,
        mode: res.mode,
        dry_run: res.dry_run,
      });
      await loadFeishu();
      onToast(
        res.executed_live
          ? '已通过 lark-cli (--as bot) 真实发送至飞书群！'
          : '已生成 lark-cli 群速报 --dry-run 预演指令（未真实发送）',
        'success',
      );
    } catch (err: any) {
      await loadFeishu();
      onToast(err.message || 'CLI 发送失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleCopyText = (text: string) => {
    navigator.clipboard?.writeText(text);
    onToast('已复制到剪贴板', 'info');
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
                  cliStatus?.authenticated
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-violet-100 text-violet-800'
                }`}
              >
                {cliStatus?.authenticated
                  ? `lark-cli Live 已授权 (${cliStatus.version})`
                  : 'lark-cli 全真预演沙盒（安装并 auth login 后秒切真实套件）'}
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  cliStatus?.allow_live_cli_writes
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-slate-200 text-slate-700'
                }`}
              >
                <Lock className="h-3 w-3" />
                {cliStatus?.allow_live_cli_writes ? '服务端 Live 写入：已允许' : '服务端 Live 写入：已锁定关闭'}
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  statusData?.webhook_live
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-amber-100 text-amber-800'
                }`}
              >
                {statusData?.webhook_live ? 'Webhook 实时推送' : '交互式审批卡片沙盒'}
              </span>
            </div>
            <h2 className="mt-2 text-lg font-bold text-slate-900">
              lark-cli 官方套件联动（云文档 · 日历约面 · 群速报）+ 审批卡片 + 多维表格 + ChatOps
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              基于飞书官方 <code className="rounded bg-white px-1.5 py-0.5 text-[11px] text-indigo-700">@larksuite/cli</code> 三层命令架构（快捷命令 <code className="rounded bg-white px-1 text-[11px]">+create/+agenda</code>、双身份隔离 <code className="rounded bg-white px-1 text-[11px]">--as user|bot</code>、安全闸门 <code className="rounded bg-white px-1 text-[11px]">--dry-run</code>）打通企业招聘端到端闭环。
            </p>
          </div>
          <button
            onClick={loadFeishu}
            disabled={loading}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            探测 CLI 与同步状态
          </button>
        </div>
      </div>

      {/* NEW: Official lark-cli Enterprise Suite Orchestrator */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-3 border-b border-slate-100 pb-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-emerald-400">
              <Terminal className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                飞书官方 <code className="font-mono text-indigo-600">lark-cli</code> 企业套件联动（云文档题本 · 日历约面 · 群速报）
              </h3>
              <p className="text-xs text-slate-500">{cliStatus?.auth_summary || '正在探测本机 lark-cli 运行时...'}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Dry-Run Harness Safety Gate */}
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-1.5 text-xs font-semibold text-amber-800">
              <input
                type="checkbox"
                checked={dryRun}
                onChange={(e) => setDryRun(e.target.checked)}
                className="rounded border-amber-300 text-amber-600 focus:ring-amber-500"
              />
              <ShieldCheck className="h-3.5 w-3.5" />
              --dry-run 安全预演闸门
            </label>
            <button
              onClick={() => setShowInstallGuide(!showInstallGuide)}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              3步真实飞书接入指引
              {showInstallGuide ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

        {/* Collapsible 3-step official lark-cli setup guide */}
        {showInstallGuide && cliStatus?.install_guide && (
          <div className="mt-4 grid grid-cols-1 gap-2.5 rounded-xl border border-indigo-100 bg-indigo-50/40 p-4 sm:grid-cols-2 lg:grid-cols-4">
            {cliStatus.install_guide.map((item) => (
              <div key={item.step} className="rounded-lg bg-white p-3 ring-1 ring-indigo-100">
                <p className="text-[11px] font-bold text-indigo-800">{item.step}</p>
                <div className="mt-1.5 flex items-center justify-between gap-2 rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-emerald-300">
                  <span className="truncate">{item.cmd}</span>
                  <button
                    onClick={() => handleCopyText(item.cmd)}
                    className="shrink-0 text-slate-400 hover:text-white"
                    title="复制命令"
                  >
                    <Copy className="h-3 w-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Server-side Live Write Gate Notice */}
        {!dryRun && cliStatus && !cliStatus.allow_live_cli_writes && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-2 text-xs text-amber-800">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>
              当前服务端已关闭真实 CLI 写入开关（<code className="font-mono">ENABLE_LIVE_FEISHU_CLI_WRITES=false</code>
              ）。取消勾选 <code className="font-mono">--dry-run</code> 提交真实写操作将被服务端安全闸门（HTTP 403）拦截；请在服务器{' '}
              <code className="font-mono">.env</code> 显式开启并完成 <code className="font-mono">lark-cli auth login</code> 后执行。
            </span>
          </div>
        )}

        {/* Candidate selector bar */}
        <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl bg-slate-50 p-3">
          <span className="text-xs font-semibold text-slate-700">目标候选人：</span>
          <select
            value={cliCandidateId}
            onChange={(e) => {
              setCliCandidateId(e.target.value);
              setDocResult(null);
            }}
            className="min-w-[240px] flex-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-brand-400"
          >
            {(!statusData || statusData.bitable_rows.length === 0) && (
              <option value="">暂无候选人（请先在总览加载演示包）</option>
            )}
            {(statusData?.bitable_rows || []).map((r) => (
              <option key={r.candidate_id} value={r.candidate_id}>
                {r.name} — {r.job_title}（{Number(r.overall_score).toFixed(1)} / 10 · {r.pipeline_status_label}）
              </option>
            ))}
          </select>
          <span className="text-[11px] text-slate-500">
            身份隔离：云文档/日历走 <code className="rounded bg-white px-1 font-mono text-brand-700">--as user</code>，群速报走{' '}
            <code className="rounded bg-white px-1 font-mono text-violet-700">--as bot</code>
          </span>
        </div>

        {/* 3 Enterprise Workflow Action Cards */}
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* Card 1: Feishu Docs Interview Workbook */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-slate-50/40 p-4">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
                  <FileText className="h-4 w-4 text-emerald-600" />
                  1. 生成飞书云文档面试题本
                </span>
                <span className="rounded bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-700">
                  docs +create
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                把 5 维证据评估、RedFlag 风险清单与 12 道定制题及评分标准转为 Markdown，一键写入飞书云文档供面试官边面边记。
              </p>
              {docResult && (
                <div className="mt-3 rounded-lg border border-emerald-200 bg-white p-2.5 text-[11px]">
                  <p className="truncate font-semibold text-emerald-800">{docResult.title}</p>
                  <p className="mt-1 truncate font-mono text-[10px] text-slate-500">
                    {docResult.doc_url ? docResult.doc_url : '仅预演草案（未创建真实飞书云文档）'}
                  </p>
                  <button
                    onClick={() => setShowDocMarkdown(!showDocMarkdown)}
                    className="mt-1.5 text-[11px] font-semibold text-brand-600 hover:underline"
                  >
                    {showDocMarkdown ? '收起题本 Markdown' : '预览完整云文档内容 →'}
                  </button>
                </div>
              )}
            </div>
            <button
              onClick={handleCreateDoc}
              disabled={busyAction === 'doc' || !cliCandidateId}
              className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-700 disabled:opacity-50"
            >
              {busyAction === 'doc' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileText className="h-3.5 w-3.5" />}
              {dryRun ? '预演生成云文档 (--dry-run)' : '正式创建飞书云文档'}
            </button>
          </div>

          {/* Card 2: Feishu Calendar Busy/Free + Auto-Schedule */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-slate-50/40 p-4">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
                  <Calendar className="h-4 w-4 text-brand-600" />
                  2. 日历忙闲扫描 & 智能约面
                </span>
                <span className="rounded bg-brand-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-brand-700">
                  calendar +agenda
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                查询面试官未来 3 个工作日飞书日程避让冲突，一键预约带飞书视频会议与云文档题本链接的正式面试日程。
              </p>

              {agendaResult && (
                <div className="mt-3 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        agendaResult.data_source === 'real_calendar'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {agendaResult.data_source_label ||
                        (agendaResult.data_source === 'real_calendar' ? '真实飞书日历' : '演示样例日程')}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {agendaResult.timezone || 'Asia/Shanghai'} · ±{agendaResult.buffer_minutes ?? 15}m 缓冲
                    </span>
                  </div>
                  {Array.isArray(agendaResult.busy_events) && agendaResult.busy_events.length > 0 && (
                    <div className="rounded-lg border border-slate-200/80 bg-white p-2 text-[10px] text-slate-500">
                      <p className="font-semibold text-slate-600">
                        已识别占忙会议（{agendaResult.busy_events.length} 场）：
                      </p>
                      <ul className="mt-1 space-y-0.5">
                        {agendaResult.busy_events.slice(0, 3).map((ev: any, i: number) => (
                          <li key={i} className="truncate">
                            · {ev.start?.slice(5, 16)} ~ {ev.end?.slice(11, 16)} {ev.title}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <p className="text-[10px] font-semibold text-slate-500">推荐无冲突 60 分钟空档：</p>
                  {agendaResult.recommended_slots.map((slot: any, idx: number) => (
                    <button
                      key={slot.slot_id}
                      type="button"
                      onClick={() => setSelectedSlotIdx(idx)}
                      className={`flex w-full items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-left text-[11px] transition ${
                        selectedSlotIdx === idx
                          ? 'border-brand-500 bg-brand-50 font-semibold text-brand-800'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      <Clock className="h-3 w-3 shrink-0" />
                      <span className="truncate">{slot.label}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="mt-4 flex gap-2">
              <button
                onClick={handleQueryAgenda}
                disabled={busyAction === 'agenda'}
                className="inline-flex flex-1 items-center justify-center gap-1 rounded-xl border border-brand-200 bg-white px-2.5 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-50 disabled:opacity-50"
              >
                {busyAction === 'agenda' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Calendar className="h-3.5 w-3.5" />}
                查日程忙闲
              </button>
              <button
                onClick={handleScheduleInterview}
                disabled={busyAction === 'schedule' || !agendaResult || !cliCandidateId}
                className="inline-flex flex-1 items-center justify-center gap-1 rounded-xl bg-brand-500 px-2.5 py-2 text-xs font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
              >
                {busyAction === 'schedule' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
                {dryRun ? '预演约面' : '确认约面'}
              </button>
            </div>
          </div>

          {/* Card 3: Bot Identity IM Dispatch */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-slate-50/40 p-4">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
                  <Send className="h-4 w-4 text-violet-600" />
                  3. CLI 机器人推送招聘群速报
                </span>
                <span className="rounded bg-violet-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-violet-700">
                  im +messages-send
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                以机器人身份（<code className="font-mono">--as bot</code>）将候选人校准分、证据核验率与刚生成的云文档题本直链推送至指定招聘群。
              </p>
              <div className="mt-3">
                <label className="mb-1 block text-[10px] font-semibold text-slate-500">目标飞书群 Chat ID</label>
                <input
                  value={chatIdInput}
                  onChange={(e) => setChatIdInput(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[11px] text-slate-700 outline-none focus:border-violet-400"
                />
              </div>
            </div>
            <button
              onClick={handleSendIMViaCLI}
              disabled={busyAction === 'im' || !cliCandidateId}
              className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-violet-600 px-3 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-violet-700 disabled:opacity-50"
            >
              {busyAction === 'im' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
              {dryRun ? '预演推送群速报 (--dry-run)' : '通过 CLI 推送至飞书群'}
            </button>
          </div>
        </div>

        {/* Live CLI Command & Output Audit Console */}
        {lastCliConsole && (
          <div className="mt-4 overflow-hidden rounded-xl border border-slate-800 bg-slate-950 text-xs">
            <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-3.5 py-2">
              <div className="flex items-center gap-2">
                <Terminal className="h-3.5 w-3.5 text-emerald-400" />
                <span className="font-mono text-[11px] font-semibold text-slate-200">
                  lark-cli 执行与审计终端（{lastCliConsole.mode === 'live' ? 'LIVE' : 'SANDBOX'} ·{' '}
                  {lastCliConsole.dry_run ? 'DRY-RUN' : 'EXECUTE'}）
                </span>
              </div>
              <button
                onClick={() => handleCopyText(lastCliConsole.command)}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300 hover:bg-slate-700"
              >
                <Copy className="h-3 w-3" />
                复制命令
              </button>
            </div>
            <div className="space-y-2 p-3.5 font-mono text-[11px] leading-relaxed">
              <p className="break-all text-emerald-400">$ {lastCliConsole.command}</p>
              <pre className="whitespace-pre-wrap text-slate-300">{lastCliConsole.output}</pre>
            </div>
          </div>
        )}

        {/* Expandable Markdown Preview of Generated Feishu Doc */}
        {showDocMarkdown && docResult?.markdown_preview && (
          <div className="mt-4 rounded-xl border border-emerald-200 bg-emerald-50/30 p-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-bold text-emerald-900">飞书云文档题本 Markdown 原文预览</span>
              <button
                onClick={() => handleCopyText(docResult.markdown_preview)}
                className="inline-flex items-center gap-1 rounded-lg bg-white px-2.5 py-1 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200 hover:bg-emerald-50"
              >
                <Copy className="h-3 w-3" />
                复制全文
              </button>
            </div>
            <pre className="max-h-72 overflow-y-auto whitespace-pre-wrap rounded-lg bg-white p-3.5 text-[11px] leading-relaxed text-slate-700 ring-1 ring-emerald-100">
              {docResult.markdown_preview}
            </pre>
          </div>
        )}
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

          <div
            className="mt-3 flex-1 space-y-3 overflow-y-auto rounded-xl bg-slate-50/80 p-3.5"
            style={{ minHeight: 250, maxHeight: 340 }}
          >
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
                <th className="px-3 py-2.5 font-semibold">匹配分 (0-10)</th>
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
                  <td className="px-3 py-3 font-bold tabular-nums text-brand-600">
                    {Number(row.overall_score).toFixed(1)} / 10
                  </td>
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
        <h3 className="text-sm font-bold text-slate-900">
          飞书双向集成与 CLI 审计日志（最近 {statusData?.logs.length || 0} 条）
        </h3>
        <div className="mt-3 space-y-2">
          {(statusData?.logs || []).slice(0, 12).map((log) => (
            <div
              key={log.id}
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-slate-50/60 px-3.5 py-2.5 text-xs"
            >
              <div className="flex items-center gap-2">
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                    log.direction === 'inbound'
                      ? 'bg-violet-100 text-violet-800'
                      : log.event_type.startsWith('lark_cli')
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-brand-100 text-brand-800'
                  }`}
                >
                  {log.event_type.startsWith('lark_cli')
                    ? 'LARK-CLI'
                    : log.direction === 'inbound'
                    ? 'INBOUND'
                    : 'OUTBOUND'}
                </span>
                <span className="font-medium text-slate-800">{log.title}</span>
                <span className="rounded bg-white px-1.5 py-0.5 text-[10px] text-slate-500 ring-1 ring-slate-200">
                  {log.mode === 'live' ? 'Live' : 'Sandbox'}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                    log.status === 'failed'
                      ? 'bg-rose-100 text-rose-700'
                      : log.status === 'dry_run'
                      ? 'bg-amber-100 text-amber-800'
                      : 'bg-emerald-100 text-emerald-700'
                  }`}
                >
                  {log.status || 'success'}
                </span>
                {log.external_id && (
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                    ID: {log.external_id}
                  </span>
                )}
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
