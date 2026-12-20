import React, { useEffect, useMemo, useState } from 'react';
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
  Wifi,
  WifiOff,
  Upload,
  Zap,
  Database,
  KeyRound,
  Video,
} from 'lucide-react';
import { api } from '../api';
import type { FeishuChatItem, FeishuEventLogItem, FeishuWsStatus, JobDescriptionItem } from '../types';
import { PipelineStatusPill } from '../components/ScoreBadge';
import { ScheduleMeetingModal } from '../components/ScheduleMeetingModal';
import { AiInviteModal } from '../components/AiInviteModal';

interface Props {
  jds?: JobDescriptionItem[];
  onRefreshGlobal: () => Promise<void>;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

export function FeishuHubView({ jds = [], onRefreshGlobal, onToast }: Props) {
  const [statusData, setStatusData] = useState<{
    app_configured: boolean;
    app_bot_live: boolean;
    default_chat_id: string;
    ws_status: FeishuWsStatus;
    active_jd_id: string;
    active_jd_title: string;
    auto_doc_on_advance: boolean;
    auto_sync_bitable: boolean;
    bitable_url: string;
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

  const [chats, setChats] = useState<FeishuChatItem[]>([]);
  const [selectedChatId, setSelectedChatId] = useState<string>('');
  const [showHotConfig, setShowHotConfig] = useState<boolean>(false);
  const [hotAppId, setHotAppId] = useState<string>('');
  const [hotAppSecret, setHotAppSecret] = useState<string>('');
  const [savingHotCreds, setSavingHotCreds] = useState<boolean>(false);
  const [loading, setLoading] = useState(true);
  const [selectedCardLogId, setSelectedCardLogId] = useState<string>('');
  const [inlineUpdatedCard, setInlineUpdatedCard] = useState<any>(null);
  const [showRawJson, setShowRawJson] = useState(false);
  const [clickingAction, setClickingAction] = useState<string>('');
  const [syncingAll, setSyncingAll] = useState(false);
  const [updatingRowId, setUpdatingRowId] = useState<string>('');
  const [meetingTarget, setMeetingTarget] = useState<{
    candidate: { id: string; jd_id: string; name: string; overall_score: number };
    jdTitle: string;
  } | null>(null);
  const [aiInviteTarget, setAiInviteTarget] = useState<{
    candidate: { id: string; jd_id: string; name: string; overall_score: number };
    jdTitle: string;
  } | null>(null);
  const [updatingJdId, setUpdatingJdId] = useState<string>('');
  const [showClosedBitableRows, setShowClosedBitableRows] = useState<boolean>(false);
  const [collapsedJdGroups, setCollapsedJdGroups] = useState<Record<string, boolean>>({});
  const [bootstrappingBitable, setBootstrappingBitable] = useState(false);
  const [testingConn, setTestingConn] = useState(false);
  const [restartingWs, setRestartingWs] = useState(false);
  const [droppingResume, setDroppingResume] = useState(false);
  const [creatingOpenApiDoc, setCreatingOpenApiDoc] = useState(false);
  const [openApiDocResult, setOpenApiDocResult] = useState<any>(null);
  const [showOpenApiMarkdown, setShowOpenApiMarkdown] = useState(false);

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

  // Natural-language Feishu Copilot Agent & ChatOps state
  const [chatInput, setChatInput] = useState('');
  const [sendingChat, setSendingChat] = useState(false);
  const [chatHistory, setChatHistory] = useState<
    { sender: 'user' | 'bot'; text: string; time: string; tools?: { tool: string; ok: boolean }[] }[]
  >([
    {
      sender: 'bot',
      text: '🤖 你好！我是 **HirePilot 飞书自进化招聘 Agent**（私聊与本控制台共用 30 工具编排引擎）。直接用大白话吩咐我发 JD 建岗、管理岗位招满关闭与人才库活跃度巡检淘汰、按需跨岗捞人、生成云文档报告、维护多维表格或约面管日程！',
      time: '刚刚',
    },
  ]);

  const loadFeishu = async () => {
    setLoading(true);
    try {
      const [res, cli] = await Promise.all([api.getFeishuStatus(), api.getLarkCliStatus()]);
      setStatusData(res);
      setCliStatus(cli);
      if (!res.app_configured) {
        setShowHotConfig(true);
      }
      if (res.default_chat_id) {
        setSelectedChatId((prev) => prev || res.default_chat_id);
        setChatIdInput((prev) => (prev === 'oc_recruitment_demo_group' ? res.default_chat_id : prev));
      }
      if (res.app_configured) {
        api
          .listFeishuChats()
          .then((cRes) => {
            if (cRes.items?.length) setChats(cRes.items);
          })
          .catch(() => {});
      }
      const cardLogs = res.logs.filter((l) =>
        ['screening_card', 'interview_card', 'jd_selection_card', 'jd_created_card'].includes(l.event_type),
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

  const cardLogs = (statusData?.logs || []).filter((l) =>
    ['screening_card', 'interview_card', 'jd_selection_card', 'jd_created_card'].includes(l.event_type),
  );
  const activeCardLog = cardLogs.find((l) => l.id === selectedCardLogId) || cardLogs[0] || null;
  const activeCard = inlineUpdatedCard || activeCardLog?.payload?.card || null;
  const activeCardCandidate = statusData?.bitable_rows.find(
    (row) => row.candidate_id === activeCardLog?.candidate_id,
  );
  const selectedCandidateRow = statusData?.bitable_rows.find(
    (row) => row.candidate_id === cliCandidateId,
  );

  const activeCardSubtitle = useMemo(() => {
    const original = String(activeCard?.header?.subtitle?.content || '');
    const currentLabel = activeCardCandidate?.pipeline_status_label;
    if (!currentLabel) return original;
    if (original.includes('当前状态：')) {
      return original.replace(/当前状态：[^|]+/, '当前状态：' + currentLabel);
    }
    return original ? original + ' | 当前状态：' + currentLabel : '当前状态：' + currentLabel;
  }, [activeCard, activeCardCandidate]);

  const handleSelectCardLog = (logId: string) => {
    setSelectedCardLogId(logId);
    setInlineUpdatedCard(null);
  };

  const handleSaveHotCredentials = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hotAppId.trim() || !hotAppSecret.trim()) {
      onToast('请同时输入飞书 App ID 和 App Secret', 'error');
      return;
    }
    setSavingHotCreds(true);
    try {
      await api.updateSettings({
        feishu_app_id: hotAppId.trim(),
        feishu_app_secret: hotAppSecret.trim(),
        feishu_enable_ws: true,
        feishu_auto_doc_on_advance: true,
        feishu_auto_sync_bitable: true,
      });
      const testRes = await api.testFeishuConnection();
      if (testRes.chats?.length) {
        setChats(testRes.chats);
        if (!selectedChatId && testRes.chats[0]?.chat_id) {
          await api.updateSettings({ feishu_default_chat_id: testRes.chats[0].chat_id });
          setSelectedChatId(testRes.chats[0].chat_id);
        }
      }
      setHotAppId('');
      setHotAppSecret('');
      if (testRes.ok) {
        setShowHotConfig(false);
      }
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      setTimeout(() => {
        loadFeishu().catch(() => {});
      }, 1500);
      onToast(
        testRes.ok
          ? `凭证已热写入本地 .env 并连上飞书！${testRes.message}`
          : `凭证已热写入 .env，但连通性校验未通过：${testRes.message}`,
        testRes.ok ? 'success' : 'error',
      );
    } catch (err: any) {
      onToast(err.message || '保存飞书凭证失败', 'error');
    } finally {
      setSavingHotCreds(false);
    }
  };

  const handleTestConnection = async () => {
    setTestingConn(true);
    try {
      const res = await api.testFeishuConnection();
      if (res.chats?.length) {
        setChats(res.chats);
      }
      onToast(res.message, res.ok ? 'success' : 'error');
      await loadFeishu();
    } catch (err: any) {
      onToast(err.message || '连接探测失败', 'error');
    } finally {
      setTestingConn(false);
    }
  };

  const handleRestartWs = async () => {
    setRestartingWs(true);
    try {
      const res = await api.restartFeishuWs();
      onToast(
        res.ws_status.state === 'connected' || res.ws_status.state === 'starting'
          ? '已触发飞书 WebSocket 长连接重连，正在建立通道...'
          : `长连接状态：${res.ws_status.state}${res.ws_status.last_error ? `（${res.ws_status.last_error}）` : ''}`,
        res.ws_status.state === 'error' ? 'error' : 'info',
      );
      setTimeout(() => {
        loadFeishu().catch(() => {});
      }, 1200);
    } catch (err: any) {
      onToast(err.message || '重连失败', 'error');
    } finally {
      setRestartingWs(false);
    }
  };

  const handleSaveDefaultChat = async (newChatId: string) => {
    setSelectedChatId(newChatId);
    if (newChatId) setChatIdInput(newChatId);
    try {
      await api.updateSettings({ feishu_default_chat_id: newChatId });
      await loadFeishu();
      onToast(
        newChatId ? `已将目标招聘群绑定为 ${newChatId}，推送审批卡片将直达该群并支持点击回调！` : '已清除默认招聘群',
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '保存招聘群失败', 'error');
    }
  };

  const handleChangeActiveJd = async (jdId: string) => {
    try {
      const res = await api.setFeishuActiveJD(jdId);
      await loadFeishu();
      onToast(
        jdId
          ? `已锁定默认筛岗岗位为「${res.active_jd_title}」，后续发简历将直接按此岗位筛选`
          : '已切换为「智能多岗反问模式」：后续发简历将自动计算各岗匹配度并弹出选项卡片请你确认！',
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '切换岗位失败', 'error');
    }
  };

  const handleBootstrapBitable = async () => {
    setBootstrappingBitable(true);
    try {
      const res = await api.bootstrapFeishuBitable();
      await loadFeishu();
      onToast(res.message, res.ok ? 'success' : 'error');
    } catch (err: any) {
      onToast(err.message || '初始化多维表格失败', 'error');
    } finally {
      setBootstrappingBitable(false);
    }
  };

  const handleCreateDocOpenAPI = async (candIdOverride?: string, notifyChat = false) => {
    const targetId = candIdOverride || cliCandidateId;
    if (!targetId) {
      onToast('请先选择一位候选人', 'error');
      return;
    }
    setCreatingOpenApiDoc(true);
    try {
      const res = await api.createFeishuDocOpenAPI(targetId, true, notifyChat, selectedChatId);
      setOpenApiDocResult(res);
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      onToast(res.message, res.ok ? 'success' : 'error');
    } catch (err: any) {
      onToast(err.message || '创建飞书云文档失败', 'error');
    } finally {
      setCreatingOpenApiDoc(false);
    }
  };

  const handleSimulateResumeDrop = async () => {
    setDroppingResume(true);
    try {
      const res = await api.simulateFeishuResumeDrop({
        jd_id: statusData?.active_jd_id || '',
      });
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      if (res.card_log_id) {
        setSelectedCardLogId(res.card_log_id);
        setInlineUpdatedCard(null);
      }
      if (res.candidate_id) {
        setCliCandidateId(res.candidate_id);
      }
      onToast(
        !res.ok
          ? res.error || '演练失败'
          : res.awaiting_jd_selection
          ? `智能多岗反问卡片已生成！AI 为「${res.candidate_preview?.name || '候选人'}」匹配出 Top ${res.ranked_jds?.length || 0} 岗位，请在下方卡片点选岗位启动深度评估！`
          : `群内丢简历演练完成！「${res.candidate_name}」匹配「${res.jd_title}」得分 ${Number(res.overall_score).toFixed(1)}/10，已生成 Card 2.0 审批卡片与 ${res.question_count} 道题`,
        res.ok ? 'success' : 'error',
      );
    } catch (err: any) {
      onToast(err.message || '演练失败', 'error');
    } finally {
      setDroppingResume(false);
    }
  };

  const handleCardButtonClick = async (value: {
    action: string;
    candidate_id?: string;
    session_id?: string;
    pending_id?: string;
    jd_id?: string;
    decision_stage?: 'screening' | 'interview';
  }) => {
    if (!value?.action) return;
    if (!value.candidate_id && !value.pending_id && !value.jd_id) return;
    setClickingAction(value.action);
    try {
      const res = await api.triggerFeishuCardCallback(
        value.action,
        value.candidate_id || '',
        value.session_id || '',
        value.decision_stage || 'screening',
        '技术负责人(飞书卡片沙盒点击)',
        { pending_id: value.pending_id || '', jd_id: value.jd_id || '' },
      );
      if (res.card?.data) {
        setInlineUpdatedCard(res.card.data);
      }
      if (res.doc_result) {
        setOpenApiDocResult(res.doc_result);
      }
      const toastType = res.toast?.type === 'warning' || res.toast?.type === 'error' ? 'info' : 'success';
      onToast(res.toast?.content || '飞书回调审批成功！', toastType);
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
      const res = await api.syncBitableAll();
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      onToast(res.message, res.ok ? (res.mode === 'live' ? 'success' : 'info') : 'error');
    } catch (err: any) {
      onToast(err.message, 'error');
    } finally {
      setSyncingAll(false);
    }
  };

  const handleInlineRowStatusChange = async (
    row: { candidate_id: string; jd_id?: string; name: string; overall_score?: number; job_title?: string },
    newStatus: string,
  ) => {
    const candidateId = row.candidate_id;
    const candidateName = row.name;
    setUpdatingRowId(candidateId);
    try {
      const res = await api.updateCandidateStatus(candidateId, newStatus);
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      if (newStatus === 'advance_interview') {
        onToast(`已将「${candidateName}」推进正式面试，可直接选择时间预定飞书视频会议！`, 'success');
        setMeetingTarget({
          candidate: {
            id: candidateId,
            jd_id: row.jd_id || '',
            name: candidateName,
            overall_score: Number(row.overall_score || 0),
          },
          jdTitle: row.job_title || '',
        });
      } else if (statusData?.bitable_live && statusData?.auto_sync_bitable) {
        onToast(
          `已将「${candidateName}」更新为「${res.candidate.pipeline_status_label}」，正在原地回写飞书多维表格对应行！`,
          'success',
        );
        setTimeout(() => {
          loadFeishu().catch(() => {});
        }, 1500);
      } else {
        onToast(`已将「${candidateName}」状态更新为「${res.candidate.pipeline_status_label}」`, 'success');
      }
    } catch (err: any) {
      onToast(err.message || '更新状态失败', 'error');
    } finally {
      setUpdatingRowId('');
    }
  };

  const handleToggleJdStatus = async (jd: JobDescriptionItem, status: 'active' | 'paused' | 'closed') => {
    setUpdatingJdId(jd.id);
    try {
      const closeReason = status === 'closed' ? '已招满结束' : status === 'paused' ? '暂缓招聘' : '';
      const res: any = await api.updateJdStatus(jd.id, { status, close_reason: closeReason });
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
      const btMsg =
        res?.bitable_action === 'pruned'
          ? `，并已自动从飞书多维表格撤下 ${res.bitable_affected_count} 条记录（本地保留历史）`
          : res?.bitable_action === 'restored'
          ? `，并已自动恢复同步 ${res.bitable_affected_count} 条候选人至飞书多维表格`
          : '';
      onToast(`已将「${jd.title}」设为「${res.status_label}」${btMsg}`, 'success');
    } catch (err: any) {
      onToast(err.message || '更新岗位状态失败', 'error');
    } finally {
      setUpdatingJdId('');
    }
  };

  const groupedBitableRows = useMemo(() => {
    const allRows = statusData?.bitable_rows || [];
    const filtered = showClosedBitableRows
      ? allRows
      : allRows.filter((r) => (r.jd_status || 'active') === 'active');
    const groups = new Map<string, { jobTitle: string; jdStatus: string; jdStatusLabel: string; rows: any[] }>();
    for (const row of filtered) {
      const title = row.job_title || '未关联岗位';
      const existing = groups.get(title);
      if (existing) {
        existing.rows.push(row);
      } else {
        groups.set(title, {
          jobTitle: title,
          jdStatus: row.jd_status || 'active',
          jdStatusLabel: row.jd_status_label || '招聘中',
          rows: [row],
        });
      }
    }
    return Array.from(groups.values())
      .map((g) => ({
        ...g,
        rows: [...g.rows].sort((a, b) => Number(b.overall_score || 0) - Number(a.overall_score || 0)),
      }))
      .sort((a, b) => a.jobTitle.localeCompare(b.jobTitle, 'zh-CN'));
  }, [statusData?.bitable_rows, showClosedBitableRows]);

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
        doc_url: selectedCandidateRow?.feishu_doc_url || openApiDocResult?.doc_url || docResult?.doc_url || '',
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
        doc_url: selectedCandidateRow?.feishu_doc_url || openApiDocResult?.doc_url || docResult?.doc_url || '',
        doc_draft_ready: Boolean(docResult || openApiDocResult),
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
    if (!cmd || sendingChat) return;
    setChatInput('');
    setSendingChat(true);
    const now = new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
    setChatHistory((prev) => [...prev, { sender: 'user', text: cmd, time: now }]);
    try {
      const res = await api.simulateChatOps(cmd);
      setChatHistory((prev) => [
        ...prev,
        {
          sender: 'bot',
          text: res.reply,
          time: now,
          tools: (res.tools_used || []).map((t) => ({ tool: t.tool, ok: t.ok })),
        },
      ]);
      await Promise.all([loadFeishu(), onRefreshGlobal()]);
    } catch (err: any) {
      setChatHistory((prev) => [...prev, { sender: 'bot', text: `❌ 指令执行失败: ${err.message}`, time: now }]);
    } finally {
      setSendingChat(false);
    }
  };

  const headerBgMap: Record<string, string> = {
    green: 'from-emerald-600 to-teal-600',
    blue: 'from-brand-600 to-indigo-600',
    orange: 'from-amber-500 to-orange-500',
    red: 'from-rose-600 to-red-600',
  };

  const renderMarkdownText = (raw: string) => {
    const clean = String(raw || '')
      .replace(/<font[^>]*>(.*?)<\/font>/gi, '$1')
      .replace(/\*\*/g, '');
    return clean;
  };

  const renderCardButton = (btn: any, key: string | number) => {
    const behaviors: any[] = Array.isArray(btn.behaviors) ? btn.behaviors : [];
    const openUrlBeh = behaviors.find((b) => b?.type === 'open_url' && b?.default_url);
    const cbBeh = behaviors.find((b) => b?.type === 'callback');
    const cbValue = cbBeh?.value || btn.value;

    const style =
      btn.type === 'primary'
        ? 'bg-brand-500 text-white hover:bg-brand-600'
        : btn.type === 'danger'
        ? 'border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100'
        : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50';

    if (openUrlBeh) {
      return (
        <a
          key={key}
          href={openUrlBeh.default_url}
          target="_blank"
          rel="noreferrer"
          className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${style}`}
        >
          <ExternalLink className="h-3.5 w-3.5" />
          {btn.text?.content}
        </a>
      );
    }

    const isBusy = clickingAction && clickingAction === cbValue?.action;
    const isDisabled = Boolean(btn.disabled) || Boolean(clickingAction);
    return (
      <button
        key={key}
        disabled={isDisabled}
        onClick={() => handleCardButtonClick(cbValue)}
        className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-55 ${style}`}
      >
        {isBusy && <Loader2 className="h-3 w-3 animate-spin" />}
        {btn.text?.content}
      </button>
    );
  };

  const renderCardElements = (elements: any[]) =>
    (elements || []).map((el: any, idx: number) => {
      if (el.tag === 'hr') return <hr key={idx} className="border-slate-100" />;

      // Card JSON 2.0 column_set (metrics or button row)
      if (el.tag === 'column_set' && Array.isArray(el.columns)) {
        const hasButtons = el.columns.some((col: any) =>
          (col.elements || []).some((ce: any) => ce.tag === 'button'),
        );
        if (hasButtons) {
          return (
            <div key={idx} className="flex flex-wrap items-center gap-2 pt-1">
              {el.columns.map((col: any, ci: number) =>
                (col.elements || []).map((ce: any, cei: number) =>
                  ce.tag === 'button' ? renderCardButton(ce, `${idx}-${ci}-${cei}`) : null,
                ),
              )}
            </div>
          );
        }
        return (
          <div
            key={idx}
            className={`grid grid-cols-1 gap-3 rounded-xl p-3 sm:grid-cols-2 ${
              el.background_style === 'grey' ? 'bg-slate-50' : 'bg-white'
            }`}
          >
            {el.columns.map((col: any, ci: number) => (
              <div key={ci} className="space-y-1.5">
                {(col.elements || []).map((ce: any, cei: number) => (
                  <div key={cei} className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
                    {renderMarkdownText(ce.content || ce.text?.content || '')}
                  </div>
                ))}
              </div>
            ))}
          </div>
        );
      }

      // Card JSON 2.0 markdown block
      if (el.tag === 'markdown') {
        const isGreyNote = String(el.content || '').includes("color='grey'");
        return (
          <div
            key={idx}
            className={
              isGreyNote
                ? 'text-[11px] text-slate-400'
                : 'whitespace-pre-wrap leading-relaxed text-slate-700'
            }
          >
            {renderMarkdownText(el.content || '')}
          </div>
        );
      }

      // Card JSON 2.0 standalone button
      if (el.tag === 'button') {
        return <div key={idx}>{renderCardButton(el, idx)}</div>;
      }

      // Legacy Card JSON 1.0 compatibility
      if (el.tag === 'div' && el.fields) {
        return (
          <div key={idx} className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3">
            {el.fields.map((f: any, fi: number) => {
              const [k, ...rest] = String(f.text?.content || '').split('\n');
              return (
                <div key={fi}>
                  <p className="text-[11px] text-slate-500">{k.replace(/\*\*/g, '')}</p>
                  <p className="mt-0.5 font-bold text-slate-900">{rest.join(' ').replace(/\*\*/g, '')}</p>
                </div>
              );
            })}
          </div>
        );
      }
      if (el.tag === 'div' && el.text) {
        return (
          <div key={idx} className="whitespace-pre-wrap leading-relaxed text-slate-700">
            {renderMarkdownText(el.text.content || '')}
          </div>
        );
      }
      if (el.tag === 'action' && el.actions) {
        return (
          <div key={idx} className="flex flex-wrap items-center gap-2 pt-1">
            {el.actions.map((btn: any, bi: number) => renderCardButton(btn, `${idx}-${bi}`))}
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
    });

  const wsStatus = statusData?.ws_status;
  const activeCardElements = activeCard?.body?.elements || activeCard?.elements || [];

  return (
    <div className="space-y-6">
      {/* Mainline Hero Banner */}
      <div className="rounded-2xl border border-indigo-200/80 bg-gradient-to-r from-indigo-50/90 via-white to-brand-50/70 p-5 shadow-soft">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-600 px-2.5 py-0.5 text-xs font-semibold text-white">
                <Sparkles className="h-3 w-3" />
                核心主线 · 飞书企业自建应用双向招聘中枢
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  wsStatus?.connected
                    ? 'bg-emerald-100 text-emerald-800'
                    : wsStatus?.state === 'starting' || wsStatus?.state === 'reconnecting'
                    ? 'bg-sky-100 text-sky-800'
                    : wsStatus?.state === 'error'
                    ? 'bg-rose-100 text-rose-700'
                    : 'bg-slate-200 text-slate-700'
                }`}
              >
                {wsStatus?.connected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
                {wsStatus?.connected
                  ? `WS 长连接在线 · 已收 ${wsStatus.events_received} 事件`
                  : wsStatus?.state === 'starting'
                  ? 'WS 长连接握手中...'
                  : wsStatus?.state === 'error'
                  ? `WS 异常: ${wsStatus.last_error?.slice(0, 32)}`
                  : 'WS 长连接未启用（配 App 凭证自动上线）'}
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                  statusData?.app_bot_live
                    ? 'bg-emerald-100 text-emerald-800'
                    : statusData?.webhook_live
                    ? 'bg-amber-100 text-amber-800'
                    : 'bg-violet-100 text-violet-800'
                }`}
              >
                {statusData?.app_bot_live
                  ? 'Card 2.0 应用机器人（真实双向回调）'
                  : statusData?.webhook_live
                  ? 'Webhook 单向推送'
                  : 'Card 2.0 交互式沙盒'}
              </span>
              {statusData?.bitable_url && (
                <a
                  href={statusData.bitable_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200 hover:bg-emerald-100"
                >
                  <ExternalLink className="h-3 w-3" />
                  打开真实飞书多维表格
                </a>
              )}
            </div>
            <h2 className="mt-2 text-lg font-bold text-slate-900">
              群内丢简历自动初筛 → Card 2.0 审批回写 → 自动建云文档题本 & 多维表格同步 → 群聊 @ChatOps
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              基于飞书官方 <code className="rounded bg-white px-1.5 py-0.5 text-[11px] text-indigo-700">lark-oapi</code>{' '}
              WebSocket 长连接（零公网 IP / 零内网穿透）+ Open API（IM / Docx / Bitable / Drive 权限）+{' '}
              <code className="rounded bg-white px-1.5 py-0.5 text-[11px] text-indigo-700">lark-cli</code> 双轨融合。
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            <button
              onClick={() => setShowHotConfig((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-white px-3 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-50"
            >
              <KeyRound className="h-3.5 w-3.5" />
              {statusData?.app_configured ? '修改飞书凭证' : '热填入飞书凭证'}
            </button>
            <button
              onClick={handleTestConnection}
              disabled={testingConn}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
            >
              {testingConn ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
              测试应用 & 拉群
            </button>
            <button
              onClick={handleRestartWs}
              disabled={restartingWs}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-white px-3 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
            >
              <Wifi className={`h-3.5 w-3.5 ${restartingWs ? 'animate-pulse' : ''}`} />
              重连长连接
            </button>
            <button
              onClick={loadFeishu}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              刷新
            </button>
          </div>
        </div>
      </div>

      {/* One-Click Hot-Write Feishu Credentials Card (Zero Manual .env Editing for HR) */}
      {showHotConfig && (
        <form
          onSubmit={handleSaveHotCredentials}
          className="rounded-2xl border border-indigo-200 bg-indigo-50/40 p-5 shadow-soft"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-600 text-white">
                <KeyRound className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  飞书企业应用一键热接入（HR 免改文件 · 保存即自动持久化至本地 <code className="font-mono">.env</code> 并拉起长连接）
                </h3>
                <p className="text-xs text-slate-600">
                  从飞书开放平台「凭证与基础信息」复制 App ID 与 App Secret 粘贴到下方即可热生效；密钥仅保存在本地被 <code className="font-mono">.gitignore</code> 忽略的 <code className="font-mono">.env</code> 中，绝不硬编码入源码。
                </p>
              </div>
            </div>
            {statusData?.app_configured && (
              <button
                type="button"
                onClick={() => setShowHotConfig(false)}
                className="text-xs font-medium text-slate-500 hover:text-slate-800"
              >
                收起
              </button>
            )}
          </div>

          <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-12">
            <div className="md:col-span-4">
              <label className="mb-1 block text-[11px] font-semibold text-slate-700">飞书 App ID</label>
              <input
                value={hotAppId}
                onChange={(e) => setHotAppId(e.target.value)}
                placeholder="cli_xxxxxxxxxxxx"
                className="w-full rounded-xl border border-indigo-200 bg-white px-3 py-2 font-mono text-xs text-slate-800 outline-none focus:border-indigo-500"
              />
            </div>
            <div className="md:col-span-5">
              <label className="mb-1 block text-[11px] font-semibold text-slate-700">飞书 App Secret</label>
              <input
                type="password"
                value={hotAppSecret}
                onChange={(e) => setHotAppSecret(e.target.value)}
                placeholder="粘贴 App Secret（保存后自动脱敏展示）"
                className="w-full rounded-xl border border-indigo-200 bg-white px-3 py-2 font-mono text-xs text-slate-800 outline-none focus:border-indigo-500"
              />
            </div>
            <div className="flex items-end md:col-span-3">
              <button
                type="submit"
                disabled={savingHotCreds}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-50"
              >
                {savingHotCreds ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
                保存并立即连接飞书
              </button>
            </div>
          </div>
        </form>
      )}

      {/* Mainline Control Deck: Enterprise App Bot + Group Drop + Open API Doc + Bitable Bootstrap */}
      <div className="rounded-2xl border border-indigo-200/70 bg-white p-5 shadow-soft">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="text-sm font-bold text-slate-900">飞书企业自建应用主线控制台（Open API + WebSocket 长连接）</h3>
            <p className="mt-0.5 text-xs text-slate-500">
              在飞书群里直接发 PDF/Word 简历文件或 @HirePilot 指令，无需离开飞书即可完成初筛审批、生成云文档题本与入库多维表格
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={handleSimulateResumeDrop}
              disabled={droppingResume}
              className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-brand-600 disabled:opacity-50"
            >
              {droppingResume ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
              演练：飞书群丢简历自动初筛
            </button>
            <button
              onClick={() => handleCreateDocOpenAPI(cliCandidateId, Boolean(statusData?.app_bot_live))}
              disabled={creatingOpenApiDoc || !cliCandidateId}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-50"
            >
              {creatingOpenApiDoc ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileText className="h-3.5 w-3.5" />}
              Open API 创建云文档题本
            </button>
            <button
              onClick={handleBootstrapBitable}
              disabled={bootstrappingBitable}
              className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
            >
              {bootstrappingBitable ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Database className="h-3.5 w-3.5" />}
              一键新建/校验多维表格
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-3">
          {/* Active JD for Feishu Group Resume Drops */}
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <label className="block text-[11px] font-semibold text-slate-600">
              飞书收简历投递模式（留空 = 自动匹配多岗反问确认）
            </label>
            <select
              value={statusData?.active_jd_id || ''}
              onChange={(e) => handleChangeActiveJd(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-indigo-400"
            >
              <option value="">✨ 智能反问模式（自动计算各岗匹配度并给出选项卡片）</option>
              {jds
                .filter((j) => (j.status || 'active') === 'active')
                .map((j) => (
                  <option key={j.id} value={j.id}>
                    锁定：{j.title}（{j.department} · 招聘中 · {j.candidate_count}人）
                  </option>
                ))}
            </select>
          </div>

          {/* Target Feishu Group Chat selector */}
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <label className="block text-[11px] font-semibold text-slate-600">
              目标招聘群（应用机器人推送 Card 2.0 接收群）
            </label>
            {chats.length > 0 ? (
              <select
                value={selectedChatId}
                onChange={(e) => handleSaveDefaultChat(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-indigo-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-indigo-400"
              >
                <option value="">-- 选择机器人所在真实飞书群 --</option>
                {chats.map((c) => (
                  <option key={c.chat_id} value={c.chat_id}>
                    {c.name} ({c.chat_id})
                  </option>
                ))}
              </select>
            ) : (
              <div className="mt-1.5 flex gap-1.5">
                <input
                  value={selectedChatId}
                  onChange={(e) => setSelectedChatId(e.target.value)}
                  placeholder="oc_xxx（配置 App 凭证后点「测试应用 & 拉群」自动选择）"
                  className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[11px] text-slate-700 outline-none focus:border-indigo-400"
                />
                <button
                  type="button"
                  onClick={() => handleSaveDefaultChat(selectedChatId)}
                  className="shrink-0 rounded-lg bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800"
                >
                  绑定
                </button>
              </div>
            )}
          </div>

          {/* Target Candidate Selector */}
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <label className="block text-[11px] font-semibold text-slate-600">
              当前操作候选人（用于云文档题本 / 日历约面 / 群速报）
            </label>
            <select
              value={cliCandidateId}
              onChange={(e) => {
                setCliCandidateId(e.target.value);
                setDocResult(null);
                setOpenApiDocResult(null);
              }}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-brand-400"
            >
              {(!statusData || statusData.bitable_rows.length === 0) && (
                <option value="">暂无候选人（可点右上角演练或总览加载演示包）</option>
              )}
              {(statusData?.bitable_rows || []).map((r) => (
                <option key={r.candidate_id} value={r.candidate_id}>
                  {r.name} — {r.job_title}（{Number(r.overall_score).toFixed(1)}/10 · {r.pipeline_status_label}）
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* All-JD Active Lifecycle Control Bar (synced live to Feishu Bitable & Resume Routing) */}
        {jds.length > 0 && (
          <div className="mt-3 rounded-xl border border-slate-200/80 bg-slate-50/60 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-bold text-slate-700">
                  全部岗位活跃开关（仅「招聘中」岗位显示在飞书多维表格与多岗反问中）
                </span>
                <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                  招聘中 {jds.filter((j) => (j.status || 'active') === 'active').length} / 共 {jds.length} 个
                </span>
              </div>
              <span className="text-[10px] text-slate-400">
                关闭或暂停自动从多维表格撤下对应行（本地历史保留），重新开启自动恢复同步
              </span>
            </div>
            <div className="mt-2 grid grid-cols-1 gap-2 md:grid-cols-2">
              {jds.map((jd) => {
                const st = jd.status || 'active';
                const busy = updatingJdId === jd.id;
                return (
                  <div
                    key={jd.id}
                    className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-xs ${
                      st === 'active'
                        ? 'border-emerald-200/80 bg-white'
                        : st === 'paused'
                        ? 'border-amber-200/80 bg-amber-50/40'
                        : 'border-slate-200 bg-slate-100/70'
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`inline-block h-2 w-2 shrink-0 rounded-full ${
                            st === 'active'
                              ? 'bg-emerald-500'
                              : st === 'paused'
                              ? 'bg-amber-400'
                              : 'bg-slate-400'
                          }`}
                        />
                        <p className="truncate font-semibold text-slate-800" title={jd.title}>
                          {jd.title}
                        </p>
                      </div>
                      <p className="mt-0.5 truncate text-[10px] text-slate-500">
                        {jd.status_label || (st === 'closed' ? '已招满结束' : st === 'paused' ? '暂停招聘' : '招聘中')} · 录用{' '}
                        {jd.hired_count ?? 0}/{jd.headcount ?? 1} · 简历 {jd.candidate_count} 份
                      </p>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      {st === 'active' ? (
                        <>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => handleToggleJdStatus(jd, 'paused')}
                            className="rounded-md border border-amber-200 bg-amber-50 px-2 py-1 text-[10px] font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
                          >
                            暂停
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => handleToggleJdStatus(jd, 'closed')}
                            className="rounded-md bg-slate-800 px-2 py-1 text-[10px] font-semibold text-white hover:bg-slate-900 disabled:opacity-50"
                          >
                            招满关闭
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleToggleJdStatus(jd, 'active')}
                          className="rounded-md bg-emerald-600 px-2.5 py-1 text-[10px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                        >
                          {busy ? '同步中...' : '重新开启'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Open API Doc Result Banner */}
        {openApiDocResult && (
          <div className="mt-3 rounded-xl border border-emerald-200 bg-emerald-50/60 p-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FileText className="h-4 w-4 text-emerald-700" />
                <span className="font-bold text-emerald-900">{openApiDocResult.title}</span>
                <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                  {openApiDocResult.executed_live ? `真实云文档 · 权限 ${openApiDocResult.permission_status}` : '沙盒预览'}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {openApiDocResult.doc_url && (
                  <a
                    href={openApiDocResult.doc_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                  >
                    <ExternalLink className="h-3 w-3" />
                    在飞书中打开题本
                  </a>
                )}
                <button
                  onClick={() => setShowOpenApiMarkdown(!showOpenApiMarkdown)}
                  className="rounded-lg bg-white px-2.5 py-1 text-[11px] font-semibold text-emerald-800 ring-1 ring-emerald-200 hover:bg-emerald-50"
                >
                  {showOpenApiMarkdown ? '收起 Markdown' : '预览题本全文'}
                </button>
              </div>
            </div>
            {showOpenApiMarkdown && openApiDocResult.markdown_preview && (
              <pre className="mt-2.5 max-h-64 overflow-y-auto whitespace-pre-wrap rounded-lg bg-white p-3 text-[11px] leading-relaxed text-slate-700 ring-1 ring-emerald-100">
                {openApiDocResult.markdown_preview}
              </pre>
            )}
          </div>
        )}
      </div>

      {/* Main 2-Column Interactive Workspace: Card JSON 2.0 Preview + ChatOps */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Interactive Feishu Card JSON 2.0 Simulator */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Send className="h-4 w-4 text-brand-600" />
              <h3 className="text-sm font-bold text-slate-900">
                飞书交互式审批卡片（Card JSON {activeCard?.schema === '2.0' ? '2.0' : '1.0'} · 点击实时回写刷新）
              </h3>
            </div>
            <div className="flex items-center gap-2">
              {cardLogs.length > 0 && (
                <select
                  value={activeCardLog?.id || ''}
                  onChange={(e) => handleSelectCardLog(e.target.value)}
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
              尚未推送过飞书审批卡片。点击上方「演练：飞书群丢简历自动初筛」，或在「场景一 / 场景二」点击「推送飞书审批卡片」。
            </div>
          ) : showRawJson ? (
            <pre className="mt-4 max-h-[440px] overflow-auto rounded-xl bg-slate-900 p-4 text-[11px] leading-relaxed text-emerald-300">
              {JSON.stringify(inlineUpdatedCard ? { msg_type: 'interactive', card: inlineUpdatedCard } : activeCardLog?.payload, null, 2)}
            </pre>
          ) : (
            <div className="mt-4 overflow-hidden rounded-2xl border border-slate-200 shadow-card">
              <div
                className={`bg-gradient-to-r px-5 py-3.5 text-white ${
                  headerBgMap[activeCard.header?.template] || headerBgMap.blue
                }`}
              >
                <p className="text-sm font-bold">{activeCard.header?.title?.content}</p>
                {activeCardSubtitle && <p className="mt-0.5 text-xs text-white/85">{activeCardSubtitle}</p>}
              </div>

              <div className="space-y-3.5 bg-white p-5 text-xs">{renderCardElements(activeCardElements)}</div>
            </div>
          )}
        </div>

        {/* Right: Feishu Natural-Language Copilot Agent & ChatOps */}
        <div className="flex flex-col rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft xl:col-span-5">
          <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div className="flex min-w-0 items-center gap-2">
              <Bot className="h-4 w-4 shrink-0 text-indigo-600" />
              <h3 className="truncate text-sm font-bold text-slate-900">飞书自进化招聘 Agent（30 工具 · 记忆与飞轮）</h3>
            </div>
            <span className="shrink-0 rounded bg-indigo-50 px-2 py-0.5 font-mono text-[10px] text-indigo-700">
              ReAct + Flywheel
            </span>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {[
              '记住：核聚变岗位重点看确定性校验与物理仿真',
              '查看当前数据飞轮与长期记忆状态',
              '巡检人才库活跃度并清理超期失效候选人',
              '对比一下赵博和黄骥峥谁更合适',
              '给赵博生成一份综合录用评审单云文档',
              '查下我明后天哪段时间有空约一面',
            ].map((preset) => (
              <button
                key={preset}
                disabled={sendingChat}
                onClick={() => handleChatOps(preset)}
                className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-50"
              >
                {preset}
              </button>
            ))}
          </div>

          <div
            className="mt-3 flex-1 space-y-3 overflow-y-auto rounded-xl bg-slate-50/80 p-3.5"
            style={{ minHeight: 250, maxHeight: 340 }}
          >
            {chatHistory.map((m, i) => (
              <div key={i} className={`flex flex-col ${m.sender === 'user' ? 'items-end' : 'items-start'}`}>
                <div
                  className={`max-w-[92%] whitespace-pre-wrap rounded-xl px-3.5 py-2.5 text-xs leading-relaxed ${
                    m.sender === 'user'
                      ? 'bg-brand-500 text-white'
                      : 'border border-slate-200/80 bg-white text-slate-700'
                  }`}
                >
                  {m.tools && m.tools.length > 0 && (
                    <div className="mb-1.5 flex flex-wrap gap-1 border-b border-slate-100 pb-1.5">
                      {m.tools.map((t, idx) => (
                        <span
                          key={`${t.tool}-${idx}`}
                          className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            t.ok ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'
                          }`}
                        >
                          ⚡ {t.tool}
                        </span>
                      ))}
                    </div>
                  )}
                  {m.text.replace(/\*\*/g, '')}
                </div>
                <span className="mt-0.5 text-[10px] text-slate-400">{m.time}</span>
              </div>
            ))}
            {sendingChat && (
              <div className="flex items-center gap-1.5 text-[11px] text-indigo-600">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Agent 正在自主规划并调用飞书工具...
              </div>
            )}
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
              placeholder="直接说大白话，如：帮赵博约明天下午3点一面并出综合评审云文档"
              className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs outline-none focus:border-brand-400 focus:bg-white"
            />
            <button
              type="submit"
              disabled={sendingChat}
              className="inline-flex items-center gap-1 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              {sendingChat ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Terminal className="h-3.5 w-3.5" />}
              发送
            </button>
          </form>
        </div>
      </div>

      {/* Feishu Bitable Live ATS Maintenance View */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-emerald-600" />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  飞书多维表格（Bitable）实时状态维护中枢（21 列 ATS 标准 Schema · 含活跃状态与简历附件）
                </h3>
                {statusData?.bitable_live && statusData?.auto_sync_bitable && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                    <Zap className="h-2.5 w-2.5" />
                    自动原地维护已开启
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-500">
                仅实时保留当前开放（招聘中）岗位 · 按「应聘岗位」分组展示：关闭/暂停岗位自动撤下飞书行，重开自动恢复；飞书端视图点一次「分组 → 应聘岗位」即永久生效
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] font-medium text-slate-600">
              <input
                type="checkbox"
                checked={showClosedBitableRows}
                onChange={(e) => setShowClosedBitableRows(e.target.checked)}
                className="rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
              />
              显示已关闭/暂停岗位
            </label>
            {statusData?.bitable_url && (
              <a
                href={statusData.bitable_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                打开真实飞书多维表格
              </a>
            )}
            <button
              onClick={handleBootstrapBitable}
              disabled={bootstrappingBitable}
              className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-white px-3 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-50 disabled:opacity-50"
            >
              {bootstrappingBitable ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Database className="h-3.5 w-3.5" />}
              {statusData?.bitable_live ? '校验/升级 21 列字段' : '一键新建飞书多维表格'}
            </button>
            <button
              onClick={handleSyncAllBitable}
              disabled={syncingAll || !statusData?.bitable_rows.length}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-50"
            >
              {syncingAll ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
              清理空行并原地校准同步
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[760px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-y border-slate-200 bg-slate-50/80 text-slate-500">
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">候选人</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">应聘岗位</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">当前推进状态</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">匹配分</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">证据核验</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">AI 初筛建议</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">飞书云文档题本</th>
                <th className="whitespace-nowrap px-2.5 py-2.5 font-semibold">Bitable 记录 ID</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {groupedBitableRows.map((group) => {
                const isCollapsed = Boolean(collapsedJdGroups[group.jobTitle]);
                return (
                  <React.Fragment key={group.jobTitle}>
                    <tr
                      onClick={() =>
                        setCollapsedJdGroups((prev) => ({
                          ...prev,
                          [group.jobTitle]: !prev[group.jobTitle],
                        }))
                      }
                      className="cursor-pointer bg-slate-100/80 hover:bg-slate-100"
                    >
                      <td colSpan={8} className="px-3 py-2">
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            {isCollapsed ? (
                              <ChevronDown className="h-3.5 w-3.5 text-slate-500" />
                            ) : (
                              <ChevronUp className="h-3.5 w-3.5 text-slate-500" />
                            )}
                            <span className="font-bold text-slate-800">{group.jobTitle}</span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                group.jdStatus === 'active'
                                  ? 'bg-emerald-100 text-emerald-800'
                                  : group.jdStatus === 'paused'
                                  ? 'bg-amber-100 text-amber-800'
                                  : 'bg-zinc-200 text-zinc-700'
                              }`}
                            >
                              {group.jdStatusLabel}
                            </span>
                            <span className="text-[11px] font-medium text-slate-500">
                              {group.rows.length} 条记录
                            </span>
                          </div>
                        </div>
                      </td>
                    </tr>
                    {!isCollapsed &&
                      group.rows.map((row) => (
                        <tr key={row.candidate_id} className="hover:bg-slate-50/70">
                          <td className="whitespace-nowrap px-2.5 py-3 pl-6">
                            <p className="font-semibold text-slate-900">{row.name}</p>
                            {row.source_filename && (
                              <p
                                className="max-w-[140px] truncate text-[10px] text-slate-400"
                                title={row.source_filename}
                              >
                                {row.source_filename}
                              </p>
                            )}
                          </td>
                          <td className="max-w-[190px] truncate px-2.5 py-3 text-slate-600" title={row.job_title}>
                            {row.job_title}
                          </td>
                          <td className="whitespace-nowrap px-2.5 py-3">
                            <div className="flex items-center gap-1.5">
                              <PipelineStatusPill status={row.pipeline_status} label={row.pipeline_status_label} />
                              <select
                                value={row.pipeline_status}
                                disabled={updatingRowId === row.candidate_id}
                                onChange={(e) => handleInlineRowStatusChange(row, e.target.value)}
                                title="直接变更流程状态并自动原地回写飞书多维表格"
                                className="rounded-md border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-600 outline-none hover:border-emerald-400 focus:border-emerald-500 disabled:opacity-50"
                              >
                                <option value="screened">待评审</option>
                                <option value="advance_interview">推进正式面试</option>
                                <option value="interviewing">面试中</option>
                                <option value="talent_pool">放入人才库</option>
                                <option value="expired">超时失效归档</option>
                                <option value="offer">建议录用</option>
                                <option value="rejected">淘汰归档</option>
                              </select>
                              <button
                                type="button"
                                onClick={() =>
                                  setAiInviteTarget({
                                    candidate: {
                                      id: row.candidate_id,
                                      jd_id: row.jd_id || '',
                                      name: row.name,
                                      overall_score: Number(row.overall_score || 0),
                                    },
                                    jdTitle: row.job_title || '',
                                  })
                                }
                                title="生成候选人专属 AI 初面独立链接，完成后评估报告自动回推飞书"
                                className="inline-flex items-center gap-1 rounded-md bg-violet-50 px-1.5 py-0.5 text-[10px] font-semibold text-violet-700 hover:bg-violet-100"
                              >
                                <Bot className="h-3 w-3" />
                                AI初面
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  setMeetingTarget({
                                    candidate: {
                                      id: row.candidate_id,
                                      jd_id: row.jd_id || '',
                                      name: row.name,
                                      overall_score: Number(row.overall_score || 0),
                                    },
                                    jdTitle: row.job_title || '',
                                  })
                                }
                                title="预定飞书视频面试会议并生成入会链接"
                                className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700 hover:bg-indigo-100"
                              >
                                <Video className="h-3 w-3" />
                                约会议
                              </button>
                            </div>
                          </td>
                          <td className="whitespace-nowrap px-2.5 py-3 font-bold tabular-nums text-brand-600">
                            {Number(row.overall_score).toFixed(1)} / 10
                          </td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-emerald-700">{row.grounding_rate}%</td>
                          <td className="whitespace-nowrap px-2.5 py-3 text-slate-700">{row.recommendation}</td>
                          <td className="whitespace-nowrap px-2.5 py-3">
                            {row.feishu_doc_url ? (
                              <a
                                href={row.feishu_doc_url}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-100"
                              >
                                <ExternalLink className="h-3 w-3" />
                                打开题本
                              </a>
                            ) : (
                              <button
                                type="button"
                                onClick={() => handleCreateDocOpenAPI(row.candidate_id, false)}
                                className="text-[11px] font-medium text-indigo-600 hover:underline"
                              >
                                + 生成云文档
                              </button>
                            )}
                          </td>
                          <td className="whitespace-nowrap px-2.5 py-3 font-mono text-[11px] text-slate-500">
                            {row.synced ? (
                              <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-emerald-700">
                                <ExternalLink className="h-3 w-3 shrink-0" />
                                {row.record_id}
                              </span>
                            ) : (
                              <span className="text-slate-400">未同步</span>
                            )}
                          </td>
                        </tr>
                      ))}
                  </React.Fragment>
                );
              })}
              {groupedBitableRows.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    当前无在招岗位候选人记录（可开启岗位或勾选右上角「显示已关闭/暂停岗位」）
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Secondary Track: Official lark-cli Enterprise Suite Orchestrator (Calendar Busy/Free & CLI Audit) */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-3 border-b border-slate-100 pb-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-emerald-400">
              <Terminal className="h-4 w-4" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  飞书官方 <code className="font-mono text-indigo-600">lark-cli</code> 个人身份套件联动（日历忙闲约面 · 云文档 · 群速报）
                </h3>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    cliStatus?.allow_live_cli_writes
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-slate-200 text-slate-700'
                  }`}
                >
                  <Lock className="h-2.5 w-2.5" />
                  {cliStatus?.allow_live_cli_writes ? '服务端 Live 写入：已允许' : '服务端 Live 写入：已锁定关闭'}
                </span>
              </div>
              <p className="text-xs text-slate-500">{cliStatus?.auth_summary || '正在探测本机 lark-cli 运行时...'}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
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
              lark-cli 接入指引
              {showInstallGuide ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>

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

        {!dryRun && cliStatus && !cliStatus.allow_live_cli_writes && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3.5 py-2 text-xs text-amber-800">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>
              当前服务端已关闭真实 CLI 写入开关（<code className="font-mono">ENABLE_LIVE_FEISHU_CLI_WRITES=false</code>
              ），提交真实 CLI 写操作将被服务端安全闸门拦截（HTTP 403）。
            </span>
          </div>
        )}

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* Card 1: Feishu Docs via CLI */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-slate-50/40 p-4">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
                  <FileText className="h-4 w-4 text-emerald-600" />
                  1. CLI 个人身份建云文档题本
                </span>
                <span className="rounded bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-700">
                  docs +create
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                以面试官个人身份（<code className="font-mono">--as user</code>）写入个人云空间（或使用上方 Open API 一键建组织共享云文档）。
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
                查询面试官飞书日程避让 ±15 分钟缓冲冲突，自动附带已生成的飞书云文档题本链接并预约飞书视频面试。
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
                      ±{agendaResult.buffer_minutes ?? 15}m 缓冲
                    </span>
                  </div>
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
                以机器人身份（<code className="font-mono">--as bot</code>）将候选人校准分、证据核验率与云文档直链推送至指定群。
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

      {/* Audit Event Log */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <h3 className="text-sm font-bold text-slate-900">
          飞书双向集成与 CLI 审计日志（最近 {statusData?.logs.length || 0} 条）
        </h3>
        <div className="mt-3 space-y-2">
          {(statusData?.logs || []).slice(0, 14).map((log) => (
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
                {log.created_at
                  ? new Date(log.created_at).toLocaleString('zh-CN', {
                      year: 'numeric',
                      month: '2-digit',
                      day: '2-digit',
                      hour: '2-digit',
                      minute: '2-digit',
                      second: '2-digit',
                      hour12: false,
                    })
                  : ''}
              </span>
            </div>
          ))}
        </div>
      </div>
      <ScheduleMeetingModal
        candidate={meetingTarget?.candidate || null}
        jdTitle={meetingTarget?.jdTitle}
        onClose={() => setMeetingTarget(null)}
        onBooked={async () => {
          await Promise.all([loadFeishu(), onRefreshGlobal()]);
        }}
        onToast={onToast}
      />
      <AiInviteModal
        candidate={aiInviteTarget?.candidate || null}
        jdTitle={aiInviteTarget?.jdTitle}
        onClose={() => setAiInviteTarget(null)}
        onCreated={async () => {
          await Promise.all([loadFeishu(), onRefreshGlobal()]);
        }}
        onToast={onToast}
      />
    </div>
  );
}
