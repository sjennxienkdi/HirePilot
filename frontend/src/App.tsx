import React, { useCallback, useEffect, useState } from 'react';
import {
  LayoutDashboard,
  FileSearch,
  Mic,
  Send,
  Settings,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  Info,
  RefreshCw,
} from 'lucide-react';
import { api } from './api';
import type {
  CandidateItem,
  DashboardData,
  InterviewSessionItem,
  InterviewerPersona,
  JobDescriptionItem,
  NavTab,
} from './types';
import { DashboardView } from './views/DashboardView';
import { ScreeningView } from './views/ScreeningView';
import { InterviewView } from './views/InterviewView';
import { FeishuHubView } from './views/FeishuHubView';
import { SettingsView } from './views/SettingsView';
import { CandidateInterviewPortal } from './views/CandidateInterviewPortal';

export default function App() {
  const inviteToken =
    typeof window !== 'undefined'
      ? (new URLSearchParams(window.location.search).get('invite') || '').trim()
      : '';
  if (inviteToken) {
    return <CandidateInterviewPortal inviteToken={inviteToken} />;
  }
  return <HirePilotAdminApp />;
}

function HirePilotAdminApp() {
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [jds, setJds] = useState<JobDescriptionItem[]>([]);
  const [candidates, setCandidates] = useState<CandidateItem[]>([]);
  const [personas, setPersonas] = useState<InterviewerPersona[]>([]);
  const [sessions, setSessions] = useState<InterviewSessionItem[]>([]);
  const [loading, setLoading] = useState(true);

  const [selectedJdId, setSelectedJdId] = useState('');
  const [selectedCandidateId, setSelectedCandidateId] = useState('');
  const [interviewCandidate, setInterviewCandidate] = useState<CandidateItem | null>(null);

  const [toast, setToast] = useState<{ msg: string; type: 'success' | 'error' | 'info' } | null>(null);

  const showToast = useCallback((msg: string, type: 'success' | 'error' | 'info' = 'info') => {
    setToast({ msg, type });
    setTimeout(() => {
      setToast((prev) => (prev?.msg === msg ? null : prev));
    }, 4500);
  }, []);

  const refreshAll = useCallback(async (preferredJdId?: string, preferredCandidateId?: string) => {
    try {
      const [dash, jdRes, candRes, personaRes, sessRes] = await Promise.all([
        api.getDashboard(),
        api.listJDs(),
        api.listCandidates(),
        api.getPersonas(),
        api.listInterviewSessions(),
      ]);
      setDashboard(dash);
      setJds(jdRes.items);
      setCandidates(candRes.items);
      setPersonas(personaRes.personas);
      setSessions(sessRes.items);

      const preferredJd =
        jdRes.items.find((jd) => jd.id === preferredJdId)?.id ||
        jdRes.items.find((jd) => jd.id === selectedJdId)?.id ||
        jdRes.items.find((jd) => jd.candidate_count > 0)?.id ||
        jdRes.items[0]?.id ||
        '';
      const candidatesForJd = candRes.items.filter((candidate) => candidate.jd_id === preferredJd);
      const preferredCandidate =
        candidatesForJd.find((candidate) => candidate.id === preferredCandidateId)?.id ||
        candidatesForJd.find((candidate) => candidate.id === selectedCandidateId)?.id ||
        candidatesForJd[0]?.id ||
        '';
      if (preferredJd !== selectedJdId) setSelectedJdId(preferredJd);
      if (preferredCandidate !== selectedCandidateId) setSelectedCandidateId(preferredCandidate);
    } catch (err: any) {
      showToast(err.message || '加载数据失败，请确认后端服务已启动', 'error');
    } finally {
      setLoading(false);
    }
  }, [selectedJdId, selectedCandidateId, showToast]);

  useEffect(() => {
    refreshAll();
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [activeTab]);

  const handleLoadSamples = async () => {
    try {
      const res = await api.loadDemoSamples();
      await refreshAll(res.jd.id, res.candidates[0]?.id);
      showToast(
        res.newly_created > 0
          ? `演示包加载成功！已真实解析 ${res.newly_created} 份 PDF/Word 简历并生成 12 道定制题与飞书审批卡片`
          : '演示数据包已就绪，可直接体验全部核心场景！',
        'success',
      );
    } catch (err: any) {
      showToast(err.message || '加载演示包失败', 'error');
    }
  };

  const navItems: { id: NavTab; label: string; badge?: string; icon: any }[] = [
    { id: 'dashboard', label: '总览工作台', icon: LayoutDashboard },
    {
      id: 'screening',
      label: '智能筛选与出题',
      badge: candidates.length ? String(candidates.length) : '场景一',
      icon: FileSearch,
    },
    {
      id: 'interview',
      label: 'AI 模拟面试官',
      badge: sessions.length ? String(sessions.length) : '场景二',
      icon: Mic,
    },
    {
      id: 'feishu',
      label: '飞书协同中心',
      badge: '主线',
      icon: Send,
    },
    { id: 'settings', label: '模型与 Prompt', icon: Settings },
  ];

  const tabMeta: Record<NavTab, { title: string; subtitle: string }> = {
    dashboard: {
      title: '总览工作台',
      subtitle: '实时招聘漏斗、结构化人才检索（NL2Filter）与 HR 校准数据飞轮',
    },
    screening: {
      title: '智能筛选与定制出题',
      subtitle: '硬性初筛门槛 · 跨行业防通胀证据链打分 · 五段式题本与 HR/技术必问题',
    },
    interview: {
      title: 'AI 模拟面试官中心',
      subtitle: '候选人独立免登录 AI 初面链接发放 · HR 只读历史回放、异常核实与逐字文字稿',
    },
    feishu: {
      title: '飞书协同中心',
      subtitle: '零公网 IP WebSocket 长连接 · 36 工具自然语言 Agent · 22 列多维表格 & VC 视频约面',
    },
    settings: {
      title: '模型、安全与版本化 Prompt',
      subtitle: 'OpenAI 兼容多模型热切换 · 8 套版本化 Prompt 契约审计 · 企业级安全边界',
    },
  };

  return (
    <div className="app-canvas flex min-h-screen text-slate-900">
      {/* Left Executive Sidebar */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-slate-200/80 bg-white/95 px-4 py-5 backdrop-blur-md lg:flex">
        <div className="flex items-center gap-3 px-2">
          <div className="relative flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-brand-500 via-brand-600 to-indigo-600 text-white shadow-md shadow-brand-500/25">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <p className="text-[15px] font-extrabold tracking-tight text-slate-900">HirePilot AI</p>
              <span className="rounded-md bg-brand-50 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wider text-brand-700 ring-1 ring-brand-200/60">
                Pro
              </span>
            </div>
            <p className="text-[11px] font-medium text-slate-400">企业级招聘 Agent 平台</p>
          </div>
        </div>

        <nav className="mt-7 flex-1 space-y-1.5">
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`group relative flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                  active
                    ? 'bg-gradient-to-r from-brand-50 to-indigo-50/60 font-semibold text-brand-700 shadow-sm ring-1 ring-brand-200/60'
                    : 'text-slate-600 hover:bg-slate-100/70 hover:text-slate-900'
                }`}
              >
                {active && (
                  <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-gradient-to-b from-brand-500 to-indigo-600" />
                )}
                <span className="flex items-center gap-2.5">
                  <span
                    className={`flex h-7 w-7 items-center justify-center rounded-lg transition ${
                      active
                        ? 'bg-white text-brand-600 shadow-sm ring-1 ring-brand-100'
                        : 'bg-transparent text-slate-400 group-hover:bg-white group-hover:text-slate-600'
                    }`}
                  >
                    <item.icon className="h-4 w-4" />
                  </span>
                  {item.label}
                </span>
                {item.badge && (
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      active
                        ? 'bg-brand-600 text-white'
                        : item.id === 'feishu'
                        ? 'bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200/60'
                        : 'bg-slate-100 text-slate-500'
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Runtime Mode Status Footer */}
        <div className="rounded-2xl border border-slate-200/80 bg-gradient-to-b from-slate-50 to-white p-3.5 text-xs shadow-soft">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-700">引擎状态</span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                dashboard?.demo_mode
                  ? 'bg-amber-100 text-amber-800'
                  : 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200/80'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  dashboard?.demo_mode ? 'bg-amber-500' : 'animate-pulse bg-emerald-500'
                }`}
              />
              {dashboard?.demo_mode ? 'Demo 沙盒' : 'Live LLM'}
            </span>
          </div>
          <p className="mt-2 truncate text-[11px] text-slate-500">
            SQLite 结构化索引 · Harness 治理
          </p>
          <button
            onClick={() => setActiveTab('settings')}
            className="mt-2.5 w-full rounded-xl border border-slate-200/90 bg-white py-1.5 text-[11px] font-semibold text-slate-700 shadow-xs transition hover:border-brand-300 hover:bg-brand-50/40 hover:text-brand-700"
          >
            切换模型 / 飞书配置
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Desktop Sticky Context Bar */}
        <header className="sticky top-0 z-20 hidden items-center justify-between border-b border-slate-200/70 bg-white/80 px-7 py-3 backdrop-blur-md lg:flex">
          <div className="min-w-0">
            <h2 className="text-sm font-bold tracking-tight text-slate-900">{tabMeta[activeTab].title}</h2>
            <p className="truncate text-[11px] text-slate-500">{tabMeta[activeTab].subtitle}</p>
          </div>
          <div className="flex shrink-0 items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-semibold ${
                dashboard?.demo_mode
                  ? 'bg-amber-50 text-amber-800 ring-1 ring-amber-200/80'
                  : 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200/80'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  dashboard?.demo_mode ? 'bg-amber-500' : 'animate-pulse bg-emerald-500'
                }`}
              />
              {dashboard?.demo_mode ? '零配置演示模式' : 'Live LLM 在线'}
            </span>
            <button
              type="button"
              onClick={() => refreshAll()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 shadow-xs transition hover:border-slate-300 hover:bg-slate-50 hover:text-slate-900"
              title="刷新全局数据"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              刷新
            </button>
          </div>
        </header>

        {/* Mobile Top Navigation */}
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200/80 bg-white/95 px-4 py-3 backdrop-blur-sm lg:hidden">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-indigo-600 text-white">
              <Sparkles className="h-4 w-4" />
            </div>
            <span className="text-sm font-bold">HirePilot AI</span>
          </div>
          <div className="flex gap-1 overflow-x-auto">
            {navItems.map((item) => (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold ${
                  activeTab === item.id ? 'bg-brand-500 text-white' : 'text-slate-600'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </header>

        <main className="animate-fade-in mx-auto w-full max-w-[1440px] flex-1 p-5 lg:px-7 lg:py-6">
          {activeTab === 'dashboard' && (
            <DashboardView
              data={dashboard}
              loading={loading}
              onLoadSamples={handleLoadSamples}
              onNavigate={setActiveTab}
              onSelectCandidate={(c) => {
                setSelectedJdId(c.jd_id);
                setSelectedCandidateId(c.id);
                setActiveTab('screening');
              }}
              onOpenCandidateById={(candidateId, jdId) => {
                if (jdId) setSelectedJdId(jdId);
                setSelectedCandidateId(candidateId);
                setActiveTab('screening');
              }}
              onStartInterviewForCandidate={(c) => {
                setInterviewCandidate(c);
                setActiveTab('interview');
              }}
            />
          )}

          {activeTab === 'screening' && (
            <ScreeningView
              jds={jds}
              candidates={candidates}
              selectedJdId={selectedJdId}
              selectedCandidateId={selectedCandidateId}
              onSelectJd={(id) => {
                setSelectedJdId(id);
                const first = candidates.find((c) => c.jd_id === id);
                setSelectedCandidateId(first?.id || '');
              }}
              onSelectCandidate={setSelectedCandidateId}
              onRefresh={refreshAll}
              onLoadSamples={handleLoadSamples}
              onStartInterview={(c) => {
                setInterviewCandidate(c);
                setActiveTab('interview');
              }}
              onGoFeishu={() => setActiveTab('feishu')}
              onToast={showToast}
            />
          )}

          {activeTab === 'interview' && (
            <InterviewView
              jds={jds}
              candidates={candidates}
              personas={personas}
              sessions={sessions}
              preselectedCandidate={interviewCandidate}
              onRefresh={refreshAll}
              onGoFeishu={() => setActiveTab('feishu')}
              onToast={showToast}
            />
          )}

          {activeTab === 'feishu' && (
            <FeishuHubView jds={jds} onRefreshGlobal={refreshAll} onToast={showToast} />
          )}

          {activeTab === 'settings' && (
            <SettingsView onRefreshGlobal={refreshAll} onToast={showToast} />
          )}
        </main>
      </div>

      {/* Floating Toast Notification */}
      {toast && (
        <div className="fixed bottom-5 right-5 z-50 flex max-w-md items-center gap-2.5 rounded-2xl border border-slate-200 bg-slate-900 px-4 py-3 text-xs font-medium text-white shadow-xl">
          {toast.type === 'success' && <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />}
          {toast.type === 'error' && <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />}
          {toast.type === 'info' && <Info className="h-4 w-4 shrink-0 text-brand-400" />}
          <span>{toast.msg}</span>
        </div>
      )}
    </div>
  );
}
