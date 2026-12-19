import React, { useState } from 'react';
import {
  Sparkles,
  Users,
  CheckCircle2,
  Mic,
  Send,
  Search,
  Database,
  ShieldCheck,
  ArrowRight,
  Layers,
  Loader2,
} from 'lucide-react';
import { api } from '../api';
import type { CandidateItem, DashboardData, NavTab, VectorSearchHit } from '../types';
import { PipelineStatusPill, ScoreRing } from '../components/ScoreBadge';

interface Props {
  data: DashboardData | null;
  loading: boolean;
  onLoadSamples: () => Promise<void>;
  onNavigate: (tab: NavTab) => void;
  onSelectCandidate: (c: CandidateItem) => void;
  onStartInterviewForCandidate: (c: CandidateItem) => void;
}

export function DashboardView({
  data,
  loading,
  onLoadSamples,
  onNavigate,
  onSelectCandidate,
  onStartInterviewForCandidate,
}: Props) {
  const [searchQuery, setSearchQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [searchHits, setSearchHits] = useState<VectorSearchHit[] | null>(null);
  const [seeding, setSeeding] = useState(false);

  const handleVectorSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setSearching(true);
    try {
      const res = await api.vectorSearch(searchQuery.trim(), 5);
      setSearchHits(res.results);
    } finally {
      setSearching(false);
    }
  };

  const handleSeed = async () => {
    setSeeding(true);
    try {
      await onLoadSamples();
    } finally {
      setSeeding(false);
    }
  };

  const metrics = data?.metrics;
  const maxFunnel = Math.max(1, ...(data?.pipeline_distribution.map((p) => p.count) || [1]));

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-200/80 bg-gradient-to-br from-white via-brand-50/40 to-indigo-50/60 p-6 shadow-soft">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full bg-white/90 px-3 py-1 text-xs font-semibold text-brand-700 shadow-sm ring-1 ring-brand-200/70">
              <Sparkles className="h-3.5 w-3.5" />
              LangGraph Multi-Agent · Harness 防幻觉治理 · ChromaDB RAG · 飞书深度融合
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              HirePilot AI 智能招聘工作台
            </h1>
            <p className="text-sm leading-relaxed text-slate-600">
              全链路自动化招聘 Agent 系统：支持批量 PDF/Word 简历结构化提取、原文证据链核验打分、Critic 自反思定制面试题库（≥10道）、多性格拟人语音模拟面试，以及飞书审批卡片与多维表格实时协同。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={handleSeed}
              disabled={seeding || loading}
              className="inline-flex items-center gap-2 rounded-xl bg-brand-500 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-60"
            >
              {seeding ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              一键加载真实演示包（4岗位JD + 6份PDF/Word简历）
            </button>
            <button
              onClick={() => onNavigate('screening')}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 shadow-sm transition hover:bg-slate-50"
            >
              进入智能筛选
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            label: '已解析入库简历',
            value: metrics?.total_candidates ?? 0,
            sub: `${metrics?.total_jds ?? 0} 个在招岗位 · ${data?.vector_store.indexed_chunks ?? 0} 语义切片`,
            icon: Users,
            accent: 'text-brand-600 bg-brand-50',
          },
          {
            label: '建议推进面试',
            value: metrics?.recommended_candidates ?? 0,
            sub: `平均匹配分 ${metrics?.avg_match_score ?? 0} / 10 · 已推进 ${metrics?.advanced_candidates ?? 0} 人`,
            icon: CheckCircle2,
            accent: 'text-emerald-600 bg-emerald-50',
          },
          {
            label: 'Harness 原文核验率',
            value: `${metrics?.avg_grounding_rate ?? 0}%`,
            sub: '防幻觉引用逐字核验 · 确定性算分校准',
            icon: ShieldCheck,
            accent: 'text-violet-600 bg-violet-50',
          },
          {
            label: 'AI 面试 & 飞书协同',
            value: `${metrics?.total_interviews ?? 0} / ${metrics?.feishu_events_count ?? 0}`,
            sub: `模拟面试场次 / 飞书卡片与多维表格事件`,
            icon: Send,
            accent: 'text-amber-600 bg-amber-50',
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft transition hover:border-slate-300/80"
          >
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-slate-500">{card.label}</p>
                <p className="mt-2 text-2xl font-bold tabular-nums text-slate-900">{card.value}</p>
              </div>
              <div className={`rounded-xl p-2.5 ${card.accent}`}>
                <card.icon className="h-5 w-5" />
              </div>
            </div>
            <p className="mt-3 text-xs text-slate-500">{card.sub}</p>
          </div>
        ))}
      </div>

      {/* ChromaDB Semantic Talent Search */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
              <Database className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">ChromaDB 向量人才库语义检索 (RAG)</h2>
              <p className="text-xs text-slate-500">
                支持中英双语自然语言跨简历检索 · 引擎：{data?.vector_store.backend || 'chromadb_persistent'}（已索引 {data?.vector_store.indexed_candidates ?? 0} 位候选人）
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {['LangGraph 确定性校验 溯源', 'vLLM QLoRA Prompt Registry', '多模态 音频 OCR 合同审查'].map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => {
                  setSearchQuery(preset);
                  api.vectorSearch(preset, 5).then((res) => setSearchHits(res.results));
                }}
                className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-600 transition hover:bg-brand-50 hover:text-brand-700"
              >
                试搜：{preset}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleVectorSearch} className="mt-4 flex gap-2">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="输入自然语言人才画像，例如：熟悉 LangGraph 多智能体编排、有飞书多维表格集成和量化提效经验..."
              className="w-full rounded-xl border border-slate-200 bg-slate-50/70 py-2.5 pl-10 pr-4 text-sm text-slate-800 outline-none transition focus:border-brand-400 focus:bg-white focus:ring-2 focus:ring-brand-100"
            />
          </div>
          <button
            type="submit"
            disabled={searching || !searchQuery.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-slate-800 disabled:opacity-50"
          >
            {searching ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
            语义检索
          </button>
        </form>

        {searchHits && (
          <div className="mt-4 space-y-2">
            {searchHits.length === 0 ? (
              <p className="rounded-xl bg-slate-50 p-3 text-xs text-slate-500">
                当前向量库暂无候选人，请先点击上方「一键加载演示包」或在场景一上传简历。
              </p>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {searchHits.map((hit) => (
                  <div
                    key={hit.candidate_id}
                    className="rounded-xl border border-slate-200/80 bg-slate-50/60 p-3.5 transition hover:border-brand-300 hover:bg-white"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-900">{hit.name}</span>
                      <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-xs font-semibold text-indigo-700">
                        向量相关度 {hit.similarity}%
                      </span>
                    </div>
                    <p className="mt-1.5 line-clamp-2 text-xs text-slate-600">{hit.skills || hit.snippet}</p>
                    <div className="mt-2.5 flex items-center justify-between text-xs">
                      <span className="text-slate-500">综合初筛分：{hit.overall_score} / 10</span>
                      <button
                        onClick={() => {
                          const found = data?.top_candidates.find((c) => c.id === hit.candidate_id);
                          if (found) {
                            onSelectCandidate(found);
                          } else {
                            onNavigate('screening');
                          }
                        }}
                        className="font-medium text-brand-600 hover:underline"
                      >
                        查看档案 →
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom 2-column Grid: Top Candidates + Pipeline Funnel */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft lg:col-span-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">候选人智能初筛排行</h2>
            <button
              onClick={() => onNavigate('screening')}
              className="text-xs font-medium text-brand-600 hover:text-brand-700"
            >
              管理全部简历 →
            </button>
          </div>

          {!data || data.top_candidates.length === 0 ? (
            <div className="mt-6 flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 py-10 text-center">
              <Layers className="h-8 w-8 text-slate-300" />
              <p className="mt-2 text-sm font-medium text-slate-600">还没有候选人数据</p>
              <p className="mt-1 text-xs text-slate-400">
                点击右上角「一键加载真实演示包」自动导入 4 个真实岗位 JD 并解析 6 份 PDF/Word 参考简历，或前往场景一自行上传。
              </p>
            </div>
          ) : (
            <div className="mt-4 divide-y divide-slate-100">
              {data.top_candidates.map((c) => (
                <div
                  key={c.id}
                  className="flex flex-col gap-3 py-3.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="flex items-center gap-3.5">
                    <ScoreRing score={c.overall_score} size={50} />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          onClick={() => onSelectCandidate(c)}
                          className="text-sm font-semibold text-slate-900 hover:text-brand-600"
                        >
                          {c.name}
                        </button>
                        <PipelineStatusPill status={c.pipeline_status} label={c.pipeline_status_label} />
                        <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-medium text-emerald-700">
                          证据核验 {Math.round(c.grounding_rate * 100)}%
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500">
                        {c.education_level} · {c.years_experience}年经验 · {c.recommendation} · 已生成 {c.questions.length} 道面试题
                      </p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => onSelectCandidate(c)}
                      className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
                    >
                      评估与题库
                    </button>
                    <button
                      onClick={() => onStartInterviewForCandidate(c)}
                      className="inline-flex items-center gap-1 rounded-lg bg-brand-50 px-3 py-1.5 text-xs font-semibold text-brand-700 transition hover:bg-brand-100"
                    >
                      <Mic className="h-3.5 w-3.5" />
                      AI 模拟面
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Recruitment Funnel & Quick Scenarios */}
        <div className="space-y-6">
          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
            <h2 className="text-sm font-semibold text-slate-900">招聘流程漏斗分布</h2>
            <div className="mt-4 space-y-3">
              {(data?.pipeline_distribution || []).map((row) => (
                <div key={row.status} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-slate-600">{row.label}</span>
                    <span className="font-semibold tabular-nums text-slate-900">{row.count} 人</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                    <div
                      className="h-full rounded-full bg-brand-500 transition-all duration-500"
                      style={{ width: `${Math.max(row.count > 0 ? 12 : 0, (row.count / maxFunnel) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
            <h2 className="text-sm font-semibold text-slate-900">核心场景直达</h2>
            <div className="mt-3 space-y-2.5">
              {[
                {
                  tab: 'screening' as NavTab,
                  title: '场景一：智能简历解析与出题引擎',
                  desc: '批量解析 PDF/Word · 证据链打分 · Critic 自反思 12 题',
                },
                {
                  tab: 'interview' as NavTab,
                  title: '场景二：AI 模拟面试官 Agent',
                  desc: '4大拟真人设 · 动态追问记忆 · 语音TTS · 实时评估报告',
                },
                {
                  tab: 'feishu' as NavTab,
                  title: '加分项：飞书审批卡片 & 多维表格',
                  desc: '交互式卡片审批回调 · 多维表格同步 · 群聊 ChatOps',
                },
              ].map((item) => (
                <button
                  key={item.tab}
                  onClick={() => onNavigate(item.tab)}
                  className="flex w-full items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 p-3 text-left transition hover:border-brand-200 hover:bg-brand-50/40"
                >
                  <div>
                    <p className="text-xs font-semibold text-slate-900">{item.title}</p>
                    <p className="mt-0.5 text-[11px] text-slate-500">{item.desc}</p>
                  </div>
                  <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
