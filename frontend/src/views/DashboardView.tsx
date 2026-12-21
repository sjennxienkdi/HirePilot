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
  SlidersHorizontal,
  RotateCcw,
  RefreshCw,
} from 'lucide-react';
import { api } from '../api';
import type { CandidateItem, DashboardData, NavTab, TalentSearchResponse } from '../types';
import { PipelineStatusPill, ScoreRing } from '../components/ScoreBadge';

interface Props {
  data: DashboardData | null;
  loading: boolean;
  onLoadSamples: () => Promise<void>;
  onNavigate: (tab: NavTab) => void;
  onSelectCandidate: (c: CandidateItem) => void;
  onOpenCandidateById: (candidateId: string, jdId?: string) => void;
  onStartInterviewForCandidate: (c: CandidateItem) => void;
}

export function DashboardView({
  data,
  loading,
  onLoadSamples,
  onNavigate,
  onSelectCandidate,
  onOpenCandidateById,
  onStartInterviewForCandidate,
}: Props) {
  const [searchQuery, setSearchQuery] = useState('');
  const [minEducation, setMinEducation] = useState('');
  const [minYears, setMinYears] = useState('');
  const [minScore, setMinScore] = useState('');
  const [pipelineStatus, setPipelineStatus] = useState('all');
  const [selectedSkills, setSelectedSkills] = useState<string[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<TalentSearchResponse | null>(null);
  const [seeding, setSeeding] = useState(false);

  const runStructuredSearch = async (overrides?: {
    query?: string;
    minEducation?: string;
    minYears?: string;
    minScore?: string;
    pipelineStatus?: string;
    skills?: string[];
  }) => {
    const q = overrides?.query ?? searchQuery;
    const edu = overrides?.minEducation ?? minEducation;
    const yrs = overrides?.minYears ?? minYears;
    const sc = overrides?.minScore ?? minScore;
    const st = overrides?.pipelineStatus ?? pipelineStatus;
    const sks = overrides?.skills ?? selectedSkills;

    setSearching(true);
    try {
      const res = await api.talentSearch({
        query: q.trim(),
        top_k: 9,
        min_education: edu || null,
        min_years: yrs ? Number(yrs) : null,
        min_score: sc ? Number(sc) : null,
        pipeline_status: st !== 'all' ? st : null,
        skills: sks,
      });
      setSearchResult(res);
    } finally {
      setSearching(false);
    }
  };

  const handleSearchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await runStructuredSearch();
  };

  const handleToggleSkill = async (skill: string) => {
    const next = selectedSkills.includes(skill)
      ? selectedSkills.filter((s) => s !== skill)
      : [...selectedSkills, skill];
    setSelectedSkills(next);
    await runStructuredSearch({ skills: next });
  };

  const handleResetFilters = () => {
    setSearchQuery('');
    setMinEducation('');
    setMinYears('');
    setMinScore('');
    setPipelineStatus('all');
    setSelectedSkills([]);
    setSearchResult(null);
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
  const talentStats = data?.talent_index || data?.vector_store;
  const maxFunnel = Math.max(1, ...(data?.pipeline_distribution.map((p) => p.count) || [1]));
  const hasActiveFilter = Boolean(
    searchQuery.trim() || minEducation || minYears || minScore || pipelineStatus !== 'all' || selectedSkills.length > 0,
  );

  return (
    <div className="space-y-6">
      {/* Flagship Executive AI Hero Banner */}
      <div className="hero-mesh relative overflow-hidden rounded-3xl p-6 text-white shadow-card ring-1 ring-white/10 lg:p-7">
        <div className="hero-grid pointer-events-none absolute inset-0 opacity-70" />
        <div className="relative flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-3">
            <div className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3.5 py-1 text-xs font-semibold text-sky-200 backdrop-blur-md ring-1 ring-white/15">
              <Sparkles className="h-3.5 w-3.5 shrink-0 text-sky-300" />
              LangGraph 多智能体 · Harness 防通胀治理 · 飞书 36 工具自然语言闭环
            </div>
            <h1 className="text-2xl font-extrabold tracking-tight text-white lg:text-3xl">
              HirePilot AI 智能招聘工作台
            </h1>
            <p className="text-sm leading-relaxed text-slate-300">
              面向研发线与职能线的全链路智能招聘 Agent 平台：打通结构化硬门槛初筛、跨行业防通胀证据链打分、五段式自反思题本与必问题、独立免登录语音 AI 初面（含明显漏洞礼貌核实与逐字文字稿）以及飞书实时协同。
            </p>
            <div className="flex flex-wrap gap-2 pt-1 text-[11px] font-medium text-slate-200">
              {[
                '⚡ 飞书两阶段极速出卡',
                '🛡️ 原文核验 & 防通胀校准',
                '🎙️ 独立语音初面 + 漏洞核实',
                '📊 22 列多维表格原地维护',
              ].map((tag) => (
                <span
                  key={tag}
                  className="rounded-lg bg-white/[0.08] px-2.5 py-1 backdrop-blur-sm ring-1 ring-white/10"
                >
                  {tag}
                </span>
              ))}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2.5 lg:shrink-0">
            <button
              onClick={handleSeed}
              disabled={seeding || loading}
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-xl bg-white px-4 py-2.5 text-sm font-bold text-slate-900 shadow-lg shadow-slate-950/25 transition hover:bg-sky-50 disabled:opacity-60"
            >
              {seeding ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4 text-brand-600" />}
              一键加载示范包（含核聚变岗 · 5 JD）
            </button>
            <button
              onClick={() => onNavigate('screening')}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-white/10 px-4 py-2.5 text-sm font-semibold text-white backdrop-blur-md ring-1 ring-white/20 transition hover:bg-white/20"
            >
              进入智能筛选
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Elevated KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          {
            label: '已解析入库简历',
            value: metrics?.total_candidates ?? 0,
            sub: `${metrics?.total_jds ?? 0} 个岗位 · ${talentStats?.indexed_candidates ?? 0} 位去重人才 · ${talentStats?.indexed_projects ?? talentStats?.indexed_chunks ?? 0} 段项目经历`,
            icon: Users,
            iconBg: 'from-brand-500 to-indigo-600 shadow-brand-500/25',
            barBg: 'from-brand-500 to-indigo-500',
          },
          {
            label: '建议推进面试',
            value: metrics?.recommended_candidates ?? 0,
            sub: `平均匹配分 ${metrics?.avg_match_score ?? 0} / 10 · 已推进 ${metrics?.advanced_candidates ?? 0} 人`,
            icon: CheckCircle2,
            iconBg: 'from-emerald-500 to-teal-600 shadow-emerald-500/25',
            barBg: 'from-emerald-500 to-teal-500',
          },
          {
            label: '原文证据核验率',
            value: `${metrics?.avg_grounding_rate ?? 0}%`,
            sub: '每项打分锚定简历原文 · 防幻觉防通胀校准',
            icon: ShieldCheck,
            iconBg: 'from-violet-500 to-purple-600 shadow-violet-500/25',
            barBg: 'from-violet-500 to-purple-500',
          },
          {
            label: 'AI 面试 & 飞书协同',
            value: `${metrics?.total_interviews ?? 0} / ${metrics?.feishu_events_count ?? 0}`,
            sub: '独立 AI 初面场次 / 飞书卡片与多维表格事件',
            icon: Send,
            iconBg: 'from-amber-500 to-orange-500 shadow-amber-500/25',
            barBg: 'from-amber-400 to-orange-500',
          },
        ].map((card) => (
          <div
            key={card.label}
            className="group relative overflow-hidden rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft transition-all duration-200 hover:-translate-y-0.5 hover:border-slate-300/80 hover:shadow-card"
          >
            <div className={`absolute inset-x-0 top-0 h-1 bg-gradient-to-r ${card.barBg} opacity-80`} />
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-500">{card.label}</p>
                <p className="mt-2 text-3xl font-extrabold tracking-tight tabular-nums text-slate-900">{card.value}</p>
              </div>
              <div className={`rounded-xl bg-gradient-to-br p-2.5 text-white shadow-md ${card.iconBg}`}>
                <card.icon className="h-5 w-5" />
              </div>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-slate-500">{card.sub}</p>
          </div>
        ))}
      </div>

      {/* Structured Relational Talent Pool Search + NL2Filter */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">
              <Database className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                精准找人 · 结构化人才库多维检索
              </h2>
              <p className="text-xs text-slate-500">
                输入自然语言条件或勾选硬性标签，按技能、项目、年限与初筛分精确召回（已按人去重索引{' '}
                {talentStats?.indexed_candidates ?? 0} 位人才）
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              '2年以上 硕士 LangGraph',
              '8分以上 确定性校验 溯源',
              'vLLM QLoRA Prompt Registry',
              '多模态 OCR 合同审查',
            ].map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => {
                  setSearchQuery(preset);
                  runStructuredSearch({ query: preset });
                }}
                className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-600 transition hover:bg-brand-50 hover:text-brand-700"
              >
                试搜：{preset}
              </button>
            ))}
          </div>
        </div>

        {/* Search Input + Structured Facet Filters */}
        <form onSubmit={handleSearchSubmit} className="mt-4 space-y-3">
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="支持自然语言硬条件 + 技能关键词，例如：3年以上 硕士 LangGraph FastAPI，或直接用下方筛选条件过滤..."
                className="w-full rounded-xl border border-slate-200 bg-slate-50/70 py-2.5 pl-10 pr-4 text-sm text-slate-800 outline-none transition focus:border-brand-400 focus:bg-white focus:ring-2 focus:ring-brand-100"
              />
            </div>
            <button
              type="submit"
              disabled={searching}
              className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-slate-800 disabled:opacity-50"
            >
              {searching ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
              精准检索
            </button>
            {hasActiveFilter && (
              <button
                type="button"
                onClick={handleResetFilters}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                重置
              </button>
            )}
          </div>

          {/* Deterministic Structured Facet Controls */}
          <div className="flex flex-wrap items-center gap-2 rounded-xl bg-slate-50/90 p-2.5 text-xs">
            <span className="inline-flex items-center gap-1 font-semibold text-slate-600">
              <SlidersHorizontal className="h-3.5 w-3.5 text-brand-600" />
              结构化硬筛选：
            </span>
            <select
              value={minEducation}
              onChange={(e) => {
                setMinEducation(e.target.value);
                runStructuredSearch({ minEducation: e.target.value });
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
            >
              <option value="">学历：不限</option>
              <option value="本科">本科及以上</option>
              <option value="硕士">硕士及以上</option>
              <option value="博士">博士</option>
            </select>

            <select
              value={minYears}
              onChange={(e) => {
                setMinYears(e.target.value);
                runStructuredSearch({ minYears: e.target.value });
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
            >
              <option value="">经验：不限</option>
              <option value="1">经验 ≥ 1 年</option>
              <option value="2">经验 ≥ 2 年</option>
              <option value="3">经验 ≥ 3 年</option>
              <option value="5">经验 ≥ 5 年</option>
            </select>

            <select
              value={minScore}
              onChange={(e) => {
                setMinScore(e.target.value);
                runStructuredSearch({ minScore: e.target.value });
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
            >
              <option value="">评分：不限</option>
              <option value="6.8">初筛分 ≥ 6.8 / 10</option>
              <option value="8.0">初筛分 ≥ 8.0 / 10</option>
            </select>

            <select
              value={pipelineStatus}
              onChange={(e) => {
                setPipelineStatus(e.target.value);
                runStructuredSearch({ pipelineStatus: e.target.value });
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 outline-none focus:border-brand-400"
            >
              <option value="all">流程状态：全部</option>
              <option value="screened">已初筛</option>
              <option value="advance_interview">推进面试</option>
              <option value="interviewing">面试中</option>
              <option value="offer">待发 Offer</option>
              <option value="talent_pool">人才库</option>
            </select>
          </div>

          {/* Live Top Structured Skills Facet Pills */}
          {talentStats?.top_skills && talentStats.top_skills.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-semibold text-slate-500">高频技能标签（点选必含）：</span>
              {talentStats.top_skills.slice(0, 12).map((item) => {
                const active = selectedSkills.includes(item.skill);
                return (
                  <button
                    key={item.skill}
                    type="button"
                    onClick={() => handleToggleSkill(item.skill)}
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                      active
                        ? 'border-brand-500 bg-brand-500 text-white shadow-sm'
                        : 'border-slate-200 bg-white text-slate-600 hover:border-brand-300 hover:text-brand-700'
                    }`}
                  >
                    {item.skill} <span className={active ? 'text-white/80' : 'text-slate-400'}>({item.count})</span>
                  </button>
                );
              })}
            </div>
          )}
        </form>

        {/* Search Results & Transparent NL2Filter Explanation */}
        {searchResult && (
          <div className="mt-4 space-y-3 border-t border-slate-100 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-semibold text-slate-700">
                  精准命中 {searchResult.total_matched} 位候选人
                </span>
                {searchResult.parsed_filters.map((f, idx) => (
                  <span
                    key={idx}
                    className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200/70"
                  >
                    条件：{f.label}
                  </span>
                ))}
                {searchResult.query_terms.map((t) => (
                  <span
                    key={t}
                    className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700"
                  >
                    关键词：{t}
                  </span>
                ))}
              </div>
              <span
                title={`检索后端：${searchResult.backend}`}
                className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-500"
              >
                确定性结构化检索 · 零无关噪音
              </span>
            </div>

            {searchResult.results.length === 0 ? (
              <p className="rounded-xl bg-slate-50 p-3.5 text-xs text-slate-500">
                没有候选人满足当前全部结构化硬条件或检索词（已严格过滤 0 命中噪音）。你可以放宽上方学历/年限/技能条件后重试。
              </p>
            ) : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {searchResult.results.map((hit) => (
                  <div
                    key={hit.candidate_id}
                    className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-slate-50/60 p-3.5 transition hover:border-brand-300 hover:bg-white"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="flex items-center gap-1.5">
                            <span className="font-semibold text-slate-900">{hit.name}</span>
                            {hit.pipeline_status && (
                              <PipelineStatusPill
                                status={hit.pipeline_status}
                                label={hit.pipeline_status_label || hit.pipeline_status}
                              />
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            {[
                              hit.education_level,
                              hit.years_experience ? `${hit.years_experience}年经验` : '',
                              hit.location,
                            ]
                              .filter(Boolean)
                              .join(' · ')}
                          </p>
                          {(hit.jd_title || hit.source_filename) && (
                            <p className="mt-0.5 truncate text-[10px] text-slate-400" title={`${hit.jd_title || ''} · ${hit.source_filename || ''}`}>
                              {[hit.jd_title ? `岗位：${hit.jd_title}` : '', hit.source_filename].filter(Boolean).join(' · ')}
                            </p>
                          )}
                        </div>
                        <span className="shrink-0 rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-bold text-indigo-700">
                          匹配度 {hit.match_rate}%
                        </span>
                      </div>

                      {/* Explainable matched / missed structured fields */}
                      {(hit.matched_terms.length > 0 || hit.missed_terms.length > 0) && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          {hit.matched_terms.map((m, i) => (
                            <span
                              key={i}
                              className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200/60"
                            >
                              ✓ {m.term} · {m.field}
                            </span>
                          ))}
                          {hit.missed_terms.map((mt) => (
                            <span
                              key={mt}
                              className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-400 line-through"
                            >
                              {mt}
                            </span>
                          ))}
                        </div>
                      )}

                      <p className="mt-2 line-clamp-2 text-[11px] leading-relaxed text-slate-600">
                        {hit.snippet || hit.skills}
                      </p>
                    </div>

                    <div className="mt-3 flex items-center justify-between border-t border-slate-200/60 pt-2 text-xs">
                      <span className="text-slate-500">
                        综合初筛分：<strong className="text-slate-800">{Number(hit.overall_score).toFixed(1)} / 10</strong>
                      </span>
                      <button
                        onClick={() => onOpenCandidateById(hit.candidate_id, hit.jd_id)}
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
                点击右上角「一键加载示范包」自动导入含可控核聚变研发中心在内的 5 个岗位 JD 并解析 7 份 PDF/Word 参考简历，或前往场景一自行上传。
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
                          评分引文核验 {Math.round(c.grounding_rate * 100)}%
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500">
                        {[
                          c.jd_title ? `岗位：${c.jd_title}` : '',
                          c.education_level || '学历待核实',
                          c.years_experience > 0 ? c.years_experience + '年经验' : '年限待核实',
                          c.recommendation,
                          c.questions.length > 0 ? `已生成 ${c.questions.length} 题` : '待按需出题',
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </p>
                      {c.source_filename && (
                        <p className="mt-0.5 text-[11px] text-slate-400">来源文件：{c.source_filename}</p>
                      )}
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

        {/* Recruitment Funnel, Self-Improving Flywheel & Quick Scenarios */}
        <div className="space-y-6">
          {/* Self-Improving HR Calibration Flywheel Card */}
          <div className="rounded-2xl border border-violet-200/80 bg-gradient-to-br from-white via-violet-50/30 to-indigo-50/40 p-5 shadow-soft">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div className="rounded-lg bg-violet-100 p-1.5 text-violet-700">
                  <RefreshCw className="h-4 w-4" />
                </div>
                <h2 className="text-sm font-semibold text-slate-900">HR 校准数据飞轮</h2>
              </div>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                  data?.flywheel?.flywheel_active
                    ? 'bg-emerald-100 text-emerald-800'
                    : 'bg-slate-100 text-slate-600'
                }`}
              >
                {data?.flywheel?.flywheel_active ? '已激活学习中' : '待采集反馈'}
              </span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">
              {data?.flywheel?.flywheel_stage || '收集 HR 评分校准与面试题点赞/标踩，持续优化后续初筛与出题。'}
            </p>
            <div className="mt-3 grid grid-cols-3 gap-2 rounded-xl bg-white/90 p-2.5 text-center ring-1 ring-violet-100">
              <div>
                <p className="text-base font-bold tabular-nums text-violet-700">
                  {data?.flywheel?.total_calibrations ?? 0}
                </p>
                <p className="text-[10px] text-slate-500">HR 校准样本</p>
              </div>
              <div>
                <p className="text-base font-bold tabular-nums text-emerald-700">
                  {data?.flywheel?.ai_hr_agreement_rate !== null && data?.flywheel?.ai_hr_agreement_rate !== undefined
                    ? `${data.flywheel.ai_hr_agreement_rate}%`
                    : '--'}
                </p>
                <p className="text-[10px] text-slate-500">AI-HR 一致率</p>
              </div>
              <div>
                <p className="text-base font-bold tabular-nums text-brand-700">
                  {data?.flywheel?.question_upvotes ?? 0} / {data?.flywheel?.question_downvotes ?? 0}
                </p>
                <p className="text-[10px] text-slate-500">好题赞 / 踩</p>
              </div>
            </div>
            {data?.flywheel?.weight_rationale && (
              <p className="mt-2.5 text-[11px] leading-relaxed text-violet-800/90">
                💡 {data.flywheel.weight_rationale}
              </p>
            )}
            <button
              onClick={() => onNavigate('screening')}
              className="mt-3 inline-flex w-full items-center justify-center gap-1 rounded-xl border border-violet-200 bg-white py-2 text-xs font-semibold text-violet-700 transition hover:bg-violet-50"
            >
              前往筛选页校准评分 / 调优权重
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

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
                  desc: '5大拟真人设 · 题本驱动与漏洞核实 · 语音ASR/TTS · 逐字文字稿',
                },
                {
                  tab: 'feishu' as NavTab,
                  title: '加分项：飞书自然语言 Agent & 多维表格',
                  desc: 'WS长连接私聊Agent · Card 2.0表单 · 22列多维表格 · VC约面',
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
