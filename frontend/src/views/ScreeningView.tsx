import React, { useMemo, useRef, useState } from 'react';
import {
  Upload,
  Plus,
  FileText,
  Sparkles,
  CheckCircle2,
  AlertTriangle,
  ShieldCheck,
  Download,
  Mic,
  Send,
  Table2,
  Cpu,
  ChevronDown,
  ChevronUp,
  Loader2,
  Quote,
  Trash2,
} from 'lucide-react';
import { api } from '../api';
import type { CandidateItem, JobDescriptionItem } from '../types';
import {
  CompetencyRadar,
  PipelineStatusPill,
  ScoreRing,
  VerificationBadge,
} from '../components/ScoreBadge';

interface Props {
  jds: JobDescriptionItem[];
  candidates: CandidateItem[];
  selectedJdId: string;
  selectedCandidateId: string;
  onSelectJd: (id: string) => void;
  onSelectCandidate: (id: string) => void;
  onRefresh: () => Promise<void>;
  onLoadSamples: () => Promise<void>;
  onStartInterview: (c: CandidateItem) => void;
  onGoFeishu: () => void;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

export function ScreeningView({
  jds,
  candidates,
  selectedJdId,
  selectedCandidateId,
  onSelectJd,
  onSelectCandidate,
  onRefresh,
  onLoadSamples,
  onStartInterview,
  onGoFeishu,
  onToast,
}: Props) {
  const [showNewJdModal, setShowNewJdModal] = useState(false);
  const [jdTitle, setJdTitle] = useState('');
  const [jdDept, setJdDept] = useState('AI 效能工程部');
  const [jdText, setJdText] = useState('');
  const [creatingJd, setCreatingJd] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [rescreening, setRescreening] = useState(false);
  const [autoPushFeishu, setAutoPushFeishu] = useState(true);
  const [detailTab, setDetailTab] = useState<'evaluation' | 'questions' | 'profile' | 'harness'>('evaluation');
  const [qCategory, setQCategory] = useState('全部');
  const [qDifficulty, setQDifficulty] = useState('全部');
  const [expandedQ, setExpandedQ] = useState<number | null>(1);
  const [pushingFeishu, setPushingFeishu] = useState(false);
  const [creatingDoc, setCreatingDoc] = useState(false);

  const resumeInputRef = useRef<HTMLInputElement>(null);
  const jdFileInputRef = useRef<HTMLInputElement>(null);

  const filteredCandidates = useMemo(
    () => (selectedJdId ? candidates.filter((c) => c.jd_id === selectedJdId) : candidates),
    [candidates, selectedJdId],
  );

  const activeCandidate = useMemo(
    () => filteredCandidates.find((c) => c.id === selectedCandidateId) || filteredCandidates[0] || null,
    [filteredCandidates, selectedCandidateId],
  );

  const activeJd = useMemo(
    () => jds.find((j) => j.id === (selectedJdId || activeCandidate?.jd_id)) || jds[0] || null,
    [jds, selectedJdId, activeCandidate],
  );

  const handleCreateJD = async (e: React.FormEvent) => {
    e.preventDefault();
    if (jdText.trim().length < 20) {
      onToast('岗位 JD 内容至少需要 20 个字', 'error');
      return;
    }
    setCreatingJd(true);
    try {
      const res = await api.createJD({
        title: jdTitle.trim() || undefined,
        department: jdDept.trim() || 'AI 效能工程部',
        raw_text: jdText.trim(),
      });
      await onRefresh();
      onSelectJd(res.jd.id);
      setShowNewJdModal(false);
      setJdTitle('');
      setJdText('');
      onToast(`已解析并创建岗位「${res.jd.title}」`, 'success');
    } catch (err: any) {
      onToast(err.message || '创建 JD 失败', 'error');
    } finally {
      setCreatingJd(false);
    }
  };

  const handleUploadJdFile = async (files: FileList | null) => {
    if (!files || !files[0]) return;
    setCreatingJd(true);
    try {
      const res = await api.uploadJDFile(files[0], jdDept);
      await onRefresh();
      onSelectJd(res.jd.id);
      setShowNewJdModal(false);
      onToast(`已解析 JD 文件「${res.jd.title}」`, 'success');
    } catch (err: any) {
      onToast(err.message || '上传 JD 文件失败', 'error');
    } finally {
      setCreatingJd(false);
    }
  };

  const handleResumeFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    if (!activeJd) {
      onToast('请先创建或选择一个岗位 JD，或点击「一键加载演示包」', 'error');
      return;
    }
    setUploading(true);
    try {
      const files = Array.from(fileList);
      const res = await api.uploadResumes(activeJd.id, files, autoPushFeishu);
      await onRefresh();
      if (res.candidates.length > 0) {
        onSelectCandidate(res.candidates[0].id);
      }
      if (res.errors.length > 0) {
        onToast(
          `成功解析 ${res.processed_count} 份，${res.error_count} 份失败：${res.errors[0].error}`,
          'info',
        );
      } else {
        onToast(
          `LangGraph 多智能体流水线已完成 ${res.processed_count} 份简历解析、证据核验与定制出题！`,
          'success',
        );
      }
    } catch (err: any) {
      onToast(err.message || '批量解析简历失败', 'error');
    } finally {
      setUploading(false);
      if (resumeInputRef.current) resumeInputRef.current.value = '';
    }
  };

  const handleRescreenSamples = async () => {
    if (!activeJd) {
      await onLoadSamples();
      return;
    }
    setRescreening(true);
    try {
      const res = await api.rescreenSamplesForJD(activeJd.id);
      await onRefresh();
      if (res.candidates.length > 0) {
        onSelectCandidate(res.candidates[0].id);
      }
      onToast(
        res.newly_created > 0
          ? `已用「${activeJd.title}」完成 ${res.newly_created} 份参考简历的跨岗位匹配、证据核验与定制出题！`
          : `当前岗位「${activeJd.title}」已包含全部参考简历评估结果！`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '跨岗位批量匹配失败', 'error');
    } finally {
      setRescreening(false);
    }
  };

  const handleStatusChange = async (cand: CandidateItem, status: string) => {
    try {
      await api.updateCandidateStatus(cand.id, status);
      await onRefresh();
      onToast(`已更新「${cand.name}」的招聘流程状态`, 'success');
    } catch (err: any) {
      onToast(err.message, 'error');
    }
  };

  const handlePushFeishu = async (cand: CandidateItem) => {
    setPushingFeishu(true);
    try {
      const res = await api.pushScreeningCard(cand.id, true);
      await onRefresh();
      onToast(
        res.mode === 'live'
          ? `已真实推送「${cand.name}」飞书审批卡片并同步多维表格！`
          : `已生成「${cand.name}」飞书审批卡片并同步至多维表格沙盒，可前往飞书协同中心交互审批`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message, 'error');
    } finally {
      setPushingFeishu(false);
    }
  };

  const handleSyncBitable = async (cand: CandidateItem) => {
    try {
      await api.syncBitable(cand.id);
      await onRefresh();
      onToast(`已将「${cand.name}」同步至飞书多维表格`, 'success');
    } catch (err: any) {
      onToast(err.message, 'error');
    }
  };

  const handleCreateFeishuDoc = async (cand: CandidateItem) => {
    setCreatingDoc(true);
    try {
      const res = await api.larkCliCreateDoc(cand.id, true);
      await onRefresh();
      onToast(
        res.executed_live
          ? `已通过 lark-cli 创建真实飞书云文档题本：${res.doc_url}`
          : `已通过 lark-cli 生成「${cand.name}」飞书云文档题本（Dry-Run 预览），可前往飞书协同中心查看与约面`,
        'success',
      );
    } catch (err: any) {
      onToast(err.message || '生成飞书云文档失败', 'error');
    } finally {
      setCreatingDoc(false);
    }
  };

  const handleDelete = async (cand: CandidateItem) => {
    try {
      await api.deleteCandidate(cand.id);
      await onRefresh();
      onToast(`已移除候选人「${cand.name}」`, 'info');
    } catch (err: any) {
      onToast(err.message, 'error');
    }
  };

  const filteredQuestions = useMemo(() => {
    if (!activeCandidate) return [];
    return activeCandidate.questions.filter(
      (q) =>
        (qCategory === '全部' || q.category === qCategory) &&
        (qDifficulty === '全部' || q.difficulty === qDifficulty),
    );
  }, [activeCandidate, qCategory, qDifficulty]);

  return (
    <div className="space-y-5">
      {/* Top Bar: JD Selector & Batch Upload */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-soft">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-1 flex-wrap items-center gap-3">
            <div className="min-w-[260px] flex-1">
              <label className="mb-1 block text-xs font-semibold text-slate-500">当前筛选岗位（JD）</label>
              <select
                value={activeJd?.id || ''}
                onChange={(e) => onSelectJd(e.target.value)}
                className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-medium text-slate-800 outline-none focus:border-brand-400 focus:bg-white"
              >
                {jds.length === 0 && <option value="">暂无岗位 JD（请新建或加载演示包）</option>}
                {jds.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.title}（{j.candidate_count} 份简历）
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-end gap-2 pt-4">
              <button
                onClick={() => setShowNewJdModal(true)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
              >
                <Plus className="h-4 w-4" />
                新建 / 上传 JD
              </button>
              <button
                onClick={handleRescreenSamples}
                disabled={rescreening}
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-50 px-3.5 py-2 text-xs font-semibold text-brand-700 transition hover:bg-brand-100 disabled:opacity-50"
              >
                {rescreening ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                {activeJd && filteredCandidates.length === 0 ? '一键用本岗位评估6份参考简历' : '加载 / 评估参考简历'}
              </button>
            </div>
          </div>

          {/* Batch Resume Drop Button */}
          <div className="flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3 lg:border-t-0 lg:pt-0">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={autoPushFeishu}
                onChange={(e) => setAutoPushFeishu(e.target.checked)}
                className="rounded border-slate-300 text-brand-600 focus:ring-brand-500"
              />
              高分（≥6.8/10）自动推飞书
            </label>
            <input
              ref={resumeInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md"
              className="hidden"
              onChange={(e) => handleResumeFiles(e.target.files)}
            />
            <button
              onClick={() => resumeInputRef.current?.click()}
              disabled={uploading || !activeJd}
              className="inline-flex items-center gap-2 rounded-xl bg-brand-500 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-600 disabled:opacity-50"
            >
              {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
              {uploading ? 'Multi-Agent 解析与出题中...' : '批量上传简历（PDF / Word）'}
            </button>
          </div>
        </div>

        {/* Parsed JD Requirements Ribbon */}
        {activeJd && (
          <div className="mt-4 flex flex-wrap items-center gap-2 rounded-xl bg-slate-50/80 px-3.5 py-2.5 text-xs">
            <span className="font-semibold text-slate-700">JD 结构化基线：</span>
            <span className="rounded bg-white px-2 py-0.5 text-slate-600 ring-1 ring-slate-200">
              {activeJd.parsed.level || '高级'} · {activeJd.parsed.min_years ?? 3}年+ · {activeJd.parsed.education_requirement || '本科及以上'}
            </span>
            {(activeJd.parsed.must_have_skills || []).slice(0, 7).map((s) => (
              <span key={s} className="rounded-md bg-brand-50 px-2 py-0.5 font-medium text-brand-700">
                必备: {s}
              </span>
            ))}
            {(activeJd.parsed.nice_to_have_skills || []).slice(0, 3).map((s) => (
              <span key={s} className="rounded-md bg-violet-50 px-2 py-0.5 font-medium text-violet-700">
                加分: {s}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Main Split Workspace: Left Ranked List + Right Detail Panel */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left Candidate Ranking List */}
        <div className="space-y-3 xl:col-span-4">
          <div className="flex items-center justify-between px-1">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              候选人匹配度排序（{filteredCandidates.length}）
            </h3>
            <span className="text-[11px] text-slate-400">按 Harness 校准分降序</span>
          </div>

          {filteredCandidates.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center">
              <FileText className="mx-auto h-9 w-9 text-slate-300" />
              <p className="mt-3 text-sm font-semibold text-slate-700">暂无已筛选简历</p>
              <p className="mt-1 text-xs text-slate-500">
                当前岗位尚未匹配简历：支持批量上传本地 PDF/Word 简历，或点击上方「一键用本岗位评估6份参考简历」对比跨岗位匹配差异！
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {filteredCandidates.map((cand) => {
                const selected = activeCandidate?.id === cand.id;
                return (
                  <button
                    key={cand.id}
                    onClick={() => onSelectCandidate(cand.id)}
                    className={`w-full rounded-2xl border p-4 text-left transition ${
                      selected
                        ? 'border-brand-400 bg-white shadow-card ring-2 ring-brand-100'
                        : 'border-slate-200/80 bg-white hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-start gap-3">
                      <ScoreRing score={cand.overall_score} size={52} />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-sm font-bold text-slate-900">{cand.name}</p>
                          <PipelineStatusPill status={cand.pipeline_status} label={cand.pipeline_status_label} />
                        </div>
                        <p className="mt-0.5 truncate text-xs text-slate-500">
                          {cand.parsed.current_title || '候选人'} · {cand.years_experience}年 · {cand.education_level}
                        </p>
                        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                          <span
                            className={`rounded-md px-2 py-0.5 font-semibold ${
                              cand.evaluation.should_advance
                                ? 'bg-emerald-50 text-emerald-700'
                                : 'bg-rose-50 text-rose-700'
                            }`}
                          >
                            {cand.recommendation}
                          </span>
                          <span className="rounded-md bg-slate-100 px-1.5 py-0.5 text-slate-600">
                            核验 {Math.round(cand.grounding_rate * 100)}%
                          </span>
                          <span className="rounded-md bg-indigo-50 px-1.5 py-0.5 text-indigo-700">
                            {cand.questions.length} 题
                          </span>
                        </div>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Right Deep Detail Panel */}
        <div className="xl:col-span-8">
          {!activeCandidate ? (
            <div className="flex h-96 items-center justify-center rounded-2xl border border-slate-200/80 bg-white text-sm text-slate-400">
              请在左侧选择一位候选人查看深度评估报告与定制面试题库
            </div>
          ) : (
            <div className="rounded-2xl border border-slate-200/80 bg-white shadow-soft">
              {/* Candidate Header & Actions */}
              <div className="border-b border-slate-100 p-5">
                <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
                  <div className="flex items-start gap-4">
                    <ScoreRing score={activeCandidate.overall_score} size={64} />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-lg font-bold text-slate-900">{activeCandidate.name}</h2>
                        <PipelineStatusPill
                          status={activeCandidate.pipeline_status}
                          label={activeCandidate.pipeline_status_label}
                        />
                        <span className="inline-flex items-center gap-1 rounded-full bg-violet-50 px-2.5 py-0.5 text-xs font-medium text-violet-700">
                          <ShieldCheck className="h-3.5 w-3.5" />
                          证据核验 {Math.round(activeCandidate.grounding_rate * 100)}%
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500">
                        来源文件：{activeCandidate.source_filename} · 向量语义相似度：{activeCandidate.semantic_similarity}% · 风险扣分：-{activeCandidate.evaluation.risk_penalty ?? 0}
                      </p>
                      <p className="mt-2 text-sm text-slate-700">{activeCandidate.evaluation.detailed_rationale}</p>
                    </div>
                  </div>
                </div>

                {/* Action Toolbar */}
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  <button
                    onClick={() => onStartInterview(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-600"
                  >
                    <Mic className="h-3.5 w-3.5" />
                    发起 AI 模拟面试
                  </button>
                  <button
                    onClick={() => handlePushFeishu(activeCandidate)}
                    disabled={pushingFeishu}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100"
                  >
                    {pushingFeishu ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
                    推送飞书审批卡片
                  </button>
                  <button
                    onClick={() => handleSyncBitable(activeCandidate)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
                  >
                    <Table2 className="h-3.5 w-3.5" />
                    同步飞书多维表格
                  </button>
                  <button
                    onClick={() => handleCreateFeishuDoc(activeCandidate)}
                    disabled={creatingDoc}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs font-semibold text-emerald-700 transition hover:bg-emerald-100 disabled:opacity-50"
                  >
                    {creatingDoc ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileText className="h-3.5 w-3.5" />}
                    生成飞书云文档题本
                  </button>
                  <select
                    value={activeCandidate.pipeline_status}
                    onChange={(e) => handleStatusChange(activeCandidate, e.target.value)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700"
                  >
                    <option value="screened">状态：待评审</option>
                    <option value="advance_interview">状态：推进正式面试</option>
                    <option value="interviewing">状态：面试中</option>
                    <option value="talent_pool">状态：放入人才库</option>
                    <option value="offer">状态：建议录用</option>
                    <option value="rejected">状态：暂不合适</option>
                  </select>
                  <button
                    onClick={onGoFeishu}
                    className="text-xs font-medium text-brand-600 hover:underline"
                  >
                    打开飞书中心 →
                  </button>
                  <button
                    onClick={() => handleDelete(activeCandidate)}
                    title="移除该候选人"
                    className="ml-auto rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>

                {/* Inner Tabs */}
                <div className="mt-4 flex flex-wrap gap-1 border-t border-slate-100 pt-3">
                  {[
                    { id: 'evaluation', label: '匹配评估与原文证据链' },
                    { id: 'questions', label: `定制面试题库（${activeCandidate.questions.length}道）` },
                    { id: 'profile', label: '结构化简历档案' },
                    { id: 'harness', label: `Agent Harness 追踪（${activeCandidate.harness_trace.length}步）` },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      onClick={() => setDetailTab(tab.id as any)}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        detailTab === tab.id
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:bg-slate-100'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Tab Content */}
              <div className="p-5">
                {detailTab === 'evaluation' && (
                  <div className="space-y-6">
                    {/* Radar + Skills + Strengths */}
                    <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                      <div className="rounded-xl border border-slate-100 bg-slate-50/50 p-4">
                        <h4 className="text-xs font-semibold text-slate-700">五维能力匹配雷达图</h4>
                        <CompetencyRadar
                          data={(activeCandidate.evaluation.dimensions || []).map((d) => ({
                            dimension: d.dimension,
                            score: d.score,
                          }))}
                        />
                      </div>

                      <div className="space-y-4">
                        <div>
                          <h4 className="text-xs font-semibold text-slate-700">技能命中与缺口对照</h4>
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            {(activeCandidate.evaluation.matched_skills || []).map((s) => (
                              <span
                                key={s}
                                className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200/70"
                              >
                                <CheckCircle2 className="h-3 w-3" />
                                {s}
                              </span>
                            ))}
                            {(activeCandidate.evaluation.missing_skills || []).map((s) => (
                              <span
                                key={s}
                                className="inline-flex items-center gap-1 rounded-md bg-rose-50 px-2 py-1 text-xs font-medium text-rose-700 ring-1 ring-rose-200/70"
                              >
                                缺口: {s}
                              </span>
                            ))}
                          </div>
                        </div>

                        <div>
                          <h4 className="text-xs font-semibold text-slate-700">核心优势摘要</h4>
                          <ul className="mt-2 space-y-1.5">
                            {(activeCandidate.evaluation.strengths || []).map((s, idx) => (
                              <li key={idx} className="flex items-start gap-2 text-xs text-slate-700">
                                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                                <span>{s}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>

                    {/* Red Flags */}
                    {activeCandidate.evaluation.red_flags && activeCandidate.evaluation.red_flags.length > 0 && (
                      <div className="rounded-xl border border-amber-200/80 bg-amber-50/50 p-4">
                        <div className="flex items-center gap-2 text-xs font-semibold text-amber-800">
                          <AlertTriangle className="h-4 w-4" />
                          RedFlag 风险扫描与核验建议（{activeCandidate.evaluation.red_flags.length} 项）
                        </div>
                        <div className="mt-2.5 space-y-2">
                          {activeCandidate.evaluation.red_flags.map((rf, i) => (
                            <div
                              key={i}
                              className="flex flex-col gap-1 rounded-lg bg-white/90 p-3 text-xs ring-1 ring-amber-200/60"
                            >
                              <div className="flex items-center justify-between">
                                <span className="font-semibold text-slate-900">
                                  [{rf.severity.toUpperCase()}] {rf.category}
                                </span>
                                <VerificationBadge status={rf.verification_status} />
                              </div>
                              <p className="text-slate-600">{rf.description}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* 5 Dimensions with Evidence Grounding */}
                    <div className="space-y-3">
                      <h4 className="text-xs font-semibold text-slate-700">
                        分维度评分与防幻觉原文证据链（Harness Grounded）
                      </h4>
                      {(activeCandidate.evaluation.dimensions || []).map((dim) => (
                        <div
                          key={dim.dimension}
                          className="rounded-xl border border-slate-200/80 bg-white p-4 transition hover:border-slate-300"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="text-sm font-semibold text-slate-900">{dim.dimension}</span>
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-500">
                                权重 {Math.round(dim.weight * 100)}%
                              </span>
                            </div>
                            <div className="flex items-center gap-2">
                              <VerificationBadge status={dim.verification_status} />
                              <span className="text-sm font-bold tabular-nums text-brand-600">{dim.score.toFixed(1)} / 10</span>
                            </div>
                          </div>
                          <p className="mt-2 text-xs leading-relaxed text-slate-600">{dim.reasoning}</p>
                          {dim.evidence_quote && (
                            <div className="mt-2.5 flex items-start gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
                              <Quote className="mt-0.5 h-3.5 w-3.5 shrink-0 text-brand-500" />
                              <span className="italic">原文摘录：「{dim.evidence_quote}」</span>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {detailTab === 'questions' && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {['全部', '技术深挖', '项目核验', '系统设计', '风险排查', '业务场景', '行为与STAR'].map((cat) => (
                          <button
                            key={cat}
                            onClick={() => setQCategory(cat)}
                            className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                              qCategory === cat
                                ? 'bg-brand-500 text-white'
                                : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                            }`}
                          >
                            {cat}
                          </button>
                        ))}
                      </div>
                      <div className="flex items-center gap-2">
                        <select
                          value={qDifficulty}
                          onChange={(e) => setQDifficulty(e.target.value)}
                          className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700"
                        >
                          <option value="全部">全部难度</option>
                          <option value="基础">基础</option>
                          <option value="进阶">进阶</option>
                          <option value="专家">专家</option>
                        </select>
                        <a
                          href={`/api/candidates/${activeCandidate.id}/questions/export`}
                          download={`${activeCandidate.name}_定制面试题库.md`}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                        >
                          <Download className="h-3.5 w-3.5" />
                          导出 Markdown 题本
                        </a>
                      </div>
                    </div>

                    <div className="space-y-2.5">
                      {filteredQuestions.map((q) => {
                        const open = expandedQ === q.id;
                        const diffColor =
                          q.difficulty === '专家'
                            ? 'bg-rose-50 text-rose-700'
                            : q.difficulty === '进阶'
                            ? 'bg-amber-50 text-amber-700'
                            : 'bg-emerald-50 text-emerald-700';
                        return (
                          <div
                            key={q.id}
                            className="overflow-hidden rounded-xl border border-slate-200/80 bg-white"
                          >
                            <button
                              onClick={() => setExpandedQ(open ? null : q.id)}
                              className="flex w-full items-start justify-between gap-3 p-4 text-left hover:bg-slate-50/70"
                            >
                              <div className="space-y-1.5">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[11px] font-bold text-white">
                                    Q{q.id}
                                  </span>
                                  <span className="rounded-md bg-brand-50 px-2 py-0.5 text-[11px] font-semibold text-brand-700">
                                    {q.category}
                                  </span>
                                  <span className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${diffColor}`}>
                                    {q.difficulty}
                                  </span>
                                  {q.resume_anchor && (
                                    <span className="text-[11px] text-slate-500">锚点：{q.resume_anchor}</span>
                                  )}
                                </div>
                                <p className="text-sm font-semibold text-slate-900">{q.question}</p>
                              </div>
                              {open ? (
                                <ChevronUp className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
                              ) : (
                                <ChevronDown className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
                              )}
                            </button>
                            {open && (
                              <div className="space-y-2.5 border-t border-slate-100 bg-slate-50/60 p-4 text-xs">
                                <div>
                                  <span className="font-semibold text-slate-800">🎯 核心考察点：</span>
                                  <span className="text-slate-600">{q.competency_focus}</span>
                                </div>
                                <div>
                                  <span className="font-semibold text-emerald-800">✅ 高分回答参考要点：</span>
                                  <span className="text-slate-600">{q.expected_good_answer}</span>
                                </div>
                                <div>
                                  <span className="font-semibold text-brand-800">📏 可量化评分标准：</span>
                                  <span className="text-slate-600">{q.scoring_rubric}</span>
                                </div>
                                {q.follow_up_hint && (
                                  <div>
                                    <span className="font-semibold text-violet-800">🔍 面试官进阶追问提示：</span>
                                    <span className="text-slate-600">{q.follow_up_hint}</span>
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {detailTab === 'profile' && (
                  <div className="space-y-5 text-xs">
                    <div className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-4 sm:grid-cols-4">
                      <div>
                        <p className="text-slate-400">邮箱</p>
                        <p className="mt-0.5 font-medium text-slate-800">{activeCandidate.email || '未提供'}</p>
                      </div>
                      <div>
                        <p className="text-slate-400">电话</p>
                        <p className="mt-0.5 font-medium text-slate-800">{activeCandidate.phone || '未提供'}</p>
                      </div>
                      <div>
                        <p className="text-slate-400">城市 / 年限</p>
                        <p className="mt-0.5 font-medium text-slate-800">
                          {activeCandidate.location || '-'} · {activeCandidate.years_experience}年
                        </p>
                      </div>
                      <div>
                        <p className="text-slate-400">最高学历</p>
                        <p className="mt-0.5 font-medium text-slate-800">{activeCandidate.education_level}</p>
                      </div>
                    </div>

                    <div>
                      <h4 className="font-semibold text-slate-800">AI 结构化画像总结</h4>
                      <p className="mt-1.5 leading-relaxed text-slate-600">{activeCandidate.parsed.summary}</p>
                    </div>

                    <div>
                      <h4 className="font-semibold text-slate-800">核心项目经历</h4>
                      <div className="mt-2 space-y-2.5">
                        {(activeCandidate.parsed.projects || []).map((p, idx) => (
                          <div key={idx} className="rounded-xl border border-slate-200/80 p-3.5">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-bold text-slate-900">{p.name}</span>
                              <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
                                {p.role}
                              </span>
                            </div>
                            <p className="mt-1.5 leading-relaxed text-slate-600">{p.description}</p>
                            {p.quantified_impact && (
                              <p className="mt-1.5 font-medium text-emerald-700">
                                量化指标：{p.quantified_impact}
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {detailTab === 'harness' && (
                  <div className="space-y-3">
                    <div className="flex items-center gap-2 rounded-xl bg-violet-50/70 px-3.5 py-2.5 text-xs text-violet-800">
                      <Cpu className="h-4 w-4 shrink-0" />
                      以下为 LangGraph 多智能体状态机完整执行遥测记录（含 SQLite 结构化建档与精准证据召回、防幻觉证据核验及 Critic 自反思重写闭环）。
                    </div>
                    <div className="space-y-2">
                      {(activeCandidate.harness_trace || []).map((t, idx) => {
                        const badgeColor =
                          t.status === 'reflected'
                            ? 'bg-violet-100 text-violet-800'
                            : t.status === 'repaired'
                            ? 'bg-amber-100 text-amber-800'
                            : t.status === 'fallback'
                            ? 'bg-orange-100 text-orange-800'
                            : 'bg-emerald-100 text-emerald-800';
                        return (
                          <div
                            key={idx}
                            className="flex flex-col gap-1 rounded-xl border border-slate-200/80 bg-white p-3.5 text-xs sm:flex-row sm:items-center sm:justify-between"
                          >
                            <div className="space-y-1">
                              <div className="flex items-center gap-2">
                                <span className="font-mono text-[11px] font-bold text-slate-400">#{idx + 1}</span>
                                <span className="font-mono font-semibold text-slate-900">{t.node}</span>
                                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${badgeColor}`}>
                                  {t.status.toUpperCase()}
                                </span>
                                {t.retries > 0 && (
                                  <span className="text-[11px] text-amber-700">重试 {t.retries} 次</span>
                                )}
                              </div>
                              <p className="text-slate-600">{t.detail}</p>
                            </div>
                            <span className="shrink-0 font-mono text-[11px] text-slate-400">{t.latency_ms} ms</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* New JD Modal */}
      {showNewJdModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-xs">
          <div className="w-full max-w-2xl rounded-2xl bg-white p-6 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-slate-900">新建 / 上传岗位描述（JD）</h3>
              <button
                onClick={() => setShowNewJdModal(false)}
                className="text-xs text-slate-400 hover:text-slate-700"
              >
                关闭 ✕
              </button>
            </div>
            <div className="mt-4 flex items-center justify-between rounded-xl border border-dashed border-brand-200 bg-brand-50/40 px-4 py-3">
              <span className="text-xs text-brand-800">支持直接上传 PDF / Word / TXT 格式 JD 文档自动提取</span>
              <input
                ref={jdFileInputRef}
                type="file"
                accept=".pdf,.docx,.txt,.md"
                className="hidden"
                onChange={(e) => handleUploadJdFile(e.target.files)}
              />
              <button
                type="button"
                onClick={() => jdFileInputRef.current?.click()}
                disabled={creatingJd}
                className="rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-brand-700 shadow-sm ring-1 ring-brand-200 hover:bg-brand-50"
              >
                选择 JD 文件上传
              </button>
            </div>

            <form onSubmit={handleCreateJD} className="mt-4 space-y-3">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-600">岗位名称（可选，AI 自动提取）</label>
                  <input
                    value={jdTitle}
                    onChange={(e) => setJdTitle(e.target.value)}
                    placeholder="如：高级 AI Agent 工程师"
                    className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-brand-400"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-600">所属部门</label>
                  <input
                    value={jdDept}
                    onChange={(e) => setJdDept(e.target.value)}
                    className="w-full rounded-xl border border-slate-200 px-3 py-2 text-sm outline-none focus:border-brand-400"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">粘贴完整岗位描述（JD）</label>
                <textarea
                  rows={8}
                  value={jdText}
                  onChange={(e) => setJdText(e.target.value)}
                  placeholder="请粘贴岗位职责、任职要求与加分项..."
                  className="w-full rounded-xl border border-slate-200 p-3 text-sm outline-none focus:border-brand-400"
                />
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setShowNewJdModal(false)}
                  className="rounded-xl border border-slate-200 px-4 py-2 text-xs font-medium text-slate-600"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={creatingJd}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-4 py-2 text-xs font-semibold text-white hover:bg-brand-600 disabled:opacity-50"
                >
                  {creatingJd && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  AI 结构化解析并保存
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
