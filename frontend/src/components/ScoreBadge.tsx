import React from 'react';
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';
import { CheckCircle2, AlertTriangle, HelpCircle } from 'lucide-react';

export function ScoreRing({ score, size = 56, max = 10 }: { score: number; size?: number; max?: number }) {
  const normalized = score > max && max === 10 ? score / 10 : score;
  const clamped = Math.max(0, Math.min(max, normalized));
  const ratio = clamped / max;
  const strokeWidth = 5;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - ratio * circumference;

  const color =
    ratio >= 0.82
      ? '#059669'
      : ratio >= 0.68
      ? '#2563eb'
      : ratio >= 0.55
      ? '#d97706'
      : '#dc2626';

  return (
    <div
      className="relative inline-flex items-center justify-center shrink-0"
      style={{ width: size, height: size }}
      title={`匹配度评分：${clamped.toFixed(1)} / ${max}`}
    >
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="#e2e8f0"
          strokeWidth={strokeWidth}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth={strokeWidth}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          strokeLinecap="round"
          className="transition-all duration-500"
        />
      </svg>
      <div className="absolute flex flex-col items-center leading-none">
        <span className="text-xs font-bold tabular-nums text-slate-800">{clamped.toFixed(1)}</span>
        <span className="text-[9px] text-slate-400">/{max}</span>
      </div>
    </div>
  );
}

export function VerificationBadge({ status }: { status: 'verified' | 'partial' | 'unverified' }) {
  if (status === 'verified') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-emerald-200/80">
        <CheckCircle2 className="h-3 w-3" />
        原文精确核验
      </span>
    );
  }
  if (status === 'partial') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-amber-200/80">
        <AlertTriangle className="h-3 w-3" />
        语义部分匹配
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700 ring-1 ring-rose-200/80">
      <HelpCircle className="h-3 w-3" />
      待人工复核
    </span>
  );
}

export function PipelineStatusPill({ status, label }: { status: string; label?: string }) {
  const styles: Record<string, string> = {
    screened: 'bg-slate-100 text-slate-700 ring-slate-200',
    advance_interview: 'bg-blue-50 text-blue-700 ring-blue-200',
    interviewing: 'bg-violet-50 text-violet-700 ring-violet-200',
    talent_pool: 'bg-amber-50 text-amber-700 ring-amber-200',
    expired: 'bg-zinc-100 text-zinc-600 ring-zinc-300',
    offer: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    rejected: 'bg-rose-50 text-rose-700 ring-rose-200',
  };
  const fallbackLabels: Record<string, string> = {
    screened: '待评审',
    advance_interview: '已推进正式面试',
    interviewing: '面试进行中',
    talent_pool: '已放入人才库',
    expired: '超时失效归档',
    offer: '建议录用',
    rejected: '已淘汰归档',
  };
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${
        styles[status] || styles.screened
      }`}
    >
      {label || fallbackLabels[status] || status}
    </span>
  );
}

export function CompetencyRadar({
  data,
  color = '#3370ff',
}: {
  data: { dimension: string; score: number }[];
  color?: string;
}) {
  const shortLabel = (name: string) => {
    const map: Record<string, string> = {
      核心技能匹配: '核心技能',
      项目深度与含金量: '项目深度',
      工作经验契合度: '工作经验',
      教育与基础素质: '教育基础',
      加分项与成长潜力: '加分潜力',
      岗位核心匹配度: '岗位匹配',
      专业与技术深度: '技术深度',
      专业与基础技术功底: '技术基础',
      沟通与结构化表达: '沟通表达',
      沟通表达与回应清晰度: '沟通回应',
      问题解决与追问抗压: '追问抗压',
      问题思考与实践复盘: '思考复盘',
      业务思维与协作潜力: '业务协作',
      团队协作与岗位潜力: '协作潜力',
      问题回应质量: '回应质量',
      个人沟通表达: '沟通表达',
      项目经历真实性: '项目真实',
      JD核心技术了解度: '核心了解',
      协作与初面契合度: '初面契合',
    };
    return map[name] || (name.length > 4 ? name.slice(0, 4) : name);
  };

  const formatted = data.map((d) => {
    const val = d.score > 10 ? d.score / 10 : d.score;
    return {
      subject: shortLabel(d.dimension),
      fullName: d.dimension,
      score: Number(val.toFixed(1)),
    };
  });

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={formatted} cx="50%" cy="52%" outerRadius="64%" margin={{ top: 14, right: 24, bottom: 10, left: 24 }}>
          <PolarGrid stroke="#e2e8f0" />
          <PolarAngleAxis
            dataKey="subject"
            tick={{ fill: '#334155', fontSize: 12, fontWeight: 600 }}
            tickLine={false}
          />
          <PolarRadiusAxis
            angle={18}
            domain={[0, 10]}
            tick={{ fill: '#94a3b8', fontSize: 10 }}
            tickCount={6}
            axisLine={false}
          />
          <Tooltip
            formatter={(value: any, _name: any, props: any) => [`${value} / 10`, props?.payload?.fullName || '维度评分']}
            contentStyle={{
              borderRadius: '10px',
              border: '1px solid #e2e8f0',
              boxShadow: '0 8px 24px -8px rgba(15,23,42,0.12)',
              fontSize: '12px',
            }}
          />
          <Radar
            name="得分"
            dataKey="score"
            stroke={color}
            strokeWidth={2}
            fill={color}
            fillOpacity={0.18}
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
