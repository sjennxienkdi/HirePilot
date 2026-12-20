import { useEffect, useState } from 'react';
import {
  Calendar,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  ExternalLink,
  FileText,
  Loader2,
  Paperclip,
  Video,
  X,
} from 'lucide-react';
import { api } from '../api';
import type { CandidateItem } from '../types';

interface Props {
  candidate: Pick<CandidateItem, 'id' | 'jd_id' | 'name' | 'overall_score'> | null;
  jdTitle?: string;
  onClose: () => void;
  onBooked: () => Promise<void> | void;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

interface SlotItem {
  start: string;
  end: string;
  label: string;
}

interface BookingResult {
  ok: boolean;
  mode: string;
  executed_live: boolean;
  event_id: string;
  summary: string;
  start_time: string;
  end_time: string;
  vc_url: string;
  meeting_no: string;
  app_link: string;
  doc_url: string;
  resume_url: string;
  invited_ok?: boolean;
  feishu_card_sent: boolean;
  invitation_text: string;
  message: string;
}

function toDatetimeLocalValue(cnStr: string): string {
  // Convert "2026-12-22 14:00" -> "2026-12-22T14:00"
  return (cnStr || '').trim().replace(' ', 'T').slice(0, 16);
}

export function ScheduleMeetingModal({ candidate, jdTitle, onClose, onBooked, onToast }: Props) {
  const [slots, setSlots] = useState<SlotItem[]>([]);
  const [loadingSlots, setLoadingSlots] = useState(false);
  const [durationMinutes, setDurationMinutes] = useState(60);
  const [startDatetime, setStartDatetime] = useState('');
  const [interviewerName, setInterviewerName] = useState('HR / 面试官');
  const [notes, setNotes] = useState('');
  const [notifyFeishuChat, setNotifyFeishuChat] = useState(true);
  const [booking, setBooking] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [bookedResult, setBookedResult] = useState<BookingResult | null>(null);
  const [copiedField, setCopiedField] = useState<'url' | 'invite' | null>(null);

  useEffect(() => {
    if (!candidate) return;
    setBookedResult(null);
    setErrorMsg('');
    setNotes('');
    setCopiedField(null);
    let cancelled = false;
    setLoadingSlots(true);
    api
      .getFeishuMeetingSlots(durationMinutes, 4)
      .then((res) => {
        if (cancelled) return;
        const list = res.slots || [];
        setSlots(list);
        if (list.length > 0) {
          setStartDatetime((prev) => prev || toDatetimeLocalValue(list[0].start));
        }
      })
      .catch(() => {
        if (!cancelled) setSlots([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingSlots(false);
      });
    return () => {
      cancelled = true;
    };
  }, [candidate?.id, durationMinutes]);

  if (!candidate) return null;

  const handleBook = async (overrideStart?: string, overrideEnd?: string) => {
    const startVal = (overrideStart || startDatetime || '').trim();
    if (!startVal) {
      setErrorMsg('请先选择一个面试开始日期和时间');
      return;
    }
    setBooking(true);
    setErrorMsg('');
    try {
      const res = await api.bookFeishuMeeting({
        candidate_id: candidate.id,
        start_time: startVal,
        end_time: overrideEnd || '',
        duration_minutes: durationMinutes,
        interviewer_name: interviewerName.trim() || '面试官',
        notes: notes.trim(),
        notify_feishu_chat: notifyFeishuChat,
        check_conflict: true,
      });
      setBookedResult(res);
      onToast(
        res.vc_url
          ? `飞书面试会议已预定成功！会议链接已生成${res.feishu_card_sent ? '并同步至飞书私聊' : ''}`
          : res.message || '面试日程预定成功！',
        'success',
      );
      await onBooked();
    } catch (err: any) {
      const msg = err?.message || '预定飞书面试会议失败，请换一个时段重试';
      setErrorMsg(msg);
      onToast(msg, 'error');
    } finally {
      setBooking(false);
    }
  };

  const handleCopy = async (text: string, field: 'url' | 'invite') => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      onToast(field === 'url' ? '飞书会议链接已复制' : '候选人面试邀请话术已复制', 'success');
      setTimeout(() => setCopiedField(null), 2000);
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
        <div
          className={`flex items-start justify-between border-b px-6 py-4 ${
            bookedResult
              ? 'border-emerald-200 bg-emerald-50/70'
              : 'border-slate-100 bg-gradient-to-r from-brand-50/70 via-white to-indigo-50/60'
          }`}
        >
          <div className="flex items-start gap-3">
            <div
              className={`mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${
                bookedResult ? 'bg-emerald-600 text-white' : 'bg-brand-600 text-white'
              }`}
            >
              {bookedResult ? <CheckCircle2 className="h-5 w-5" /> : <Video className="h-5 w-5" />}
            </div>
            <div>
              <h3 className="text-base font-bold text-slate-900">
                {bookedResult
                  ? `飞书面试会议已预定成功 · ${candidate.name}`
                  : `预约飞书视频会议 · ${candidate.name}`}
              </h3>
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

        {/* Body */}
        <div className="space-y-5 px-6 py-5">
          {!bookedResult ? (
            <>
              <p className="text-xs leading-relaxed text-slate-600">
                确定面试时间后，系统将自动调用飞书日历与视频会议接口生成<strong>真实入会链接（vc.feishu.cn）</strong>，
                把简历原件和五段式云文档题本附进日程，同步更新多维表格状态。
              </p>

              {errorMsg && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
                  ⚠️ {errorMsg}
                </div>
              )}

              {/* Quick-pick recommended slots */}
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-800">⚡ 推荐无冲突空闲时段（点一下直接预定）</span>
                  {loadingSlots && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                      <Loader2 className="h-3 w-3 animate-spin" /> 扫描飞书日历忙闲…
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {slots.map((slot) => (
                    <button
                      key={slot.start}
                      type="button"
                      disabled={booking}
                      onClick={() => handleBook(slot.start, slot.end)}
                      className="flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2.5 text-left text-xs font-medium text-slate-700 transition hover:border-brand-400 hover:bg-brand-50 hover:text-brand-800 disabled:opacity-50"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <Clock className="h-3.5 w-3.5 text-brand-600" />
                        {slot.label}
                      </span>
                      <span className="text-[10px] font-semibold text-brand-600">一键预定 →</span>
                    </button>
                  ))}
                  {!loadingSlots && slots.length === 0 && (
                    <div className="col-span-2 rounded-xl border border-dashed border-slate-200 px-3 py-2 text-xs text-slate-400">
                      暂未获取到推荐时段，请在下方自定义选择面试日期与时间。
                    </div>
                  )}
                </div>
              </div>

              {/* Custom datetime form */}
              <div className="rounded-xl border border-slate-200/90 bg-slate-50/40 p-4">
                <div className="mb-3 flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                  <Calendar className="h-3.5 w-3.5 text-brand-600" />
                  自定义面试日期、时间与时长
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">开始日期与时间</label>
                    <input
                      type="datetime-local"
                      value={startDatetime}
                      onChange={(e) => setStartDatetime(e.target.value)}
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 outline-none focus:border-brand-500"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">面试时长</label>
                    <div className="flex gap-1.5">
                      {[45, 60, 90].map((m) => (
                        <button
                          key={m}
                          type="button"
                          onClick={() => setDurationMinutes(m)}
                          className={`flex-1 rounded-lg border px-2 py-2 text-xs font-semibold transition ${
                            durationMinutes === m
                              ? 'border-brand-500 bg-brand-50 text-brand-700'
                              : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                          }`}
                        >
                          {m} 分钟
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">面试官称呼</label>
                    <input
                      type="text"
                      value={interviewerName}
                      onChange={(e) => setInterviewerName(e.target.value)}
                      placeholder="例如：林婉 / 技术负责人"
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 outline-none focus:border-brand-500"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">备注（可选）</label>
                    <input
                      type="text"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      placeholder="如：一面重点核验 LangGraph 经验"
                      className="w-full rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-800 outline-none focus:border-brand-500"
                    />
                  </div>
                </div>

                <label className="mt-3 inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={notifyFeishuChat}
                    onChange={(e) => setNotifyFeishuChat(e.target.checked)}
                    className="rounded border-slate-300 text-brand-600"
                  />
                  同步推送「飞书会议已预定」确认卡片到我的飞书机器人私聊
                </label>

                <div className="mt-4 flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={onClose}
                    className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
                  >
                    暂不预约
                  </button>
                  <button
                    type="button"
                    disabled={booking || !startDatetime}
                    onClick={() => handleBook()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:opacity-50"
                  >
                    {booking ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Video className="h-3.5 w-3.5" />}
                    {booking ? '正在预定飞书会议…' : '确认时间并预定飞书会议'}
                  </button>
                </div>
              </div>
            </>
          ) : (
            /* Booked Confirmation View */
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-3 rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 sm:grid-cols-2">
                <div>
                  <div className="text-[11px] font-medium text-emerald-700">面试时间</div>
                  <div className="mt-0.5 text-sm font-bold text-slate-900">
                    {bookedResult.start_time} ~ {bookedResult.end_time.slice(-5)}
                  </div>
                  <div className="mt-1 text-[11px] text-slate-500">
                    {bookedResult.invited_ok ? '✅ 已发送日程邀请至你的飞书日历' : '✅ 已写入飞书招聘日历'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-medium text-emerald-700">飞书视频会议</div>
                  {bookedResult.vc_url ? (
                    <>
                      <a
                        href={bookedResult.vc_url}
                        target="_blank"
                        rel="noreferrer"
                        className="mt-0.5 inline-flex items-center gap-1 break-all text-sm font-bold text-brand-600 hover:underline"
                      >
                        {bookedResult.vc_url}
                        <ExternalLink className="h-3.5 w-3.5 shrink-0" />
                      </a>
                      {bookedResult.meeting_no && (
                        <div className="mt-1 font-mono text-[11px] text-slate-600">
                          会议号：{bookedResult.meeting_no}
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="mt-0.5 text-xs text-slate-600">
                      演示日历模式（接入真实飞书应用后自动返回 vc.feishu.cn 链接）
                    </div>
                  )}
                </div>
              </div>

              {/* Action links */}
              <div className="flex flex-wrap gap-2">
                {bookedResult.vc_url && (
                  <>
                    <a
                      href={bookedResult.vc_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-brand-700"
                    >
                      <Video className="h-3.5 w-3.5" />
                      一键进入飞书会议
                    </a>
                    <button
                      type="button"
                      onClick={() => handleCopy(bookedResult.vc_url, 'url')}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                    >
                      {copiedField === 'url' ? (
                        <Check className="h-3.5 w-3.5 text-emerald-600" />
                      ) : (
                        <Copy className="h-3.5 w-3.5 text-slate-500" />
                      )}
                      {copiedField === 'url' ? '已复制链接' : '复制会议链接'}
                    </button>
                  </>
                )}
                {bookedResult.app_link && (
                  <a
                    href={bookedResult.app_link}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Calendar className="h-3.5 w-3.5 text-brand-600" />
                    打开飞书日程
                  </a>
                )}
                {bookedResult.resume_url && (
                  <a
                    href={bookedResult.resume_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Paperclip className="h-3.5 w-3.5 text-slate-500" />
                    查看简历原件
                  </a>
                )}
                {bookedResult.doc_url && (
                  <a
                    href={bookedResult.doc_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <FileText className="h-3.5 w-3.5 text-emerald-600" />
                    打开五段式题本
                  </a>
                )}
              </div>

              {/* Copyable candidate invitation text */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-700">📋 可直接复制发给候选人的面试邀请话术</span>
                  <button
                    type="button"
                    onClick={() => handleCopy(bookedResult.invitation_text, 'invite')}
                    className="inline-flex items-center gap-1 rounded-lg bg-white px-2.5 py-1 text-[11px] font-semibold text-brand-700 ring-1 ring-slate-200 hover:bg-brand-50"
                  >
                    {copiedField === 'invite' ? (
                      <Check className="h-3 w-3 text-emerald-600" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    {copiedField === 'invite' ? '已复制话术' : '一键复制话术'}
                  </button>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700">
                  {bookedResult.invitation_text}
                </pre>
              </div>

              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-slate-400">
                  {bookedResult.feishu_card_sent
                    ? '✅ 会议确认卡片已同步推送到你的飞书机器人私聊'
                    : '✅ 候选人状态与飞书多维表格已自动同步'}
                </span>
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                >
                  完成
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
