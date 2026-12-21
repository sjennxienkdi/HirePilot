import type {
  CandidateItem,
  DashboardData,
  FeishuChatItem,
  FeishuEventLogItem,
  FeishuWsStatus,
  FlywheelInsights,
  InterviewQuestion,
  InterviewSessionItem,
  InterviewerPersona,
  JDHardCriteria,
  JobDescriptionItem,
  ScreeningStreamEvent,
  TalentSearchResponse,
} from './types';

const API_TOKEN_STORAGE_KEY = 'hirepilot_api_token';

export function getStoredApiToken(): string {
  try {
    return sessionStorage.getItem(API_TOKEN_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

export function setStoredApiToken(token: string): void {
  try {
    if (token.trim()) {
      sessionStorage.setItem(API_TOKEN_STORAGE_KEY, token.trim());
    } else {
      sessionStorage.removeItem(API_TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage restriction
  }
}

function localizeHttpError(status: number, rawDetail?: string): string {
  const cleaned = (rawDetail || '').trim();
  const lower = cleaned.toLowerCase();
  if (lower === 'method not allowed' || status === 405) {
    return '接口方法不匹配（若刚更新过代码，请重启后端 python run.py 服务）';
  }
  if (lower === 'not found' || lower === 'api endpoint not found') {
    return '请求的接口不存在（请确认后端已更新并重启到最新版本）';
  }
  if (status === 401) return cleaned || '未授权访问，请在设置页填写正确的 API 访问令牌';
  if (status === 403) return cleaned || '操作被服务端安全策略拦截（无写权限）';
  if (status === 409) return cleaned || '检测到时间或数据冲突，请刷新后重试';
  if (status >= 500) return cleaned || `服务端处理异常 (${status})，请稍后重试`;
  return cleaned || `请求失败 (${status})`;
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const token = getStoredApiToken();
  const headers = new Headers(options?.headers || {});
  if (token) {
    headers.set('X-API-Key', token);
  }
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    let rawDetail = '';
    try {
      const data = await res.json();
      if (data?.error_message) rawDetail = String(data.error_message);
      else if (data?.detail) rawDetail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore
    }
    throw new Error(localizeHttpError(res.status, rawDetail));
  }
  return res.json() as Promise<T>;
}

export const api = {
  getDashboard: () => request<DashboardData>('/api/dashboard'),

  loadDemoSamples: () =>
    request<{ ok: boolean; jd: JobDescriptionItem; jds_loaded?: number; newly_created: number; candidates: CandidateItem[] }>(
      '/api/demo/load-samples',
      { method: 'POST' },
    ),

  rescreenSamplesForJD: (jdId: string) => {
    const fd = new FormData();
    fd.append('jd_id', jdId);
    return request<{ ok: boolean; jd_id: string; newly_created: number; candidates: CandidateItem[] }>(
      '/api/screening/rescreen-samples',
      { method: 'POST', body: fd },
    );
  },

  talentSearch: (payload: {
    query?: string;
    top_k?: number;
    jd_id?: string | null;
    min_years?: number | null;
    min_education?: string | null;
    min_score?: number | null;
    pipeline_status?: string | null;
    location?: string | null;
    skills?: string[];
  }) =>
    request<TalentSearchResponse>('/api/talent/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  vectorSearch: (query: string, top_k = 5, jd_id?: string) =>
    request<TalentSearchResponse>('/api/talent/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k, jd_id: jd_id || null }),
    }),

  // JDs
  listJDs: () => request<{ items: JobDescriptionItem[] }>('/api/jds'),

  createJD: (payload: {
    title?: string;
    department?: string;
    raw_text: string;
    hard_criteria?: JDHardCriteria;
  }) =>
    request<{ jd: JobDescriptionItem }>('/api/jds', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  uploadJDFile: (file: File, department = '', hardCriteria?: JDHardCriteria) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('department', department);
    if (hardCriteria) {
      fd.append('hard_criteria_json', JSON.stringify(hardCriteria));
    }
    return request<{ jd: JobDescriptionItem }>('/api/jds/upload', { method: 'POST', body: fd });
  },

  updateJD: (
    jdId: string,
    payload: { title?: string; department?: string; raw_text: string; hard_criteria?: JDHardCriteria },
  ) =>
    request<{ ok: boolean; jd: JobDescriptionItem }>(`/api/jds/${jdId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateJdHardCriteria: (jdId: string, criteria: JDHardCriteria) =>
    request<{
      ok: boolean;
      jd: JobDescriptionItem;
      hard_criteria: JDHardCriteria;
      hard_criteria_summary: string;
      message: string;
    }>(`/api/jds/${jdId}/hard-criteria`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(criteria),
    }),

  deleteJD: (jdId: string) =>
    request<{ ok: boolean; deleted_id: string; removed_candidates: number }>(`/api/jds/${jdId}`, {
      method: 'DELETE',
    }),

  updateJdStatus: (
    jdId: string,
    payload: { status: 'active' | 'paused' | 'closed'; headcount?: number; close_reason?: string },
  ) =>
    request<{
      ok: boolean;
      jd_id: string;
      status: string;
      status_label: string;
      headcount: number;
      hired_count: number;
      released_active_lock?: boolean;
      jd: JobDescriptionItem;
    }>(`/api/jds/${jdId}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  sweepExpiredTalent: (payload: { ttl_days?: number; dry_run?: boolean } = {}) =>
    request<{
      ok: boolean;
      dry_run: boolean;
      ttl_days: number;
      expired_count: number;
      archived_now_count: number;
      expiring_soon_count: number;
      message: string;
    }>('/api/lifecycle/sweep-talent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  reactivateCandidate: (
    candidateId: string,
    payload: { target_status?: 'screened' | 'talent_pool' | 'advance_interview'; note?: string } = {},
  ) =>
    request<{ ok: boolean; message: string; candidate: CandidateItem }>(
      `/api/candidates/${candidateId}/reactivate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
    ),

  // Scenario 1: Screening
  uploadResumes: (
    jdId: string,
    files: File[],
    autoPushFeishu = false,
    generateQuestionsMode: 'all' | 'recommended_only' | 'skip' = 'all',
  ) => {
    const fd = new FormData();
    fd.append('jd_id', jdId);
    fd.append('auto_push_feishu', String(autoPushFeishu));
    fd.append('generate_questions_mode', generateQuestionsMode);
    files.forEach((f) => fd.append('files', f));
    return request<{
      jd_id: string;
      processed_count: number;
      error_count: number;
      candidates: CandidateItem[];
      errors: { filename: string; error: string }[];
    }>('/api/screening/upload', { method: 'POST', body: fd });
  },

  uploadResumesStream: async (
    jdId: string,
    files: File[],
    autoPushFeishu = false,
    onEvent?: (ev: ScreeningStreamEvent) => void,
    generateQuestionsMode: 'all' | 'recommended_only' | 'skip' = 'all',
  ): Promise<{
    jd_id: string;
    processed_count: number;
    error_count: number;
    candidates: CandidateItem[];
    errors: { filename: string; error: string }[];
  }> => {
    const fd = new FormData();
    fd.append('jd_id', jdId);
    fd.append('auto_push_feishu', String(autoPushFeishu));
    fd.append('generate_questions_mode', generateQuestionsMode);
    files.forEach((f) => fd.append('files', f));

    const token = getStoredApiToken();
    const headers = new Headers();
    if (token) headers.set('X-API-Key', token);

    const res = await fetch('/api/screening/upload-stream', { method: 'POST', body: fd, headers });
    if (res.status === 404 || res.status === 405) {
      // Graceful fallback to non-streaming upload if an older backend process is running
      onEvent?.({
        type: 'stage',
        index: 1,
        total: files.length,
        filename: files[0]?.name,
        node: 'parse_resume',
        label: '正在使用标准通道批量处理简历...',
      });
      return api.uploadResumes(jdId, files, autoPushFeishu, generateQuestionsMode);
    }
    if (!res.ok) {
      let rawDetail = '';
      try {
        const errData = await res.json();
        if (errData?.detail) rawDetail = String(errData.detail);
      } catch {
        // ignore
      }
      throw new Error(localizeHttpError(res.status, rawDetail));
    }

    const reader = res.body?.getReader();
    if (!reader) {
      throw new Error('浏览器不支持流式响应读取');
    }
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let finalPayload: any = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      for (const block of parts) {
        const line = block
          .split('\n')
          .find((l) => l.startsWith('data:'));
        if (!line) continue;
        const jsonStr = line.replace(/^data:\s*/, '').trim();
        if (!jsonStr) continue;
        try {
          const ev = JSON.parse(jsonStr) as ScreeningStreamEvent;
          onEvent?.(ev);
          if (ev.type === 'complete') {
            finalPayload = ev;
          }
        } catch {
          // ignore malformed heartbeat chunk
        }
      }
    }

    if (!finalPayload) {
      throw new Error('筛选流意外中断，请刷新查看已处理候选人');
    }
    return {
      jd_id: finalPayload.jd_id || jdId,
      processed_count: finalPayload.processed_count || 0,
      error_count: finalPayload.error_count || 0,
      candidates: finalPayload.candidates || [],
      errors: finalPayload.errors || [],
    };
  },

  exportQuestionsMarkdown: async (candidateId: string, candidateName: string): Promise<void> => {
    const token = getStoredApiToken();
    const headers = new Headers();
    if (token) headers.set('X-API-Key', token);
    const res = await fetch(`/api/candidates/${encodeURIComponent(candidateId)}/questions/export`, { headers });
    if (!res.ok) {
      throw new Error(localizeHttpError(res.status, '导出题本失败'));
    }
    const blob = await res.blob();
    const safeName = `${(candidateName || '候选人').replace(/[\\/:*?"<>|]/g, '_')}_定制面试题库.md`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = safeName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },

  exportDecisionPacket: async (candidateId: string, candidateName: string): Promise<void> => {
    const token = getStoredApiToken();
    const headers = new Headers();
    if (token) headers.set('X-API-Key', token);
    const res = await fetch(`/api/candidates/${encodeURIComponent(candidateId)}/decision-packet`, { headers });
    if (!res.ok) {
      throw new Error(localizeHttpError(res.status, '导出综合评审单失败'));
    }
    const blob = await res.blob();
    const safeName = `${(candidateName || '候选人').replace(/[\\/:*?"<>|]/g, '_')}_综合录用评审单.md`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = safeName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },

  fetchOriginalResumeBlobUrl: async (candidateId: string): Promise<{ url: string; contentType: string }> => {
    const token = getStoredApiToken();
    const headers = new Headers();
    if (token) headers.set('X-API-Key', token);
    const res = await fetch(`/api/candidates/${encodeURIComponent(candidateId)}/resume-file`, { headers });
    if (!res.ok) {
      let rawDetail = '';
      try {
        const d = await res.json();
        rawDetail = d?.detail || '';
      } catch {
        // ignore
      }
      throw new Error(localizeHttpError(res.status, rawDetail));
    }
    const blob = await res.blob();
    return {
      url: URL.createObjectURL(blob),
      contentType: res.headers.get('content-type') || blob.type || '',
    };
  },

  generateCandidateQuestions: (candidateId: string) =>
    request<{ ok: boolean; candidate: CandidateItem; question_count: number }>(
      `/api/candidates/${candidateId}/questions/generate`,
      { method: 'POST' },
    ),

  addCustomCandidateQuestion: (
    candidateId: string,
    payload: {
      question: string;
      stage: 'intro' | 'project_intro' | 'project_probe' | 'jd_skill' | 'closing_fit';
      added_by: string;
      difficulty: '基础' | '进阶' | '专家';
      competency_focus?: string;
      expected_good_answer?: string;
      must_ask?: boolean;
      sync_feishu_doc?: boolean;
    },
  ) =>
    request<{
      ok: boolean;
      question: any;
      candidate: CandidateItem;
      doc_refreshed: boolean;
      feishu_doc_url: string;
    }>(`/api/candidates/${encodeURIComponent(candidateId)}/questions/custom`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  deleteCandidateQuestion: (candidateId: string, questionId: number) =>
    request<{ ok: boolean; deleted_question_id: number; candidate: CandidateItem }>(
      `/api/candidates/${encodeURIComponent(candidateId)}/questions/${questionId}`,
      { method: 'DELETE' },
    ),

  exportInterviewTranscriptMarkdown: async (sessionId: string, candidateName: string): Promise<void> => {
    const token = getStoredApiToken();
    const headers = new Headers();
    if (token) headers.set('X-API-Key', token);
    const res = await fetch(
      `/api/interview/sessions/${encodeURIComponent(sessionId)}/transcript.md?download=1`,
      { headers },
    );
    if (!res.ok) {
      throw new Error(localizeHttpError(res.status, '导出面试完整文字稿失败'));
    }
    const blob = await res.blob();
    const safeName = `${(candidateName || '候选人').replace(/[\\/:*?"<>|]/g, '_')}_AI初面完整文字稿.md`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = safeName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },

  createInterviewTranscriptFeishuDoc: (sessionId: string) =>
    request<{
      ok: boolean;
      doc_url: string;
      mode: string;
      detail: string;
      session: InterviewSessionItem;
    }>(`/api/interview/sessions/${encodeURIComponent(sessionId)}/transcript-doc`, {
      method: 'POST',
    }),

  batchUpdateCandidateStatus: (candidate_ids: string[], pipeline_status: string) =>
    request<{ ok: boolean; updated_count: number; pipeline_status: string; pipeline_status_label: string }>(
      '/api/candidates/batch-status',
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ candidate_ids, pipeline_status }),
      },
    ),

  // Human-in-the-Loop Calibration Flywheel
  getFlywheelInsights: (jdId?: string) =>
    request<FlywheelInsights>(
      jdId ? `/api/flywheel/insights?jd_id=${encodeURIComponent(jdId)}` : '/api/flywheel/insights',
    ),

  submitCandidateFeedback: (
    candidateId: string,
    payload: { hr_score: number; hr_decision: string; note: string; sync_pipeline_status?: boolean },
  ) =>
    request<{ ok: boolean; feedback_id: string; candidate: CandidateItem; flywheel: FlywheelInsights }>(
      `/api/candidates/${candidateId}/feedback`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
    ),

  submitQuestionFeedback: (candidateId: string, questionId: number, rating: 'up' | 'down', note = '') =>
    request<{ ok: boolean; feedback_id: string; questions: InterviewQuestion[]; flywheel: FlywheelInsights }>(
      `/api/candidates/${candidateId}/questions/${questionId}/feedback`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rating, note }),
      },
    ),

  updateJdWeights: (jdId: string, weights: Record<string, number>, recalculate_existing = true) =>
    request<{ ok: boolean; jd: JobDescriptionItem; flywheel: FlywheelInsights; recalculated_count?: number }>(
      `/api/jds/${jdId}/weights`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ weights, recalculate_existing }),
      },
    ),

  resetJdWeights: (jdId: string) =>
    request<{ ok: boolean; jd: JobDescriptionItem; flywheel: FlywheelInsights; recalculated_count?: number }>(
      `/api/jds/${jdId}/weights`,
      {
        method: 'DELETE',
      },
    ),

  rescreenCandidate: (candidateId: string) =>
    request<{ ok: boolean; candidate: CandidateItem; flywheel_meta: any }>(
      `/api/candidates/${candidateId}/rescreen`,
      { method: 'POST' },
    ),

  listCandidates: (jdId?: string) =>
    request<{ items: CandidateItem[] }>(jdId ? `/api/candidates?jd_id=${encodeURIComponent(jdId)}` : '/api/candidates'),

  getCandidateDetail: (candidateId: string) =>
    request<{ candidate: CandidateItem; jd: JobDescriptionItem | null }>(`/api/candidates/${candidateId}`),

  updateCandidateStatus: (candidateId: string, pipeline_status: string) =>
    request<{ candidate: CandidateItem }>(`/api/candidates/${candidateId}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pipeline_status }),
    }),

  deleteCandidate: (candidateId: string) =>
    request<{ ok: boolean }>(`/api/candidates/${candidateId}`, { method: 'DELETE' }),

  // Scenario 2: Mock Interview
  getPersonas: () => request<{ personas: InterviewerPersona[] }>('/api/interview/personas'),

  listInterviewSessions: () => request<{ items: InterviewSessionItem[] }>('/api/interview/sessions'),

  startInterview: (payload: { jd_id: string; candidate_id: string; persona_id: string; max_turns: number }) =>
    request<{
      session: InterviewSessionItem;
      invite_token?: string;
      invite_url?: string;
      invitation_text?: string;
    }>('/api/interview/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getInterviewSession: (sessionId: string) =>
    request<{ session: InterviewSessionItem }>(`/api/interview/sessions/${encodeURIComponent(sessionId)}`),

  generateSecondRoundQuestions: (sessionId: string) =>
    request<{
      ok: boolean;
      question_count: number;
      second_round_questions: any[];
      session: InterviewSessionItem;
    }>(`/api/interview/sessions/${encodeURIComponent(sessionId)}/second-round-questions`, {
      method: 'POST',
    }),

  quickUploadStartInterview: (payload: {
    jdText: string;
    jdFile?: File | null;
    resumeFile: File;
    personaId: string;
    maxTurns: number;
  }) => {
    const fd = new FormData();
    fd.append('jd_text', payload.jdText);
    if (payload.jdFile) fd.append('jd_file', payload.jdFile);
    fd.append('resume_file', payload.resumeFile);
    fd.append('persona_id', payload.personaId);
    fd.append('max_turns', String(payload.maxTurns));
    return request<{
      session: InterviewSessionItem;
      invite_token?: string;
      invite_url?: string;
      invitation_text?: string;
    }>('/api/interview/sessions/quick-upload', {
      method: 'POST',
      body: fd,
    });
  },

  sendInterviewMessage: (sessionId: string, message: string) =>
    request<{ session: InterviewSessionItem; latest_analysis: any }>(
      `/api/interview/sessions/${sessionId}/message`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message }),
      },
    ),

  endInterview: (sessionId: string) =>
    request<{ session: InterviewSessionItem }>(`/api/interview/sessions/${sessionId}/end`, {
      method: 'POST',
    }),

  resumeInterview: (sessionId: string) =>
    request<{ ok: boolean; session: InterviewSessionItem }>(`/api/interview/sessions/${sessionId}/resume`, {
      method: 'POST',
    }),

  synthesizeTTS: async (text: string, persona_id: string, signal?: AbortSignal): Promise<Blob | null> => {
    try {
      const token = getStoredApiToken();
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (token) headers['X-API-Key'] = token;
      const res = await fetch('/api/tts/synthesize', {
        method: 'POST',
        headers,
        body: JSON.stringify({ text, persona_id }),
        signal,
      });
      if (res.status === 200) {
        return await res.blob();
      }
      return null;
    } catch {
      return null;
    }
  },

  // Feishu Mainline (App Bot + WebSocket Long Connection + Card 2.0 + Docx + Bitable + ChatOps)
  getFeishuStatus: () =>
    request<{
      app_configured: boolean;
      app_bot_live: boolean;
      default_chat_id: string;
      ws_status: FeishuWsStatus;
      active_jd_id: string;
      active_jd_locked?: boolean;
      active_jd_title: string;
      auto_doc_on_advance: boolean;
      auto_sync_bitable: boolean;
      bitable_url: string;
      calendar_id?: string;
      memories?: any[];
      webhook_live: boolean;
      bitable_live: boolean;
      verification_configured?: boolean;
      allow_live_cli_writes?: boolean;
      mode: string;
      bitable_rows: any[];
      logs: FeishuEventLogItem[];
    }>('/api/feishu/status'),

  listFeishuChats: () =>
    request<{ ok: boolean; mode: string; items: FeishuChatItem[]; message: string }>('/api/feishu/chats'),

  testFeishuConnection: () =>
    request<{
      ok: boolean;
      bot_name: string;
      bot_open_id: string;
      chats: FeishuChatItem[];
      latency_ms?: number;
      ws_status?: FeishuWsStatus;
      message: string;
    }>('/api/feishu/test-connection', { method: 'POST' }),

  restartFeishuWs: () =>
    request<{ ok: boolean; ws_status: FeishuWsStatus }>('/api/feishu/ws/restart', { method: 'POST' }),

  bootstrapFeishuBitable: (payload: { app_token?: string; table_id?: string; name?: string; folder_token?: string } = {}) =>
    request<{
      ok: boolean;
      mode: string;
      created_new_app?: boolean;
      app_token?: string;
      table_id?: string;
      bitable_url?: string;
      created_fields?: string[];
      existing_fields?: string[];
      message: string;
    }>('/api/feishu/bitable/bootstrap', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  createFeishuDocOpenAPI: (
    candidate_id: string,
    sync_bitable = true,
    notify_chat = false,
    chat_id = '',
    folder_token = '',
  ) =>
    request<{
      ok: boolean;
      mode: string;
      executed_live: boolean;
      title: string;
      doc_url: string | null;
      doc_token: string | null;
      written_blocks?: number;
      permission_status?: string;
      markdown_preview: string;
      message: string;
    }>('/api/feishu/docs/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, sync_bitable, notify_chat, chat_id, folder_token }),
    }),

  setFeishuActiveJD: (jd_id: string) =>
    request<{ ok: boolean; active_jd_id: string; active_jd_title: string }>('/api/feishu/active-jd', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jd_id }),
    }),

  simulateFeishuResumeDrop: (payload: { jd_id?: string; sample_filename?: string; operator?: string } = {}) =>
    request<{
      ok: boolean;
      awaiting_jd_selection?: boolean;
      pending_id?: string;
      candidate_preview?: { name?: string };
      ranked_jds?: { rank: number; jd_id: string; jd_title: string; match_score: number; match_pct: number }[];
      candidate_id?: string;
      candidate_name?: string;
      jd_id?: string;
      jd_title?: string;
      overall_score?: number;
      recommendation?: string;
      question_count?: number;
      card_log_id?: string;
      error?: string;
    }>('/api/feishu/sandbox/receive-resume', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  pushScreeningCard: (candidate_id: string, sync_bitable = true, chat_id = '') =>
    request<{ ok: boolean; mode: string; card_log: FeishuEventLogItem }>('/api/feishu/push-screening', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, sync_bitable, chat_id }),
    }),

  pushInterviewCard: (candidate_id: string, session_id: string, sync_bitable = true, chat_id = '') =>
    request<{ ok: boolean; mode: string; card_log: FeishuEventLogItem }>('/api/feishu/push-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, session_id, sync_bitable, chat_id }),
    }),

  syncBitable: (candidate_id: string) =>
    request<{ ok: boolean; log: FeishuEventLogItem }>('/api/feishu/sync-bitable', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, sync_bitable: true }),
    }),

  syncBitableAll: () =>
    request<{
      ok: boolean;
      mode: string;
      synced_count: number;
      created_count?: number;
      updated_count?: number;
      cleaned_blank_count?: number;
      deduped_count?: number;
      removed_default_fields?: string[];
      bitable_url?: string;
      message: string;
    }>('/api/feishu/sync-bitable-all', { method: 'POST' }),

  triggerFeishuCardCallback: (
    action: string,
    candidate_id: string,
    session_id = '',
    decision_stage: 'screening' | 'interview' = 'screening',
    operator = '技术负责人(飞书卡片沙盒点击)',
    extra: { pending_id?: string; jd_id?: string } = {},
  ) =>
    request<{
      ok: boolean;
      toast: { type: string; content: string };
      new_status?: string;
      status_label?: string;
      card?: { type: string; data: any };
      doc_result?: any;
    }>('/api/feishu/sandbox/card-action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action,
        candidate_id,
        session_id,
        decision_stage,
        operator,
        pending_id: extra.pending_id || '',
        jd_id: extra.jd_id || '',
      }),
    }),

  simulateChatOps: (text: string, operator = 'HRBP 负责人', reset_memory = false) =>
    request<{
      ok: boolean;
      command: string;
      reply: string;
      engine?: string;
      tools_used?: { tool: string; args: Record<string, any>; ok: boolean }[];
    }>('/api/feishu/chatops/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, operator, reset_memory }),
    }),

  chatFeishuAgent: (text: string, operator = 'HRBP 负责人', reset_memory = false) =>
    request<{
      ok: boolean;
      command: string;
      reply: string;
      engine?: string;
      tools_used?: { tool: string; args: Record<string, any>; ok: boolean }[];
    }>('/api/feishu/agent/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, operator, reset_memory }),
    }),

  // Official lark-cli (@larksuite/cli) Suite Endpoints
  getLarkCliStatus: () =>
    request<{
      installed: boolean;
      authenticated: boolean;
      allow_live_cli_writes: boolean;
      executable: string;
      version: string;
      auth_summary: string;
      mode: string;
      install_guide: { step: string; cmd: string }[];
    }>('/api/feishu/cli/status'),

  larkCliCreateDoc: (candidate_id: string, dry_run = true, folder_token = '') =>
    request<{
      ok: boolean;
      mode: string;
      dry_run: boolean;
      executed_live: boolean;
      idempotent_replay?: boolean;
      idempotency_key?: string;
      command: string;
      title: string;
      doc_url: string | null;
      doc_token: string | null;
      markdown_preview: string;
      cli_output: string;
      error_code?: string;
      error_message?: string;
    }>('/api/feishu/cli/create-doc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, dry_run, folder_token }),
    }),

  larkCliCalendarAgenda: (dry_run = true, interviewer_name = '技术面试官', buffer_minutes = 15) =>
    request<{
      ok: boolean;
      mode: string;
      dry_run: boolean;
      executed_live: boolean;
      data_source: 'real_calendar' | 'demo_sample' | 'none';
      data_source_label: string;
      timezone: string;
      buffer_minutes: number;
      command: string;
      interviewer_name: string;
      busy_events: { title: string; start: string; end: string; timezone?: string }[];
      recommended_slots: { slot_id: string; label: string; start: string; end: string }[];
      cli_output: string;
      error_code?: string;
      error_message?: string;
    }>('/api/feishu/cli/calendar-agenda', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dry_run, interviewer_name, buffer_minutes }),
    }),

  larkCliScheduleInterview: (payload: {
    candidate_id: string;
    slot_start: string;
    slot_end: string;
    interviewer_name?: string;
    doc_url?: string;
    dry_run?: boolean;
    buffer_minutes?: number;
    idempotency_key?: string;
  }) =>
    request<{
      ok: boolean;
      mode: string;
      dry_run: boolean;
      executed_live: boolean;
      idempotent_replay?: boolean;
      idempotency_key?: string;
      data_source?: string;
      command: string;
      event_id: string | null;
      summary: string;
      slot_start: string;
      slot_end: string;
      pipeline_status: string;
      pipeline_status_label: string;
      cli_output: string;
      error_code?: string;
      error_message?: string;
    }>('/api/feishu/cli/schedule-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  larkCliSendIM: (payload: {
    candidate_id: string;
    chat_id?: string;
    doc_url?: string;
    doc_draft_ready?: boolean;
    dry_run?: boolean;
  }) =>
    request<{
      ok: boolean;
      mode: string;
      dry_run: boolean;
      executed_live: boolean;
      command: string;
      cli_output: string;
      message_text: string;
    }>('/api/feishu/cli/send-im', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Plan A: Standalone Candidate AI First-Round Interview Invites & Isolated Portal APIs
  createInterviewInvite: (payload: {
    candidate_id: string;
    persona_id?: string;
    max_turns?: number;
    force_new?: boolean;
    notify_feishu_chat?: boolean;
    public_base_url?: string;
  }) =>
    request<{
      ok: boolean;
      reused: boolean;
      session_id: string;
      invite_token: string;
      invite_url: string;
      invitation_text: string;
      persona_id: string;
      persona_name: string;
      max_turns: number;
      candidate_id: string;
      candidate_name: string;
      jd_title: string;
      feishu_card_sent: boolean;
    }>('/api/interview/invites', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getPublicInterview: (inviteToken: string) =>
    request<{
      ok: boolean;
      session: {
        invite_token: string;
        candidate_name: string;
        jd_title: string;
        jd_department: string;
        persona_id: string;
        persona_name: string;
        persona_title: string;
        status: string;
        current_turn: number;
        max_turns: number;
        transcript: Array<{
          role: 'interviewer' | 'candidate';
          turn: number;
          content: string;
          stage_label?: string;
          timestamp?: string;
        }>;
      };
    }>(`/api/public/interview/${encodeURIComponent(inviteToken)}`),

  sendPublicInterviewMessage: (inviteToken: string, message: string) =>
    request<{
      ok: boolean;
      completed: boolean;
      session: {
        invite_token: string;
        candidate_name: string;
        jd_title: string;
        jd_department: string;
        persona_id: string;
        persona_name: string;
        persona_title: string;
        status: string;
        current_turn: number;
        max_turns: number;
        transcript: Array<{
          role: 'interviewer' | 'candidate';
          turn: number;
          content: string;
          stage_label?: string;
          timestamp?: string;
        }>;
      };
    }>(`/api/public/interview/${encodeURIComponent(inviteToken)}/message`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    }),

  finishPublicInterview: (inviteToken: string) =>
    request<{ ok: boolean; completed: boolean; session: any }>(
      `/api/public/interview/${encodeURIComponent(inviteToken)}/finish`,
      { method: 'POST' },
    ),

  synthesizePublicTts: async (inviteToken: string, text: string, personaId = 'warm_hr'): Promise<Blob | null> => {
    try {
      const res = await fetch(`/api/public/interview/${encodeURIComponent(inviteToken)}/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, persona_id: personaId }),
      });
      if (res.status === 204 || !res.ok) return null;
      return await res.blob();
    } catch {
      return null;
    }
  },

  transcribePublicAudio: async (inviteToken: string, wavBlob: Blob): Promise<{ ok: boolean; text: string; model?: string }> => {
    const fd = new FormData();
    fd.append('file', wavBlob, 'speech.wav');
    const res = await fetch(`/api/public/interview/${encodeURIComponent(inviteToken)}/asr`, {
      method: 'POST',
      body: fd,
    });
    if (!res.ok) {
      let detail = '';
      try {
        const j = await res.json();
        detail = j?.detail || j?.error_message || '';
      } catch {
        // ignore
      }
      throw new Error(detail || `语音转写失败 (${res.status})`);
    }
    return res.json();
  },

  transcribeAudio: async (wavBlob: Blob): Promise<{ ok: boolean; text: string; model?: string }> => {
    const fd = new FormData();
    fd.append('file', wavBlob, 'speech.wav');
    return request<{ ok: boolean; text: string; model?: string }>('/api/asr/transcribe', {
      method: 'POST',
      body: fd,
    });
  },

  // Feishu Open API Direct Video Meeting Booking (Web UI <-> Feishu Calendar & VC)
  getFeishuMeetingSlots: (durationMinutes = 60, maxSlots = 4) =>
    request<{
      ok: boolean;
      mode: string;
      slots: Array<{ start: string; end: string; label: string }>;
      duration_minutes: number;
    }>(`/api/feishu/meetings/slots?duration_minutes=${durationMinutes}&max_slots=${maxSlots}`),

  bookFeishuMeeting: (payload: {
    candidate_id: string;
    start_time: string;
    end_time?: string;
    duration_minutes?: number;
    interviewer_name?: string;
    notes?: string;
    notify_feishu_chat?: boolean;
    check_conflict?: boolean;
  }) =>
    request<{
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
      pipeline_status: string;
      pipeline_status_label: string;
      message: string;
      candidate?: CandidateItem;
    }>('/api/feishu/meetings/book', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Structured Hard-Criteria Filter (Preview & One-Click Reject / Talent Pool)
  hardFilterCandidates: (payload: {
    jd_id?: string;
    min_years?: number | null;
    max_years?: number | null;
    min_education?: 'any' | 'college' | 'bachelor' | 'master' | 'phd';
    school_tier?: 'any' | '985' | '211' | 'top_global';
    required_skills?: string[];
    skill_match_mode?: 'all' | 'any';
    min_score?: number | null;
    location?: string;
    action?: 'preview' | 'reject' | 'talent_pool';
  }) =>
    request<{
      ok: boolean;
      action: string;
      total_checked: number;
      passed_count: number;
      failed_count: number;
      affected_count: number;
      skipped_final_count: number;
      passed_ids: string[];
      failed_ids: string[];
      failed_items: Array<{
        id: string;
        jd_id: string;
        name: string;
        pipeline_status: string;
        pipeline_status_label: string;
        overall_score: number;
        years_experience: number;
        education_level: string;
        school_name: string;
        school_tier: string;
        passed: boolean;
        failed_reasons: string[];
      }>;
      passed_items: Array<{
        id: string;
        name: string;
        overall_score: number;
        years_experience: number;
        education_level: string;
        school_name: string;
        school_tier: string;
      }>;
      message: string;
    }>('/api/candidates/hard-filter', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Settings & Prompts
  getSettings: () => request<any>('/api/settings'),
  updateSettings: (patch: Record<string, any>) =>
    request<{ ok: boolean; settings: any }>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
  testLLM: () => request<{ ok: boolean; message: string }>('/api/settings/test-llm', { method: 'POST' }),
  getPrompts: () => request<{ prompts: any[]; personas: InterviewerPersona[] }>('/api/prompts'),
};
