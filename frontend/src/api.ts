import type {
  CandidateItem,
  DashboardData,
  FeishuEventLogItem,
  InterviewSessionItem,
  InterviewerPersona,
  JobDescriptionItem,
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

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const token = getStoredApiToken();
  const headers = new Headers(options?.headers || {});
  if (token) {
    headers.set('X-API-Key', token);
  }
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    let detail = `请求失败 (${res.status})`;
    try {
      const data = await res.json();
      if (data?.error_message) detail = data.error_message;
      else if (data?.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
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

  createJD: (payload: { title?: string; department?: string; raw_text: string }) =>
    request<{ jd: JobDescriptionItem }>('/api/jds', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  uploadJDFile: (file: File, department = 'AI 效能工程部') => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('department', department);
    return request<{ jd: JobDescriptionItem }>('/api/jds/upload', { method: 'POST', body: fd });
  },

  // Scenario 1: Screening
  uploadResumes: (jdId: string, files: File[], autoPushFeishu = false) => {
    const fd = new FormData();
    fd.append('jd_id', jdId);
    fd.append('auto_push_feishu', String(autoPushFeishu));
    files.forEach((f) => fd.append('files', f));
    return request<{
      jd_id: string;
      processed_count: number;
      error_count: number;
      candidates: CandidateItem[];
      errors: { filename: string; error: string }[];
    }>('/api/screening/upload', { method: 'POST', body: fd });
  },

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
    request<{ session: InterviewSessionItem }>('/api/interview/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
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
    return request<{ session: InterviewSessionItem }>('/api/interview/sessions/quick-upload', {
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

  synthesizeTTS: async (text: string, persona_id: string): Promise<Blob | null> => {
    try {
      const token = getStoredApiToken();
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (token) headers['X-API-Key'] = token;
      const res = await fetch('/api/tts/synthesize', {
        method: 'POST',
        headers,
        body: JSON.stringify({ text, persona_id }),
      });
      if (res.status === 200) {
        return await res.blob();
      }
      return null;
    } catch {
      return null;
    }
  },

  // Feishu Bonus
  getFeishuStatus: () =>
    request<{
      webhook_live: boolean;
      bitable_live: boolean;
      mode: string;
      bitable_rows: any[];
      logs: FeishuEventLogItem[];
    }>('/api/feishu/status'),

  pushScreeningCard: (candidate_id: string, sync_bitable = true) =>
    request<{ ok: boolean; mode: string; card_log: FeishuEventLogItem }>('/api/feishu/push-screening', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, sync_bitable }),
    }),

  pushInterviewCard: (candidate_id: string, session_id: string, sync_bitable = true) =>
    request<{ ok: boolean; mode: string; card_log: FeishuEventLogItem }>('/api/feishu/push-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, session_id, sync_bitable }),
    }),

  syncBitable: (candidate_id: string) =>
    request<{ ok: boolean; log: FeishuEventLogItem }>('/api/feishu/sync-bitable', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ candidate_id, sync_bitable: true }),
    }),

  triggerFeishuCardCallback: (action: string, candidate_id: string, operator = '技术负责人(飞书卡片沙盒点击)') =>
    request<{ ok: boolean; toast: { type: string; content: string }; new_status: string; status_label: string }>(
      '/api/feishu/sandbox/card-action',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, candidate_id, operator }),
      },
    ),

  simulateChatOps: (text: string, operator = 'HRBP 负责人') =>
    request<{ ok: boolean; command: string; reply: string }>('/api/feishu/chatops/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, operator }),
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
