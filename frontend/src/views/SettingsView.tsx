import React, { useEffect, useState } from 'react';
import {
  Sliders,
  KeyRound,
  CheckCircle2,
  Shield,
  BookOpen,
  Loader2,
  Zap,
  Send,
  Lock,
  ShieldCheck,
} from 'lucide-react';
import { api, getStoredApiToken, setStoredApiToken } from '../api';

interface Props {
  onRefreshGlobal: () => Promise<void>;
  onToast: (msg: string, type?: 'success' | 'error' | 'info') => void;
}

export function SettingsView({ onRefreshGlobal, onToast }: Props) {
  const [cfg, setCfg] = useState<any>(null);
  const [prompts, setPrompts] = useState<any[]>([]);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);

  // Form states
  const [demoMode, setDemoMode] = useState(true);
  const [provider, setProvider] = useState('openai');
  const [baseUrl, setBaseUrl] = useState('https://api.openai.com/v1');
  const [model, setModel] = useState('gpt-4o-mini');
  const [apiKey, setApiKey] = useState('');
  const [enableTts, setEnableTts] = useState(true);
  const [feishuWebhook, setFeishuWebhook] = useState('');
  const [feishuSecret, setFeishuSecret] = useState('');
  const [feishuAppId, setFeishuAppId] = useState('');
  const [feishuAppSecret, setFeishuAppSecret] = useState('');
  const [feishuBitableApp, setFeishuBitableApp] = useState('');
  const [feishuBitableTable, setFeishuBitableTable] = useState('');
  const [clientApiToken, setClientApiToken] = useState(() => getStoredApiToken());

  const handleSaveClientToken = () => {
    setStoredApiToken(clientApiToken);
    onToast(
      clientApiToken.trim()
        ? '已在本浏览器会话中保存 API 访问令牌（X-API-Key），刷新数据生效'
        : '已清除本浏览器会话中的 API 访问令牌',
      'info',
    );
    loadAll().catch(() => {});
  };

  const loadAll = async () => {
    const [s, p] = await Promise.all([api.getSettings(), api.getPrompts()]);
    setCfg(s);
    setPrompts(p.prompts || []);
    setDemoMode(s.demo_mode);
    setProvider(s.llm_provider);
    setBaseUrl(s.llm_base_url);
    setModel(s.llm_model);
    setEnableTts(s.enable_edge_tts);
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleSelectProvider = (key: string) => {
    setProvider(key);
    const preset = cfg?.provider_presets?.[key];
    if (preset) {
      setBaseUrl(preset.base_url);
      setModel(preset.models[0]);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const patch: Record<string, any> = {
        demo_mode: demoMode,
        llm_provider: provider,
        llm_base_url: baseUrl,
        llm_model: model,
        enable_edge_tts: enableTts,
      };
      if (apiKey.trim()) patch.llm_api_key = apiKey.trim();
      if (feishuWebhook.trim()) patch.feishu_webhook_url = feishuWebhook.trim();
      if (feishuSecret.trim()) patch.feishu_webhook_secret = feishuSecret.trim();
      if (feishuAppId.trim()) patch.feishu_app_id = feishuAppId.trim();
      if (feishuAppSecret.trim()) patch.feishu_app_secret = feishuAppSecret.trim();
      if (feishuBitableApp.trim()) patch.feishu_bitable_app_token = feishuBitableApp.trim();
      if (feishuBitableTable.trim()) patch.feishu_bitable_table_id = feishuBitableTable.trim();

      await api.updateSettings(patch);
      await Promise.all([loadAll(), onRefreshGlobal()]);
      setApiKey('');
      onToast('运行期配置已更新（敏感密钥仅存内存/请通过 .env 持久化，严禁写入源码）', 'success');
    } catch (err: any) {
      onToast(err.message || '保存配置失败', 'error');
    } finally {
      setSaving(false);
    }
  };

  const handleTestLLM = async () => {
    setTesting(true);
    try {
      const res = await api.testLLM();
      onToast(res.message, res.ok ? 'success' : 'error');
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="space-y-6">
      <form onSubmit={handleSave} className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* LLM Provider Card */}
        <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft xl:col-span-7">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-brand-600" />
              <h2 className="text-sm font-bold text-slate-900">大模型接入配置（OpenAI 协议多模型路由）</h2>
            </div>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
              <input
                type="checkbox"
                checked={demoMode}
                onChange={(e) => setDemoMode(e.target.checked)}
                className="rounded border-slate-300 text-brand-600"
              />
              启用免 Key 演示模式
            </label>
          </div>

          <div className="flex flex-wrap gap-2">
            {Object.entries(cfg?.provider_presets || {}).map(([key, val]: [string, any]) => (
              <button
                key={key}
                type="button"
                onClick={() => handleSelectProvider(key)}
                className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                  provider === key
                    ? 'border-brand-500 bg-brand-50 text-brand-700'
                    : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                {val.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">API Base URL</label>
              <input
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">模型名称 (Model)</label>
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
          </div>

          <div>
            <label className="mb-1 flex items-center justify-between text-xs font-medium text-slate-600">
              <span>API Key（当前状态：{cfg?.llm_api_key_configured ? `已配置 ${cfg.llm_api_key_masked}` : '未配置'}）</span>
              <span className="inline-flex items-center gap-1 text-[11px] text-emerald-700">
                <Shield className="h-3 w-3" />
                仅运行期内存生效 · 推荐在 .env 管理
              </span>
            </label>
            <div className="relative">
              <KeyRound className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="输入新 API Key（留空保持当前值），关闭「免 Key 演示模式」即切换真实模型"
                className="w-full rounded-xl border border-slate-200 py-2 pl-9 pr-3 text-xs outline-none focus:border-brand-400"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={enableTts}
                onChange={(e) => setEnableTts(e.target.checked)}
                className="rounded border-slate-300 text-brand-600"
              />
              启用 Edge Neural TTS 高品质拟人语音
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleTestLLM}
                disabled={testing}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
                测试模型连通性
              </button>
              <button
                type="submit"
                disabled={saving}
                className="inline-flex items-center gap-1.5 rounded-xl bg-brand-500 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-brand-600"
              >
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
                保存运行配置
              </button>
            </div>
          </div>
        </div>

        {/* Feishu Enterprise Credentials Card */}
        <div className="space-y-3 rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft xl:col-span-5">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <Send className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-bold text-slate-900">飞书（Lark）生产凭证配置（可选）</h2>
          </div>
          <p className="text-xs text-slate-500">
            未配置时自动运行「全真飞书沙盒模式」；填入真实 Webhook 或企业应用凭证后将自动真实推送到企业飞书群与多维表格。
          </p>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">自定义群机器人 Webhook URL</label>
            <input
              value={feishuWebhook}
              onChange={(e) => setFeishuWebhook(e.target.value)}
              placeholder={cfg?.feishu_webhook_configured ? cfg.feishu_webhook_url_masked : 'https://open.feishu.cn/open-apis/bot/v2/hook/...'}
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Webhook 签名密钥（可选）</label>
            <input
              type="password"
              value={feishuSecret}
              onChange={(e) => setFeishuSecret(e.target.value)}
              placeholder="开启签名校验时填写"
              className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
            />
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">飞书 App ID</label>
              <input
                value={feishuAppId}
                onChange={(e) => setFeishuAppId(e.target.value)}
                placeholder="cli_xxx"
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">飞书 App Secret</label>
              <input
                type="password"
                value={feishuAppSecret}
                onChange={(e) => setFeishuAppSecret(e.target.value)}
                placeholder="••••••••"
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">Bitable App Token</label>
              <input
                value={feishuBitableApp}
                onChange={(e) => setFeishuBitableApp(e.target.value)}
                placeholder="bascnxxx"
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">Bitable Table ID</label>
              <input
                value={feishuBitableTable}
                onChange={(e) => setFeishuBitableTable(e.target.value)}
                placeholder="tblxxx"
                className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs outline-none focus:border-brand-400"
              />
            </div>
          </div>
        </div>
      </form>

      {/* Server-side Security Boundary & Access Control Inspector */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-600" />
            <div>
              <h2 className="text-sm font-bold text-slate-900">服务端安全边界与访问控制策略（只读，由 .env 管控）</h2>
              <p className="text-xs text-slate-500">
                敏感写权限（真实 lark-cli 写入、飞书回调来源校验、API 鉴权）均由服务端环境变量强制收敛，前端无法绕过
              </p>
            </div>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
            <Lock className="h-3 w-3" />
            HOST: {cfg?.app_host || '127.0.0.1'}
          </span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <p className="text-[11px] text-slate-500">默认网络监听</p>
            <p className="mt-1 font-mono text-xs font-bold text-slate-900">{cfg?.app_host || '127.0.0.1'}</p>
            <p className="mt-0.5 text-[10px] text-slate-500">
              {cfg?.app_host === '127.0.0.1' || cfg?.app_host === 'localhost'
                ? '仅本机回环访问（默认安全）'
                : '跨网暴露时请务必启用 API_ACCESS_TOKEN'}
            </p>
          </div>
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <p className="text-[11px] text-slate-500">API 身份校验 (API_ACCESS_TOKEN)</p>
            <p className={`mt-1 text-xs font-bold ${cfg?.api_auth_enabled ? 'text-emerald-700' : 'text-amber-700'}`}>
              {cfg?.api_auth_enabled ? '已启用（Bearer / X-API-Key）' : '未设置（本机演示免密）'}
            </p>
            <p className="mt-0.5 text-[10px] text-slate-500">覆盖设置、候选人资料、飞书及 CLI 接口</p>
          </div>
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <p className="text-[11px] text-slate-500">服务端 Live CLI 写入开关</p>
            <p
              className={`mt-1 text-xs font-bold ${
                cfg?.enable_live_feishu_cli_writes ? 'text-emerald-700' : 'text-slate-800'
              }`}
            >
              {cfg?.enable_live_feishu_cli_writes ? '已开启（允许真实云文档/日历/群发）' : '已锁定关闭（仅允许 --dry-run）'}
            </p>
            <p className="mt-0.5 font-mono text-[10px] text-slate-500">ENABLE_LIVE_FEISHU_CLI_WRITES</p>
          </div>
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3">
            <p className="text-[11px] text-slate-500">飞书回调来源校验</p>
            <p
              className={`mt-1 text-xs font-bold ${
                cfg?.feishu_verification_configured ? 'text-emerald-700' : 'text-amber-700'
              }`}
            >
              {cfg?.feishu_verification_configured ? '已启用 Verification Token 校验' : '未配置（请配置 .env 后开放公网）'}
            </p>
            <p className="mt-0.5 font-mono text-[10px] text-slate-500">FEISHU_VERIFICATION_TOKEN</p>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2 rounded-xl border border-slate-200/80 bg-slate-50/50 p-3">
          <span className="text-xs font-semibold text-slate-700">浏览器会话 API 访问令牌（可选，仅存 sessionStorage）：</span>
          <input
            type="password"
            value={clientApiToken}
            onChange={(e) => setClientApiToken(e.target.value)}
            placeholder="当服务端启用 API_ACCESS_TOKEN 时在此输入"
            className="min-w-[220px] flex-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs outline-none focus:border-brand-400"
          />
          <button
            type="button"
            onClick={handleSaveClientToken}
            className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
          >
            应用令牌
          </button>
        </div>
      </div>

      {/* Versioned Prompt & Harness Catalog Inspector */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-soft">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-violet-600" />
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                核心 Prompt 工程与 Harness 治理契约浏览器（共 {prompts.length} 个版本化模板）
              </h2>
              <p className="text-xs text-slate-500">
                透明展示系统全部核心 Prompt（含 XML 边界隔离、防幻觉原文摘录约束与 Critic 自反思审校指令）
              </p>
            </div>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          {prompts.map((p) => (
            <div key={p.key} className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-900">{p.name}</span>
                <span className="rounded-full bg-violet-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-violet-800">
                  {p.version}
                </span>
              </div>
              <p className="mt-1 text-[11px] text-slate-500">{p.purpose}</p>
              <pre className="mt-2.5 max-h-40 overflow-y-auto whitespace-pre-wrap rounded-lg bg-white p-3 font-mono text-[11px] leading-relaxed text-slate-700 ring-1 ring-slate-200/70">
                {p.system_prompt}
              </pre>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
