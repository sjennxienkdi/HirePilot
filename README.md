# HirePilot AI · 企业级智能招聘与模拟面试 Agent 平台（MVP）

> **打通「飞书自然语言私聊 Agent 入口 → 智能简历解析、结构化硬筛与跨行业防通胀打分 → 五段式自反思定制题本 + HR/技术自定义必问题 → 独立免登录多模态语音 AI 模拟初面 + 明显漏洞礼貌核实 + 完整逐字文字稿云文档 → 22 列飞书多维表格原地维护 & 飞书视频会议一键预约」的全链路自动化 AI 招聘助手。**

---

## 一、核心能力全景（对照任务书逐项深化）

### 场景一：智能简历解析与试题生成引擎（必选 · 完整闭环 + 硬筛 + 自进化飞轮）
1. **多模态与并发 SSE 批量文档解析 + 全量结构化简历档案**：
   - 支持 Web 端批量上传 `.pdf` / `.docx` / `.txt` 简历，也支持**直接在飞书私聊或群聊拖入简历文件、粘贴文本或发送截图**（原生 Vision 多模态识别）。
   - PyMuPDF 视觉坐标重排 + `pypdf` 双引擎解析 + 扫描件 Vision OCR 兜底 + Word 段落/表格全提取，自动抽取**求职意向、期望薪资、到岗时间、教育经历（含 985/211/双一流/海外院校标签与 GPA/荣誉）、工作履历（含部门与技术栈）、项目周期与量化指标、按领域分组的完整技能清单**，单一事实源持久化至 SQLite，支持一键核对原始 PDF/Word 与展开原始 JSON。
   - **按岗位配置结构化硬性初筛门槛**（最低工作年限、学历门槛、是否要求 985/211、必备技能关键词）：支持在建岗（Web 或飞书 Card 2.0 表单）与后续随时设定，并一键批量筛掉不满足硬条件的候选人。
2. **跨行业 JD 驱动的证据链打分 + 防通胀 Harness 校准（全链路统一 0–10 分制）**：
   - 五维权重体系（核心技能 30% / 项目深度 25% / 工作经验 20% / 教育基础 10% / 加分潜力 15%），支持 HR 手动调权并在 `<50ms` 内零 LLM 消耗即时重算排序；
   - **严格原文逐字核验（Evidence Grounding）**：每个维度强制摘录简历原句（`evidence_quote`），由 [grounding.py](backend/harness/grounding.py) 做确定性精确子串 + 4-gram 覆盖率核验并标注核验率；
   - **JD 驱动多学科客观事实审计 & 防通胀确定性护栏**：根据当前 JD 实际学科方向（计算机/AI、理工交叉、硬件/核聚变、设计/创意、金融/商科/HR、法务或无学科限制岗）客观核对专业与加分项背书，杜绝“拍马屁式虚高打分”（如把普通非对口专业硬夸成加成）；
   - 支持 **多候选人横向 PK 对比**、**一页纸《综合录用评审单》导出**、以及**在招/已招满岗位生命周期管理 + 人才库 90 天超时淘汰机制**。
3. **五段式定制题本（12 题）+ Critic 自反思回路 + HR/技术自定义必问题**：
   - 题本结构严格对齐真实初面节奏：**① 自我介绍（1题）→ ② 最近项目概述（1题）→ ③ 项目递进追问（4题：业务背景/技术架构/核心实现/难点优化）→ ④ 岗位 JD 必备技能问答（4–5题，按技能族去重，融合真实企业高频面试题库 RAG）→ ⑤ 协作习惯与求职意向（1题）**；
   - 独立低温 `question_critic` Agent 审查锚定率与评分标准，不达标时触发 LangGraph 自反思回路自动重写；
   - **HR / 技术面试官随时追加必问题**：支持在 Web 端题库页或直接对飞书机器人说一句话（如「给张三补充一道关于工具调用幂等性的技术必问题」），系统将必问题写入题本（`source="custom"`），并在 AI 模拟初面与飞书云文档题本中 **100% 优先必问**。
4. **HR 人类反馈校准飞轮（Self-Improving Calibration Flywheel）**：
   - HR 提交人工校准分、复核结论及对面试题的 `👍 好题沉淀 / 👎 避坑` 标注后，系统自动提炼岗位级脱敏组织偏好记忆（`<org_calibration_memory>`），同步反向注入后续初筛打分、定制出题与 AI 模拟面试官上下文。

### 场景二：AI 模拟面试官 Agent（完整闭环 · HR 观察与候选人独立作答彻底解耦 · 语音 ASR/TTS · 漏洞核实 · 逐字文字稿）
1. **5 大拟真人设 + HR/候选人双视角彻底解耦（Plan A）**：
   - 内置 **林婉（亲和力 HRBP，默认推荐）**、**陈锋（严肃技术总监）**、**周明远（AI Agent 首席架构师）**、**沈知行（业务产品负责人）**、**周承宇（核聚变研发线负责人）**；
   - **HR 控制台「AI 模拟面试官」中心**专注管理与观察：点击「开启新一场 AI 面试（生成链接）」直接返回候选人专属免登录链接（`/?invite=<token>`）与完整邀请话术；选中任意历史或进行中会话仅做**只读对话回放、实时进度刷新、异常核实核查与评估报告导出**（不含候选人输入窗）；
   - **候选人免登录独立 AI 初面门户**专注沉浸式语音/文字作答，严格隔离所有 HR 内部评分、红旗风险与题本答案。
2. **五段式动态自适应追问 + 真题库 RAG 检索驱动 + HR/技术特别关注点融入（绝非机械念题）**：
   - 严格遵循任务书「动态追问而非机械问答」要求：场景二 AI 面试官**不照本宣科逐题念场景一题本**，而是按 **① 自我介绍 → ② 项目介绍 → ③ 动态项目追问 → ④ 真题库 RAG 技术问答 → ⑤ 开放问答** 五段式节奏，每轮紧贴候选人刚说过的真实内容与未展开线索实时调整提问；
   - 技术问答阶段自动从精选企业真实面试题库（[interview_question_bank.json](backend/data/interview_question_bank.json)）按技能大类去重检索 RAG 资料，并根据候选人前几轮作答深度动态调节难度（基础/进阶）；
   - 若 HR 或技术面试官提前在 Web 端（筛选页 / 发链页）或飞书私聊补充了**特别想问的内容或问题**，AI 面试官会自然融入对应阶段确保问透。
3. **高精准「明显矛盾 / 常识错误」礼貌核实机制（4 重护栏防误触、绝不审讯）**：
   - 当候选人口述与简历信息存在**明显硬冲突**（`resume_conflict`）、前后对话**明显自相矛盾**（`self_contradiction`），或对核心技术概念出现**明显事实性错误**（`factual_error`）时，自动触发 `clarify_anomaly` 当场用温和、给台阶下的自然口吻礼貌核实；
   - **4 重确定性护栏**：仅 `severity="clear"` 且给出具体 `anomaly_evidence` 才触发（诚实表示不熟悉或轻微口误 **0 误触**）；绝不连续两轮核实；整场最多 2 次；触发时自动将弹性轮次 `max_turns + 1`（上限 14 轮）避免挤占原定题本与必问题；候选人侧温和显示「细节确认」，HR 侧与文字稿清晰标注「🔎 异常核实」与核实依据。
4. **全浏览器可用的多模态语音交互（16kHz PCM WAV 服务端 ASR + Edge Neural TTS）**：
   - 彻底摒弃国内静默失效的 `webkitSpeechRecognition`，前端自研零依赖 16kHz 16-bit 单声道 PCM WAV 麦克风录音器与实时音量波纹（[audioRecorder.ts](frontend/src/utils/audioRecorder.ts)），服务端通过 OpenAI 兼容 `/audio/transcriptions` 自动发现转写模型（[asr.py](backend/services/asr.py)），实测 2.5 秒精准转写中文语音；
   - 搭配 Edge Neural TTS 拟人语音播报与磁盘缓存（离线无缝降级浏览器语音合成）。
5. **证据覆盖度护栏 + 实时五维评估报告 + 完整逐字文字稿 + 基于一轮表现的真人复试推荐题库（10 道）**：
   - 有效实质作答不足 3 轮时，护栏自动阻断误导性录用评分并支持重新开放链接补足轮次；
   - 面试结束后自动输出 **5 维能力评估报告（附轮次证据引用、亮点、风险与复试建议）** 与 **完整面试逐字文字稿**；
   - **🔥 一轮 AI 面反哺二面真人复试闭环**：当一轮 AI 初面推荐进入真人复试时，系统自动结合「简历 + JD + 一轮 AI 面真实问答暴露的短板/异常核实点 + 真题库 RAG」，定向生成 **10 道《真人复试建议面试题》**（明确避开初面已问透的基础题，每题附带「一轮 AI 面依据」、考察点、难度与 5/3/1 评分标准），直接展示在报告页并同步写入飞书文字稿云文档与审批卡片！

### 加分项（核心主线）：飞书企业级深度融合（零公网 IP 长连接 + 36 工具自然语言 Agent）
1. **纯 Agent-First 飞书私聊自然语言助手（36 工具 ReAct + 多模态 + 两阶段极速出卡）**（[feishu_agent.py](backend/agents/feishu_agent.py)）：
   - 通过官方 `lark-oapi` **WebSocket 长连接**（[feishu_ws.py](backend/services/feishu_ws.py)），无需公网 IP 或域名即可在飞书机器人私聊/群聊实时收发文本、PDF/Word 简历、JD 截图与卡片回调；
   - **5.3 倍极速出卡引擎**：丢简历弹选岗下拉卡片时后台并发预解析单飞缓存（选岗后 `1ms` 命中）+ 并行上传云盘原件 + 两阶段先秒出初筛卡片（实测由 ~130 秒压缩至 **24.5 秒**）后后台异步生成 12 题并原地 `PATCH` 刷新卡片；
   - HR 直接丢一份 JD → 自动解析建岗并弹 **Card 2.0 表单卡片**设定硬性初筛门槛；丢一份简历未定岗位 → 弹 **Card 2.0 下拉选岗卡片**展示各在招岗位初估匹配度；日常直接用自然语言让 Agent 查进度、加必问题、出报告、改表格、查日历忙闲、约飞书视频会议、沉淀组织招聘偏好记忆。
2. **22 列飞书多维表格（Bitable）原地维护 + 仅在招岗位同步 + 附件预览**：
   - 一键自动建表或补齐全部 22 列标准字段（第 3 列即为「当前流程状态」，含简历匹配分、证据核验率、AI 面试分、HR 校准分、题本云文档、文字稿云文档、Type-17 可直接点击预览的简历原件附件）；
   - 按候选人 ID 原地 Upsert 维护（不再重复插行），自动过滤已关闭岗位，支持按岗位分组视图。
3. **飞书云文档（Docx Open API）+ 飞书日历 v4 & 飞书视频会议（VC）一键预约**：
   - 推进正式面试时，Web 端与飞书卡片均弹出可视化约面交互（默认带入未来工作日时段与忙闲检测），确认后直接调用飞书 Calendar v4 创建日程并自动生成 **真实 `https://vc.feishu.cn/j/...` 飞书视频会议链接**，随题本云文档直链一并回传。
4. **零配置交互沙盒 + 官方 `lark-cli` 安全双轨**：未填飞书密钥时，Web「飞书协同中心」完整提供 Card 2.0 全真交互沙盒与 `--dry-run` 预演模式，评审官零门槛即可体验全套飞书协同闭环。

---

## 二、系统整体架构与端到端调用链路

### 2.1 分层系统架构图

```mermaid
flowchart TB
    subgraph Channels["多端交互与业务入口"]
        U1["Web HR 工作台 (React 18 + TypeScript + Tailwind + Recharts)"]
        U2["候选人免登录独立 AI 初面门户 (16kHz WAV 录音 + TTS)"]
        U3["飞书私聊/群聊 (文本/PDF/Word/图片 + Card 2.0 表单与回调)"]
    end

    subgraph Gateway["FastAPI 网关与实时服务层 (backend/main.py)"]
        G1["文档解析引擎 (PyMuPDF 视觉重排 + pypdf + docx + Vision OCR)"]
        G2["语音服务 (16kHz PCM 服务端 ASR + Edge Neural TTS 缓存)"]
        G3["飞书 WS 长连接 & Open API (IM / Card 2.0 / Bitable 22列 / Docx / Calendar VC)"]
        G4["安全边界 (回环默认绑定 / API Token / Docker 内网桥接门禁 / 回调验签)"]
    end

    subgraph Agents["LangGraph 多智能体编排 + Agent Harness 治理层"]
        H["Harness 治理底座: Pydantic V2 强契约 / 错误回传自愈重试 / 原文逐字核验 / 跨行业防通胀护栏"]
        A1["场景一 StateGraph: 解析 -> 结构化召回 -> 5维证据打分 -> 五段式出题 <-> Critic 自反思"]
        A2["场景二 StateGraph: 答案与异常分析 -> 策略路由(含4重核实护栏) -> 题本/必问题驱动人设回复 -> 报告与文字稿"]
        A3["飞书 ReAct Copilot Agent: 36 个业务工具 + 无损附件句柄 + 多轮上下文记忆"]
    end

    subgraph Storage["单一事实源与模型底座"]
        LLM["OpenAI 兼容多模型网关 (DeepSeek / OpenAI / Qwen / Kimi / Ollama / Demo 模式)"]
        DB["SQLite 单一事实源 (JD / 硬筛条件 / 候选人全量档案 / 题本 / 面试逐字稿 / 飞轮记忆 / 幂等审计日志)"]
        QBank["真实高频企业面试题库 RAG (interview_question_bank.json)"]
    end

    U1 --> Gateway
    U2 --> G2
    U2 --> A2
    U3 <--> G3
    G1 --> A1
    G3 --> A3
    A3 --> A1
    A3 --> A2
    A1 <--> H
    A2 <--> H
    A3 <--> H
    H <--> LLM
    A1 <--> DB
    A2 <--> DB
    A3 <--> DB
    A1 --> QBank
    A2 --> QBank
```

### 2.2 端到端招聘闭环时序图

```mermaid
sequenceDiagram
    actor HR as HR / 技术面试官
    actor Cand as 候选人
    participant FS as 飞书 (私聊/卡片/多维表格/云文档/VC)
    participant API as HirePilot FastAPI + WS
    participant LG as LangGraph + Harness

    HR->>FS: 发送 JD（文本/文件/截图）并设定硬性初筛门槛
    FS->>API: WS 实时事件推送
    API->>LG: Feishu ReAct Agent 解析建岗 + 持久化硬筛条件
    API-->>FS: 返回 Card 2.0 门槛表单卡片

    HR->>FS: 拖入候选人简历 PDF/Word
    API->>LG: 预匹配在招岗位 -> 选岗后执行场景一 StateGraph
    LG->>LG: 结构化档案提取 -> 证据链核验 -> 跨行业防通胀校准 -> 12题自反思
    API-->>FS: 推送初筛卡片(含简历原件/题本云文档直链) + 原地维护 22 列多维表格

    HR->>FS: 一句话补充技术必问题 & 点击「发起 AI 初面」
    API-->>Cand: 生成免登录独立 AI 初面链接 (/?invite=token)
    Cand->>API: 语音(16kHz WAV -> ASR) / 文字多轮作答
    API->>LG: 严格按题本推进 + 优先问必问题 + 明显矛盾/常识错误礼貌核实
    LG-->>API: 生成 5 维评估报告 + 完整面试逐字文字稿云文档
    API-->>FS: 推送面试报告卡片 + 更新多维表格 + 一键预约飞书视频会议(VC)
```

---

## 三、目录与核心模块划分

```text
HirePilot-AI/
├── Dockerfile                           # 多阶段生产镜像（Node 20 构建前端 + Python 3.11 精简运行）
├── docker-compose.yml                   # Docker 一键部署编排（自动持久化 ./data 与健康检查）
├── .dockerignore                        # 隔离密钥、本地库与缓存的构建忽略清单
├── .env.example                         # 完整环境变量模板（兼容本地与 Docker 双模式）
├── run.py                               # 一键启动入口（FastAPI + 托管编译后 React SPA）
├── requirements.txt / pyproject.toml    # Python 依赖声明与 uv 锁定文件
├── backend/
│   ├── main.py                          # FastAPI 主入口、全量 REST/SSE 接口、公开面试门户与 SPA 托管
│   ├── core/
│   │   ├── config.py                    # 强类型配置、允许热保存白名单与 Docker 安全门禁配置
│   │   ├── security.py                  # API 鉴权、Docker 本地桥接门禁、飞书回调验签与 CLI 写入闸门
│   │   ├── database.py                  # SQLite + SQLAlchemy 会话管理与自动增量列迁移
│   │   ├── document_parser.py           # PyMuPDF 视觉重排 / pypdf / python-docx / Vision OCR 扫描件解析
│   │   └── talent_index.py              # SQLite 结构化多维检索、NL2Filter 自然语言转硬条件与分字段召回
│   ├── models/
│   │   ├── orm.py                       # JD / Candidate / InterviewSession / AgentMemory / FeishuEventLog
│   │   └── schemas.py                   # Pydantic V2 强类型契约（0–10 归一化、异常核实与全量简历结构）
│   ├── prompts/
│   │   └── templates.py                 # 8 套版本化 Prompt（v2.1–v3.6）+ 5 大拟人面试官注册表
│   ├── harness/
│   │   ├── llm_gateway.py               # OpenAI 协议多模型网关、JSON 清洗、Schema 校验失败自愈重试
│   │   └── grounding.py                 # 原文逐字/4-gram 核验、确定性算分校准与反偏见护栏
│   ├── agents/
│   │   ├── screening_graph.py           # 场景一 LangGraph（含跨行业 JD 客观事实审计、防通胀校准与 Critic 自反思）
│   │   ├── interview_graph.py           # 场景二 LangGraph（题本驱动、必问题置顶、4 重异常核实护栏与报告证据门槛）
│   │   ├── feishu_agent.py              # 飞书 36 工具多模态 ReAct Agent + 无损附件存储 + 多轮记忆
│   │   └── local_intelligence.py        # 零配置高保真本地分析与降级引擎（免 API Key 亦可完整演示）
│   ├── services/
│   │   ├── workbook.py                  # 五段式题本统一规划器与 HR/技术自定义必问题管理
│   │   ├── hard_filter.py               # 岗位结构化硬性初筛规则引擎（年限/学历/985·211/技能）
│   │   ├── asr.py                       # 服务端 16kHz PCM WAV 语音转文字（自动发现网关转写模型）
│   │   ├── tts.py                       # Edge Neural TTS 拟人语音合成与 SHA-256 磁盘缓存
│   │   ├── interview_invite.py          # 独立候选人 AI 初面邀请令牌、隐私隔离视图与完面自动推送
│   │   ├── feishu.py                    # Card JSON 2.0（含表单与加权按钮栅格）、22 列多维表格、云文档与 VC 约面
│   │   ├── feishu_ws.py                 # 官方 lark-oapi WebSocket 长连接、多模态附件下载与卡片回调路由
│   │   ├── flywheel.py                  # HR 人工校准与好题反馈飞轮（跨初筛与模拟面试注入组织偏好记忆）
│   │   ├── lifecycle.py                 # 岗位在招/招满状态流转与人才库 90 天超时淘汰治理
│   │   ├── question_bank.py             # 真实企业高频面试题库检索与技能族去重
│   │   ├── lark_cli.py                  # 官方 lark-cli 适配器（真实日历解析、±15 分钟缓冲冲突与幂等约面）
│   │   └── sample_data.py               # 5 份企业示范 JD（含核聚变研发中心）与 7 份脱敏中文 PDF/DOCX 简历
│   └── data/
│       └── interview_question_bank.json # 蒸馏后的结构化企业面试题库与参考要点
├── frontend/                            # React 18 + TypeScript + Vite + Tailwind CSS + Recharts
│   └── src/
│       ├── views/                       # Dashboard / Screening / Interview / CandidateInterviewPortal / FeishuHub / Settings
│       ├── components/                  # ScoreBadge / AiInviteModal / ScheduleMeetingModal / ...
│       └── utils/audioRecorder.ts       # 零依赖浏览器 16kHz 16-bit PCM WAV 录音器与音量可视化
├── sample_data/                         # 预置真实中文 PDF/DOCX 演示简历与企业 JD
├── docs/
│   ├── PROMPT_ENGINEERING.md            # 交付物 4：Prompt 设计思路与防幻觉/防通胀/异常核实专题
│   ├── CHALLENGES_AND_SOLUTIONS.md      # 交付物 5：8 大真实工程难题与生产级解决方案
│   ├── DEMO_SCRIPT.md                   # 3 分钟高分演示视频分镜脚本
│   └── FEISHU_SETUP_GUIDE.md            # 飞书企业自建应用 5 分钟真机接入指南
└── tests/
    └── test_hirepilot.py                # 42 项端到端自动化与安全回归测试套件
```

---

## 四、快速开始（支持 Docker 一键部署 & 本地源码启动）

### 方式一：Docker Compose 一键部署（推荐 · 零环境依赖）

只需本机已安装 Docker（支持 Docker Compose v2+），**一条命令即可自动编译前端、打包后端并启动全栈服务**：

```bash
# 1. 克隆仓库并进入项目根目录
git clone <your-repo-url>
cd HirePilot-AI

# 2. （可选）配置真实大模型或飞书凭证；跳过此步将直接以「零配置高保真演示模式」启动
cp .env.example .env
# 编辑 .env：设置 DEMO_MODE=false，并填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（以及可选的飞书 App ID/Secret）

# 3. 一键构建并后台启动（首次约 1–2 分钟；国内网络可按需追加镜像加速参数）
docker compose up -d --build
# （可选国内镜像加速示例：docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple --build-arg NPM_REGISTRY=https://registry.npmmirror.com && docker compose up -d）

# 4. 查看运行状态与健康检查
docker compose ps
docker compose logs -f hirepilot
```

启动完成后打开浏览器访问：
- **HR Web 工作台**：`http://127.0.0.1:8000`
- **Swagger API 文档**：`http://127.0.0.1:8000/docs`
- **健康检查探针**：`http://127.0.0.1:8000/api/health`

> **Docker 部署实用说明**：
> - **数据持久化**：SQLite 数据库、上传的原始简历 PDF/Word、TTS 缓存与 Web 端热保存配置均自动挂载持久化在宿主机 `./data/` 目录，重建镜像零数据丢失。
> - **访问宿主机本地模型（Ollama / 本地代理网关）**：`docker-compose.yml` 已内置 `host.docker.internal:host-gateway`，在 `.env` 或设置页将 `LLM_BASE_URL` 填为 `http://host.docker.internal:11434/v1` 即可直连宿主机模型。
> - **公网/局域网暴露安全指引**：默认仅映射 `127.0.0.1:8000:8000` 保证本机安全；如需对外网开放，请先在 `.env` 配置强随机 `API_ACCESS_TOKEN` 与 `FEISHU_VERIFICATION_TOKEN`，再将 `docker-compose.yml` 中的端口改为 `"8000:8000"` 并设置 `ALLOW_LOCAL_DOCKER_NO_AUTH=false`。

---

### 方式二：本地源码启动（`uv` / Python + Node.js）

适合本地二次开发调试（要求 **Python 3.10–3.13**、**Node.js 18+**）：

```bash
# 1. 安装 Python 依赖（推荐使用 uv，也可用 python -m venv + pip install -r requirements.txt）
uv sync

# 2. 复制环境变量模板（默认 DEMO_MODE=true 免 Key 体验；填 Key 并设 DEMO_MODE=false 即切真实模型）
cp .env.example .env

# 3. 编译前端静态产物
cd frontend && npm install && npm run build && cd ..

# 4. 一键启动（同时托管 API 与前端 Web UI）
uv run python run.py
```

> Windows 用户亦可直接双击 [start.bat](start.bat)，macOS / Linux 用户可执行 `bash start.sh`。敏感密钥既可写在 `.env` 中，也可在 Web 端「模型与 Prompt」设置页热填写保存（白名单安全落盘，严禁硬编码进源代码）。

---

## 五、交付物专题文档索引

为满足任务书全部交付与评审维度要求，核心工程沉淀如下：

- 📘 **[交付物 4 · Prompt 工程与 Agent Harness 稳定性设计文档](docs/PROMPT_ENGINEERING.md)**：系统拆解 8 套版本化 Prompt（`v2.1`–`v3.6`）与 36 工具飞书 ReAct 系统提示词的演化思路、防注入隔离、跨行业防通胀评分校准、Critic 自反思回路与高精准异常核实护栏。
- 🛠️ **[交付物 5 · 核心技术挑战与工程解决方案](docs/CHALLENGES_AND_SOLUTIONS.md)**：深度复盘真实开发与实测中攻克的 **9 大工程痛点**（含评分拍马屁通胀、飞书深度解析提速 5.3 倍两阶段原地刷新、国内浏览器 STT 静默失效、题本与 AI 面试脱节及 LLM 抢占必问题优先级、漏洞核实误触防审讯、飞书 WS 与 Card 2.0 栅格/表格排版、多维表格原地维护、中文复杂 PDF 乱序/扫描件、Docker 与企业级安全边界）。
- 🚀 **[飞书企业自建应用 5 分钟真机接入指南](docs/FEISHU_SETUP_GUIDE.md)**：零公网 IP 跑通 WebSocket 长连接、私聊自然语言 Agent、Card 2.0 交互表单与 22 列多维表格一键建表。
- 🎬 **[3 分钟高分演示视频分镜脚本](docs/DEMO_SCRIPT.md)**：完整串联飞书私聊建岗/筛简历/加必问题 → Web 证据链与结构化档案 → 独立语音 AI 初面与漏洞礼貌核实 → 逐字文字稿/飞书视频会议/多维表格闭环。

---

## 六、自动化测试与实测验证

运行全量隔离测试套件（使用独立临时 SQLite，零污染本地库、零外部费用）：

```bash
uv run pytest -v
```

当前共包含 **44 项自动化回归测试**，完整覆盖：
1. **文档解析与结构化档案**：PDF 视觉坐标重排 / Word 表格提取 / 扫描件拦截 / 完整结构化简历字段与分组技能自动补全；
2. **Harness 防幻觉与跨行业防通胀评分**：JSON 清洗与校验自愈、原文精确/4-gram 核验、0–10 全链路分数统一、JD 驱动多学科客观事实审计（CS/AI、理工交叉、硬件、设计、商科等无偏见防拍马屁校准）、五维权重零 LLM 即时重算；
3. **场景一与硬性筛选**：每岗位结构化硬门槛（年限/学历/985·211/技能）持久化与一键淘汰、12 题五段式定制题本 + Critic 自反思、HR/技术自定义必问题 CRUD 且严格优先于 AI 题、并发 SSE + ROI 按需出题、HR 校准数据飞轮；
4. **场景二 AI 模拟面试官与复试反哺闭环**：5 大拟真人设、五段式动态追问 + 真题库 RAG（去重与难度自适应）、HR/技术特别关注点自然融入、高精准 `clear`-only 明显矛盾/常识错误礼貌核实（4 重防误触护栏 + 弹性轮次 `+1`）、一轮推荐复试后自动基于对话表现生成 10 道真人复试推荐题、证据不足拦截与续面、独立候选人免登录门户隐私隔离、16kHz WAV 服务端 ASR 路由、完整面试逐字文字稿导出与云文档渲染；
5. **飞书深度融合、极速出卡与安全门禁**：Card 2.0 加权栅格与表单回调、36 工具自然语言 Agent、并发预解析单飞缓存与两阶段异步出题不覆盖自定义必问题、22 列多维表格原地维护与仅在招岗位同步、Docx 表格降级干净排版、日历忙闲与 VC 视频会议约面、岗位关闭/人才库 90 天过期治理、以及回环绑定 / `API_ACCESS_TOKEN` / `ALLOW_LOCAL_DOCKER_NO_AUTH` 桥接安全门禁 / 回调验签测试。
