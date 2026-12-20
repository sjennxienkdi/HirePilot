# HirePilot AI · 企业级智能招聘与模拟面试 Agent 平台（MVP）

> **从「批量 PDF/Word 简历结构化筛选 + 证据链打分 + 自反思定制出题」到「多性格拟人语音模拟面试 + 实时评估报告」，深度融合飞书（Lark）审批卡片、多维表格与群聊 ChatOps 的全链路自动化 AI 招聘助手。**

---

## 一、项目亮点与开源标杆借鉴

在架构设计前，我们系统调研了开源社区多个高星标杆项目的工程实践，并取其精华进行整合与深化：

| 开源参考方向 | 借鉴的核心设计思想 | 本项目（HirePilot AI）的工程深化 |
| :--- | :--- | :--- |
| **`hule-recruitment` (Horo AI)** | Agent Harness 治理与原文证据链强约束 | 自研 `backend/harness/`：Pydantic V2 强契约 + 校验错误回传自愈重试 + **确定性原文摘录核验算法（Evidence Grounding）** + 代码公式校准总分 + 反偏见护栏 |
| **`CareerLens_AI` / `Interview Forge`** | LangGraph 有状态多 Agent 编排与结构化人才检索 | 构建双 LangGraph `StateGraph`：场景一内置 **Critic 自反思重写闭环（Self-Reflection）**；针对简历天然高度结构化的特点，采用 **SQLite 关系型结构化人才库 + NL2Filter 自然语言转硬条件过滤 + 分字段加权精确匹配**，消除纯向量库模糊噪音与双库同步负担 |
| **`jobhunter-ai` / `lark-hire-cli`** | 飞书多维表格中枢、审批卡片与 ChatOps 协同 | 完整实现飞书 Interactive Card JSON 2.0 推送、HMAC-SHA256 签名、Bitable 多维表格同步、`/api/feishu/webhook/card` 双向回调审批及 `@HirePilot` 群机器人指令流（同时内置零门槛交互式全真沙盒！） |
| **`interviewstreet/hiring-agent`** | 异构非标简历解析与 RedFlag 风险扫描 | PyMuPDF + pypdf 双引擎 PDF 解析（支持扫描件前置拦截）、Word 段落与表格全提取、高频跳槽/缺量化指标/必备技能缺口自动扫描 |

---

## 二、核心功能全景

### 场景一：智能简历解析与试题生成引擎（必选 · 完整闭环 + 自进化飞轮 + ROI 提速）
1. **并发 SSE 批量文档解析、原文/原件核查与精准人才库**：支持一次上传多份 `.pdf` / `.docx` / `.txt` 简历与 JD，支持 JD 完整生命周期管理（新建 / 编辑 / 删除）及候选人原文全文搜索高亮与原版 PDF 在线预览；内置**可控核聚变研发中心（研发线与职能线）AI Agent 效能岗**及 4 个企业对照示范 JD（共 5 岗位 JD + 7 份脱敏简历）；`/api/screening/upload-stream` 采用**线程池并发 + 队列 SSE** 实时推送各文件阶段进度，支持**按需/仅高潜自动出题的 ROI 提速策略**（低分简历可先跳过高耗时出题，后续随时一键补生成）；AI 提取结构化字段单一事实源持久化至 **SQLite 关系数据库**，按归一化身份（邮箱/手机/姓名）跨文件跨岗位精准去重，支持搜索/状态筛选与批量流转。
2. **证据链驱动的智能匹配打分与权重即时重算（对外统一 0–10 分制，内部保留 0–100 校准精度）**：
   - 五维权重体系（核心技能 30% / 项目深度 25% / 工作经验 20% / 教育基础 10% / 加分潜力 15%），支持 HR 按岗位标准手动确认权重，**保存或恢复权重后以零 LLM 消耗的确定性公式即时重算本岗位已有候选人总分与排序（<50ms）**；Web 界面、API、Markdown 题本、综合录用评审单、飞书审批卡片、多维表格与飞书云文档全链路口径严格一致（如 `8.5 / 10`）；
   - 对 Live LLM 提取的复合技能短语（如 `多智能体编排（LangGraph / Function Calling / MCP）`）做原子词自动拆解匹配；每个维度强制输出简历原文摘录（`evidence_quote`），由 Harness 层做确定性逐字/N-gram 核验并自动对齐摘要文本与校准总分；
   - 扫描 RedFlag 风险项（区分原文矛盾型与缺失型风险，避免重复扣分），确定性输出推进结论，支持 **多候选人横向对比矩阵（Side-by-Side PK）**、**一页纸《综合录用评审单》导出**，以及所有删除操作的**二次确认安全防护与级联清理**。
3. **Critic 自反思定制面试题库（≥10 道，默认 12 道，支持按需补生成）**：
   - 覆盖技术深挖、项目核验、系统设计、风险排查、业务场景、行为与 STAR 六大维度；
   - 每道题包含**难度阶梯、核心考察点、简历/JD 锚点、高分回答要点、可量化评分标准及追问方向**，支持鉴权安全导出规范命名的 Markdown 面试官题本；
   - 独立 Critic Agent 对题库进行二次质量审校，若锚定率或评分标准不达标则自动触发 LangGraph 反思回路重写。
4. **HR 人类反馈校准飞轮（Self-Improving Calibration Flywheel · 筛选与模拟面试双联动）**（[flywheel.py](backend/services/flywheel.py)）：
   - HR 可对任意候选人提交人工校准分、复核结论与团队用人偏好理由，并对每道面试题执行 `👍 好题沉淀 / 👎 避坑` 标注；
   - 系统自动统计 AI–HR 一致率，提炼岗位级脱敏偏好记忆并同步注入**后续初筛打分、定制出题及场景二 AI 模拟面试官追问上下文**（Harness Trace 追踪 `flywheel_calibration_memory` 与 `flywheel_interview_memory` 节点）。

### 场景二：AI 模拟面试官 Agent（完整交付 + 核聚变科研人设 + 多模态语音）
1. **5 大拟人化面试官人设**：严肃技术总监（陈锋）、亲和力 HRBP（林婉）、AI Agent 首席架构师（周明远）、业务产品负责人（沈知行）及**核聚变研发线负责人（周承宇）**，支持从候选人库一键发起或独立上传 JD + 简历直接开面，自动融合本岗位飞轮偏好记忆。
2. **上下文记忆与动态追问（非机械问答）**：每轮候选人作答后，经过 LangGraph `analyze_answer -> route_strategy -> generate_reply` 三阶段决策——当回答模糊、缺乏量化指标或前后口径矛盾时自动触发 `🔍 深度追问` 或 `⚡ 压力核验`；同一话题连续追问达上限（2次）自动防死循环切题。
3. **多模态语音交互**：接入 **Edge Neural TTS** 为 5 位面试官匹配拟人音色（带本地音频缓存与浏览器 Web Speech API 无缝降级），配合动态声波头像及浏览器原生麦克风语音识别（STT）。
4. **证据覆盖度护栏、可续面与实时评估报告**：有效实质问答不足 3 轮时，护栏自动拦截误导性总分并提示「证据不足 · 暂不评分」，同时支持 HR 一键**「继续补充问答」**恢复对话补足轮次；完整评估报告包含五维能力雷达图、岗位匹配复核、沟通能力专评、**附带对话轮次引用的亮点与潜在风险**，以及下一轮面试官定向考察建议。

### 核心主线 / 加分项：飞书（Lark）企业招聘深度融合（自建应用 WebSocket 长连接 + Open API + 官方 `lark-cli` 双轨）
1. **企业自建应用 + 官方 `lark-oapi` WebSocket 长连接（零公网 IP 实时双向通信）**（[feishu_ws.py](backend/services/feishu_ws.py) / [feishu.py](backend/services/feishu.py)）：
   - **群内直接丢简历自动初筛**：HR 直接将 `.pdf` / `.docx` 简历文件拖入飞书招聘群或私聊机器人，后端自动经 `im/v1/messages/{id}/resources/{file_key}` 下载并执行完整 LangGraph 初筛 + 证据链打分 + 12 道自反思出题，秒级在群里回复可点击的 **Card JSON 2.0** 审批卡片；
   - **Card JSON 2.0 真实双向审批 + 原地刷新卡片**：通过自建应用机器人（`im/v1/messages`）推送标准 `schema: "2.0"` 审批卡片；点击 `✅ 推进正式面试` / `🗂 放入人才库` / `❌ 暂不合适` / `📄 生成云文档题本` 在 3 秒 SLA 内同步回写 `toast` 与刷新后的已审批卡片，同时后台异步自动同步多维表格、生成组织可编辑的飞书云文档面试题本并回写卡片直链；
   - **飞书云文档 Open API（`docx/v1`）与多维表格一键建表**：无需公网域名与 CLI 长度限制，直接调用 `docx/v1` + `drive/v1/permissions` 创建组织可编辑云文档并持久化 `feishu_doc_url`；支持一键自动新建或校验补齐全部 14 列飞书多维表格标准字段，以及一键拉取机器人所在群聊列表；
   - **真实群聊 ChatOps 双向回复**：`@HirePilot /统计`、`/高分候选人`、`/岗位列表`、`/切换岗位 <关键词>`、`/搜人 <NL2Filter自然语言>`、`/题本 <姓名>`、`/推进`、`/淘汰` 均支持 `<at>` 清洗、`event_id` 幂等去重与真实 `im/v1/messages/{id}/reply` 群回复（详细 5 分钟接入见 [飞书真机接入指南](docs/FEISHU_SETUP_GUIDE.md)）。
2. **官方 `lark-cli`（`@larksuite/cli`）个人身份套件联动**（[lark_cli.py](backend/services/lark_cli.py)）：
   - **一键生成飞书云文档面试题本**（`lark-cli docs +create --doc-format markdown --as user`）：将 5 维证据报告（0–10 分制）+ 12 道定制题与评分标准直接生成排版精美的飞书云文档，面试官边看题本边记录；
   - **真实日历忙闲解析 & 缓冲冲突校验约面**（`lark-cli calendar +agenda --as user` → `lark-cli api POST /open-apis/calendar/v4/calendars/primary/events`）：将真实 CLI 返回日程解析为统一 `Asia/Shanghai` 时区区间，按前后 **15 分钟缓冲时间** 计算无冲突空档；界面明确区分「真实飞书日历」与「演示样例日程（Dry-Run）」数据源；预约前严格校验时间合法性、未来时间约束与缓冲冲突（冲突返回 HTTP `409`）；
   - **严格结果语义、真实 ID 解析与幂等保护**：Dry-Run 只生成预演草案与 `dry_run` 审计日志，**绝不修改候选人状态、不虚构事件 ID**；Live 模式下非零退出码、超时、未授权或未解析到真实 `event_id` 一律返回失败（HTTP `401/502/503/504`）并写入 `failed` 审计日志，**仅在真实创建成功并取得真实 `event_id` 后才推进候选人状态**；支持 `idempotency_key` 幂等键防超时重试重复建会；
   - **服务端安全边界与权限控制**（[security.py](backend/core/security.py)）：默认仅绑定本机回环 `127.0.0.1`；支持 `API_ACCESS_TOKEN`（`Authorization: Bearer` / `X-API-Key`）保护设置、候选人与 CLI 接口；真实 CLI 写入由服务端环境变量 `ENABLE_LIVE_FEISHU_CLI_WRITES`（默认 `false`）强制锁定，前端无法单方面绕过。
2. **交互式审批卡片推送**：支持将简历初筛结果与 AI 面试评估报告按真实飞书 Card JSON 2.0 协议推送至招聘群，携带 `✅ 推进正式面试`、`🗂 放入人才库`、`❌ 暂不合适` 按钮。
3. **双向回调来源校验与状态改写**：实现标准 `POST /api/feishu/webhook/card`（完整支持 `url_verification` 握手与点击回调）与 `POST /api/feishu/webhook/event`，强制校验 `FEISHU_VERIFICATION_TOKEN`（兼容 v1 `token` 与 v2 `header.token`），非回环暴露且未配置 Token 时默认 Fail-Closed 拒绝；前端沙盒演练走独立的鉴权接口 `/api/feishu/sandbox/card-action`。
4. **飞书多维表格（Bitable）同步**：封装飞书 Open API v3 `tenant_access_token` 与 `bitable/v1` 写入/更新接口（同步 `0–10` 统一口径分数）。
5. **群聊 ChatOps 机器人**：支持 `@HirePilot /统计`、`@HirePilot /高分候选人`、`@HirePilot /推进 <姓名>`、`@HirePilot /淘汰 <姓名>`。

---

## 三、系统整体架构与调用链路

### 3.1 分层系统架构图

```mermaid
flowchart TB
    subgraph Client["前端交互层 (React 18 + TypeScript + Tailwind + Recharts)"]
        UI1["总览工作台 & 结构化人才库精准检索 (NL2Filter)"]
        UI2["场景一: 简历批量筛选 & 12道定制题库"]
        UI3["场景二: AI模拟面试间 (语音STT/TTS + 实时报告)"]
        UI4["加分项: 飞书审批卡片预览 / Bitable / ChatOps"]
        UI5["设置中心 & 版本化Prompt浏览器"]
    end

    subgraph API["FastAPI 服务网关层 (backend/main.py)"]
        R1["文档解析引擎 (PyMuPDF + pypdf + python-docx)"]
        R2["REST APIs & SPA静态托管"]
        R3["飞书双向集成服务 (Webhook / Bitable / Callback)"]
        R4["Edge Neural TTS 语音合成 + 缓存"]
    end

    subgraph Orchestration["LangGraph 多智能体编排与 Harness 治理层"]
        H["Harness Governance Engine\nPydantic V2强契约 · 错误回传自愈重试\n原文证据链核验 · 确定性算分校准"]
        G1["Scenario 1 StateGraph\nParse -> StructuredRecall -> Match -> GenQ <-> CriticReflect"]
        G2["Scenario 2 StateGraph\nAnalyzeAnswer -> StrategyRouter -> PersonaReply -> Report"]
    end

    subgraph Infra["模型与单一事实源关系数据库底座"]
        LLM["OpenAI协议多模型网关\nOpenAI / DeepSeek / Qwen / Kimi / Ollama / Demo模式"]
        DB["SQLite (SQLAlchemy ORM · 单一事实源)\n结构化简历档案 · 多维过滤与NL2Filter索引 · 面试记录 · 飞书幂等审计日志"]
        FS["飞书开放平台\n官方 lark-cli · 群机器人Webhook · Bitable API · 回调验签"]
    end

    Client --> API
    R1 --> G1
    R2 --> G1
    R2 --> G2
    G1 <--> H
    G2 <--> H
    H <--> LLM
    G1 <--> DB
    API <--> DB
    R3 <--> FS
```

### 3.2 场景一 & 场景二核心 Agent 调用链路

```mermaid
sequenceDiagram
    actor HR as HR / 面试官
    participant Web as React Web UI
    participant API as FastAPI 后端
    participant LG as LangGraph + Harness
    participant DB as SQLite 结构化索引
    participant FS as 飞书 (卡片/Bitable)

    HR->>Web: 上传 JD + 批量 PDF/Word 简历
    Web->>API: POST /api/screening/upload
    API->>API: PyMuPDF/python-docx 清洗提取 + 扫描件防护
    API->>LG: 执行 Screening StateGraph
    LG->>DB: 解析结构化档案 + 按 JD 技能/领域精准召回 Top-5 项目履历证据
    LG->>LG: 5维证据打分 + Harness 原文逐字核验 + 确定性校准总分
    LG->>LG: 生成 12 道定制面试题 -> Critic 反思审校 -> 必要时自动重写
    LG-->>API: 返回结构化档案 + 校准报告 + 题库 + Telemetry追踪
    API-->>Web: 渲染候选人排序榜、雷达图、高亮原文证据与题库
    HR->>Web: 点击「推送飞书审批卡片」
    Web->>API: POST /api/feishu/push-screening
    API->>FS: 推送交互式审批卡片 + 同步多维表格
    FS-->>API: 点击「推进正式面试」触发 POST /api/feishu/webhook/card
    API-->>Web: 实时更新候选人状态为「已推进正式面试」
```

---

## 四、目录与模块划分

```text
HirePilot-AI/
├── backend/
│   ├── main.py                      # FastAPI 主入口、全部 REST API 与前端 SPA 托管
│   ├── core/
│   │   ├── config.py                # .env 强类型配置与安全策略边界（默认 127.0.0.1，零硬编码密钥）
│   │   ├── security.py              # API 鉴权、飞书回调 Verification Token 校验与服务端 Live 写入闸门
│   │   ├── database.py              # SQLite + SQLAlchemy 会话管理与增量 schema 迁移
│   │   ├── document_parser.py       # PDF (PyMuPDF+pypdf双引擎+OCR) / DOCX (含表格) / TXT 解析器
│   │   └── talent_index.py          # SQLite 结构化人才库多维筛选、NL2Filter 解析与分字段精准召回引擎
│   ├── models/
│   │   ├── orm.py                   # JobDescription / Candidate / InterviewSession / FeishuEventLog(含幂等键)
│   │   └── schemas.py               # 严格 Pydantic V2 契约模型（对外统一 0–10 评分与长度强校验）
│   ├── prompts/
│   │   └── templates.py             # 8个版本化 Prompt 模板 + 5大面试官人设注册表（含核聚变研发线负责人）
│   ├── harness/
│   │   ├── llm_gateway.py           # 多模型网关、JSON 清洗、Schema 校验失败自愈重试引擎
│   │   └── grounding.py             # 原文证据链逐字核验算法、确定性算分校准（0–100内算/0–10对外）与反偏见护栏
│   ├── agents/
│   │   ├── screening_graph.py       # 场景一 LangGraph StateGraph（含 Critic 自反思回路）
│   │   ├── interview_graph.py       # 场景二 LangGraph StateGraph（含动态追问策略路由）
│   │   └── local_intelligence.py    # 零配置内容感知型本地分析器（Demo 模式与降级兜底）
│   └── services/
│       ├── feishu.py                # 飞书 Card JSON 2.0、应用机器人 IM、Docx 云文档、Bitable 自动建表与 ChatOps
│       ├── feishu_ws.py             # 飞书官方 lark-oapi WebSocket 长连接与群内丢简历自动初筛引擎
│       ├── flywheel.py              # HR 人类反馈校准飞轮（评分校准、题库赞/踩与跨场景记忆注入）
│       ├── lark_cli.py              # 官方 lark-cli 适配器（真实日历解析、缓冲冲突、幂等预约、云文档与群速报）
│       ├── tts.py                   # Edge Neural TTS 拟人语音合成与磁盘缓存
│       └── sample_data.py           # 5个企业 JD 与 7份脱敏中文 PDF/DOCX 演示简历生成器
├── frontend/                        # React 18 + TypeScript + Vite（分包构建）+ Tailwind CSS + Recharts
│   └── src/
│       ├── views/                   # DashboardView / ScreeningView / InterviewView / FeishuHubView / SettingsView
│       └── components/              # ScoreRing(0-10) / VerificationBadge / PipelineStatusPill / CompetencyRadar
├── sample_data/                     # 预生成的真实中文 PDF/DOCX 演示简历与 JD 文件
├── tests/
│   └── test_hirepilot.py            # 自动化端到端 + 安全门禁 + Mock CLI + 0-10 一致性测试套件
├── docs/
│   ├── PROMPT_ENGINEERING.md        # Prompt 设计思路、防幻觉与稳定性专题文档
│   ├── CHALLENGES_AND_SOLUTIONS.md  # 开发过程中遇到的核心技术挑战与工程解决方案
│   └── DEMO_SCRIPT.md               # 3–5 分钟演示视频录制脚本
├── .env.example                     # 环境变量配置模板（含安全边界配置）
├── pyproject.toml / uv.lock         # uv 环境与锁定依赖声明
├── requirements.txt                 # Python 依赖清单
├── run.py                           # 一键启动脚本
├── start.bat / start.sh             # Windows / macOS-Linux 一键启动脚本
└── README.md
```

---

## 五、快速开始（一键启动）

### 环境要求
- **Python 3.10–3.13** + **[uv](https://docs.astral.sh/uv/)**（推荐用于极速可复现虚拟环境管理）
- **Node.js 18+**（用于构建前端源码）

### 方式一：使用 uv 一键启动（推荐）

```bash
# 1. 克隆仓库并进入目录
git clone <your-repo-url>
cd HirePilot-AI

# 2. 使用 uv 自动创建 .venv 并精确锁定同步全部依赖
uv sync

# 3. 复制环境变量模板（默认开启免 Key 高保真演示模式，填入 API Key 并设 DEMO_MODE=false 即切真实模型）
cp .env.example .env

# 4. 构建前端静态资源（首次运行）
cd frontend && npm install && npm run build && cd ..

# 5. 一条命令启动完整系统（API + Web UI）
uv run python run.py
```

> Windows 用户可直接双击运行 `start.bat`；macOS / Linux 用户可执行 `bash start.sh`（自动执行 `uv sync` 与前端构建）。

启动后访问：
- **Web 交互界面**：`http://127.0.0.1:8000`
- **Swagger API 文档**：`http://127.0.0.1:8000/docs`

### 切换为真实大模型（OpenAI / DeepSeek / 通义千问 Qwen / Kimi / Ollama）

有两种安全方式（敏感密钥绝不硬编码）：
1. **通过 `.env` 文件**（推荐用于部署）：将 `DEMO_MODE=false`，填入对应厂商的 `LLM_PROVIDER`、`LLM_BASE_URL`、`LLM_MODEL` 与 `LLM_API_KEY` 后重启 `python run.py`。
2. **通过 Web UI「模型与 Prompt」设置页**：一键选择厂商预设、输入 API Key、关闭「免 Key 演示模式」并点击「测试模型连通性」，即时热切换生效。

### 接入企业真实飞书与安全配置（可选，推荐 `lark-cli` 极速接入）
- **默认安全策略**：应用默认仅监听 `APP_HOST=127.0.0.1` 且服务端锁定 `ENABLE_LIVE_FEISHU_CLI_WRITES=false`（仅允许 `--dry-run` 预演）。如需开放局域网/公网访问，**必须在 `.env` 中配置 `API_ACCESS_TOKEN` 与 `FEISHU_VERIFICATION_TOKEN`**。
- **方式一（官方 `lark-cli` · 跑通真实云文档 / 日历 / 群消息）**：
  ```bash
  npm install -g @larksuite/cli
  lark-cli config init --new
  lark-cli auth login --recommend
  lark-cli auth status
  ```
  并在 `.env` 显式设置 `ENABLE_LIVE_FEISHU_CLI_WRITES=true` 重启后端后，在 Web 端「飞书协同中心」取消勾选 `--dry-run` 即可执行真实飞书套件写入。
- **方式二（企业自建应用 Webhook & 多维表格直连）**：在 `.env` 或「模型与 Prompt」设置页填入 `FEISHU_WEBHOOK_URL`、`FEISHU_APP_ID` / `FEISHU_APP_SECRET` / `FEISHU_BITABLE_APP_TOKEN` / `FEISHU_BITABLE_TABLE_ID` 与 `FEISHU_VERIFICATION_TOKEN`，并在飞书开放平台配置卡片回调 `/api/feishu/webhook/card` 与事件订阅 `/api/feishu/webhook/event`。

---

## 六、Prompt 设计思路与技术挑战文档索引

为满足交付物深度评审要求，我们将核心工程思考沉淀在独立专题文档中：
- 📘 **[Prompt 设计思路与防幻觉 Harness 体系](docs/PROMPT_ENGINEERING.md)**：详解 XML 边界防注入、强 Schema 自愈、原文逐字证据核验、Critic 自反思重写及多轮面试动态追问路由。
- 🚀 **[飞书企业自建应用 5 分钟真机接入指南](docs/FEISHU_SETUP_GUIDE.md)**：零公网 IP 跑通 WebSocket 长连接、群内丢简历自动初筛、Card 2.0 双向审批回写、多维表格一键自动建表与云文档题本直链。
- 🛠️ **[核心技术挑战与工程解决方案](docs/CHALLENGES_AND_SOLUTIONS.md)**：复盘开发中解决的 6 大真实工程难题（结构化格式崩溃、评分幻觉与口径统一、非标中文 PDF/Word 与扫描件解析、Windows ChromaDB ABI 崩溃隔离降级、飞书 3 秒回调 SLA、`lark-cli` 安全边界/真实日历缓冲冲突与幂等预约）。
- 🎬 **[3–5 分钟演示视频录制脚本](docs/DEMO_SCRIPT.md)**：可直接照读的分镜脚本，完整覆盖输入、处理、自反思追踪、语音追问面试与飞书 Demo/Live 协同闭环（提交前需由开发者按脚本录制 ≥ 2–3 分钟实际操作视频）。

---

## 七、自动化测试与验证边界说明

```bash
uv run pytest -v
```

- **已通过自动化测试验证的能力（全隔离临时 SQLite 数据库，零污染生产库）**：
  1. 真实 PDF/DOCX 文档解析、水印/拉宽标签清洗与非法/空文件防护；
  2. Harness JSON 清洗、原文证据链逐字核验、Live LLM 复合技能拆解匹配、摘要与校准总分口径强对齐；
  3. 场景一（含可控核聚变研发中心在内的 5 份企业 JD + 7 份脱敏简历、跨岗位错配拦截、≥10 道定制题、Critic 自反思、SSE 流式筛选与 RFC 5987 题本导出）与场景二（多轮动态追问、敷衍回答亮点拦截护栏 + `0–10` 实时评估报告）完整闭环；
  4. HR 校准数据飞轮端到端闭环：评分校准、好题赞/踩、`<org_calibration_memory>` 岗位隔离与脱敏注入追踪、重复反馈去重，以及 HR 手动确认五维权重；
  5. P0 安全门禁：`127.0.0.1` 默认绑定、`API_ACCESS_TOKEN` 鉴权、服务端 `ENABLE_LIVE_FEISHU_CLI_WRITES` 403 拦截、`FEISHU_VERIFICATION_TOKEN` v1/v2 校验与非回环 Fail-Closed；
  6. P1 真实日历解析与校验：Mock CLI 返回 JSON/文本日程 → 统一 `Asia/Shanghai` 时区解析 → 15 分钟前后缓冲算空档 → 过去时间/非法区间（400）与缓冲冲突（409）拦截；
  7. P1 CLI 执行结果、幂等性与跨界面 `0–10` 分数一致性及飞书 ChatOps 多岗消歧；
  8. P0–P2 全量 HR 体验升级回归（共 19 项自动化测试）：UTC 时区一致性、跨文件名按人去重、五维权重零 LLM 即时重算、候选人/JD 安全删除级联清理、并发 SSE + ROI 按需出题、简历原文与原件预览接口、批量流转、核聚变研发线负责人第 5 人设、飞轮反向注入模拟面试、证据不足续面与一页纸《综合录用评审单》导出。
- **需在授权飞书环境补充真机验收的能力**：
  - 当前开发测试机未安装并登录 `@larksuite/cli`，因此 `lark-cli` 的真实子进程成功/失败/超时/日历解析链路均通过 **Mock 单元测试** 验证；生产上线或需要展示 Live 飞书写入前，需在已执行 `lark-cli auth login` 且开启 `ENABLE_LIVE_FEISHU_CLI_WRITES=true` 的环境中做一次真实飞书云文档、日历约面与群消息端到端验收。
