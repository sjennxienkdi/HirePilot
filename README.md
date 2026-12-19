# HirePilot AI · 企业级智能招聘与模拟面试 Agent 平台（MVP）

> **从「批量 PDF/Word 简历结构化筛选 + 证据链打分 + 自反思定制出题」到「多性格拟人语音模拟面试 + 实时评估报告」，深度融合飞书（Lark）审批卡片、多维表格与群聊 ChatOps 的全链路自动化 AI 招聘助手。**

---

## 一、项目亮点与开源标杆借鉴

在架构设计前，我们系统调研了开源社区多个高星标杆项目的工程实践，并取其精华进行整合与深化：

| 开源参考方向 | 借鉴的核心设计思想 | 本项目（HirePilot AI）的工程深化 |
| :--- | :--- | :--- |
| **`hule-recruitment` (Horo AI)** | Agent Harness 治理与原文证据链强约束 | 自研 `backend/harness/`：Pydantic V2 强契约 + 校验错误回传自愈重试 + **确定性原文摘录核验算法（Evidence Grounding）** + 代码公式校准总分 + 反偏见护栏 |
| **`CareerLens_AI` / `Interview Forge`** | LangGraph 有状态多 Agent 编排与向量检索 RAG | 构建双 LangGraph `StateGraph`：场景一内置 **Critic 自反思重写闭环（Self-Reflection）**；场景二内置 **回答深度分析 + 防死循环追问策略路由器** |
| **`jobhunter-ai` / `lark-hire-cli`** | 飞书多维表格中枢、审批卡片与 ChatOps 协同 | 完整实现飞书 Interactive Card JSON 2.0 推送、HMAC-SHA256 签名、Bitable 多维表格同步、`/api/feishu/webhook/card` 双向回调审批及 `@HirePilot` 群机器人指令流（同时内置零门槛交互式全真沙盒！） |
| **`interviewstreet/hiring-agent`** | 异构非标简历解析与 RedFlag 风险扫描 | PyMuPDF + pypdf 双引擎 PDF 解析（支持扫描件前置拦截）、Word 段落与表格全提取、高频跳槽/缺量化指标/必备技能缺口自动扫描 |

---

## 二、核心功能全景

### 场景一：智能简历解析与试题生成引擎（必选 · 完整闭环）
1. **批量异构文档解析**：支持一次上传多份 `.pdf` / `.docx` / `.txt` 简历与 JD，自动提取结构化档案并持久化至 **SQLite + 向量数据库（ChromaDB / Crash-Safe SQLite Vector 双引擎）**。
2. **证据链驱动的智能匹配打分（0–100）**：
   - 五维权重体系（核心技能 30% / 项目深度 25% / 工作经验 20% / 教育基础 10% / 加分潜力 15%）；
   - 每个维度强制输出简历原文摘录（`evidence_quote`），由 Harness 层进行确定性逐字/N-gram 核验并展示**原文核验率**；
   - 扫描 RedFlag 风险项，由代码公式确定性计算校准分并输出明确的推进结论（`强烈推荐推进面试` / `建议安排一面` / `待人工复核` / `暂不推进`）。
3. **Critic 自反思定制面试题库（≥10 道，默认 12 道）**：
   - 覆盖技术深挖、项目核验、系统设计、风险排查、业务场景、行为与 STAR 六大维度；
   - 每道题包含**难度阶梯、核心考察点、简历/JD 锚点、高分回答要点、可量化评分标准及追问方向**，并支持一键导出 Markdown 面试官题本；
   - 独立 Critic Agent 对题库进行二次质量审校，若锚定率或评分标准不达标则自动触发 LangGraph 反思回路重写。

### 场景二：AI 模拟面试官 Agent（完整交付 + 多模态语音）
1. **4 大拟人化面试官人设**：严肃技术总监（陈锋）、亲和力 HRBP（林婉）、AI Agent 首席架构师（周明远）、业务产品负责人（沈知行），支持从候选人库一键发起或独立上传 JD + 简历直接开面。
2. **上下文记忆与动态追问（非机械问答）**：每轮候选人作答后，经过 LangGraph `analyze_answer -> route_strategy -> generate_reply` 三阶段决策——当回答模糊、缺乏量化指标或仅泛泛而谈时自动触发 `🔍 深度追问` 或 `⚡ 压力核验`；同一话题连续追问达上限（2次）自动防死循环切题。
3. **多模态语音交互**：接入 **Edge Neural TTS** 为 4 位面试官匹配不同中式拟人音色（带本地音频缓存与浏览器 Web Speech API 无缝降级），配合动态声波头像及浏览器原生麦克风语音识别（STT）。
4. **实时评估报告**：面试结束自动产出五维能力雷达图、岗位匹配复核、沟通能力专评、**附带对话轮次引用的亮点与潜在风险**，以及下一轮面试官定向考察建议。

### 加分项：飞书（Lark）企业招聘深度融合（Open API + 官方 `lark-cli` 套件双轨）
1. **官方 `lark-cli`（`@larksuite/cli`）办公套件闭环**（[lark_cli.py](backend/services/lark_cli.py)）：
   - **一键生成飞书云文档面试题本**（`lark-cli docs +create --doc-format markdown --as user`）：将 5 维证据报告 + 12 道定制题与评分标准直接生成排版精美的飞书云文档，面试官边看题本边记录；
   - **面试官日历忙闲扫描 & 智能约面**（`lark-cli calendar +agenda --as user` → `lark-cli api POST /open-apis/calendar/v4/calendars/primary/events`）：自动避让冲突推荐 60 分钟空档，一键预约带**飞书视频会议 + 云文档题本直链**的正式面试日程；
   - **双身份隔离与安全闸门**：个人日程/文档走 `--as user`，群速报（`im +messages-send`）走 `--as bot`，全面支持 **`--dry-run` 安全预演闸门** 与无 shell 注入风险的 `argv` 执行；自动探测本机 `lark-cli auth status`，授权即跑真飞书、未授权自动降级全真预演沙盒。
2. **交互式审批卡片推送**：支持将简历初筛结果与 AI 面试评估报告按真实飞书 Card JSON 2.0 协议推送至招聘群，携带 `✅ 推进正式面试`、`🗂 放入人才库`、`❌ 暂不合适` 按钮。
3. **双向回调实时改写状态**：实现标准 `POST /api/feishu/webhook/card`（完整支持 `url_verification` 握手与点击回调），点击按钮即刻更新本地 SQLite 招聘状态。
4. **飞书多维表格（Bitable）同步**：封装飞书 Open API v3 `tenant_access_token` 与 `bitable/v1` 写入/更新接口。
5. **群聊 ChatOps 机器人**：实现 `POST /api/feishu/webhook/event`，支持 `@HirePilot /统计`、`@HirePilot /高分候选人`、`@HirePilot /推进 <姓名>`、`@HirePilot /淘汰 <姓名>`。

---

## 三、系统整体架构与调用链路

### 3.1 分层系统架构图

```mermaid
flowchart TB
    subgraph Client["前端交互层 (React 18 + TypeScript + Tailwind + Recharts)"]
        UI1["总览工作台 & 语义人才检索"]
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
        G1["Scenario 1 StateGraph\nParse -> VectorRAG -> Match -> GenQ <-> CriticReflect"]
        G2["Scenario 2 StateGraph\nAnalyzeAnswer -> StrategyRouter -> PersonaReply -> Report"]
    end

    subgraph Infra["模型与双库持久化底座"]
        LLM["OpenAI协议多模型网关\nOpenAI / DeepSeek / Qwen / Kimi / Ollama / Demo模式"]
        DB["SQLite (SQLAlchemy ORM)\n岗位 · 候选人 · 面试记录 · 飞书审计日志"]
        VDB["向量数据库 (ChromaDB / Crash-Safe SQLite Vector)\n384d中英双语向量 + 语义切片RAG"]
        FS["飞书开放平台\n群机器人Webhook · Bitable API · 事件回调"]
    end

    Client --> API
    R1 --> G1
    R2 --> G1
    R2 --> G2
    G1 <--> H
    G2 <--> H
    H <--> LLM
    G1 <--> VDB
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
    participant VDB as 向量库 (RAG)
    participant FS as 飞书 (卡片/Bitable)

    HR->>Web: 上传 JD + 批量 PDF/Word 简历
    Web->>API: POST /api/screening/upload
    API->>API: PyMuPDF/python-docx 清洗提取 + 扫描件防护
    API->>LG: 执行 Screening StateGraph
    LG->>VDB: 简历切片向量化入库 + 召回 Top-5 相关证据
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
│   │   ├── config.py                # .env 强类型配置与运行期安全热更新（零硬编码密钥）
│   │   ├── database.py              # SQLite + SQLAlchemy 会话管理
│   │   ├── document_parser.py       # PDF (PyMuPDF+pypdf双引擎) / DOCX (含表格) / TXT 解析器
│   │   └── vector_store.py          # ChromaDB + ABI安全探针 + SQLite持久化向量双引擎
│   ├── models/
│   │   ├── orm.py                   # JobDescription / Candidate / InterviewSession / FeishuEventLog
│   │   └── schemas.py               # 严格 Pydantic V2 契约模型（含字段范围与长度强校验）
│   ├── prompts/
│   │   └── templates.py             # 8个版本化 Prompt 模板 + 4大面试官人设注册表
│   ├── harness/
│   │   ├── llm_gateway.py           # 多模型网关、JSON 清洗、Schema 校验失败自愈重试引擎
│   │   └── grounding.py             # 原文证据链逐字核验算法、确定性算分校准与反偏见护栏
│   ├── agents/
│   │   ├── screening_graph.py       # 场景一 LangGraph StateGraph（含 Critic 自反思回路）
│   │   ├── interview_graph.py       # 场景二 LangGraph StateGraph（含动态追问策略路由）
│   │   └── local_intelligence.py    # 零配置内容感知型本地分析器（Demo 模式与降级兜底）
│   └── services/
│       ├── feishu.py                # 飞书交互卡片构造、签名推送、Bitable 同步、回调与 ChatOps
│       ├── tts.py                   # Edge Neural TTS 拟人语音合成与磁盘缓存
│       └── sample_data.py           # 真实中文 PDF / Word 演示简历与 JD 生成器
├── frontend/                        # React 18 + TypeScript + Vite + Tailwind CSS + Recharts
│   └── src/
│       ├── views/                   # DashboardView / ScreeningView / InterviewView / FeishuHubView / SettingsView
│       └── components/              # ScoreRing / VerificationBadge / PipelineStatusPill / CompetencyRadar
├── sample_data/                     # 预生成的真实中文 PDF/DOCX 演示简历与 JD 文件
├── tests/
│   └── test_hirepilot.py            # 自动化端到端 Pytest 测试套件
├── docs/
│   ├── PROMPT_ENGINEERING.md        # Prompt 设计思路、防幻觉与稳定性专题文档
│   ├── CHALLENGES_AND_SOLUTIONS.md  # 开发过程中遇到的核心技术挑战与工程解决方案
│   └── DEMO_SCRIPT.md               # 3–5 分钟演示视频录制脚本
├── .env.example                     # 环境变量配置模板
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

### 接入企业真实飞书（可选，推荐 `lark-cli` 极速接入）
- **方式一（推荐 · 2 分钟跑通云文档/日历/群消息）**：
  ```bash
  npm install -g @larksuite/cli
  lark-cli config init --new
  lark-cli auth login --recommend
  ```
  完成后在 Web 端「飞书协同中心」点击「探测 CLI 与同步状态」，关闭 `--dry-run` 开关即可真实操作飞书云文档、日历和群消息。
- **方式二（企业自建应用 Webhook & 多维表格直连）**：在 `.env` 或「模型与 Prompt」设置页填入 `FEISHU_WEBHOOK_URL`、`FEISHU_APP_ID` / `FEISHU_APP_SECRET` / `FEISHU_BITABLE_APP_TOKEN` / `FEISHU_BITABLE_TABLE_ID`，并在飞书开放平台配置卡片回调 `/api/feishu/webhook/card` 与事件订阅 `/api/feishu/webhook/event`。

---

## 六、Prompt 设计思路与技术挑战文档索引

为满足交付物深度评审要求，我们将核心工程思考沉淀在独立专题文档中：
- 📘 **[Prompt 设计思路与防幻觉 Harness 体系](docs/PROMPT_ENGINEERING.md)**：详解 XML 边界防注入、强 Schema 自愈、原文逐字证据核验、Critic 自反思重写及多轮面试动态追问路由。
- 🛠️ **[核心技术挑战与工程解决方案](docs/CHALLENGES_AND_SOLUTIONS.md)**：复盘开发中解决的 5 大真实工程难题（结构化格式崩溃、大模型评分幻觉、非标中文 PDF/Word 解析、Windows 下 ChromaDB Rust/NumPy ABI 崩溃自动隔离降级、飞书 3 秒回调超时与无凭证演示闭环）。
- 🎬 **[3–5 分钟演示视频录制脚本](docs/DEMO_SCRIPT.md)**：可直接照读的分镜脚本，完整覆盖输入、处理、自反思追踪、语音追问面试与飞书审批闭环。

---

## 七、运行自动化测试

```bash
uv run pytest -v
```
测试覆盖文档解析与异常拦截、Harness JSON 清洗与原文证据核验、场景一批量筛选与 Critic 反思闭环、向量语义检索、场景二模糊回答触发动态追问与实时报告、飞书 `challenge` 握手与审批卡片回调持久化。
