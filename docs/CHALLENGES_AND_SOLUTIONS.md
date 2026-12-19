# 核心技术挑战与工程解决方案

本文档记录 HirePilot AI 在架构设计、开发实现与跨平台验证过程中遇到的 **5 大真实工程挑战** 及其落地解决方案。

---

## 挑战一：大模型结构化输出偶发格式错乱与字段越界

- **现象与根因**：在批量筛选简历和生成 ≥10 道嵌套结构化试题时，不同模型厂商（OpenAI / DeepSeek / Qwen / Kimi / Ollama 本地小模型）偶发返回 Markdown 代码块包裹、尾逗号、缺少必填字段、或试题条数少于 10 条，直接反序列化会导致整个批处理链路崩溃。
- **解决方案**：
  1. 在 `backend/models/schemas.py` 中用 **Pydantic V2** 定义强类型数据契约（包含 `ge=0, le=100`、`min_length=10`、`Literal` 枚举及自定义 `@field_validator`）；
  2. 在 `backend/harness/llm_gateway.py` 构建 `HarnessLLMGateway`：正则清洗 Markdown 围栏并精准截取最外层 JSON；一旦发生 `JSONDecodeError` 或 `ValidationError`，自动将精确错误堆栈封装成修复指令回传模型进行**自愈重试（最多 3 次）**；
  3. 超过重试上限或上游 API 断网时，自动触发安全降级兜底并在 `HarnessStepTrace` 记录遥测状态，确保业务流程永不雪崩。

---

## 挑战二：简历筛选中的「评分幻觉」与「总分算术漂移」

- **现象与根因**：LLM 评估简历时容易产生两类隐蔽幻觉：（1）把 JD 里的技能误当成候选人具备的技能，凭空写出看似合理的夸奖；（2）给出的 5 个分项得分加权仅 72 分，却在总分字段拍脑袋填了 85 分，导致不同候选人横向排序失真。
- **解决方案**：
  1. **原文证据链逐字核验（Evidence Grounding）**：在 `backend/harness/grounding.py` 实现确定性核验算法 `verify_quote_against_source()`，对每个维度强制要求模型摘录简历原文片段，再通过归一化精确子串 + 4-gram 覆盖率算法验证其真实存在性，实时计算 `grounding_rate` 并在 UI 上标注「原文精确核验 / 语义部分匹配 / 待人工复核」；
  2. **确定性加权算分校准（Score Calibrator）**：总分不由 LLM 直接给出，而是由代码按固定 5 维权重公式 + 8% 向量语义相似度锚点 - 风险等级扣分（上限 -12 分）确定性计算，同时对未核验的高分项进行保守阻尼校正，彻底消除算术漂移。

---

## 挑战三：Windows + NumPy 2.5 环境下 ChromaDB 原生 Rust 绑定崩溃与离线 Embedding 阻塞

- **现象与根因**：
  1. ChromaDB 默认的 `DefaultEmbeddingFunction` 首次运行会尝试从 HuggingFace 下载 ~80MB 的 ONNX 模型，在企业内网或国内弱网环境下极易超时卡死；
  2. 在本项目实测验证（Windows + Python 3.12 + `chromadb 1.5.9` + `numpy 2.5.4`）中，我们捕获到一个真实底层坑：调用 ChromaDB Rust 扩展 `RustBindingsAPI._upsert` 时会触发 **OS 级 `Windows fatal exception: access violation (0xC0000005)`**（Python `try/except` 无法捕获，直接导致服务进程退出！）。
- **解决方案**：
  1. **零下载中英双语混合 Embedding**：在 `backend/core/vector_store.py` 实现 `embed_texts()`——当 `.env` 配置了真实 Embedding API 时优先调用 API；未配置或离线时自动启用确定性 **384 维中英双语特征哈希向量**（融合中文 1/2/3-gram、英文词元及招聘领域同义概念映射，如「大模型 ↔ LLM」「飞书 ↔ Lark」），单次编码 < 2ms，零外部下载；
  2. **子进程 ABI 安全探针 + 持久化 SQLite 向量双引擎**：系统启动时在**独立子进程**中对 ChromaDB 执行 6 秒安全探针（`upsert` + `query`）。若宿主环境 ChromaDB 原生扩展健康则直接启用 `ChromaDB PersistentClient`；若探针检测到 OS 级段错误/ABI 冲突，则无缝激活内置的 `SQLitePersistentVectorStore`（同样持久化于 `data/chroma_db/vectors.sqlite3`，支持余弦相似度与分片 RAG 召回），做到在任何操作系统与 NumPy 版本下 **100% 零崩溃启动**。

---

## 挑战四：真实中文 PDF / Word 简历的乱序排版、模板水印、表格漏读与纯图片扫描件

- **现象与根因**：在用 7 份真实企业求职简历（PDF / DOCX）做压力测试时，我们暴露出了 4 类高频真实痛点：（1）多栏 PDF 原始流顺序错乱，导致候选人姓名与联系方式出现在第一页末尾而非顶部；（2）简历生成器自带 `试用水印` 及拉宽空格标签（如 `姓   名`、`E m a i l`）干扰字段抽取；（3）部分简历为**纯图片扫描件 PDF**（无嵌入式文字层），直接解析仅得 0 字符；（4）Word 简历将核心项目藏在 Table 表格中。
- **解决方案**：
  1. **PyMuPDF 视觉坐标重排（Visual Block Sorting）**：在 `backend/core/document_parser.py` 中用 `page.get_text("blocks")` 按量化视觉坐标 `(round(y0 / 10), x0)` 从上到下、从左到右重排文本块，彻底修复多栏/乱序 PDF 头部沉底问题，失败时降级至 `pypdf`；
  2. **水印与拉宽标签清洗**：自动剔除 `试用水印` 等模板噪音并还原 `姓 名 -> 姓名`、`E m a i l -> Email` 等表单标签；
  3. **扫描件多模态 Vision OCR 兜底**：当检测到有页数但有效文本 `< 25` 字时，若系统配置了支持多模态的 LLM API，自动用 `fitz.get_pixmap(dpi=150)` 渲染页面并调用 Vision API 提取全文；离线模式下则抛出清晰的 `DocumentParseError` 提示，避免空文本污染后续打分；
  4. **Word 段落 + 表格全量去重提取**：同步遍历 `doc.paragraphs` 与 `doc.tables`，确保信息零遗漏。

---

## 挑战五：飞书深度融合的「回调 3 秒 SLA」与「无企业凭证可演示性」

- **现象与根因**：飞书开放平台要求交互式卡片回调接口必须在 3 秒内响应，否则客户端报错；同时，开源仓库评审官克隆代码后通常手头没有现成的企业飞书 Webhook 与多维表格凭证，很难直观验证飞书深度集成效果。
- **解决方案**：
  1. **真实企业协议全实现**：完整实现飞书 Card JSON 2.0 审批卡片、Webhook HMAC-SHA256 签名、Open API v3 `tenant_access_token` + Bitable 多维表格同步、`POST /api/feishu/webhook/card`（含 `url_verification` 握手与 < 50ms 本地快速回写响应）及 `POST /api/feishu/webhook/event` 群聊 ChatOps；
  2. **双模切换与全真交互沙盒**：当 `.env` 填入真实飞书密钥时自动进入 `Live` 模式直连企业飞书；未填密钥时自动运行 `Interactive Sandbox`——在 Web 端「飞书协同中心」按真实飞书卡片 UI 渲染每一条推送的 JSON 卡片，点击「✅ 推进正式面试 / 🗂 放入人才库 / ❌ 暂不合适」将**真实请求后端回调接口并实时修改数据库状态**，评审官无需繁琐配置即可零门槛验证完整企业协同闭环。
