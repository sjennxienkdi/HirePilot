"""Real-World Enterprise Sample Pack (5 JDs incl. Nuclear Fusion R&D + 7 Anonymized Resumes).

Includes 5 authentic enterprise AI Agent JDs across distinct hiring tracks:
1. 可控核聚变装置研发中心 — AI Agent 应用工程师（研发线与职能线效率平台，贴合企业业务背景）
2. 钉钉·千问办公 — AI Agent Harness 工程师（30-60K·16薪）
3. 虹影生长 Hologrow — Agent 后端工程师（35-65K·14薪）
4. 成都风摇千絮落 — AI Agent 算法工程师（游戏资产估值与交易，20-40K）
5. 群核科技·酷家乐 — AI Agent 产品经理（设计行业方向，23-35K·15薪，跨领域对比测试）

And 7 anonymized reference resumes (6 PDF + 1 DOCX) generated cleanly under `sample_data/`
with personal phone/email PII safely masked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

from backend.core.config import BASE_DIR


SAMPLE_DIR = BASE_DIR / "sample_data"
SAMPLE_JD_DIR = SAMPLE_DIR / "jds"
SAMPLE_RESUME_DIR = SAMPLE_DIR / "resumes"


SAMPLE_JDS: list[dict[str, str]] = [
    {
        "filename": "00_聚变能源研发中心_AI_Agent应用工程师_研发与职能线.txt",
        "title": "可控核聚变研发中心 - AI Agent 应用工程师（研发与职能线）",
        "department": "可控核聚变装置研发中心 · AI 效能团队",
        "raw_text": """岗位名称：可控核聚变研发中心 - AI Agent 应用工程师（研发与职能线）
薪资待遇：30-55K·15薪
工作城市：上海 / 合肥
经验与学历：2-5年 | 本科及以上（理工科/计算机优先）
招聘公司：未来聚变能源科技
所属部门：可控核聚变装置研发中心 · AI 效能团队

一、岗位职责
1. 与可控核聚变装置研发线（磁体、真空、诊断控制、实验数据团队）及职能线（HR 招聘、采购招标、项目管理）深度协作，梳理业务痛点、判断需求优先级，快速交付员工日常可用的 AI Agent 应用 MVP 并持续迭代。
2. 设计并落地多智能体编排（LangGraph / Function Calling / MCP）、结构化信息抽取、复杂科研/工程文档解析（PDF/Word/图纸/实验报告）、混合检索 RAG 与防幻觉 Harness 校验机制。
3. 深度整合飞书（审批卡片、多维表格 Bitable、日历、云文档、群聊机器人与 lark-cli），将 AI 助手无缝嵌入企业日常研发与职能审批流。
4. 构建自动化评测（Eval / Benchmark）与人类反馈校准数据飞轮，让系统基于业务专家反馈持续进化、越用越聪明。

二、任职要求
1. 本科及以上学历，2 年以上 Python 后端或 AI 应用研发经验，熟练掌握 Python、FastAPI、Pydantic 及现代 LLM 应用开发框架（LangGraph / LangChain / LlamaIndex）。
2. 具备 RAG 混合检索、Prompt 工程、结构化输出治理、防幻觉校验（Harness）及多轮对话记忆设计实战经验。
3. 具备极强的业务同理心与端到端交付能力，能够独立完成从需求拆解、MVP 搭建、工程规范化到生产可用闭环。
4. 熟悉关系型数据库（SQLite / PostgreSQL / MySQL）与容器化部署（Docker）。

三、加分项
1. 有飞书开放平台（Webhook / Bitable / 回调卡片 / lark-cli）或钉钉/企微深度集成经验。
2. 有科研院所、新能源、硬科技、工业制造或复杂工程文档/图纸（DWG/DXF/扫描件 OCR）智能化处理经验。
3. 具备多 Agent 自反思（Critic Reflection）、线上 Trace 可观测及反馈数据飞轮建设经验。
""",
    },
    {
        "filename": "01_钉钉千问办公_AI_Agent_Harness工程师.txt",
        "title": "千问办公 - AI Agent Harness 工程师",
        "department": "钉钉 · 千问办公",
        "raw_text": """岗位名称：千问办公 - AI Agent Harness 工程师
薪资待遇：30-60K·16薪
工作城市：杭州 · 余杭区 · 仓前
经验与学历：1-3年 | 本科
招聘公司：钉钉
工作地址：杭州余杭区未科阿里中心D1

一、岗位职责
1. 参与设计和建设千问办公 AI Agent 的底层 Harness 架构，支撑 Agent 会话生命周期、Turn/Event 流、工具调用、文件上下文、沙箱执行、插件/技能加载等核心链路。
2. 建设 Agent Runtime 与多 Engine 适配层，支持不同 Agent / 模型执行引擎在统一协议和运行环境下稳定工作。
3. 设计工具调用与 MCP / Plugin / Skill 的加载、投影、隔离、权限、诊断和 fallback 机制。
4. 建设面向研发的本地与云端 Harness，包括场景启动器、会话回放、事件重放、调试面板、日志与 Trace 等。
5. 提升 Agent 系统的可观测性，围绕 Agent 事件流、沙箱状态、工具调用链路、文件读写、模型响应、错误恢复等建立完整诊断能力。
6. 把 Agent 产品中的不稳定、不透明、难复现问题沉淀为底层能力和工程工具。
7. 持续优化 Agent 启动性能、运行稳定性、调试效率、开发体验和发布安全性；以评测驱动 Harness 工程迭代，参与评测、回归和 benchmark 体系建设。

二、任职要求
1. 扎实的软件工程能力，熟悉 Go / Python / TypeScript / Rust 中至少一门，掌握两门及以上更佳。
2. 理解 AI Agent 的基本架构，包括 tool calling、MCP、function calling、prompt / context 构造、多轮会话、执行环境、插件/技能机制、Multi-Agent 架构等。
3. 有后端基础设施、开发者工具、自动化平台、测试平台、运行时系统、分布式系统或 Agent 平台相关经验。
4. 熟悉异步事件流、WebSocket、状态机、任务编排、容器、沙箱、文件系统、权限隔离、日志追踪等工程问题。
5. 能设计可复现、可调试、可扩展的工程系统，而不是只靠人工排查和一次性脚本；有较强的工程抽象能力，能把零散问题收敛成统一协议、工具、框架或平台能力。

三、加分项
1. 深度使用或研究过 Codex、Claude Code、OpenCode、Cursor、Cline、LangGraph、AutoGen、CrewAI、MCP 等 Agent 生态。
2. 做过 Agent Runtime、插件系统、工具调用框架、沙箱执行环境、Browser/Computer Use、代码执行环境或开发者平台。
3. 熟悉 Kubernetes、容器镜像、远程执行、文件存储、消息队列、事件溯源、分布式 tracing。
4. 有 CLI、SDK、协议适配层、自动化调试工具、优化 Harness、场景回放系统建设经验。
""",
    },
    {
        "filename": "02_虹影生长Hologrow_Agent后端工程师.txt",
        "title": "Agent 后端工程师（组织智能层）",
        "department": "虹影生长 Hologrow",
        "raw_text": """岗位名称：Agent 后端工程师
薪资待遇：35-65K·14薪
工作城市：杭州 · 萧山区 · 西兴（部分岗位支持远程）
经验与学历：1-3年 | 本科
招聘公司：虹影生长（Hologrow）
岗位标签：分布式经验、Django、MySQL、MongoDB、架构设计经验、NumPy、Python、Flask

一、关于 Hologrow
Hologrow 正在为 AI-native 公司打造「组织智能层」（The Organizational Intelligence Layer）。我们捕捉人与 AI 在真实工作中的协作轨迹，归因结果由什么驱动，并将最有效的人机协作方式沉淀为可复用、自进化的 Skills。

二、岗位职责
1. 开发与维护 Agent 执行链路：工具调用（tool/function calling）、Prompt 模板、上下文拼装、结果解析。
2. 接入主流 LLM API（Anthropic、OpenAI、国产模型等），封装统一调用层，处理超时、重试、限流与降级。
3. 实现 Work Trace 采集：记录 Agent 的 prompt、工具调用、SQL、判断路径与输出结果。
4. 编写 Benchmark / Eval 测试用例，跑回归，定位 skill 退化问题。
5. 参与 Simulation 任务生成的数据处理与标注流程。

三、任职要求
1. 1–3 年后端开发经验，Python 或 Node.js / TypeScript 扎实。
2. 理解 LLM / Agent 基本原理：prompt、function calling、RAG、上下文窗口。
3. 有调用第三方 API 的工程经验，理解异步、队列、幂等、重试。
4. 熟悉至少一种数据库（PostgreSQL / MongoDB）。
5. 主动、细致，能熟练用 AI 编码助手提升效率，愿意在快节奏创业环境快速成长。

四、加分项
1. 用过 LangChain / LangGraph / LlamaIndex 等 Agent 框架。
2. 有向量数据库（pgvector / Pinecone / Milvus）经验。
3. 接触过 eval / benchmark 体系。
""",
    },
    {
        "filename": "03_成都风摇千絮落_AI_Agent算法工程师.txt",
        "title": "AI Agent 算法工程师（游戏资产估值与交易）",
        "department": "成都风摇千絮落网络",
        "raw_text": """岗位名称：AI Agent 算法工程师（双休+高薪）
薪资待遇：20-40K
工作城市：成都 · 武侯区 · 石羊场
经验与学历：3-5年 | 本科及以上（985/211 院校优先）
招聘公司：成都风摇千絮落网络

一、职位描述
1. 负责 Agent 在游戏资产估值与交易中的应用，包括游戏资产识别、交易撮合等场景：
   - 游戏资产识别与结构化：基于图像 / 多模态识别与规则抽取，对游戏物品、角色、账号等资产进行识别、属性解析与归一化，形成可被 Agent 理解和调用的资产结构化数据；
   - 资产估值建模：构建行情数据采集与清洗链路，结合结构化行情库、RAG 检索与动态定价模型，输出有依据、可解释、能随市场波动更新的估值结果；
   - 交易撮合与履约：设计供需匹配与智能报价、议价机制，打通订单、支付与交割链路，沉淀风控与反欺诈能力，保障交易在真实场景中的合规与安全。
2. 负责 Agent 运行时与编排引擎的设计与实现，包括任务规划与拆解、多步工具调用、上下文与记忆管理、长任务异步调度与失败重试、执行沙箱，保障 Agent 在真实业务场景下的稳定与可控。
3. 参与多 Agent 协作与群体智能方向的工程落地，包括 Agent 间通信与任务仲裁、共享记忆与知识沉淀、跨组织能力复用机制。
4. 负责 Agent 效果与成本优化，涵盖 Prompt 与 Context 工程、RAG 检索策略、模型路由与蒸馏、自动化评测体系与全链路 Trace 可观测，在效果、延迟与推理成本之间取得平衡。

二、任职要求
1. 本科及以上学历，计算机、软件工程、人工智能等相关专业，985/211 院校优先。
2. 3 年以上服务端或 AI 工程研发经验，精通 Python、Go、TypeScript 中至少一门，具备扎实的工程实现与系统设计能力。
3. 有 LLM 应用或 Agent 系统的一线落地经验，熟悉 Function Calling、MCP、RAG、多 Agent 编排、上下文与记忆管理等核心技术。
4. 熟悉分布式系统与工程基础设施，包括微服务、消息队列、异步任务、容器与沙箱、可观测性。
5. 至少一个在线运营 7 个月以上的成功 Agent 项目。

三、加分项
1. 有 AI Agent、AI Coding、AI Workflow、RAG、多智能体协作等实际项目经验。
2. 有游戏产品、推荐 / 交易系统相关经验。
3. 有从 0 到 1 搭建 AI 应用或核心技术模块的经验与小团队核心研发经验。
""",
    },
    {
        "filename": "04_群核科技酷家乐_AI_Agent产品经理_设计行业.txt",
        "title": "AI Agent 产品经理（设计行业方向）",
        "department": "群核科技 · 酷家乐",
        "raw_text": """岗位名称：AI Agent 产品经理（设计行业方向）
薪资待遇：23-35K·15薪
工作城市：杭州 · 拱墅区
经验与学历：1-3年 | 本科
招聘公司：群核科技（酷家乐）

一、岗位职责
1. 负责酷家乐面向建筑、室内、景观、规划等设计场景的 AI Agent 产品设计与创新，探索 AI 对设计工作流的重构，提升设计效率与用户体验。
2. 深入设计师的真实工作场景，理解从客户沟通、概念构思、方案设计、效果表现到方案交付等业务流程，挖掘用户痛点，并将其转化为可落地的 AI 产品方案。
3. 独立开展用户调研、需求分析、产品规划及原型设计，协同算法、研发、设计、运营团队，推动产品从 0 到 1 验证及规模化落地。
4. 发挥自身设计专业能力与审美判断力，建立 AI 生成内容的效果评价标准，持续优化生成质量及产品体验。
5. 结合用户反馈与业务数据，探索 AI 产品的使用场景、付费价值与商业化机会，推动用户活跃、留存及付费转化。

二、任职要求
1. 本科及以上学历，建筑学、室内设计、环境艺术设计、风景园林、城乡规划、家具设计等相关专业优先。
2. 半年以上设计行业从业经验，例如在装修公司、全屋定制公司、建筑设计院、室内设计事务所、景观规划设计公司、效果图表现公司等机构的实际设计项目经验。
3. 熟悉至少一个细分设计领域的完整业务流程，理解设计师的工作习惯、效率瓶颈、客户需求及项目交付标准。
4. 具备良好的审美能力与设计判断力，对空间、构图、色彩、材质、光影及视觉表达有较深理解，能够有效评估 AI 生成内容的专业性与实用性。
5. 对 AI 有强烈的兴趣和探索欲，主动使用过主流大语言模型、AI 生图或 AI Agent 产品，了解其基本能力与应用边界。

三、加分项
1. 有实际设计项目作品集（个人设计作品集或实际参与的设计项目）。
2. 有通过 AI 改造自身设计工作流、提升设计效率的实际案例。
3. 熟悉 ComfyUI 工具，有 AI 工作流或智能体搭建经验。
4. 有设计行业创业、客户服务、设计培训、市场运营或商业化经验。
""",
    },
]

# Default primary JD for backward compatibility
SAMPLE_JD_TITLE = SAMPLE_JDS[0]["title"]
SAMPLE_JD_DEPARTMENT = SAMPLE_JDS[0]["department"]
SAMPLE_JD_TEXT = SAMPLE_JDS[0]["raw_text"]


SAMPLE_RESUMES: list[dict[str, str]] = [
    {
        "filename": "01_黄骥峥_AI应用工程师_大模型与Harness.pdf",
        "format": "pdf",
        "content": """黄骥峥
求职意向：AI 应用工程师 / 大模型应用开发
联系方式：189-xxxx-6380 | huang***@example.com
教育情况：北京理工大学（985/211） | 本科 | 统计学 | 3 年工作经验

一、个人优势
- 大模型与 Agent 架构：擅长 RAG 与 Agent 架构设计，熟练使用 LangChain/LangGraph 构建"大小模型协同"的多 Agent 工作流，深度实践 MCP 工具接入与私有化部署，能基于成本、延迟与准确率约束进行最优技术选型；掌握 Transformer 底层架构。
- 模型工程化：具备从传统 NLP 到大模型的完整演进经验；熟悉知识蒸馏、ONNX 转换与动态量化；通过前缀缓存复用将 Qwen3.5 4B 首字延迟（TTFT）降低 67%、端到端决策耗时降低 24%。
- 业务与 ROI：主导投标标书全流程系统 0-1 落地，单份标书制作从单人一周缩短至 1 小时以内；设计经济标分层调价算法，造价调整从造价师 3–5 天缩短至 5 分钟，显著降低废标风险与外采成本。

二、专业技能
- Agent 编排与 Harness：熟练使用 LangChain、LangGraph 构建单/多 Agent 复杂工作流，实践 MCP 工具调用、长短期记忆管理、断点续跑与任务自愈；了解 A2A 多智能体协作协议；确立"语义判断交给模型，切块、计算、校验与写回全部由确定性代码完成"的架构原则。
- Prompt 与微调加速：掌握 CoT、ToT、ReAct、Self-Consistency 与幻觉抑制；掌握 LoRA 微调、vLLM 私有化部署、ONNX 量化与 BERT 意图分类微调。
- RAG 与向量检索：熟练使用 Milvus、FAISS、PostgreSQL(pgvector)、Redis；擅长父子分块、向量+BM25+RRF 混合检索、CrossEncoder 精排与生成后引用回验，并以 Hit@K、Context Recall、Faithfulness 量化验收。

三、工作经历
上海奕凯信息科技有限公司 | AI 大模型应用开发工程师 | 2025.06 - 至今
- 负责投标标书全流程系统、售前技术支持系统两大 AI 系统的架构设计与 0-1 落地。
江西律诚企业服务有限公司 | NLP/RAG 应用工程师 | 2024.09 - 2025.04
- 负责企业法律咨询智能问答系统的 RAG 链路设计与效果优化。
中企宝集团 | 算法实习生 | 2024.02 - 2024.08
- 负责 PCB 缺陷检测系统（YOLOv5）数据与评测闭环建设。

四、核心项目经历
项目一：投标标书全流程系统 | AI 大模型应用开发 | 2025.06 - 2026.01
技术栈：Python 3.12、LangGraph、python-docx、openpyxl、PyMuPDF、MySQL、MinIO、MCP、ReAct
- 系统整体设计：LangGraph 多阶段工作流编排 + 不可变模板与 journal 事件重放数据模型（MySQL + MinIO + MCP 工具接入），每次交付从原始模板重放生成，从机制上保证原格式零改写。
- 填写值溯源硬闸门：所有写入文档的值按 record_id + 字段回验，记录不存在或字段对不上即判失败，修复"引用 A 人员却填成 B 人姓名、仅因置信度高而通过"的幻觉缺陷。
- 经济标分层调价与盲评生产线：ReAct 探测清单层级 + Decimal 最大余额法分层调价 + 13-15 项分层确定性校验；多模型评委三轮修订并定位"越改越差"根因为评委上下文被静默截断，全流程支持断点续跑。
- 量化成果：单份标书制作从一周缩短至 1 小时以内，造价调整从 3-5 天缩短至 5 分钟，初审一次通过率超 90%，累计支撑 6 个真实投标项目、产出 40+ 份标书无一废标，审核意见 100% 证据可追溯。

项目二：售前技术支持系统 | 核心开发（0-1，主导三代迭代） | 2025.06 - 至今
技术栈：Python、LangGraph、TypedDict State、Ollama、MinerU OCR、DWG/DXF 解析
- 三代版本演进：围绕"获客交流->图纸估算->选型报价->结算归因"主导三代迭代，三个子图共享 TypedDict State 底座（异常即短路至出口节点），沉淀约 3300 行可复用工具层。
- 五层归因规则引擎与"数字不出自模型"：统一解析跨行合并 xlsx、443 页审核报告扫描件（Ollama+MinerU 双 OCR）与广联达 GBQ，数字全程不经模型，将 2-3 天人工归因压缩至 4-5 分钟自动跑完。

项目三：企业法律咨询智能问答系统 | RAG 应用工程师 | 2024.09 - 2025.04
技术栈：Python、FastAPI、bge-m3、bge-reranker-v2-m3、DeepSeek Chat、PostgreSQL(pgvector)、Redis
- 设计父子两级分块（181 部法规、8.9 万向量子块）、向量+BM25+RRF+CrossEncoder 精排与生成后引用条号自动校验，RAG 效果达 Hit@K 85.71%、Context Recall>=0.85、Faithfulness>=0.90、拒答准确率>=90%；客服团队由 60 余人精简至 10 余人，月省成本 10 万余元。

项目四：全量缺陷检测系统（YOLOv5 数据与评测闭环） | 2024.02 - 2024.08
- 清洗 15 万张缺陷图并建立分层抽样 1.2 万测试集 + 泄漏检查 + badcase 回流闭环，支撑 mAP@0.5 从 78% 提升至 92.4%、误报率从 30% 降至 4.5%。
""",
    },
    {
        "filename": "02_陈工_AI算法工程师_OpenClaw平台与微调.docx",
        "format": "docx",
        "content": """陈工（简历原件匿名：XXX）
联系方式：136-xxxx-1111 | chen***@example.com
求职意向：AI 算法工程师 | 4 年 AI 工程经验 | 本科

一、专业技能
- 大模型微调与推理部署：掌握 LoRA、QLoRA（4-bit NF4）与 DeepSpeed ZeRO-2/3 分布式训练；熟悉 vLLM（PagedAttention + LoRA Adapter 动态热切换）、SGLang、FastAPI、SQLModel 与自动化评测体系（RAGAS / BLEU / ROUGE）。
- 智能体编排与可观测：掌握 LangChain、LangGraph（Supervisor-Worker / ReAct），利用 Function Call 与 FastMCP 集成 ASR/OCR/NER 多工具调用；熟悉 Docker、CI/CD（GitHub Actions）、Prompt Registry、LangSmith Trace、Redis、Prometheus + Grafana、Elasticsearch。
- RAG 与知识图谱：基于 Milvus 2.6 原生混合检索（稠密 + BM25/SPLADE）+ RRF + bge-reranker-large 精排，结合 HyDE 与子查询拆分；熟悉 Neo4j 图数据库与 Cypher。

二、工作经历
星盾法律科技有限公司 | AI 算法工程师 | 2022.03 - 2026.02
- 负责法律 AI 平台从 0 到 1 核心研发，主导知识检索、案情分析、文书生成三大系统及平台工程化升级。

三、核心项目经历
项目一：OpenClaw 法律 AI 平台工程化升级与迭代优化 | AI 算法工程师 | 2025.03 - 2026.02
技术栈：FastAPI、GitHub Actions、Docker、Prompt Registry、LangSmith、PostgreSQL、vLLM、Prometheus、Grafana、Elasticsearch
- 统一服务网关与 CI/CD：基于 FastAPI 整合三大 AI 子系统至单一路由网关；搭建自动化流水线，发版时间从人工 4 小时压缩至 20 分钟。
- Prompt 版本管理与热切换：设计 PostgreSQL Prompt Registry 模块支持多版本 A/B 对比并接入 LangSmith 链路追踪，RAGAS 综合评分提升 11%；基于 vLLM LoRA Adapter 实现模型不停机热更新。
- 监控告警与全链路 Trace：搭建 Prometheus + Grafana 四维监控（Token 消耗、P99 延迟、幻觉率、召回命中率）与 Elasticsearch ai_trace_logs 溯源索引，线上幻觉率稳定在 4% 以内。

项目二：Multi-Agent 案情分析律师智配系统 | AI 算法工程师 | 2024.03 - 2025.02
技术栈：LangGraph、Whisper ASR、PaddleOCR、BERT-BiLSTM-CRF、Milvus、FastAPI、PostgreSQL
- 多模态接入（微调 Whisper WER 降至 7.1% + PaddleOCR）+ LangGraph Supervisor-Worker 三智能体协作 + BGE-large 律师画像向量匹配 + 回调 API 自动同步日程。
- 量化成果：累计处理案件 6800+ 件，案情录入时长从 45 分钟降至 8 分钟（降幅 82%），律师匹配准确率从 62% 提升至 87%，响应时效从 24 小时缩至 3 小时。

项目三：法律大模型 QLoRA 微调 + RAG 知识问答系统 | 2023.10 - 2024.02
- 清洗 9200 条指令对在 2×A100 上完成 Qwen2-7B QLoRA 微调，结合 Milvus 45 万法条混合检索 + HyDE 子查询拆分 + RAGAS 周度自动评测，幻觉率从 18% 降至 3.9%，检索 Top-5 精度达 91%。

项目四：法律文书智能生成系统（RAG + Neo4j 知识图谱） | 2023.03 - 2023.09
- Milvus 28 万向量 + Neo4j 6 万节点 15 万关系三维联合检索，文书起草时间从 2.5 小时降至 30 分钟，合规通过率从 71% 提升至 92%。
""",
    },
    {
        "filename": "03_刘XX_大模型算法工程师_供应链MultiAgent.pdf",
        "format": "pdf",
        "content": """刘XX
基本信息：男 | 25岁 | 4 年工作经验 | 联系方式：158-xxxx-xxxx | liu***@example.com
求职意向：大模型算法工程师
教育经历：某高校 | 本科 | 计算机科学与技术 | 2018 - 2022

一、个人优势
- 熟悉 RAG 系统与 Multi-Agent 端到端架构设计与优化，理解 LangChain、LangGraph 框架并配合 MCP 构建多 Agent 工作流。
- 熟练使用 Elasticsearch、Milvus、MySQL、PostgreSQL、Redis 与混合检索重排序技术。
- 熟悉 vLLM、SGLang 高性能私有化部署，熟练掌握 LoRA、QLoRA 与 DeepSpeed 分布式微调，熟练配置 OpenClaw 飞书机器人应用。

二、工作经历
福智人工智能应用软件有限公司 | 大模型算法工程师 | 2024.06 - 2026.02
- 主导企业 AI 智能体与垂直领域大模型（DeepSpeed + QLoRA）分布式微调与工程落地。
福星科技有限公司 | 智能 AI 研发工程师 | 2022.06 - 2024.06
- 主导 AI 工具研发，负责 LoRA/QLoRA 微调优化与 vLLM 私有化部署。

三、核心项目经历
项目一：企业智能供应链预测与采购决策系统 | 大模型算法工程师 | 2025.05 - 2026.01
技术栈：Python、LangGraph、Pydantic、PostgreSQL、MCP、Qwen3-8B LoRA、Llama-Factory、Milvus、BGE-Reranker、Redis、FastAPI、Docker Compose
- 多 Agent 编排与异常降级：基于 LangGraph 构建库存监控、需求预测、供应商谈判三 Agent 状态图，Pydantic Schema 结构化通信，全程状态持久化至 PostgreSQL；设计三层异常兜底（重试 -> 降级简化回答 -> 人工介入通知）与 10 轮滑动窗口+摘要压缩记忆。
- LLM 微调与 MCP 工具层：3000+ 供应链样本 LoRA 微调 Qwen3-8B，结合近 30/90 天时序统计特征注入上下文，预测采纳率达 72%（较基座提升 35%）；通过 MCP 对接 ERP 与外部物流/行情数据源，Redis 缓存减少 ERP 重复调用 40%。
- RAG 检索与合规审计：5 万+ 知识条目双路召回 + BGE-Reranker 精排，分数低于 0.70 自动标注"建议人工复核"，FastAPI SSE 全链路 P90 < 5s，处理时间从人工 2-3 天压缩至分钟级。

项目二：教育智能问答系统（EduRAG） | 大模型算法工程师 | 2024.11 - 2025.04
- 构建 50 万+ 知识条目 Milvus 3 Collection 隔离库 + PaddleOCR 图表解析 + BERT 意图分类器（F1 90%）+ HyDE 改写 + 父子多级索引 + Qwen2.5-7B LoRA 微调；RAGAS Answer Relevance>=0.89、Faithfulness>=0.90，自动应答率超 80%，人工客服工作量降低约 50%。

项目三：保险实体与关系结构化抽取系统 | 大模型算法工程师 | 2024.04 - 2024.10
- 基于 Llama-Factory 对 Qwen2.5-7B 实施 LoRA（r=64）+ JSON Schema 指令约束 + 数据增强扩充至 5000+ 样本，抽取 F1 从 78.5% 提升至 92%，潜在合规风险识别率提高至 95% 以上。
""",
    },
    {
        "filename": "04_林默_大模型应用开发_业务流程Agent平台.pdf",
        "format": "pdf",
        "content": """林默（原件为扫描件简历转录参考）
求职意向：大模型应用开发工程师 | 工作年限：3 年工作经验 | 本科
联系方式：137-xxxx-8820 | linmo***@example.com

一、专业技能
- 编程语言与数据：熟练使用 Python 进行后端服务与 AI 应用开发，掌握 SQL、Pandas、NumPy 数据处理与建模。
- Agent 与 Workflow 架构：掌握 ReAct、Function Calling、Tool Use 模式；熟悉 LangChain、LangGraph（StateGraph / Conditional Edge）、Human-in-the-loop、Memory 机制与 Structured Output 异常重试。
- RAG 与后端工程：熟悉 Milvus、Elasticsearch 混合检索与 BGE-M3 / BGE-Reranker；熟悉 FastAPI、MySQL、PostgreSQL、Redis 缓存与会话管理、Kafka 消息队列、vLLM、ONNX Runtime、Docker 容器化部署。

二、核心项目经历
项目一：企业级智能业务流程 Agent 平台 | 核心开发工程师 | 2025.09 - 2026.06
技术栈：Python、FastAPI、LangGraph、LangChain、Pydantic、Redis、MySQL、DeepSeek、vLLM、Docker
- 基于 LangGraph StateGraph 构建 Orchestrator + 4 个业务 Agent、20+ Workflow 节点的状态化流程引擎，通过 Conditional Edge 实现动态路径调度。
- 引入 Human-in-the-loop 机制在低置信度任务场景自动触发人工审核；通过异步任务执行与 Redis 状态管理支持 100+ 并发长流程任务；通过 Structured Output 与异常重试机制使结构化任务输出成功率达到 95%+，实现 70%+ 业务流程自动化执行。

项目二：企业级知识库智能问答平台（RAG） | RAG 应用开发工程师 | 2025.01 - 2025.08
技术栈：Python、FastAPI、LangChain、LlamaIndex、RAG、Milvus、Elasticsearch、BGE-M3、BGE-Reranker-v2-M3、vLLM、Redis、PostgreSQL、Docker
- 搭建支持 PDF/Word/Markdown 5+ 文档格式的万级知识片段库，采用 Elasticsearch BM25 + Milvus 向量 Hybrid Retrieval + Reranker 架构，并基于 RAGAS 评估持续优化幻觉问题。

项目三：企业 AI 应用快速构建平台（Dify）与智能工单分类系统 | 2024.01 - 2024.12
技术栈：Python、PyTorch、Transformers、BERT、FastAPI、ONNX Runtime、Kafka、Milvus、Docker、Dify
- 构建两级文本分类与低置信度样本回流闭环，ONNX Runtime 加速推理，日均工单自动处理能力由 500 条提升至 10000+ 条（提效 20 倍+），一级分类 F1 达 0.95+、二级 F1 达 0.88+，结合 Metadata Filter 使 RAG 召回准确率提升 15%+。
""",
    },
    {
        "filename": "05_周女士_大模型算法工程师_合同多模态审查.pdf",
        "format": "pdf",
        "content": """周女士（简历原件匿名：XXXX）
基本信息：女 | 3 年工作经验 | 联系方式：136-xxxx-xxxx | zhou***@example.com
求职意向：大模型算法工程师
教育经历：某高校 | 本科 | 数字媒体技术

一、专业技能
- 多模态 RAG 全链路：熟练运用 Milvus + Elasticsearch 构建混合检索引擎，结合法律领域微调 BGE-M3、BM25 双路召回与 bge-reranker-v2-M3 精排，检索准确率较单路提升 30%+。
- 垂直微调与推理部署：掌握 LoRA、QLoRA 参数高效微调，熟练基于 SGLang + Qwen3-14B 框架训练多头专业 Agent；通过强制溯源 Prompt 显著降低幻觉；熟悉 Redis 分层缓存、Docker、FastAPI。
- 多 Agent 与音频多模态：熟练运用 LangGraph 构建三 Agent 协同工作流并结合 Function Calling / MCP；掌握 FFmpeg -> FunASR/Paraformer-zh 方言识别 -> LLM 结构化语义转换全链路。

二、工作经历
明鉴人工智能科技集团有限公司 | 大模型算法工程师 | 2023.07 - 2026.02
- 主导法律垂直领域大模型应用从 0 到 1 全流程落地，统筹 RAG、多 Agent 协同、微调与 SGLang 推理部署优化。

三、核心项目经历
项目一：合同智能审查系统 | AI 大模型算法工程师 | 2025.06 - 2025.12
技术栈：LangGraph、SGLang、Qwen3-14B、LoRA 多头微调、BGE-M3、bge-reranker-v2-M3、Milvus、PyMuPDF、PaddleOCR-VL、FastAPI、Docker
- 五阶段端到端审查流水线：数字 PDF（PyMuPDF >98%）与扫描件（PaddleOCR-VL >95%）双格式解析 -> 条款 JSON 结构化拆解 -> BGE-M3+BM25+Reranker 检索 -> LangGraph 合规判断/风险评估/修改意见三 Agent 共享 Qwen3-14B 基座并通过 SGLang 实现多头 LoRA 并发推理 -> 生成《合同合规审查报告》。
- 量化成果：单份合同审查时长从人工 2 小时压缩至 10 分钟以内（提效 11 倍），关键风险条款召回率 >92%，合规判断准确率较 zero-shot 提升 18%，误报率下降 35%，答案忠实度 >0.88。

项目二：智能 AI 案情分析助手（音频多模态） | AI 算法工程师 | 2024.09 - 2025.01
- FFmpeg 标准化 -> Paraformer-zh + FunASR 方言识别与说话人分离 -> LLM 结构化抽取 -> Milvus+MySQL+RRF 检索与律师匹配；单条录音分析从数小时缩至 3 分钟以内（提效 10 倍+），单月匹配成功案例提升超 2 倍。

项目三：法律智能 AI 助手 | AI 算法工程师 | 2023.07 - 2023.11
- 五层递进式检索问答（Redis 高频缓存 P99<200ms 命中率 40% + FAQ 精准匹配 + BM25 + Milvus 稠密向量 + 强制溯源生成），系统整体吞吐量提升 3 倍，实现法律引用零误导性投诉。
""",
    },
    {
        "filename": "06_吴工_大模型应用开发_MaILQAS与Dify.pdf",
        "format": "pdf",
        "content": """吴工（简历原件匿名：个人简历）
基本信息：26岁 | 3 年工作经验 | 安徽省亳州市 | 联系方式：198-xxxx-xx35 | wu***@example.com
求职意向：大模型应用开发
教育背景：某高校 | 本科

一、个人技能
- Python 与服务化：熟练掌握 Python、Pydantic 类型注解、FastAPI、Flask，理解 C++ 面向对象；熟练使用 MySQL、Redis、Milvus。
- RAG 与多智能体协议：熟悉完整 RAG 链路（文档解析、向量存储、混合检索、重排）；熟练运用 LangChain 构建复杂应用，掌握 MCP、A2A（PythonA2A）多智能体通信协议。
- 深度学习与低代码生态：熟练使用 PyTorch、Transformers（BERT / RoBERTa 微调与 DistilRoBERTa 知识蒸馏）、Scikit-learn、Pandas、NumPy；熟练使用 Dify、Coze、RAGFlow 构建企业知识库与智能体工作流。

二、工作经历
深圳智法科技有限公司 | 大模型应用开发工程师 | 2023.04 - 2026.01
- 主导基于 Multi-Agent + MCP + A2A 的法律问答系统、RoBERTa 情感分类蒸馏及基于 Dify/RAGFlow 的新员工培训平台研发。

三、核心项目经历
项目一：MaILQAS——智能法律问答系统 | 核心架构设计 | 2025.04 - 2026.01
技术栈：LangChain、MCP、PythonA2A、FastAPI、Milvus、Redis、MySQL、BGE-M3、BGE-Reranker、ReAct
- 设计并实现六智能体协作架构（协调智能体、查询理解智能体、检索智能体、法律专精智能体、会话管理智能体与通用兜底），为每个核心智能体开发 MCP Server 实现标准化解耦，并基于 PythonA2A 实现并行调用与回溯问题检索。
- 量化成果：简单 FAQ 响应时间小于 1 秒，复杂问题流式输出，专业问题准确率超过 90%。

项目二：基于 RoBERTa 微调与蒸馏的文本情感分类 | 2024.10 - 2024.12
- FastText 基线（F1 72%）-> 中文 RoBERTa 微调（F1 94%）-> DistilRoBERTa 知识蒸馏，模型体积缩减 65%，推理速度提升 3 倍，精度损失约 2%。

项目三：启明星智培平台——基于 Dify 的新员工培训系统 | 2024.03 - 2024.06
- 基于 RAGFlow 搭建多源规章知识库，设计三层问答链路与个性化学习路径推荐，实现新员工培训周期缩短 70%。
""",
    },
    {
        "filename": "07_赵博_核聚变科研AI与飞书效能工程师.pdf",
        "format": "pdf",
        "content": """赵博
基本信息：上海 / 合肥 | 4 年工作经验 | 联系方式：139-xxxx-2048 | zhaobo***@example.com
求职意向：AI Agent 应用工程师 / 科研效能平台架构师
教育背景：中国科学技术大学（985/211） | 硕士 | 核科学与技术（等离子体诊断与计算方向）

一、个人优势
- 硬科技科研 + AI Agent 复合背景：深入理解可控核聚变装置研发线（磁体、真空、诊断控制、实验数据归档）与职能线协作痛点，擅长用 LangGraph + MCP + 确定性 Harness 将科研实验报告、工程图纸与飞书审批流打通。
- 飞书深度集成与数据飞轮：主导企业级飞书机器人、多维表格 Bitable 审批中枢与云文档自动生成流水线落地，搭建人类专家反馈校准飞轮，持续降低科研问答幻觉率。

二、专业技能
- Agent 与 Harness：精通 Python、FastAPI、Pydantic、LangGraph、Function Calling、MCP、Multi-Agent、Tool Calling、结构化输出治理、Critic 自反思与多轮对话记忆管理。
- 科研文档与 RAG：熟练使用 PyMuPDF、PaddleOCR、DWG/DXF 图纸解析、PostgreSQL(pgvector)、SQLite、Milvus、BGE-M3 + BM25 + RRF 混合检索、RAGAS / Eval 回归评测。
- 企业办公协同与工程：熟悉飞书开放平台（Interactive Card 2.0、Bitable、Webhook 验签、lark-cli）、Docker、GitHub Actions、Prometheus + Trace 可观测。

三、工作经历
星核先进能源研究院 | 高级 AI 应用工程师 | 2024.03 - 至今
- 联合可控核聚变装置诊断控制团队、真空工程团队及 HR/采购职能团队梳理 18 项高优先级痛点，主导 3 个生产级 AI Agent 应用从 0 到 1 上线。
华东工业智能研究所 | 算法与后端工程师 | 2022.07 - 2024.02
- 负责能源装备实验报告结构化抽取、OCR 与知识库检索系统研发。

四、核心项目经历
项目一：聚变实验日志与诊断异常智能分析 Agent（FusionPilot） | 项目负责人 | 2024.09 - 至今
技术栈：Python、FastAPI、LangGraph、MCP、Pydantic、PostgreSQL、PyMuPDF、飞书开放平台、lark-cli、Docker
- 围绕托卡马克放电实验日志、磁体/真空传感器告警与 PDF 科研周报，构建 LangGraph 多智能体编排与确定性数值校验闸门（所有物理参数与放电炮号由确定性代码回验，禁止模型估算）。
- 接入飞书交互式审批卡片与多维表格，异常工单自动推送至对应研发小组并同步云文档复盘报告；引入工程师点赞/纠正反馈飞轮，每两周自动回归 Eval 评测集。
- 量化成果：单次放电实验异常初判与周报汇总从 4 小时缩短至 12 分钟，数值引用准确率达 99.6%，已服务研发线 80+ 名物理与控制工程师，月活跃留存率 88%。

项目二：硬科技职能线智能招聘与采购评审助手 | 核心架构师 | 2024.03 - 2024.08
技术栈：Python、FastAPI、LangGraph、SQLite、飞书 Bitable、Webhook、Edge TTS
- 为 HR 与采购团队搭建 PDF/Word 简历与供应商标书结构化解析引擎、证据链打分及飞书群聊审批工作流，并沉淀历史 HR 校准偏好反哺初筛排序。
- 量化成果：研发岗简历初筛耗时降低 75%，用人经理对 AI 推荐 Top-5 候选人的面试通过率由 46% 提升至 78%。
""",
    },
]


def _write_cjk_pdf(filepath: Path, text: str) -> None:
    """Create a clean, text-extractable Chinese/English PDF using built-in CJK CID fonts."""
    font_name = "STSong-Light"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(font_name))

    c = canvas.Canvas(str(filepath), pagesize=A4)
    width, height = A4
    margin_x = 18 * mm
    y = height - 18 * mm
    max_chars_per_line = 44

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            y -= 4.5 * mm
            continue

        is_heading = line.startswith(("一、", "二、", "三、", "四、", "五、", "项目一", "项目二", "项目三", "项目四")) or len(line) <= 10
        font_size = 13 if y > height - 25 * mm else (10.5 if is_heading else 9.2)
        c.setFont(font_name, font_size)

        segments: list[str] = []
        buf = ""
        for ch in line:
            buf += ch
            visual_len = sum(1.0 if ord(x) > 127 else 0.52 for x in buf)
            if visual_len >= max_chars_per_line:
                segments.append(buf)
                buf = ""
        if buf:
            segments.append(buf)

        for seg in segments:
            if y < 18 * mm:
                c.showPage()
                y = height - 18 * mm
                c.setFont(font_name, font_size)
            c.drawString(margin_x, y, seg)
            y -= (font_size * 0.54) * mm

    c.save()


def _write_docx(filepath: Path, text: str) -> None:
    """Create a clean, realistic Word (.docx) resume document."""
    doc = DocxDocument()
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if idx == 0:
            doc.add_heading(stripped, level=1)
        elif stripped.startswith(("一、", "二、", "三、", "四、", "五、")):
            doc.add_heading(stripped, level=2)
        else:
            doc.add_paragraph(stripped)
    doc.save(str(filepath))


def ensure_sample_files_generated() -> list[dict[str, Any]]:
    """Ensure all 5 enterprise JDs and 7 anonymized PDF/DOCX resumes exist under `sample_data/`."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_JD_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_RESUME_DIR.mkdir(parents=True, exist_ok=True)

    for jd in SAMPLE_JDS:
        path = SAMPLE_JD_DIR / jd["filename"]
        if not path.exists():
            path.write_text(jd["raw_text"], encoding="utf-8")

    generated: list[dict[str, Any]] = []
    for item in SAMPLE_RESUMES:
        path = SAMPLE_RESUME_DIR / item["filename"]
        if not path.exists():
            writer = _write_cjk_pdf if item["format"] == "pdf" else _write_docx
            writer(path, item["content"])
        generated.append(
            {
                "filename": item["filename"],
                "path": str(path),
                "format": item["format"],
                "size_bytes": path.stat().st_size,
            }
        )
    return generated
