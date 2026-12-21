# 核心技术挑战与工程解决方案（交付物 5）

本文档复盘 HirePilot AI 从原型到真实飞书、真实大模型与真实语音全链路跑通期间，暴露并攻克的 **9 大核心工程难题** 及对应落地架构。

---

## 挑战一：大模型「评分幻觉」与「拍马屁式评分通胀」，如何做到跨行业客观严谨？

- **现象与根因**：
  1. 早期实测中，模型容易在无项目证据时仅凭关键词堆砌打高分，或分项加权与总分自相矛盾；
  2. 更隐蔽的问题是**迎合式通胀**：面对一份「普通院校本科·数字媒体技术、3 年法律垂直经验」的简历投递「AI Agent 算法工程师（985/211 优先、游戏交易背景）」时，模型竟写出 *“数字媒体技术对多模态处理有加成”* 并在教育项打出 `6.8`、加分项无硬核背书打出 `7.8`，综合高达 `7.3`；
  3. 同时，系统定位是通用企业招聘平台（覆盖研发、核聚变、设计、金融、HR、法务等所有岗位），绝不能用“写死只有计算机专业给高分”的粗暴规则来防通胀。
- **工程解决方案**：
  1. **原文逐字证据链核验（Evidence Grounding）**（[grounding.py](file:///d:/workspace/面试系统2/backend/harness/grounding.py)）：强制 5 个维度分别摘录 10–60 字原文 `evidence_quote`，由确定性代码执行归一化精确子串 + 4-gram 覆盖率核验；未核验高分自动阻尼降分，最终总分由代码按权重公式确定性计算并全链路统一为 `0–10` 分制；
  2. **JD 驱动多学科客观事实审计 + 防通胀确定性护栏**（[screening_graph.py](file:///d:/workspace/面试系统2/backend/agents/screening_graph.py)）：先从当前 JD 解析其自身所属学科家族（CS/AI、理工交叉、硬件/物理、设计/创意、商科/金融/HR、法务或无学科限制），将候选人院校层次、专业匹配度与竞赛/开源/顶会/专利背书整理为 `<objective_fact_audit>` 注入评分 Prompt；输出后再由 `_apply_anti_inflation_guardrail()` 对违背客观事实的虚高维度保守校准；
  3. **实测效果**：上述同一份简历总分从 `7.3（建议一面）` 客观校准为 `5.7（待人工复核）`，教育项 `5.8` 且彻底根除拍马屁表述，同时投递设计岗/综合职能岗也能按该岗位自身标准公正评估。

---

## 挑战二：国内网络环境下浏览器原生语音识别（`webkitSpeechRecognition`）静默失效

- **现象与根因**：早期方案依赖浏览器原生 `webkitSpeechRecognition`，在国内网络环境调用 Chrome/Edge 底层 Google 语音服务时经常卡死在“正在聆听”却完全收不到任何转写文本，且在 Firefox/Safari 下直接不可用，导致语音面试体验中断。
- **工程解决方案**：
  1. **前端零依赖 16kHz PCM WAV 录音器**（[audioRecorder.ts](file:///d:/workspace/面试系统2/frontend/src/utils/audioRecorder.ts)）：使用 Web Audio API（`AudioContext` + 实时重采样至 16kHz 16-bit 单声道线性 PCM WAV + 实时 RMS 音量动态波纹），跨 Chrome / Edge / Firefox / Safari 稳定采集无损语音；
  2. **服务端 OpenAI 兼容 ASR 网关 + 模型自动发现**（[asr.py](file:///d:/workspace/面试系统2/backend/services/asr.py)）：新增 `/api/asr/transcribe` 与公开候选人接口 `/api/public/interview/{invite_token}/asr`，自动向 `{LLM_BASE_URL}/models?kind=transcription` 探测可用转写模型（支持 `ASR_MODEL` 显式覆盖与 404 自动刷新回退），搭配 Edge Neural TTS 拟人播报与磁盘缓存；
  3. **实测效果**：实测 16kHz WAV 中文语音 **2.5 秒内 100% 逐字精准转写**，彻底脱离 Google 服务依赖。

---

## 挑战三：初筛题本与 AI 模拟面试脱节，且实测暴露大模型自设 `must_ask=True` 抢占人工必问题优先级

- **现象与根因**：
  1. 初版场景一生成了 12 道定制面试题，但场景二 AI 面试官却只看简历自由提问，导致“出题归出题、面试归面试”，面试完也缺少完整的逐字文字稿供技术面试官复盘；
  2. 引入 HR/技术主管自定义必问题后，**上线前真实大模型实测抓到一个隐蔽 Bug**：由于 `InterviewQuestion` Schema 暴露了 `must_ask` 布尔字段，大模型在生成 AI 题目时偶发主动输出 `must_ask: true`，导致在同阶段排序时 `Q11 (source="ai", must_ask=True)` 竟然排在了技术主管手动补充的 `Q99 (source="custom", must_ask=True)` 前面！
- **工程解决方案**：
  1. **统一五段式题本规划器**（[workbook.py](file:///d:/workspace/面试系统2/backend/services/workbook.py)）：将每道题规范映射为 `intro` / `project_intro` / `project_probe` / `jd_skill` / `closing_fit` 五大阶段，面试状态机按阶段精准选定未问过的题本原题；
  2. **严格自定义必问题优先级隔离**：在 `screening_graph.py` 强制将 AI 生成题目标记为 `source="ai", must_ask=False`；在 `workbook.py` 采用三级排序（`custom + must_ask` > `custom` > `ai`），彻底杜绝 AI 题抢占 HR/技术主管必问题，并配套回归单元测试；
  3. **完整逐字文字稿输出**：新增 `build_interview_transcript_markdown()` 与 `/transcript.md`、`/transcript-doc` 接口，一键将完整逐字对话、每轮依据题本编号、异常核实依据与五维报告沉淀为飞书云文档并回写 22 列多维表格。

---

## 挑战四：面试中「明显漏洞追问」如何做到高精准、不误触、不审讯、不挤占题本？

- **现象与根因**：真实面试中，候选人口述与简历时间/学历明显对不上，或说出严重违背基本常识的技术回答时，优秀面试官会当场温和核实；但如果直接让 LLM 自由“挑刺”，模型会变得像审犯人，甚至在候选人诚实表示“这块我平时没怎么用过”时也穷追猛打，或者因为多追问了 2 轮把原本排好的技术必问题挤掉。
- **工程解决方案（4 重确定性护栏 + 隐私隔离渲染）**（[interview_graph.py](file:///d:/workspace/面试系统2/backend/agents/interview_graph.py)）：
  1. **高精度触发门槛**：`interview_analyzer` 显式区分 `none / minor / clear`，仅在 `anomaly_detected=True`、`anomaly_severity=="clear"` 且提供具体 `anomaly_evidence` 时才触发 `clarify_anomaly`；
  2. **防审讯频控**：禁止连续两轮核实（`consecutive_clarifications == 0`），整场上限 2 次，且回复 Prompt 设立红线禁用任何指责词汇；
  3. **弹性轮次补偿**：每触发 1 次核实，自动将 `max_turns + 1`（上限 14 轮）并在计算题本阶段时扣除核实轮次，确保原定题本与必问题 100% 完整执行；
  4. **双端差异化展示**：候选人免登录门户仅温和显示「细节确认」，而 HR 视图与面试文字稿高亮标注「🔎 异常核实」与具体冲突依据。

---

## 挑战五：飞书机器人从“死板关键词路由”升级为“多模态 36 工具自然语言 Agent”与零公网 IP 实时交互

- **现象与根因**：
  1. 传统 HTTP Webhook 要求配置公网域名、HTTPS 与公网穿透，本地或内网部署门槛极高，且飞书要求卡片回调必须在 **3 秒 SLA** 内返回；
  2. 早期机器人依赖正则/关键词路由，用户发图片截图、发长文本 JD 或用自然语言提复合需求（如“查下在招岗位顺便给 XX 加一道技术必问题”）时经常没反应；
  3. 飞书 Card JSON 2.0 一行塞 5 个按钮会导致文字被截断成 `推进终...`、`淘...`；飞书云文档和私聊直接丢原始 Markdown `|---|---|` 表格也会渲染成密密麻麻的竖线乱码。
- **工程解决方案**：
  1. **官方 `lark-oapi` WebSocket 长连接 + 3 秒 SLA 异步解耦**（[feishu_ws.py](file:///d:/workspace/面试系统2/backend/services/feishu_ws.py)）：零公网 IP 即可实时接收私聊/群聊消息、下载简历与图片附件并响应卡片回调；卡片按钮点击在 `<100ms` 内返回 `toast` 与刷新后的卡片，耗时的云文档生成、多维表格同步与 VC 建会交由后台线程池异步执行并回写；
  2. **纯 Agent-First 36 工具 ReAct 架构 + 无损附件句柄 + 原生视觉**（[feishu_agent.py](file:///d:/workspace/面试系统2/backend/agents/feishu_agent.py)）：将全部招聘能力封装为 36 个 OpenAI Tool Calling 工具；超长文件/文本先落内存附件库仅向 LLM 传递 `att_xxx` 短句柄；图片与图文混排消息直连模型原生 Vision 识别；
  3. **Card 2.0 表单交互、加权按钮栅格与 Docx 干净降级**（[feishu.py](file:///d:/workspace/面试系统2/backend/services/feishu.py)）：硬性门槛与多岗确认升级为原生 Card 2.0 `form` 下拉选框；所有卡片按钮经 `_wrap_buttons_rows` 按文字长度动态分配 1–3 列 `width: "fill"` 栅格；云文档降级写入器自动将 Markdown 表格转换为清晰结构化条目列表，彻底告别竖线乱码。

---

## 挑战六：飞书多维表格「只插不改、历史脏数据堆积」与真实企业招聘台账维护

- **现象与根因**：早期多维表格同步采用简单追加插入，候选人状态从“待评审”变为“面试中”再变为“推进终面”后表里会出现 3 条重复记录；且已招满关闭的岗位仍占满表格、HR 无法一键看到简历附件原件。
- **工程解决方案**：
  1. **22 列标准表结构 + 按 `候选人ID` 原地 Upsert 维护**：将「当前流程状态」前置到最醒目的第 3 列，每次审批回调、自然语言改状态、AI 初面完面或约面成功后，通过本地记录的 `record_id`（及远端按 `候选人ID` 反查）执行原地更新；
  2. **仅同步在招活跃岗位 + 简历附件列**：自动清理已关闭/已删除岗位的多维表格冗余行，并通过飞书 `drive/v1/medias/upload_all` 将简历 PDF/Word 上传至 Type-17 附件列，HR 在多维表格按岗位分组即可直接点开原件预览。

---

## 挑战七：放弃简历纯向量数据库（ChromaDB），转向「SQLite 单一事实源 + NL2Filter」与复杂中文文档解析

- **现象与根因**：
  1. 简历天然高度结构化，纯向量余弦相似度既会给不相关简历打出 40%–50% 模糊噪音分，又无法精准执行「≥3 年」「硕士」「985/211」等硬筛选；且独立向量库存在双库同步漂移、删除残留以及 Windows + NumPy 2.x 下 `chromadb` 原生 Rust 绑定段错误风险；
  2. 真实中文 PDF 简历普遍存在多栏视觉乱序（姓名沉底）、模板水印、拉宽空格标签（`姓   名`）、表格藏项目以及纯图片扫描件问题。
- **工程解决方案**：
  1. **SQLite 单一事实源 + NL2Filter 精准引擎**（[talent_index.py](file:///d:/workspace/面试系统2/backend/core/talent_index.py) + [hard_filter.py](file:///d:/workspace/面试系统2/backend/services/hard_filter.py)）：统一落主库 SQLite，自然语言搜索自动拆解为结构化硬条件 + 分字段加权精确匹配（0 命中噪音直接过滤），并按归一化身份跨文件按人去重；
  2. **视觉坐标重排 + Vision OCR 兜底**（[document_parser.py](file:///d:/workspace/面试系统2/backend/core/document_parser.py)）：PyMuPDF 按 `(round(y0/10), x0)` 重排文本块，清洗水印与拉宽标签，扫描件 `<25` 字时自动渲染图像调用多模态 Vision 提取全文，Word 同步提取段落与表格。

---

## 挑战八：一键 Docker 容器化部署与企业级纵深安全边界的平衡

- **现象与根因**：本地源码运行默认绑定 `127.0.0.1` 并在非回环绑定且未设 `API_ACCESS_TOKEN` 时强制 Fail-Closed 返回 `403`；但 Docker 容器内 uvicorn 必须监听 `0.0.0.0`，且经宿主机端口映射进入容器的请求来源 IP 是 Docker 桥接网段（如 `172.18.0.1`）而非 `127.0.0.1`。如果直接放松校验会引入公网越权风险，如果不做容器桥接适配则评审官 `docker compose up -d` 开箱就会遇到 403。
- **工程解决方案**（[Dockerfile](file:///d:/workspace/面试系统2/Dockerfile) + [docker-compose.yml](file:///d:/workspace/面试系统2/docker-compose.yml) + [security.py](file:///d:/workspace/面试系统2/backend/core/security.py)）：
  1. **多阶段瘦身镜像与热配置持久化**：`node:20-alpine` 编译 React SPA + `python:3.11-slim` 运行后端，挂载 `./data:/app/data` 持久化 SQLite、简历原件、TTS 缓存与 Web 端热保存的 `runtime.env`，内置纯 Python 健康检查探针与 `host.docker.internal` 宿主机模型直连；
  2. **安全零妥协的本地 Docker 门禁**：`docker-compose.yml` 默认仅发布宿主机回环端口 `127.0.0.1:8000:8000`；服务端引入不可由 Web 修改的 `ALLOW_LOCAL_DOCKER_NO_AUTH`（代码默认 `false`），仅在显式开启且来源为 RFC-1918/回环内网桥接 IP 时免 Token 放行——**公网 IP 仍一律 403 拦截，且一旦配置了 `API_ACCESS_TOKEN` 立即强制 Bearer/X-API-Key 鉴权**，并编写了完整安全回归单元测试验证。

---

## 挑战九：飞书简历深度解析到卡片返回耗时过长（~130 秒 → 24.5 秒，提速 5.3 倍）

- **现象与根因**：在真实大模型端到端测试中，通过 SQLite `HarnessStepTrace` 逐节点剖析耗时，发现单份简历从飞书确认岗位到弹出初筛审批卡片平均耗时 **~118–130 秒**：其中 `parse_resume`（15–19s）+ `evidence_matcher`（19–35s）仅占 ~35%，而串行等待 **`question_generator`（48–67s）+ `question_critic`（7–14s）占了 65%（约 75 秒）**，叠加同步上传飞书云盘原件、同步写多维表格与 Agent 终轮长文总结，导致 HR 等待体验漫长。
- **工程解决方案（4 层并发与渐进式交付架构）**（[screening_graph.py](file:///d:/workspace/面试系统2/backend/agents/screening_graph.py) + [feishu_ws.py](file:///d:/workspace/面试系统2/backend/services/feishu_ws.py) + [feishu.py](file:///d:/workspace/面试系统2/backend/services/feishu.py)）：
  1. **并发预解析单飞缓存（Single-Flight Speculative Parse）**：飞书收到简历并弹出「下拉选岗卡片」的瞬间，后台立即启动 `prefetch_parsed_resume()`；利用 HR 阅读选岗卡片的 5–15 秒窗口完成简历结构化解析并缓存，选岗确认后 `parse_resume_agent` 直接 **`1ms` 命中缓存**；
  2. **并行上传飞书云盘原件**：在调用打分模型前即并发把原始 PDF/DOCX 上传至飞书云盘，与 LLM 耗时 100% 重叠（`0s` 额外阻塞）；
  3. **两阶段极速出卡 + 后台异步出题原地 `PATCH` 刷新**：Phase 1 跑完解析与跨行业防通胀打分后**立刻发出完整审批卡片**（标注「⏳ 12 题后台生成中」），HR 立即查看评分、原文证据链、原件链接并可操作推进/淘汰；Phase 2 在独立后台线程池完成 12 题生成、Critic 自反思与多维表格同步后，合并保留期间 HR 补充的自定义必问题，并调用 `patch_im_card()` 原地把已发卡片刷新为「✅ 12 题已就绪」（若 HR 在出题完成前即点云文档/AI 初面，`ensure_candidate_questions_ready()` 自动衔接等待后台事件，零重复调模型）；
  4. **Prompt 精炼输出预算**：为 `resume_parser v2.4` 与 `question_generator v3.1` 设定精炼字数预算并压缩出题上下文，后台出题自身亦提速 ~30%。
- **实测效果**：同一份真实简历在真实大模型下，飞书选岗确认后出卡时间从 **~130 秒降至 `24.5 秒`（提速 5.3 倍）**，彻底消除等待卡顿感。
