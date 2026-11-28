# FoodGuard Agent · 小微餐饮合规经营智能体

> 面向上海小微餐饮门店（奶茶 / 小吃 / 简餐 / 早餐）的 ToB 垂直业务 Agent。
> 核心能力：食品安全合规自查、证照到期预警、小规模纳税人财税风险筛查、风险报告与政策原文溯源。
> 技术路线：**LangGraph 状态机 + MCP 标准工具协议 + Agentic RAG + 分层记忆 + 幻觉校验 + 全链路评测**。

## 一句话定位

小微餐饮老板请不起法务和财税顾问，监管规则分散且更新频繁，一次证照过期或台账缺失就可能被罚款。
本项目做一个**低成本、可溯源、敢说"不确定"的合规自查助手**：所有结论必须绑定权威政策原文，证据不足就明确标注"建议人工复核"，绝不编造。

## 业务边界（产品红线）

**可以做**

- 录入门店档案、上传 PDF 台账 / 证照扫描件
- 检索上海市场监管、税务部门的公开政策文件
- 计算食品经营许可证、从业人员健康证的有效期并预警
- 对照规范校验进货 / 消毒台账的缺失项与不合规项
- 小规模纳税人通用财税风险提示
- 输出分级风险报告（高 / 中 / 低）+ 整改建议 + 政策原文链接
- 保存门店档案、历史自查记录，支持断点续跑

**绝对不做**

- 不自动报税、不向监管平台提交任何材料
- 不生成正式法律文书、不做处罚判定
- 不连接需要登录的政务系统、不做强反爬抓取
- 不对第三方系统做任何写操作（所有工具只读）
- MVP 阶段不做图片识别、不做多 Agent 协作

> 所有输出均附免责声明：**仅供自查参考，不构成法律 / 财税意见，最终以监管部门和执业会计师判定为准。**

## 技术栈

> 只列**当前代码里真实存在**的东西。"规划中"的单独标出来——README 不是许愿池。

| 层次 | 选型 | 状态 | 说明 |
| --- | --- | --- | --- |
| Agent 编排 | LangGraph 1.2（StateGraph + 条件边） | ✅ | 8 节点有状态图，含三处分叉 |
| 断点恢复 | `langgraph-checkpoint-sqlite` | ✅ | 按 `thread_id` 落 `data/checkpoints/langgraph.sqlite` |
| 工具协议 | MCP（FastMCP 4.2，stdio） | ✅ | 4 个工具，可被任意 MCP 客户端调用 |
| 检索 | 混合检索：BM25 + 向量 + 加权 RRF | ✅ | 中文免分词 tokenize；多路查询按名次融合 |
| 向量库 | Qdrant（本地文件模式） | ✅ | 618 片段，元数据过滤（city / doc_type / status） |
| 嵌入 | FastEmbed（ONNX，BAAI/bge-small-zh-v1.5） | ✅ | 512 维，不依赖 torch |
| 记忆 | 三层：会话历史（JSON）/ 门店档案（JSON）/ 坏例库（JSONL） | ✅ | 追问识别与意图继承在 `agent/memory.py` |
| 幻觉治理 | 规则校验节点（引用 / 数字 / 引文 / 主体） | ✅ | `agent/verify.py`，只标注不改写 |
| 安全 | 图内 guard（注入拦截 + 进出脱敏）+ 审计 | ✅ | `agent/nodes/guard.py`、`utils/` |
| 评测 | 黄金集 25 + 幻觉集 8 + 五指标 + ragas | ✅ | `eval/`，每次跑出 md 报告 |
| 可观测 | 自建 `trace`（每节点追加一行） | ✅ | 能看清"哪一路查询、召回几条、校验结论" |
| 可观测 | LangSmith 全链路 trace | ⬜ 规划 | 需要账号与云端，本地 trace 已够定位问题 |
| 服务层 | Streamlit 单页演示台（`app/streamlit_app.py`） | ✅ | 问答 + 门店自查报告 + 设计说明三页；用 `AppTest` 无头验收 |
| 服务层 | FastAPI 对外开放接口 | ⬜ 规划 | 需要第三方集成时再抽，演示不需要 |
| 部署 | Docker Compose | ⬜ 规划 | 单机 CLI 场景暂无必要 |
| 台账文件解析 | Excel / 图片 OCR | ⬜ 规划 | 见"已知缺口" |

## 架构（当前真实状态）

```mermaid
flowchart TD
    U[店主提问<br/>CLI 或任意调用方] --> GUARD[guard 节点<br/>注入拦截 + 入参脱敏]
    GUARD -->|命中注入/越权| BLOCK[固定拒答 → END]
    GUARD --> ROUTE[route<br/>4 类意图规则分叉]

    ROUTE -->|out_of_scope| REFUSE[refuse<br/>不检索直接指路 → END]
    ROUTE -->|license_check 且有门店档案| LIC[license<br/>确定性计算 + 出报告 → END]
    ROUTE -->|其余| RW[rewrite<br/>口语 → 法条措辞 + 追问上下文]

    RW --> RET[retrieve<br/>多路检索 + 加权 RRF + 主体过滤]
    RET --> ANS[answer<br/>按意图切换 prompt，强制标 [证据N]]
    ANS --> VER[verify<br/>引用/数字/引文校验 → 有问题就标注]
    VER --> OUT[出参脱敏 + 审计]

    LIC -.读.-> ST[门店档案<br/>data/stores/*.json]
    RW -.读.-> MEM[会话历史<br/>data/sessions/*.json]
    RET -.查.-> QD[(Qdrant 618 片段<br/>+ BM25 索引)]
    VER -.写.-> AUD[审计 JSONL<br/>只记 hash]
    ANS -.调.-> LLM[DeepSeek V4-pro<br/>探活失败自动降级离线桩]
```

> 注意：这里**不是** "Agent 自主决定要不要检索"（ReAct），而是**规则路由 + 条件边**。
> 原因写在 `docs/06`：越界意图必须拥有最高优先级，而"让模型自己决定要不要检索"没法保证它一定拦得住。

## 目录结构

```
Agent/
├── agent/                  # LangGraph 编排（当前 8 个节点）
│   ├── state.py            # 状态契约（TypedDict + reducer）
│   ├── graph.py            # 图装配 + 三处条件边 + SQLite checkpoint
│   ├── llm.py              # 模型适配层（key 探活 + 失败降级离线桩）
│   ├── rewrite.py          # 口语 → 法条措辞（17 个场景概念 + 权重）
│   ├── memory.py           # 多轮会话记忆（追问识别 / 意图继承 / 上下文查询）
│   ├── verify.py           # 结果校验（引用 / 数字 / 引文 / 主体）
│   ├── mcp_client.py       # MCP 客户端封装
│   └── nodes/
│       ├── guard.py        # 入口守卫（注入拦截 + 脱敏），图内第一个节点
│       ├── route.py        # 4 类意图路由（规则版，可审计）
│       ├── rewrite.py      # 改写节点
│       ├── retrieve.py     # 多路检索 + 主体过滤
│       ├── answer.py       # 生成（按意图切换 prompt）
│       ├── verify.py       # 校验节点（只标注，不改写）
│       ├── refuse.py       # 越界拒答（不检索）
│       └── license.py      # 证照到期确定性计算（算完即结束）
├── shop/                   # 门店域（长期记忆 + 计算 + 报告）
│   ├── models.py           # 门店档案 / 证照数据结构
│   ├── rules.py            # 到期规则与风险分级（全部对应条文原文）
│   └── report.py           # 生成 Markdown 自查报告
├── mcp_server/
│   └── server.py           # MCP 工具服务（4 个工具，stdio）
├── rag/                    # 检索层
│   ├── config.py / splitter.py / ingest.py / retriever.py / multi_query.py
├── utils/
│   ├── security.py         # 脱敏四类号码 + 注入/越权词表
│   ├── audit_log.py        # JSONL 审计（只记 hash，不记原文）
│   └── ragas_compat.py     # ragas 0.3.1 的 import 垫片
├── scripts/
│   ├── fetch_corpus.py / run_agent.py / run_store_check.py
│   ├── probe_agent32.py    # Agent 验收 25 项（路由/证据/拒答/档案）
│   ├── probe_retrieval.py / probe_mq.py / probe_topk.py / probe_rewrite.py / probe_renew.py
│   └── demo_mcp.py         # MCP 工具验收（外部客户端调用）
├── eval/
│   ├── golden_set.json     # 黄金集 25 条
│   ├── hallucination_set.json  # 幻觉集 8 条
│   ├── run_eval.py         # 五指标评测
│   ├── eval_ragas.py       # ragas（faithfulness / answer_relevancy）
│   ├── reports/            # 每次评测的 md + json
│   └── bad_cases/regressions.jsonl  # 10 条坏例回归
├── data/
│   ├── raw_docs/           # 13 份官方语料 + manifest + sources
│   ├── vector_db/          # Qdrant 本地库（618 片段）+ bm25 索引
│   ├── stores/             # 门店档案（长期记忆）
│   ├── sessions/           # 会话历史（跨进程多轮）
│   ├── checkpoints/        # 图状态 SQLite（断点恢复）
│   ├── audit/              # 月度审计日志 JSONL
│   ├── uploads/            # 预留：台账/证照文件解析
│   └── _archive/           # 不参与入库的样例与无文字层 PDF
├── reports/                # 生成的门店自查报告（Markdown）
├── docs/                   # 00~09 设计文档
├── test_env.py / pyproject.toml / .env.example
```

## 快速开始

```powershell
# 1. 依赖安装（uv 已锁定 Python 3.12，自动下载受管解释器）
uv sync

# 2. 配置密钥
Copy-Item .env.example .env
# 编辑 .env，填入 LLM_API_KEY

# 3. 环境自检
uv run python test_env.py
```

### 常用命令（每条都能直接跑）

```powershell
# 问一个合规问题（带 trace 与证据表）
uv run python -m scripts.run_agent "进货查验记录要保存多久？"

# 多轮：同一 session 记住上文（"那我要准备哪些材料？"）
uv run python -m scripts.run_agent "许可证快到期了要提前多久换证？" --session demo1
uv run python -m scripts.run_agent "那我要准备哪些材料？" --session demo1

# 证照到期自查 + 生成 Markdown 报告
uv run python -m scripts.run_store_check --store data/stores/demo-naicha.json

# MCP 工具验收（4 个工具，外部客户端调用）
uv run python -m scripts.demo_mcp

# Agent 回归验收（25 项：路由 / 证据 / 拒答 / 档案分支）
uv run python -m scripts.probe_agent32

# 全量评测（33 条，会真实调用模型，约 10 分钟）
uv run python -m eval.run_eval
uv run python -m eval.run_eval --only G13,G19     # 只跑指定 ID，迭代时用

# ragas 指标
uv run python -m eval.eval_ragas

# 演示台（浏览器打开 http://localhost:8501）
uv run streamlit run app/streamlit_app.py
```

> **服务层定位**：Streamlit 页面只负责展示，所有判断都走 `agent.graph`——避免"UI 说的和 CLI 说的不一样"。
> 页面顶部会明示当前是**真模型**还是**降级草稿**（`offline_fallback`）。设计取舍见 `docs/10-服务层与演示台.md`。

> **磁盘注意**：uv 缓存、HuggingFace 模型缓存、临时目录默认全在 C 盘，体积动辄数 GB。本项目已把 `UV_CACHE_DIR=D:\uv-cache`、`HF_HOME=D:\hf-cache`、`FASTEMBED_CACHE_PATH=D:\hf-cache\fastembed` 固定到 D 盘，详见 `docs/01-环境搭建说明.md`。

## 路线图

- **V1.0（MVP，当前）**：上海地区 + 食品类小微门店；证照预警、台账自查、财税风险筛查；单 Agent + LangGraph
- **V1.1**：接入外卖平台（美团 / 饿了么）商家规则 RAG、违规通知工单解析
- **V2.0**：拆分为 A2A 多 Agent（合规核查 / 经营分析 / 事实审核）；后厨巡检照片多模态隐患识别

## 开发进度

按 9 步框架推进：需求确认 → 执行编排 → 需求理解 → 上下文/RAG → MCP 工具 → 结果校验 → 异常治理 → 安全权限 → 评测。

- [x] 第 1 步 需求确认与环境：`docs/00` 需求规格、`docs/01` 环境搭建（12 项自检全绿）
- [x] 第 2 步 上下文与 RAG：13 份官方语料入库（**618 片段 / 618 向量**）、BM25+向量混合检索、RRF 融合；9 个真实业务问题 top3 命中 **9/9**
- [x] 第 3 步 执行编排 · 3.1 最小状态机：`question → retrieve → answer`，LangGraph 1.2，无 key 走离线桩（`docs/05`）
- [x] 第 3 步 执行编排 · 3.2 意图路由 + 查询改写：4 类意图分叉、法条措辞改写、加权多路检索（原句 0.5 / 改写 1.0）、越界拒答不检索（`docs/06`）
- [x] 第 4 步 需求理解与记忆：门店档案 + 证照到期确定性计算 + 自查报告（`docs/07`）；多轮指代记忆（`agent/memory.py`，追问继承意图 + 上下文查询 w=0.6，`docs/08`）
- [x] 第 5 步 MCP 工具服务：4 个工具（证照天数 / 税率阈值 / 台账保存期 / 门店自查），stdio 可被外部客户端调用，验收 **4/4**（`docs/09`）
- [x] 第 6 步 结果校验：引用合法性 + 数字逐句支撑 + 长引文逐字可查 + 主体错配过滤（`agent/verify.py`，`docs/08`）
- [x] 第 7 步 异常治理：SQLite checkpoint 断点恢复、key 探活失败自动降级离线桩、模型 max_retries=2、检索空结果不 raise（`docs/08`）
- [x] 第 8 步 安全与权限：guard 作为**图内第一个节点**（注入/越权拦截 + 入口脱敏）、出口脱敏、JSONL 审计（只记 hash）（`docs/08`）
- [x] 第 9 步 评测体系：黄金集 25 条 + 幻觉集 8 条 + 五指标 + ragas（`eval/`，`docs/09`）
  - 定稿：意图 **100%**｜证据 **100%**｜关键事实 **100%**｜校验 **96%**｜诚实率 **100%**（33 条，0 异常）
  - 唯一一条校验未通过是**真阳性**：模型把"90 至 15 个工作日"挂在"有效期五年"的条款上，被校验器标出
  - ragas：faithfulness **0.651** / answer_relevancy **0.840**（judge=`deepseek-flash`；偏低成因见 `docs/09`）
  - 坏例回归样本 **10 条**：`eval/bad_cases/regressions.jsonl`

**已知缺口（如实记录，未用"已优化"掩盖）**
- 模型额度：曾因 DeepSeek `402 Insufficient Balance`（2026-11-24 00:39）全链路降级；已加 `offline_fallback`
  兜底（不崩、明示"这是草稿"）。恢复后重跑 `python -m eval.run_eval` 已验证数字可复现
- 证照工作日只排周末，未接法定节假日表；报告已标注偏差风险
- 主体过滤是词表规则，遇到"混合主体"长条款仍可能漏判（保留 `mixed` 标签但不剔除）
- 数字校验对"模型改写口径"（"五年"说成"60 个月"）无能为力——这类靠 ragas Faithfulness 兜
- `uploads/` 台账文件解析（Excel/图片）未做，MVP 只接受手填 JSON 档案
- 服务层只有 Streamlit 演示台，**没有鉴权、没有多用户隔离、没有容器化**；定位是"能演示"，不是"能上线"

## 校验器能查什么、不能查什么

这一节是**刻意写出来的**：一个校验器如果只说自己"能查"，用户就会以为它"都查了"。

**能查**（全部确定性、不调模型、结果可复现）：

| 检查 | 做法 | 抓什么 |
|---|---|---|
| 引用合法性 | `[证据N]` 的 N 必须在 1..N 之间 | 编造不存在的条文编号 |
| 数字支撑 | 按**句子**切分，句内数字须在该句引用证据的并集里找到 | 凭记忆补数字、把两个条文的数字串在一起 |
| 逐字引文 | `「…」` 内 ≥12 字须在某条证据原文中逐字出现 | 编造条文原话 |
| 主体适用 | 词表判定 适用 / 部分适用 / 主体不符 | 拿"小作坊"条款回答"餐饮店"问题 |

**不能查**（必须由人来看）：

- 某句话是否出自**它标的那一条**证据（只查"存在"，不查"归属"）
- 条文是否被**读对**（反过来说、漏掉限定条件，机器看不出来）
- 把**地方规定**当**全国规定**引用（口径层级需要业务判断）
- 换算型改述（"五年"写成"60 个月"）——数字合法但等价性无法机判

**三态判定**：`pass` / `needs_review` / `fail`。
- `fail` 只给**确定是错**（引用越界）；
- `needs_review` 给"机器判不了"（数字找不到支撑、引文对不上）；
- 不把"无法确认"说成"错误"，是因为被误伤的用户很快会学会无视这条提示；
  也不说成"正确"，因为那等于给幻觉盖章。

> 这套三态与"能查/不能查"的分界，参考了开源法律检索项目
> [tw-legal-rag](https://github.com/aa0101181514/tw-legal-rag) 的 citation check 设计：
> 它把"引用防护"当一等公民，并且**明确列出自己不能检查的项**。

## 免责声明

本项目为技术演示与实习作品，输出内容仅为合规自查辅助参考，不构成法律意见、财税意见或监管结论，使用者应自行核实并以官方渠道与执业机构意见为准。
