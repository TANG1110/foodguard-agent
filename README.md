# FoodGuard Agent · 上海小餐饮合规自查

FoodGuard 面向上海的奶茶店、小吃店、简餐店和早餐店。它把政策原文、门店填写的数据和自查结果放在一起，方便店主确认下一步需要查什么、补什么、找谁核实。

![FoodGuard 四页工作台的政策问答入口](docs/media/foodguard-workbench.png)

| 工作台 | 可以体验 |
| --- | --- |
| 政策问答 | 从公开语料检索与问题对应的条款，查看出处和校验结果 |
| 门店自查 | 用示例档案或模拟日期查看证照的到期提醒、优先级和建议 |
| 台账校验 | 用样例或 CSV／XLSX 检查进货查验台账的字段和记录，查看需补充的信息 |
| 设计说明 | 查看意图路由、检索、生成、校验、审计以及评测方式 |

自查结果仅供参考。证据不足或适用条件不明确时，系统标注需要复核。本项目的权限限于只读检索和计算，业务范围排除申报、监管材料提交、法律文书和个案处罚判定。

## 本地运行

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。从仓库根目录执行：

~~~powershell
uv sync --locked
uv run python test_env.py
uv run python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
~~~

打开终端显示的本地网址。门店自查和台账示例可先独立体验。首次运行政策问答前，构建本地检索索引：

~~~powershell
uv run python -m rag.ingest --dry-run
uv run python -m rag.ingest
~~~

首次建索引可能需要下载嵌入模型。在线模型通过本地 `.env` 配置，变量见 [配置模板](.env.example)。只启用本地检索时，问答以证据摘录和复核提示呈现。使用远程模型时，处理输入和证据的请求会发送到所配置的模型服务，演示请使用样例或脱敏数据。

## 工程实现

- **编排**使用 LangGraph 连接入口守卫、意图路由、确定性规则或检索生成，以及出口校验和审计。显式指定会话或线程时，可使用本地会话记录和 SQLite 检查点。
- **检索**以 BM25 和向量检索联合召回，用 RRF 合并排名，按适用地区、文档元数据和业务场景筛选候选。语料来源记录在 [公开来源清单](data/raw_docs/sources.json)。
- **生成与校验**让模型只返回候选原文的编号，由程序取回原句并绑定来源。校验器再检查引用、数字和文本。证据不足、编号错误或条件不明确时显示复核提示。
- **工具**用 MCP 暴露四种只读查询。工具检查日期、税务阈值和留存规则，或计算门店自查结果。工具的索引与输出格式见 [MCP 说明](docs/09-MCP与评测体系.md)。
- **数据**示例档案和台账随仓库提供。模型密钥、用户上传文件、会话、检查点和运行日志存放在本地运行目录或环境配置中。

## 验证与评测

2026 年 12 月 13 日在 DeepSeek V4 Flash 上复测，25 条黄金用例全部通过，8 条缺证据用例均按预期复核或拒答。另通过 18 项单测、34 项台账回归及 4 个 MCP 工具调用。指标覆盖本次用例。 [查看复测报告](eval/reports/eval-20261213-154535-933673.md)

~~~powershell
uv run python -m unittest discover -s tests
uv run python -m scripts.probe_ledger
uv run python -m scripts.demo_mcp
uv run python -m eval.run_eval --offline --only R01,R02,R04
uv run python -m eval.run_eval
~~~

评测包含 25 条黄金用例和 8 条缺证据用例，分别记录意图、证据、关键事实、校验通过、拒答和复核表现。报告区分离线模板、在线选句和降级路径。批量评测可用 `--strict` 令未通过的用例返回非零退出状态，报告默认写入 `eval/reports/`。历史报告对应各自的代码与模型版本。另可通过 `uv run python -m eval.eval_ragas --limit 3` 用配置好的模型运行 Ragas 抽样评测。

语料更新后，关闭正在使用该索引的服务，再运行 `uv run python -m rag.ingest --rebuild`。可通过 `QDRANT_PATH` 为验证任务选择独立目录，BM25 索引会和向量库写入同一目录。

公开法规可能更新，部署前应重新核对来源、适用日期和门店类别。作品演示优先使用仓库中的样例数据。

本项目使用 [MIT 许可证](LICENSE)。
