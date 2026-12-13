"""Agent 运行时状态：节点之间唯一的数据契约。

三个设计决定（面试可讲）：
1) 用 TypedDict 而不是 Pydantic：LangGraph 的节点只返回"要改的那几个字段"，
   Pydantic 会对整张表做校验、补默认值，反而拖慢；TypedDict 是纯类型提示，零运行时开销。
2) total=False：所有字段可选。第一个节点只填 question，最后一个节点才填 answer，
   强制必填会让每个节点都得把整张表补齐，很难写。
3) trace 用 Annotated[list[str], operator.add]：
   这是 LangGraph 的"增量合并"机制（reducer）。节点只 return 新的一条日志，
   框架自动把多条日志追加而不是覆盖——将来做并行分支（同时跑证照自查和台账自查）时，
   两条分支的日志不会互相吃掉。
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


class Hit(TypedDict, total=False):
    """一条检索证据。刻意用 dict 而不是 RetrievalChunk 对象：
    第 7 步要接 checkpoint（把状态存进 SQLite 以便断点恢复），
    存进去的必须是可 JSON 序列化的东西，自定义对象会直接报错。
    """

    citation: str
    text: str
    title: str
    article: str
    doc_type: str
    status: str
    effective_date: str
    source_url: str
    subject: str
    score: float


TRACE_RESET = "__TRACE_RESET__"


def trace_reducer(current: list[str] | None, update: list[str] | None) -> list[str]:
    """trace 的合并规则：默认追加，遇到 reset 标记则清空重来。

    为什么不用 operator.add：
        接了 SQLite checkpoint 之后，同一个 thread_id 的第二次请求会**从磁盘恢复**上一轮的 trace，
        operator.add 会把它当成"同一轮的日志"继续往上堆。
        实测两轮就堆到 16 行；一个店主问十句，trace 会变成两百行，日志本身成了噪音。

    为什么需要 reset 而不是在展示层截断：
        checkpoint 里存的也不该是历史轨迹——它占空间、也会让"断点恢复"看起来像"历史回放"。
        在入口处清一次，比在每个出口处减一次更可靠。

    为什么 update 为空列表时保留 current：
        节点有时会 return {"trace": []}（比如某分支没有话说），那不是"清空"的意思，
        是"我这条没日志"。把两种意图分开，才不会出现"某次请求日志莫名其妙没了"。
    """
    if not update:
        return list(current or [])
    if update[0] == TRACE_RESET:
        return list(update[1:])
    return list(current or []) + list(update)


class AgentState(TypedDict, total=False):
    question: str            # 用户这一轮问的原话
    city: str                # 门店所在城市，用于检索时的元数据过滤
    store: dict              # 门店档案（长期记忆）：有档案时，证照类问题可直接算，不必检索
    intent: str              # 路由结果：policy_qa / license_check / tax_check / out_of_scope
    queries: list[str]       # 多路查询：原句 + 法条短语改写句（rewrite 节点产出）
    query_weights: list[float]  # 每路查询的融合权重（原句 0.5 / 改写句 1.0）
    hits: list[Hit]          # 检索到的证据（多路合并后 top-N）
    retrieval_unavailable: bool
    evidence: str            # 证据拼成的 prompt 文本块
    answer: str              # 最终回答
    answer_mode: str
    citations: list[str]     # 回答里引用到的条文标题（第 6 步要做逐字校验）
    verify: dict             # 第 6 步校验结论（引用是否合法、数字是否有支撑）
    history: list[dict]      # 多轮对话历史（第 4 步的记忆：role/content）
    blocked: str             # 第 8 步：非空表示被入口守卫拦下（injection），图直接结束
    t0: float                # guard 记下的起点时间戳，审计节点用它算耗时
    trace: Annotated[list[str], trace_reducer]   # 执行轨迹：**本次请求**为范围，见 trace_reducer
    
# 意图枚举（与 route 节点、answer 节点的分支一一对应，避免字符串拼错）
INTENTS = ("policy_qa", "license_check", "tax_check", "out_of_scope")
