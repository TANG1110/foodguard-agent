"""把节点拼成图（3.2：加入路由分叉）。

LangGraph 的三个概念，一句话记住：
    StateGraph(状态类型)  —— 声明"这张表长什么样"
    add_node(名字, 函数)   —— 声明"哪一步做什么"，函数返回值是"要更新的字段"
    add_edge(A, B)         —— 声明"谁之后接谁"；add_conditional_edges 声明"按条件分叉"

当前图结构：

          START
            │
          route（规则分类，4 类意图）
            │
     ┌──────┴───────────┐
  out_of_scope      其他三类
     │                 │
   refuse           rewrite（口语→法规术语，产出 2-3 路查询）
     │                 │
    END             retrieve（多路检索 + 名次融合）
                       │
                     answer（按意图切换 prompt 附加要求）
                       │
                      END

两个设计要点：
1) **条件边只放在 route 后面**：分叉点集中在一处，图的可读性最好；
   判断散在多个节点里，你以后很难回答"这句话到底走了哪条路"。
2) **refuse 分支不经过检索**：越界请求不该消耗检索资源，也不该拿到证据
   （否则模型可能拿着证据"顺手帮你办"）——这是安全边界的物理隔离。
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent import memory
from agent.nodes.audit import make_audit_node
from agent.nodes.guard import make_guard_node
from agent.nodes.answer import make_answer_node
from agent.nodes.license import make_license_node
from agent.nodes.refuse import make_refuse_node
from agent.nodes.retrieve import make_retrieve_node
from agent.nodes.rewrite import make_rewrite_node
from agent.nodes.route import make_route_node
from agent.nodes.verify import make_verify_node
from agent.state import TRACE_RESET, AgentState
from utils.security import mask_sensitive

log = logging.getLogger("agent.graph")
CHECKPOINT_PATH = Path(__file__).resolve().parents[1] / "data" / "checkpoints" / "langgraph.sqlite"


def get_checkpointer(path: Path | None = None):
    """第 7 步：把图状态存进 SQLite，进程挂了/关窗了还能接着跑。

    为什么用 SQLite 而不是内存字典：
    MemorySaver 活不过进程退出，"断点恢复"就只是演示里的一句台词。
    SQLite 文件在磁盘上，第二次启动 CLI 用同一个 thread_id 就能拿到上次的完整状态。

    为什么不用 Redis/Postgres：一个店主的一台电脑就是全部部署环境，
    引入外部服务只会让"能不能跑起来"多一个失败点。
    """
    target = path or CHECKPOINT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(target), check_same_thread=False)
        return SqliteSaver(conn)
    except Exception as e:  # 没装 sqlite saver 时退化为内存版，功能降级但不崩
        log.warning("SQLite checkpoint 不可用（%s），退化为内存 checkpoint", type(e).__name__)
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()


def _after_guard(state: AgentState) -> str:
    """守卫之后的分叉：拦下就直接结束，放行才进路由。"""
    return "end" if state.get("blocked") else "route"


def _branch(state: AgentState) -> str:
    """route 之后的分叉：只读 state，返回下一个节点的名字。

    三路，顺序有意义：
    - 越界 → 拒答（最高优先级，见 route 的说明）
    - 证照类 **且有门店档案** → 确定性计算（答案在你档案里，不在法规库里）
    - 其余 → 改写 + 检索
    """
    intent = state.get("intent") or ""
    if intent == "out_of_scope":
        return "refuse"
    question = state.get("question") or ""
    asks_for_own_expiry = any(word in question for word in ("什么时候到期", "几天到期", "快到期", "还有多久到期", "还剩", "有没有到期", "过期了吗"))
    asks_for_policy = any(word in question for word in ("规定", "提前", "怎么续", "如何续", "怎么办", "多久一次", "有效期是多久"))
    if intent == "license_check" and asks_for_own_expiry and not asks_for_policy:
        return "license"
    return "rewrite"


def build_graph(retriever: Any | None = None, llm: Any | None = "auto", checkpointer: Any | None = None):
    """组装并编译图 = 拿到一个可直接 .invoke(state) 的可执行对象。

    依赖注入（retriever / llm 从这里传进来）的好处：
    - 单测：传假 retriever，不碰向量库
    - 生产：不传，内部懒加载真对象
    - llm="auto"：按 .env 自动决定走真模型还是离线桩
    - checkpointer：传了就支持多轮/断点恢复；不传（默认）就是单次无状态，测试更快
    """
    if retriever is None:
        from rag.retriever import HybridRetriever

        retriever = HybridRetriever()
    graph = StateGraph(AgentState)
    graph.add_node("guard", make_guard_node())
    graph.add_node("route", make_route_node())
    graph.add_node("rewrite", make_rewrite_node())
    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("answer", make_answer_node(llm))
    graph.add_node("refuse", make_refuse_node())
    graph.add_node("license", make_license_node())
    graph.add_node("verify", make_verify_node())
    graph.add_node("audit", make_audit_node())

    # 守卫是**所有请求的第一个节点**：不管从 CLI、评测脚本还是别的 UI 进图，都绕不过去
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", _after_guard, {"end": "audit", "route": "route"})
    graph.add_conditional_edges(
        "route",
        _branch,
        {"rewrite": "rewrite", "refuse": "refuse", "license": "license"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "answer")
    # 第 6 步：生成之后先校验再交付。verify 不改主体内容，只在有问题时如实标注。
    graph.add_edge("answer", "verify")
    # 第 8 步：所有出口都汇到 audit —— 记录也必须在图里，否则又是一条"只在某个入口生效"的洞
    graph.add_edge("verify", "audit")
    graph.add_edge("refuse", "audit")
    # 证照算完直接结束：结果是"算出来的"，不能让模型再复述一遍（那是给幻觉留入口）
    graph.add_edge("license", "audit")
    graph.add_edge("audit", END)

    compiled = graph.compile(checkpointer=checkpointer)
    log.info("图已编译：9 个节点")
    return compiled


def run(
    question: str,
    city: str = "上海",
    store: dict | None = None,
    session_id: str = "",
    thread_id: str = "",
) -> AgentState:
    """一行调用：给问题，拿回完整状态（含 trace，方便调试）。

    - store：带门店档案时，证照类问题走确定性计算分支
    - session_id：会话记忆（写入 data/sessions/*.json，跨进程可用）
    - thread_id：图状态 checkpoint（写入 data/checkpoints/langgraph.sqlite）
    """
    checkpoint = get_checkpointer() if thread_id or session_id else None
    store = store or {}
    # LangGraph 先写输入快照，再运行 guard。进入持久化层前移除原始号码和人员字段。
    saved_store = {
        field: store[field]
        for field in ("name", "city", "district", "format", "area_sqm", "employees")
        if field in store
    } if checkpoint else store
    if checkpoint and store:
        saved_store["licenses"] = [
            {key: item[key] for key in ("type", "issue_date", "expire_date") if key in item}
            | ({"holder": f"人员 {index}"} if item.get("holder") else {})
            for index, item in enumerate(store.get("licenses", []), 1)
        ]
        saved_store = {
            field: mask_sensitive(value) if isinstance(value, str) else value
            for field, value in saved_store.items()
        }
    init: AgentState = {
        "question": mask_sensitive(question.strip()[:1501]), "city": city, "trace": [TRACE_RESET],
        "store": saved_store, "history": memory.load(session_id),
    }

    config = {"configurable": {"thread_id": thread_id or session_id}} if (thread_id or session_id) else None
    try:
        app = build_graph(checkpointer=checkpoint)
        state = app.invoke(init, config=config) if config else app.invoke(init)
    finally:
        conn = getattr(checkpoint, "conn", None)
        if conn is not None:
            conn.close()

    # 出口脱敏：防模型自己编出一个号码
    state["answer"] = mask_sensitive(state.get("answer", ""))
    safe_question = state.get("question", question)

    # 审计已经在图内（audit 节点）完成，这里不再重复写一条 —— 否则同一请求会记两次。

    if session_id and not state.get("blocked") and state.get("intent") != "out_of_scope":
        history = state.get("history") or []
        history.append({"role": "user", "content": safe_question, "intent": state.get("intent", "")})
        history.append({"role": "assistant", "content": state.get("answer", "")})
        memory.save(session_id, history, store_name=(store or {}).get("name", ""))
    return state
