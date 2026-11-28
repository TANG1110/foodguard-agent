"""第 5 步（客户端）：从 Agent 这一侧调用 MCP 工具。

为什么不用 import 直接调函数：
    那样确实更快，但等于把工具和 Agent 绑死，"暴露给外部"就成了一句空话。
    走 MCP 协议虽然多了一次进程启动（约 1-2 秒），换来的是：
    工具清单可被 --list 看见、参数可被 schema 校验、崩溃互相隔离。

为什么同步封装（asyncio.run）：
    Agent 的节点是同步函数，MCP 客户端是异步 API。在节点里到处 await 会把整条链路
    改成 async，收益为零、改动量很大。用一个 sync 边界把异步圈在工具调用这一处。

性能提醒：
    **一个 Client 会话里连续调多个工具，只启一次子进程**。
    反复 call_tool（每次新建 Client）会把 1 秒的启动开销乘以调用次数——
    演示时看不出来，批量跑评测时会非常明显。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "mcp_server" / "server.py"


def _result_data(result: Any) -> Any:
    data = getattr(result, "data", None)
    if data is None:
        data = getattr(result, "structured_content", None)
    if data is not None:
        return data
    return [getattr(c, "text", str(c)) for c in (result.content or [])]


def list_tools() -> list[dict[str, Any]]:
    """列出服务暴露的工具（名字 + 描述 + 入参 schema）。"""
    from fastmcp import Client

    async def _go():
        async with Client(SERVER) as client:
            tools = await client.list_tools()
            out = []
            for t in tools:
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
                out.append(
                    {
                        "name": t.name,
                        "description": (t.description or "").split("\n")[0],
                        "required": schema.get("required", []),
                    }
                )
            return out

    return asyncio.run(_go())


def call_tools(calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    """在一个会话里连续调多个工具（只启一次子进程）。"""
    from fastmcp import Client

    async def _go():
        async with Client(SERVER) as client:
            return [_result_data(await client.call_tool(name, args)) for name, args in calls]

    return asyncio.run(_go())


def call_tool(name: str, arguments: dict[str, Any]) -> Any:
    """单次调用（方便零散场景）。"""
    return call_tools([(name, arguments)])[0]
