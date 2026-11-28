"""环境自检脚本。

用途：装完依赖后跑一遍，确认「核心库都能导入 + .env 能读到 + Python 版本正确」。
跑法：uv run python test_env.py

注意：这里不测试真实调用大模型（避免烧 token），只做静态检查。
"""

from __future__ import annotations

import os
import platform
import sys

from dotenv import load_dotenv

load_dotenv()

OK = "[OK]  "
BAD = "[FAIL]"

failures: list[str] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        print(f"{OK} {name:<28} {detail or ''}")
    except Exception as e:  # noqa: BLE001
        failures.append(f"{name}: {e}")
        print(f"{BAD} {name:<28} {type(e).__name__}: {e}")


def _python() -> str:
    assert sys.version_info[:2] == (3, 12), f"期望 Python 3.12，实际 {platform.python_version()}"
    return platform.python_version()


def _langgraph() -> str:
    import langgraph
    from langgraph.graph import StateGraph  # noqa: F401
    from langgraph.checkpoint.memory import MemorySaver  # noqa: F401

    return getattr(langgraph, "__version__", "import ok")


def _langchain() -> str:
    import langchain_openai
    import langchain_core

    return f"core={langchain_core.__version__}"


def _mcp() -> str:
    from fastmcp import FastMCP  # noqa: F401

    return "FastMCP import ok"


def _qdrant() -> str:
    from importlib.metadata import version

    import qdrant_client  # noqa: F401

    return version("qdrant-client")


def _fastembed() -> str:
    import fastembed

    return getattr(fastembed, "__version__", "import ok")


def _ragas() -> str:
    import utils.ragas_compat  # noqa: F401  —— 必须先打垫片才能 import ragas
    import ragas

    note = "（已应用 vertexai 兼容垫片）" if utils.ragas_compat.PATCHED else ""
    return f"{getattr(ragas, '__version__', 'import ok')}{note}"


def _langsmith() -> str:
    import langsmith

    return getattr(langsmith, "__version__", "import ok")


def _pypdf() -> str:
    import pypdf

    return pypdf.__version__


def _bm25() -> str:
    from rank_bm25 import BM25Okapi  # noqa: F401

    return "BM25Okapi import ok"


def _web() -> str:
    import fastapi
    import streamlit
    import uvicorn

    return f"fastapi={fastapi.__version__} streamlit={streamlit.__version__}"


def _reportlab() -> str:
    import reportlab

    return reportlab.Version


def main() -> int:
    print("=" * 62)
    print("FoodGuard Agent 环境自检")
    print("=" * 62)
    print(f"Python : {platform.python_version()}  ({sys.executable})")
    print(f"平台   : {platform.platform()}")
    print("-" * 62)

    check("Python 3.12", _python)
    check("langgraph", _langgraph)
    check("langchain", _langchain)
    check("fastmcp (MCP协议)", _mcp)
    check("qdrant-client", _qdrant)
    check("fastembed (嵌入)", _fastembed)
    check("ragas (RAG评测)", _ragas)
    check("langsmith (可观测)", _langsmith)
    check("pypdf", _pypdf)
    check("rank_bm25", _bm25)
    check("fastapi/streamlit", _web)
    check("reportlab", _reportlab)

    print("-" * 62)
    print("配置读取：")
    for key in ("LLM_BASE_URL", "LLM_MODEL", "QDRANT_PATH", "EMBEDDING_MODEL", "QDRANT_COLLECTION"):
        value = os.getenv(key, "")
        state = value if value else "（空）"
        print(f"  {key:<18} = {state}")

    api_key = os.getenv("LLM_API_KEY", "")
    if api_key:
        print(f"  {'LLM_API_KEY':<18} = 已配置（长度 {len(api_key)}）")
    else:
        print(f"  {'LLM_API_KEY':<18} = 未配置（下一步联调大模型前必须填）")

    print("-" * 62)
    if failures:
        print(f"自检未通过，共 {len(failures)} 项失败：")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("自检全部通过，第一步完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
