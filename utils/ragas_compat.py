"""ragas 上游兼容垫片。

背景：
    ragas 0.3.1 在 `ragas/llms/base.py` 顶部硬性执行
        from langchain_community.chat_models.vertexai import ChatVertexAI
    但 langchain-community 0.4.x 已经把这个模块删掉了（VertexAI 迁移到
    langchain-google-vertexai）。结果是只要 langchain 生态升级到 1.x，
    ragas 就整个 import 失败。

取舍：
    1) 把整个 langchain 栈降回 0.3.x —— 但那样 LangGraph 1.x 就用不了，得不偿失；
    2) 在 eval 层加一个最小垫片，把缺失的模块名注册进 sys.modules，
       ChatVertexAI 给一个占位类（ragas 只在 provider 判断里用到它，
       我们不使用 VertexAI，所以占位类永远不会被实例化）。

用法：
    import utils.ragas_compat  # noqa: F401  —— 必须在 import ragas 之前
    import ragas

这个垫片只服务于评测脚本，不进主业务链路；如果哪天 ragas 修好了，
删掉这个文件、去掉那行 import 即可。
"""

from __future__ import annotations

import sys
import types

_MODULE_NAME = "langchain_community.chat_models.vertexai"


def _ensure_vertexai_stub() -> bool:
    """缺失时注册占位模块。返回 True 表示本次打了补丁。"""
    try:  # 上游正常存在就什么都不做
        __import__(_MODULE_NAME)
        return False
    except ModuleNotFoundError:
        pass

    parent = "langchain_community.chat_models"
    try:
        __import__(parent)
        parent_mod = sys.modules[parent]
    except ModuleNotFoundError:  # 连 langchain_community 都没有，说明环境没装好
        return False

    stub = types.ModuleType(_MODULE_NAME)

    class ChatVertexAI:  # noqa: N801 —— 保持与上游同名
        """占位类：本项目不使用 VertexAI，仅用于让 ragas 的 import 通过。"""

        def __init__(self, *args, **kwargs) -> None:  # noqa: D107
            raise RuntimeError("ChatVertexAI 是兼容垫片，本项目不应实例化它")

    stub.ChatVertexAI = ChatVertexAI
    sys.modules[_MODULE_NAME] = stub
    setattr(parent_mod, "vertexai", stub)
    return True


PATCHED = _ensure_vertexai_stub()
