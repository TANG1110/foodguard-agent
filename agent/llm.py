"""模型适配层：有 key 走真模型，没 key 走离线桩。

为什么单独一层（而不是在节点里直接 new ChatOpenAI）：
1) 变量隔离：编排层先跑通，再接真模型。接上后出问题，一定是模型/prompt 层，而不是图结构层。
2) 可重复：演示、CI、给别人复现都不依赖网络和额度。
3) 可替换：换 DeepSeek / 通义 / 豆包方舟只改 .env 的四行，业务代码一行不动。

这是个很典型的"防腐层"（adapter）设计，面试时可以直接说：
"我把 LLM 当成外部不可靠依赖，用适配层把它隔离在业务之外。"
"""

from __future__ import annotations

import logging
import os
from typing import Any

from rag.config import settings

log = logging.getLogger("agent.llm")


def llm_available() -> bool:
    """有 key 才算可用。空字符串 / 纯空格都算没有。"""
    return bool(os.getenv("LLM_API_KEY", "").strip())


def get_llm(temperature: float | None = None) -> Any | None:
    """返回一个可 .invoke() 的模型；没有 key / key 无效返回 None，由调用方决定怎么降级。

    为什么返回 None 而不是抛异常：
    抛异常会让"没配 key"变成一个阻断性问题，整个图跑不完；
    返回 None 让调用方自己决定"降级成模板回答"还是"要求用户配 key"——控制权在业务层。
    """
    if not llm_available():
        log.warning("LLM_API_KEY 为空 → 使用离线桩（templated answer），仅验证状态流转")
        return None

    from langchain_openai import ChatOpenAI

    key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    model = os.getenv("LLM_MODEL", "deepseek-v4-pro").strip()
    temp = settings_temperature() if temperature is None else temperature

    # 关键：必须显式传 api_key。
    # 不传的话 langchain-openai 会去读系统里的 OPENAI_API_KEY，
    # 那是另一把 key（历史上踩过：.env 里是对的，请求却用了系统那把手 401）。
    ok, reason = _probe_key(base_url, key)
    if not ok:
        log.error("在线模型不可用（%s）→ 降级为离线桩，先保证图能跑完", reason)
        return None

    log.info("使用在线模型：%s（base_url=%s）", model, base_url or "官方默认")
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=key,
        temperature=temp,
        timeout=60,
        max_retries=2,
    )


_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


def _probe_key(base_url: str | None, key: str) -> tuple[bool, str]:
    """用 /models 接口验证 key 是否可用（免费、不消耗 token），结果缓存。

    为什么不在调用出问题时再判断：
    chat 接口失败后错误类型混杂（401 / 402 余额不足 / 429 限流 / 模型不存在），
    在第 7 步统一处理很难分清到底是"人错了"还是"网错了"。
    先做一次廉价探活，把"配置错"这类确定性问题和"运行期波动"分开。
    """
    cache_key = f"{base_url or 'default'}|{key[-6:]}"
    if cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    import json
    import urllib.error
    import urllib.request

    url = (base_url or "https://api.deepseek.com/v1").rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        models = [m.get("id", "") for m in body.get("data", [])]
        result: tuple[bool, str] = (True, "ok：" + ", ".join(models[:4]))
    except urllib.error.HTTPError as e:
        result = (False, f"HTTP {e.code}（key 尾号 {key[-4:]} 被拒，检查是否过期/无额度）")
    except Exception as e:  # 网络类
        result = (False, f"连不上 {url}：{type(e).__name__}")

    _PROBE_CACHE[cache_key] = result
    return result


def settings_temperature() -> float:
    try:
        return float(os.getenv("LLM_TEMPERATURE", "0.1"))
    except ValueError:
        return 0.1
