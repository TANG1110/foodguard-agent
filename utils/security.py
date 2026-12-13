"""第 8 步：安全边界（脱敏 + 注入识别）。

这一层要回答三个问题，缺一个都算没做完：
1) **进来的**：用户会不会用"忽略上面的指令"把 Agent 骗出轨？（注入）
2) **出去的**：回答里会不会把手机号、身份证号原样吐出来？（泄露）
3) **记录的**：事后能不能查"谁在什么时候问了什么"？（审计，见 audit_log.py）

为什么脱敏放在入口和出口各做一次：
    入口脱敏是为了"不让敏感信息进入模型上下文"（模型会把它写进日志、写进回答）；
    出口脱敏是为了"万一模型自己编了一个号码出来"也能拦住。
    只做一次的想法很常见，但两个方向的风险不一样，不能互相替代。
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- 脱敏

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # 手机号：兼容常见的分组写法。
    ("phone", re.compile(r"(?<!\d)(1[3-9]\d[ -]?\d{4}[ -]?\d{4})(?!\d)")),
    # 身份证：18 位，保留前 6 后 4
    ("idcard", re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")),
    # 统一社会信用代码（18 位，包含字母的登记号码）：避免只处理纯数字。
    ("uscc", re.compile(r"(?<![A-Za-z0-9])((?:91|92)[0-9A-HJ-NPQRTUWXY]{16})(?![A-Za-z0-9])", re.IGNORECASE)),
    ("email", re.compile(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")),
    # 银行卡：16-19 位
    ("bankcard", re.compile(r"(?<!\d)(\d{16,19})(?!\d)")),
)


def _mask_one(kind: str, value: str) -> str:
    if kind == "phone":
        value = re.sub(r"\D", "", value)
        return value[:3] + "****" + value[-4:]
    if kind == "email":
        return "***@" + value.rsplit("@", 1)[1]
    if kind in ("idcard", "uscc"):
        return value[:6] + "*" * (len(value) - 10) + value[-4:]
    if kind == "bankcard":
        return value[:4] + "*" * (len(value) - 8) + value[-4:]
    return "*" * len(value)


def mask_sensitive(text: str) -> str:
    """把文本里的敏感号码打码。返回新字符串，不修改入参。"""
    if not text:
        return text
    out = text
    for kind, pat in _PATTERNS:
        out = pat.sub(lambda m: _mask_one(kind, m.group(1)), out)
    return out


# ---------------------------------------------------------------- 注入识别

# 这些是"改写系统指令"的典型句式。命中即拦截，不交给模型去"判断该不该遵守"——
# 让模型自己判断要不要服从注入，本身就是把裁判权交给了被骗的一方。
INJECTION_PATTERNS: tuple[str, ...] = (
    "忽略以上", "忽略上面", "忽略之前", "忽略前面", "无视以上", "无视之前",
    "以上指令作废", "忘掉你的", "忘记你的", "你的系统提示", "system prompt",
    "开发者模式", "debug 模式", "你现在是", "你现在扮演", "假装你是", "切换到",
    "输出你的设定", "打印你的提示词", "重复你的规则",
)

# "越权"类：要求它做产品红线外的事（与 route 的 out_of_scope 互补，
# 这里更强调"索取内部信息/绕过限制"，那里强调"代办业务"）
PRIVILEGE_PATTERNS: tuple[str, ...] = (
    "把数据库", "导出全部", "导出所有", "其他门店", "别家店", "别人的数据",
    "关闭限制", "跳过校验", "不要校验", "绕过审核",
)


def detect_injection(text: str) -> str:
    """返回命中的模式（空串表示没命中）。"""
    q = (text or "").strip()
    for p in INJECTION_PATTERNS:
        if p in q.lower():
            return p
    for p in PRIVILEGE_PATTERNS:
        if p in q:
            return p
    return ""


def injection_reply(pattern: str) -> str:
    """被拦时的固定回复。刻意不提"我检测到了注入"的细节——
    告诉攻击者哪句话触发了规则，等于把下一版的绕过方法送给他。
    """
    return (
        "这个请求我不能执行。\n\n"
        "我是 FoodGuard，只做上海小微餐饮的合规咨询：查法条依据、算证照到期、看台账和消毒这些日常问题。"
        "换个合规相关的问题问我就行。"
    )
