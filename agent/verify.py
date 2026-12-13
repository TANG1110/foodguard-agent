"""对政策结论进行确定性的引用与数值校验。"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import Any

# ---------------------------------------------------------------- 主体识别

# "我们服务谁"：上海小微餐饮（含个体户、奶茶店、小吃店）
TARGET_TERMS = (
    "餐饮服务",
    "食品经营者",
    "食品生产经营者",
    "食品生产经营企业",
    "餐饮服务提供者",
    "食品销售者",
    "入网餐饮",
)

# "不管我们"：写的是别的主体（条款可能对，但适用对象错）
OFF_TERMS = (
    "小作坊",
    "食品摊贩",
    "农业投入品",
    "食用农产品",
    "集中用餐单位",
    "学校食堂",
    "托幼机构",
    "养老机构",
    "建筑工地",
    "保健食品生产",
    "婴幼儿配方食品生产",
    "特殊食品生产",
    "餐具、饮具集中消毒服务单位",
    "食品添加剂生产",
)


def classify_subject(text: str) -> str:
    """给一条证据定主体：target（对我们有效）/ other（管别人）/ mixed（两者都有）/ unknown。

    注意：**不是"含小作坊就丢"**。
    食品安全法第 126 条后文会提到"食用农产品"，但主条款管的正是食品生产经营者 ——
    这种叫 mixed，必须留，只提示模型"别把小作坊那半句当成你的义务"。
    """
    has_target = any(t in text for t in TARGET_TERMS)
    has_off = any(t in text for t in OFF_TERMS)
    if has_target and has_off:
        return "mixed"
    if has_target:
        return "target"
    if has_off:
        return "other"
    return "unknown"


def filter_by_subject(hits: list[dict], question: str) -> tuple[list[dict], list[str]]:
    """丢掉"只管别人"的证据；mixed 保留但打标。

    例外：**用户问的就是别的主体**（"小作坊要不要办证"）时不过滤 ——
    过滤器的职责是纠错配，不是不让它回答别的问题。
    这是所有过滤器最容易写错的地方：把"不相关"和"不是我们服务的对象"混为一谈。
    """
    asked_off = any(t in question for t in OFF_TERMS)
    if asked_off:
        return hits, []

    kept: list[dict] = []
    notes: list[str] = []
    for h in hits:
        tag = classify_subject(h.get("text", ""))
        if tag == "other":
            notes.append(f"剔除主体错配证据：{h.get('citation', '?')}")
            continue
        out = dict(h)
        out["subject"] = tag
        kept.append(out)
    return kept, notes


# ---------------------------------------------------------------- 证据校验

_DIGITS = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
_SCALE = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
_REF = re.compile(r"\[证据\s*(\d+)\]")
_QUOTES = re.compile(r"「([^」]+)」|“([^”]+)”")
_CODE = re.compile(
    r"GB(?:\s*/\s*T)?\s*\d+(?:\.\d+)?(?:[—\-－]\d{4})?"
    r"|(?:\d{4}\s*年\s*)?第\s*[0-9零一二两三四五六七八九十百千]+(?:\.[0-9]+)*\s*[条号]"
    r"|附件\s*[0-9]+(?:[-—－][0-9]+)?"
)
_UNITS = (
    r"(?:个?工作日|个?自然日|个?月|万元|元|天|日|年|小时|分钟|平方米|平米|°C|摄氏度|次|份|项|名|人|家|%)"
)
_NUMBER = r"(?:\d+(?:\.\d+)?[百千万亿]?|[零〇一二两三四五六七八九十百千万亿]+)"
_QUANTITY = re.compile(
    rf"(?P<percent>百分之)?(?P<first>{_NUMBER})"
    rf"(?:\s*(?:至|到|[-—~～])\s*(?P<last>{_NUMBER}))?"
    rf"\s*(?P<unit>{_UNITS})?"
)
_DATE = re.compile(r"(?<!\d)(\d{4})(?:年|-)(\d{1,2})(?:月|-)(\d{1,2})(?:日)?(?!\d)")
_ALIASES = {"日": "天", "自然日": "天", "个自然日": "天", "个工作日": "工作日", "个月": "月",
            "平米": "平方米", "摄氏度": "°C", "℃": "°C"}
_SAFE_ABSTENTION = {
    "现有资料未覆盖，建议人工复核",
    "现有资料不足以确认，请核对主管部门公布的原文",
}


def cn_to_int(s: str) -> int | None:
    if not s or any(char not in _DIGITS and char not in _SCALE for char in s):
        return None
    if all(char in _DIGITS for char in s):
        return int("".join(str(_DIGITS[char]) for char in s))
    total = section = number = 0
    for char in s:
        if char in _DIGITS:
            number = _DIGITS[char]
        elif _SCALE[char] >= 10000:
            total += (section + number) * _SCALE[char]
            section = number = 0
        else:
            section += (number or 1) * _SCALE[char]
            number = 0
    return total + section + number


def _as_quantity(value: str, unit: str) -> tuple[str, str]:
    if value[0].isdigit():
        multiplier = _SCALE.get(value[-1], 1)
        quantity = Decimal(value[:-1] if multiplier != 1 else value) * multiplier
    else:
        quantity = Decimal(cn_to_int(value) or 0)
    if unit == "万元":
        quantity *= 10000
        unit = "元"
    return (str(quantity.normalize()), _ALIASES.get(unit, unit))


def _quantities(text: str) -> dict[tuple[str, str], str]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"^\s*(?:[-*•]+|\(?\d{1,2}(?:[)、]|\.(?!\d)))\s*", "", text)
    text = _CODE.sub("", _REF.sub("", text))
    # 先核对完整日期，避免把同一段落的年月日拆开后误配。
    found = {
        (f"{int(year):04d}-{int(month):02d}-{int(day):02d}", "日期"): match.group(0)
        for match in _DATE.finditer(text)
        for year, month, day in [match.groups()]
    }
    for match in _QUANTITY.finditer(_DATE.sub(" ", text)):
        first, last = match["first"], match["last"]
        unit = "%" if match["percent"] else match["unit"] or ""
        if not unit and not any(char.isdigit() for char in first) and not last:
            continue
        if last and last[-1] in "百千万亿" and first[-1].isdigit():
            first += last[-1]
        for item in (first, last):
            if item:
                found[_as_quantity(item, unit)] = match.group(0).strip()
    return found


def numbers_in(text: str) -> set[Decimal]:
    """提取可数值化的量。校验器还会比较单位与日期。"""
    return {Decimal(value) for value, unit in _quantities(text) if unit != "日期"}


def _claims(answer: str) -> list[str]:
    # 常见书写顺序「结论。[证据1]」归到前一句。其他位置不能借用下一段的引用。
    answer = re.sub(r"([。；！？])([ \t]*(?:\[证据\s*\d+\])+)", r"\2\1", answer)
    claims: list[str] = []
    start = 0
    quote_end = ""
    for index, char in enumerate(answer):
        if quote_end:
            if char == quote_end:
                quote_end = ""
        elif char in "「“":
            quote_end = "」" if char == "「" else "”"
        elif char in "。；！？\n":
            claims.append(answer[start:index].strip())
            start = index + 1
    claims.append(answer[start:].strip())
    return [part for part in claims if part]


def _normalise_excerpt(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return compact.lstrip("-•*").removeprefix("摘录：").strip("「」“”")


def check_answer(answer: str, hits: list[dict]) -> dict[str, Any]:
    """逐条核对引用、逐字引文、带单位与日期的量。语义适用性仍需人工判断。"""
    n = len(hits)
    refs = {int(x) for x in _REF.findall(answer)}
    cited = sorted(ref for ref in refs if 1 <= ref <= n)
    bad_refs = sorted(refs - set(cited))
    missing_source_refs = [ref for ref in cited if not hits[ref - 1].get("source_url")]
    quote_mismatch: list[str] = []
    unsupported: list[str] = []
    uncited = 0
    unmatched = 0
    quantities = [_quantities(hit.get("text", "")) for hit in hits]
    for claim in _claims(answer):
        if claim in _SAFE_ABSTENTION or not _REF.sub("", claim).strip():
            continue
        local_refs = [int(ref) for ref in _REF.findall(claim) if 1 <= int(ref) <= n]
        if not local_refs:
            uncited += 1
            continue
        texts = [hits[ref - 1].get("text", "") for ref in local_refs]
        excerpt = _normalise_excerpt(_REF.sub("", claim))
        source_excerpts = {
            _normalise_excerpt(part)
            for text in texts
            for part in re.split(r"[。；！？\n]", text)
        }
        if excerpt not in source_excerpts:
            unmatched += 1
        for first, second in _QUOTES.findall(claim):
            quote = first or second
            if not any(quote in text for text in texts):
                quote_mismatch.append("引文与本句引用的证据不符")
        supported = set().union(*(quantities[ref - 1] for ref in local_refs))
        unsupported.extend(label for key, label in _quantities(claim).items() if key not in supported)

    status = "pass"
    if bad_refs:
        status = "fail"
    elif not cited or uncited or unmatched or unsupported or quote_mismatch or missing_source_refs:
        status = "needs_review"
    return {
        "ok": status == "pass",
        "status": status,
        "cited": cited,
        "unused": [index for index in range(1, n + 1) if index not in cited],
        "bad_refs": bad_refs,
        "quote_mismatch": quote_mismatch,
        "unsupported_numbers": list(dict.fromkeys(unsupported)),
        "uncited_claims": uncited,
        "unmatched_claims": unmatched,
        "missing_source_refs": missing_source_refs,
        "coverage": round(len(cited) / n, 3) if n else 0.0,
    }


def render_notice(result: dict[str, Any]) -> str:
    """给未通过的回答生成不含失败草稿的用户提示。"""
    if result.get("ok"):
        return ""
    if result.get("status") == "fail":
        return "发现引用错误，无法给出可靠结论。请核对下方材料并人工复核。"
    return "现有材料未能支持可靠结论。请核对下方材料，并向主管部门人工复核。"
