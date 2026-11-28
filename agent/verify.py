"""第 6 步：结果校验（治"看起来对、其实错"的三类病）。

三类病，来自真实 bad case，不是假设：
1. **引用越界**：答案写 [证据7]，但只给了 5 条证据 —— 模型在编编号。
2. **数字无支撑**：答案说"6 个月"，引文里根本没有这个数 —— 模型在凭印象补。
3. **主体错配**：问的是"餐饮店没建台账"，引的是"食品小作坊"的条款 ——
   条款内容对，但**管的人不对**。这是最隐蔽的一类，读起来毫无破绽。

设计原则：**校验器只判断，不改写。**
改写会把"模型错了"变成"校验器替它猜"，错因就查不出来了。
校验器只做两件事：给出结构化结论 + 在答案末尾如实标注。

为什么用规则而不是再叫一次 LLM 打分：
- 规则可解释：能说出"哪个数字没找到"，而不是"我觉得不太对"（0.72 分）。
- 规则免费、确定、可回归：同一个答案永远得到同一个结论，适合当 CI。
- LLM 打分留给第 9 步的评测集（那里要的是整体质量趋势，不是逐条判定）。
"""

from __future__ import annotations

import re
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


# ---------------------------------------------------------------- 数字核对

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
_CN_NUM_RE = re.compile(r"[零一二两三四五六七八九十百千万亿]+")


def cn_to_int(s: str) -> int | None:
    """中文数字转整数，够用就行：十五 / 六万 / 五千 / 九十个工作日 里截出的「九十」。

    不做"一百零五"这种完整解析之外的花活 —— 校验器不需要完美，只需要能把
    "六"和"6"对上。做不到的部分宁可放过（漏报），也不要误报（把对的判成错的）。
    """
    if not s:
        return None
    total, section = 0, 0
    num = 0
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit >= 10000:
                total += (section + num) * unit
                section, num = 0, 0
            else:
                section += (num or 1) * unit
                num = 0
        else:
            return None
    return total + section + num


_SCALED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(万|亿|千|百)")
_SCALE = {"万": 10000, "亿": 100000000, "千": 1000, "百": 100}

# 这些不是"事实数字"，是**标识符**：标准号、条号、公告号、年份。
# 不剔掉它们，校验器就会把"GB 31654-2021"里的 31654 当成一个需要引文支撑的数字，
# 于是正确的回答被判成错的。误报比漏报更伤——它会训练用户不信任校验结论。
_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # GB 31654-2021 / GB/T 31654—2021 都要能匹配（斜杠和 T 都是可选的）
    re.compile(r"GB(?:\s*/\s*T)?\s*\d+(?:\.\d+)?(?:[—\-－]\d{4})?"),
    re.compile(r"第\s*[0-9零一二两三四五六七八九十百千]+(?:\.[0-9]+)*\s*条"),
    re.compile(r"公告\s*[0-9]{4}\s*年\s*第\s*[0-9]+\s*号"),
    re.compile(r"[0-9]{4}\s*年"),
    re.compile(r"第\s*[0-9]{1,4}\s*号"),  # 文号：第 10 号公告 / 第 19 号
    re.compile(r"主席令\s*第[^，。；\s]*号"),
    # 引用标记本身也是标识："[证据3]" 里的 3 不是事实数字
    re.compile(r"\[证据\s*[0-9]+\]"),
    # 附件编号："附件1-7、1-8" 里的 7/8 是文件里的图号，不是事实
    re.compile(r"附件\s*[0-9]+(?:[-—－][0-9]+)?(?:[、,，][0-9]+(?:[-—－][0-9]+)?)*"),
    # 条目序号："1）2）3）" / "（1）（2）" / "3. xxx" / "2、" 都是列表编号
    re.compile(r"[（(]\s*[0-9]{1,2}\s*[）)]"),
    re.compile(r"[0-9]{1,2}\s*[）)]"),
    re.compile(r"[0-9]{1,2}\s*\.\s"),
    re.compile(r"[0-9]{1,2}\s*、"),
)

# 数值区间："3-9万" 是**一个事实的两个端点**，要两端一起缩放。
# 不单独处理的话，正则会先把「9万」换成 90000，剩下一个裸 9，
# 然后在证据里找不到 9 —— 于是正确引用税率表的回答被判成错的（G19 真实踩到）。
_RANGE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*[-—－~～至]\s*([0-9]+(?:\.[0-9]+)?)\s*(万|亿|千|百)?")


def _strip_codes(text: str) -> str:
    out = text
    for p in _CODE_PATTERNS:
        out = p.sub(" ", out)
    return out


def numbers_in(text: str) -> set[int]:
    """抽出文本里所有"事实数字"（阿拉伯 + 中文），统一成 int 集合。

    处理顺序很重要：
    1. 先剔标识符（标准号/条号/年份/附件号/序号/引用标记）—— 它们不是事实；
    2. 再把区间整体缩放（"3-9万" → 30000、90000）；
    3. 最后处理单个数 + 中文数字（"六"→6）。

    为什么"顺序"值得写进注释：如果先缩放再剔序号，"3-9万" 里的 "9万" 已经被替换掉，
    序号正则就再也看不到它——问题变成不可修。
    """
    out: set[int] = set()
    text = _strip_codes(text)

    def _scale_range(m: re.Match[str]) -> str:
        unit = _SCALE.get(m.group(3) or "", 1)
        lo = int(float(m.group(1)) * unit)
        hi = int(float(m.group(2)) * unit)
        out.add(lo)
        out.add(hi)
        return " "

    text = _RANGE_RE.sub(_scale_range, text)
    rest = _SCALED_RE.sub(lambda m: f" {int(float(m.group(1)) * _SCALE[m.group(2)])} ", text)
    for m in re.findall(r"\d+(?:\.\d+)?", rest):
        try:
            out.add(int(float(m)))
        except ValueError:
            pass
    for m in _CN_NUM_RE.findall(text):
        v = cn_to_int(m)
        if v is not None:
            out.add(v)
    return out


_REF_RE = re.compile(r"\[证据(\d+)\]")


def check_answer(answer: str, hits: list[dict]) -> dict[str, Any]:
    """校验一条回答。返回结构化结论，不修改答案。"""
    n = len(hits)
    refs = [int(x) for x in _REF_RE.findall(answer)]

    bad_refs = [r for r in refs if r < 1 or r > n]
    cited = sorted({r for r in refs if 1 <= r <= n})
    unused = [i for i in range(1, n + 1) if i not in cited]

    # 逐字引用：answer 里的「……」必须在某条证据原文中逐字出现。
    # 只校验**长引文**（≥12 字）：模型常用「食品经营许可证」这种短引号包裹术语，
    # 那不是"引用原文"，把它当引文核对会产生大量误报。
    quote_mismatch: list[str] = []
    for q in re.findall(r"[「“]([^」”]{12,})[」”]", answer):
        if not any(q in (h.get("text") or "") for h in hits):
            quote_mismatch.append(q[:28])

    # 数字支撑：**按句子判定，不是按"[证据N]之后的一整段"**。
    # 为什么改：一句里常常连写 [证据1][证据2]，按段切会把后半句全算给证据2，
    # 于是"证据1 里有的数字"被判成没支撑（真实踩过，G03 封签题）。
    # 正确口径：句内出现的所有证据编号**取并集**，数字落在任一篇里就算有支撑。
    unsupported: list[str] = []
    if n:
        for sentence in re.split(r"[。；\n]", answer):
            refs_in_sentence = [int(x) for x in _REF_RE.findall(sentence)]
            valid = [r for r in refs_in_sentence if 1 <= r <= n]
            if not valid:
                continue
            ev_nums: set[int] = set()
            for r in valid:
                ev_nums |= numbers_in(hits[r - 1].get("text") or "")
            for val in numbers_in(sentence):
                # 0/1/2 这种小数字常出现在序号、条数里，误报率高，直接放过
                if val in (0, 1, 2) or val >= 1900:  # 年份一律放过
                    continue
                if val not in ev_nums:
                    # 上下文片段：答案里写的是中文数字（"九十个工作日"），而 val 是阿拉伯数字，
                    # 所以常常搜不到 → 曾输出成 "90（）" 这种空括号，很蠢。
                    # 改法：搜不到就只显示数字，不硬凑一个空壳。
                    ctx = re.search(rf"[^\s，。；]*{val}[^\s，。；]*", sentence)
                    snippet = ctx.group(0).strip() if ctx else ""
                    unsupported.append(f"{val}（{snippet}）" if snippet else str(val))

    # 三态判定（学自 tw-legal-rag 的 pass / needs_review / fail）：
    #   fail          —— 引用了不存在的编号。这是"我确定它错了"，属于硬错。
    #   needs_review  —— 数字找不到支撑、引文对不上。可能是模型换算口径（"五年"写成"60 个月"）、
    #                    也可能是幻觉。**机器无法判定**，所以不能冒充成"错"，也不该冒充成"对"。
    #   pass          —— 两类问题都没有。
    #
    # 为什么二态不够：把"我没法确认"判成"错"，用户很快学会忽略这条提示；
    # 判成"对"，则等于纵容幻觉。中间态是唯一诚实的选项。
    if bad_refs:
        status = "fail"
    elif unsupported or quote_mismatch:
        status = "needs_review"
    else:
        status = "pass"
    ok = status == "pass"
    return {
        "ok": ok,                       # 兼容旧调用方与评测口径：只有 pass 才算通过
        "status": status,               # pass / needs_review / fail
        "cited": cited,
        "unused": unused,
        "bad_refs": bad_refs,
        "quote_mismatch": quote_mismatch,
        "unsupported_numbers": unsupported,
        "coverage": round(len(cited) / n, 3) if n else 0.0,
    }


def render_notice(result: dict[str, Any]) -> str:
    """把校验结论写成人话，附在答案末尾。

    为什么不静默修正：用户看到"这句我核过了/这句我没核到"，
    比看到一句完美的假话有价值得多。合规场景里，诚实是功能不是态度。

    三态的语气必须不同（学自法律领域引用查核的做法）：
      fail         → 明确说"发现错误"，让人停手
      needs_review → 说"请复核"，不说"错了"——否则用户会开始无视这条提示
    """
    status = result.get("status") or ("pass" if result.get("ok") else "needs_review")
    if status == "pass":
        return ""

    bits: list[str] = []
    if result["bad_refs"]:
        bits.append(f"引用了不存在的证据编号 {result['bad_refs']}")
    if result["quote_mismatch"]:
        bits.append(f"引号内容在原文件中未逐字找到（{len(result['quote_mismatch'])} 处）")
    if result["unsupported_numbers"]:
        bits.append(f"以下数字未在引文中找到：{'、'.join(result['unsupported_numbers'][:4])}")

    if status == "fail":
        return "\n\n> ⛔ 系统校验发现引用错误：" + "；".join(bits) + "。以上内容请勿直接采用，请以官方原文为准。"
    return (
        "\n\n> ⚠️ 系统校验提示需人工复核：" + "；".join(bits)
        + "。这不代表结论一定错（可能是换算或表述差异），但也无法由机器确认，请核对原文。"
    )
