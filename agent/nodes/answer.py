"""节点 2：生成回答。

这里有两个模式，都用同一个 prompt 结构，差别只在"谁来写这句话"：
    模式 A（有 key）：把 prompt 丢给真模型。
    模式 B（无 key）：不调模型，用"证据拼装"生成一份结构化草稿（离线桩）。

为什么离线桩也要认真写：它输出的格式必须和真模型一致（每条结论带 [证据N]），
否则你无法用离线结果去校验"引用装配逻辑"对不对——那第 6 步的逐字校验就没有基准。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from agent.llm import settings_temperature
from agent.state import AgentState, Hit

log = logging.getLogger("agent.nodes.answer")

SYSTEM_PROMPT = """你是"FoodGuard"，一个专门服务上海小微餐饮门店（奶茶店、小吃店、简餐、早餐店）的合规自查助手。

铁律（违反任何一条都算答错）：
1. 只能依据<证据>里的内容回答。证据里没有的，就说"现有资料未覆盖，建议咨询所在区市场监管局"。
2. 每条结论后面必须标注来源编号，格式 [证据1]、[证据2]。没有编号的结论等于废话。
3. 不确定时优先说"不确定"。不要推测、不要补全数字、不要用"通常""一般""大概"来掩盖没有依据。
4. 你不出法律意见、不判定处罚金额是否成立、不代替店主申报或提交任何材料。
   你的定位是"提醒风险 + 指出依据 + 告诉他下一步去问谁"。
5. 涉及具体期限（如 15 天、60 天）时，必须说明这是"本系统的风险阈值"，不是法规原文。

输出格式（简体中文，200 字以内，不要 markdown 标题）：
先一句话给结论 → 再 2-3 条要点（每条带 [证据N]）→ 最后一句"下一步做什么"。"""

# 意图专属要求：路由不只是分类标签，它必须真的改变输出形状，否则就是装饰。
INTENT_HINTS: dict[str, str] = {
    "policy_qa": "",
    "license_check": (
        "\n\n本次是「证照类」问题，额外要求："
        "\n- 必须点明证照全称（如「食品经营许可证」或「仅销售预包装食品备案」），不要只说「办个证」。"
        "\n- 必须给办理机关（区市场监管局）与办理渠道（一网通办）。"
        "\n- 如果问题涉及期限，明确区分「法规规定的期限」与「本系统的预警阈值」。"
    ),
    "tax_check": (
        "\n\n本次是「财税类」问题，额外要求："
        "\n- 必须把「法律规定」与「国务院/部委具体标准」分成两层说。"
        "例如增值税法只写「起征点由国务院规定」，具体月 10 万在配套公告里，不能混为一谈。"
        "\n- 只讲「是否达到起征点、适用哪个征收率、该留什么凭证」，绝不算应缴税额、绝不代办申报。"
    ),
}


def build_evidence(hits: list[Hit]) -> str:
    """把命中片段拼成带编号的证据块。编号就是后面 [证据N] 的 N。

    末尾附的一段「引用纪律」是刻意放在**证据块内部**而不是 system prompt 里：
    约束离数据越近越不容易被稀释。放在 system 里时，模型读到第 6 条证据
    已经忘了开头说过什么；写在这里，它在抄每一条时都看见一次。
    （这个做法来自法律 RAG 项目 tw-legal-rag：它们把 verification_instructions
     写进每个 bundle，而不是只写在提示词里。）
    """
    if not hits:
        return "（无检索结果）"
    blocks: list[str] = []
    for i, h in enumerate(hits, start=1):
        head = f"[证据{i}] {h.get('citation', '')}｜类型：{h.get('doc_type', '')}｜时效：{h.get('status', '')}"
        eff = h.get("effective_date") or "未标注"
        blocks.append(f"{head}｜生效：{eff}\n{h.get('text', '')}")
    discipline = (
        f"\n\n---\n【引用纪律（读到这里时生效）】\n"
        f"1. 只能引用 [证据1] ~ [证据{len(hits)}]，编号不得超出。\n"
        f"2. 条文里的数字、单位、期限必须与原文一致，不得换算或改用近似说法。\n"
        f"3. 某条结论在这些证据里找不到支撑时，不要给它编号，直接写「现有资料未覆盖」。\n"
        f"4. 引用同一条证据的多句话，各自都要标注；合并两句时不得只保留前一句的编号。"
    )
    return "\n\n".join(blocks) + discipline


def build_messages(question: str, evidence: str, city: str, intent: str = "policy_qa") -> list[dict[str, str]]:
    system = SYSTEM_PROMPT + INTENT_HINTS.get(intent, "")
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": f"门店所在城市：{city}\n\n<证据>\n{evidence}\n</证据>\n\n店主的问题：{question}",
        },
    ]


def _offline_answer(hits: list[Hit], question: str, intent: str = "policy_qa") -> str:
    """离线桩：不生成自然语言，只做"证据装配"，用来验证引用链路。

    它故意显得笨（就是把条文抄出来），因为它的职责不是"回答得好"，
    而是"证明检索到的东西能被正确编号、正确带进回答"。
    """
    if not hits:
        return "现有资料未覆盖这个问题，建议咨询所在区市场监管局，或补充上传相关文件后再自查。"

    # 这里刻意不用「」包住问题：离线草稿里"引号"会被第 6 步当成逐字引文去核对，
    # 而问题原句当然不会出现在证据里——一个模板符号就能造出一条假阳性。
    lines = [f"关于这个问题（原始提问：{question}），检索到 {len(hits)} 条依据，按相关度排序如下："]
    for i, h in enumerate(hits[:3], start=1):
        first_sentence = re.split(r"[。；\n]", h.get("text", "").strip(), maxsplit=1)[0]
        lines.append(f"- {first_sentence}。[证据{i}]")
    lines.append("下一步：以上条文为检索原文，未做法律适用判断；如需确认是否适用你的门店，请咨询所在区市场监管局。")
    lines.append("（当前为离线草稿模式：未接入大模型，仅验证检索与引用装配，未做语言润色。）")
    return "\n".join(lines)


def make_answer_node(llm: Any | None = None) -> Callable[[AgentState], dict]:
    def answer(state: AgentState) -> dict:
        question = state.get("question") or ""
        city = state.get("city") or "上海"
        intent = state.get("intent") or "policy_qa"
        hits = state.get("hits") or []

        evidence = build_evidence(hits)
        mode = "online" if llm is not None else "offline"
        degrade_note = ""

        if llm is None:
            text = _offline_answer(hits, question, intent)
        else:
            messages = build_messages(question, evidence, city, intent)
            try:
                resp = llm.invoke(messages)
                text = getattr(resp, "content", str(resp)).strip()
            except Exception as e:  # 第 7 步：运行期异常（402 欠费 / 429 限流 / 超时）
                # 为什么不能直接抛：一次欠费就把整张图打断，用户看到的是栈而不是答案。
                # 降级到"证据装配草稿" + 明确告知，比假装正常更诚实。
                status = getattr(e, "status_code", None)
                code = status if isinstance(status, int) else type(e).__name__
                log.warning("在线模型调用失败（%s）→ 降级为离线草稿", code)
                text = _offline_answer(hits, question, intent)
                mode = "offline_fallback"
                degrade_note = f"（在线模型本次调用失败：{code}；以下是按证据装配的草稿，未经语言润色。）"

        citations = [h.get("citation", "") for h in hits if h.get("citation")]
        log.info("生成完成（%s/%s，%d 字）", mode, intent, len(text))
        return {
            "answer": text,
            "citations": citations,
            "evidence": evidence,
            "trace": [
                f"answer: {mode} 模式｜intent={intent}｜引用 {len(citations)} 条证据"
                + (f"｜{degrade_note}" if degrade_note else "")
            ],
        }

    return answer


__all__ = ["make_answer_node", "build_evidence", "build_messages", "SYSTEM_PROMPT", "settings_temperature"]
