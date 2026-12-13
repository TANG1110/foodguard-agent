"""第 4 步（下半）：会话记忆 —— 让"那我这个月要不要交税"知道"那"指谁。

为什么这件事不能只靠 checkpointer：
    checkpointer 存的是**图的执行状态**（哪个节点跑过、state 什么样），
    它解决"崩了能不能续上"，不解决"这句话里的'那'指的是什么"。
    语义指代属于业务，必须自己实现。

两条铁律（踩过就知道为什么）：
1) **只有判不出领域时才用历史**。当前句子已经明确说"交税"，
   历史里的"证照"就不该来抢戏——否则上下文会污染当前意图。
2) **历史只补主语，不改写意图**。上一轮问证照、这一轮问税，
   继承的只能是"哪家店"，不可能是"哪个意图"。

存储为什么用文件而不是全局变量：
    CLI 每跑一条命令就是一个新进程，内存里的 dict 活不过一行命令。
    文件（data/sessions/*.json）才能支撑"昨天聊到哪了，今天接着说"。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from utils.security import mask_sensitive

ROOT = Path(__file__).resolve().parents[1]
SESSION_DIR = ROOT / "data" / "sessions"

# 任何一个词出现，就认为"这句话自己说清了在问什么领域"
DOMAIN_WORDS: tuple[str, ...] = (
    # 财税
    "增值税", "个税", "所得税", "发票", "起征点", "免税", "小规模", "报税", "交税", "税率", "营业额", "流水",
    # 证照
    "许可", "备案", "到期", "换证", "延续", "开店", "办证", "健康证", "证照",
    # 日常合规
    "台账", "进货", "查验", "凭证", "健康", "体检", "消毒", "餐具", "封签", "留样", "冷链",
    "员工", "罚", "罚款", "自查", "报告", "外卖", "网络订餐", "储存", "温度",
)

# 这些词说明"这句话在接着上面说"
REFER_WORDS: tuple[str, ...] = (
    "那", "这", "它", "上面", "刚才", "前面", "还有", "另外", "继续", "顺便",
    "这家", "那个", "这个", "那家", "我呢", "还要", "还差", "再来",
)

FOLLOWUP_MAX_LEN = 22


def _has_domain(question: str) -> bool:
    q = question or ""
    return any(w in q for w in DOMAIN_WORDS)


def is_followup(question: str) -> bool:
    """判断"这句话是不是没头没尾"。

    两个信号任一成立即算追问：
    - 有明显指代词（那/它/刚才…）
    - 句子很短且一个领域词都没有（"要多久？""然后呢？"）

    为什么还要求"没有领域词"：反例"这些证要提前多久换"——
    长度不短、含"证"，是完整问题，不该被当成追问塞进上下文。
    """
    q = (question or "").strip()
    if not q:
        return False
    if _has_domain(q):
        return False
    if any(w in q for w in REFER_WORDS):
        return True
    return len(q) <= FOLLOWUP_MAX_LEN


def load(session_id: str) -> list[dict]:
    if not session_id:
        return []
    path = SESSION_DIR / f"{_safe(session_id)}.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _safe_history(payload.get("history", [])) if isinstance(payload, dict) else []
    except (json.JSONDecodeError, OSError):
        return []


def save(session_id: str, history: list[dict], store_name: str = "") -> Path:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    path = SESSION_DIR / f"{_safe(session_id)}.json"
    payload = {"history": _safe_history(history)}
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=SESSION_DIR, delete=False) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return path


def last_intent(history: list[dict]) -> str:
    for turn in reversed(history or []):
        if turn.get("role") == "user" and turn.get("intent"):
            return turn["intent"]
    return ""


def last_question(history: list[dict]) -> str:
    for turn in reversed(history or []):
        if turn.get("role") == "user" and turn.get("intent") != "out_of_scope":
            return turn.get("content", "")
    return ""


def inherit_intent(question: str, history: list[dict]) -> str:
    """追问时继承上一轮意图；不是追问、或上一轮也没意图，返回空串（表示不继承）。"""
    if not history or not question:
        return ""
    if not is_followup(question):
        return ""
    prev = last_intent(history)
    return prev if prev and prev != "out_of_scope" else ""


def context_query(history: list[dict]) -> str:
    """追问时额外生成的一路检索查询：把上一轮问题拿回来当上下文。

    注意权重给 0.6（低于当前改写句的 1.0）：
    上一轮只是一句背景，不能和"这一轮真正问的东西"平起平坐。
    """
    if not history:
        return ""
    prev = last_question(history)
    return prev if prev else ""


def _safe(session_id: str) -> str:
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session_id) and session_id.lower() not in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}:
        return session_id
    return "session-" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _safe_history(history: list[dict]) -> list[dict]:
    if not isinstance(history, list):
        return []
    return [
        {"role": turn["role"], "content": mask_sensitive(turn["content"]), "intent": turn.get("intent", "")}
        for turn in history[-40:]
        if isinstance(turn, dict) and turn.get("role") in {"user", "assistant"}
        and isinstance(turn.get("content"), str) and turn.get("intent") != "out_of_scope"
    ]
