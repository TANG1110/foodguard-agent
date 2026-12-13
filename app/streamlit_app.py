"""Streamlit interface for policy questions and local self-checks."""

from __future__ import annotations

import base64
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit
from zipfile import BadZipFile, ZipFile

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from agent.verify import classify_subject
from ledger import build_report as build_ledger_report
from ledger import check as check_ledger
from ledger import load as load_ledger
from ledger import verdict as ledger_verdict
from ledger.schema import LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE
from shop.models import StoreProfile
from shop.report import build_report
from shop.rules import LEVEL_EXPIRED, LEVEL_REVIEW, assess
from utils.security import mask_sensitive

DEMO_STORE = ROOT / "data" / "stores" / "demo-naicha.json"
SAMPLE_DIR = ROOT / "data" / "samples"
SHANGHAI = timezone(timedelta(hours=8))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_WORKBOOK_BYTES = 40 * 1024 * 1024
LEDGER_SUFFIXES = {".csv", ".xlsx", ".xlsm"}
PAGES = ("政策问答", "联合自查", "门店自查", "台账校验", "设计说明")
QUICK_QUESTIONS = (
    "食品经营许可证到期前如何办理延续？",
    "进货查验记录需要保存多久？",
    "增值税小规模纳税人免税条件是什么？",
)

st.set_page_config(page_title="FoodGuard Agent · 上海餐饮合规自查", layout="wide")

@st.cache_data
def stylesheet():
    assets = ROOT / "app"
    hero = base64.b64encode((assets / "hero.png").read_bytes()).decode()
    css = (assets / "workbench.css").read_text("utf8")
    return "<style>" + css.replace("HERO_IMAGE", hero) + "</style>"


@st.cache_resource(show_spinner="正在加载政策检索库…")
def get_retriever():
    from rag.retriever import HybridRetriever
    return HybridRetriever()


@st.cache_resource
def get_app():
    from agent.graph import build_graph
    return build_graph(retriever=get_retriever())


def local_date() -> date:
    return datetime.now(SHANGHAI).date()


def demo_store() -> dict | None:
    try:
        return StoreProfile.from_file(DEMO_STORE).to_dict()
    except (OSError, ValueError, TypeError):
        return None


def _source_link(hit: dict) -> str | None:
    raw = hit.get("source_url") or hit.get("url") or ""
    try:
        url = urlsplit(raw)
        host = (url.hostname or "").lower().rstrip(".")
    except (TypeError, ValueError, AttributeError):
        return None
    if url.scheme == "https" and not url.username and not url.password and (
        host == "gov.cn" or host.endswith(".gov.cn")
    ):
        return quote(raw, safe=":/?#[]@!$&'*+,;=%-._~")
    return None


def render_answer(state: dict) -> None:
    verify = state.get("verify") or {}
    status = verify.get("status")
    traces = state.get("trace") or []
    offline = state.get("answer_mode") in ("offline", "offline_fallback") or any("offline" in trace for trace in traces)
    if offline:
        st.info("当前输出由检索证据直接装配。请按来源原文核对适用条件。")

    show_answer = True
    if status == "needs_review":
        st.warning("需人工复核 · 当前证据不足以支持明确结论")
    elif status == "fail" or (not status and verify.get("ok") is False):
        st.error("校验未通过 · 请根据原文人工复核")
        show_answer = status == "fail"
    elif status == "pass" or (verify.get("ok") and not verify.get("skipped")):
        st.success("引用校验通过 · 请核对条款的适用范围")
    elif state.get("blocked"):
        st.info("此请求超出了自查助手的服务范围。")
    elif verify.get("skipped") and (state.get("hits") or state.get("intent") in ("policy_qa", "tax_check")):
        st.warning("未取得可校验的政策结论 · 请人工复核")

    if show_answer:
        st.text(state.get("answer") or "当前没有可展示的结论。")

    hits = state.get("hits") or []
    if hits:
        used = set(verify.get("cited") or [])
        with st.expander(f"政策依据与检索片段 · {len(hits)} 条", expanded=offline or status in ("needs_review", "fail")):
            for index, hit in enumerate(hits, start=1):
                st.text(f"证据 {index} · {hit.get('citation') or hit.get('title') or '待确认标题'}")
                subject = classify_subject(hit.get("text", ""))
                label = {
                    "target": "主体匹配",
                    "mixed": "部分匹配",
                    "other": "主体不匹配",
                    "unknown": "主体待确认",
                }.get(subject, "主体待确认")
                metadata = [label, hit.get("status"), hit.get("effective_date")]
                if index in used:
                    metadata.append("回答已引用")
                st.text(" · ".join(str(value) for value in metadata if value))
                st.text(hit.get("text") or "暂无片段。")
                source = _source_link(hit)
                if source:
                    st.markdown(f"[打开政策发布页]({source})")
                else:
                    st.caption("来源库未记录可打开的官方链接，请按文件名及条款核对。")
                if index < len(hits):
                    st.divider()

    if traces:
        with st.expander("查看执行过程"):
            for trace in traces:
                st.text(trace)


def page_chat() -> None:
    messages = st.session_state.messages
    store = demo_store() if st.session_state.demo else None
    if st.session_state.demo and not store:
        st.warning("样例档案暂不可用，仍可查询政策。")
    if not messages:
        st.html('<div class="hero"><strong>门店合规，<wbr>有问题就问</strong><span>查政策原文，核对证照与台账</span></div>')
    prompt = None
    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                render_answer(message["state"])

    with st.container(key="compose"), st.form("ask", clear_on_submit=True, border=False):
        draft = st.text_area("经营合规问题", placeholder="输入你的问题，例如进货台账需要记录哪些信息？",
                             height=86, max_chars=500, label_visibility="collapsed")
        label, send = st.columns([8, 1], vertical_alignment="center")
        label.markdown(":material/menu_book:　政策检索")
        submitted = send.form_submit_button("", icon=":material/arrow_upward:", help="发送问题")
    text = draft if submitted else ""
    if not messages:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader("试试这样问")
            if st.button("换一组", icon=":material/shuffle:", type="tertiary"):
                st.session_state.alternate = not st.session_state.get("alternate", False)
        examples = ("健康证快到期了怎么办？", "进货台账要记录哪些信息？", "小规模纳税人起征点是多少？") if st.session_state.get("alternate") else QUICK_QUESTIONS
        cards = zip(st.columns(3), ("证照管理", "进货台账", "财税政策"), ("description", "assignment", "receipt_long"), examples)
        for index, (col, title, icon, example) in enumerate(cards):
            if col.button(f"**{title}**  \n{example}", icon=f":material/{icon}:", key=f"quick_question_{index}", width="stretch"):
                prompt = example
    st.html('<div class="foot">仅供自查参考，具体要求请以政策原文为准。请勿输入个人信息。</div>')
    question = (text or prompt or "").strip()
    if not question:
        return

    history = [
        {"role": message["role"], "content": message["content"]}
        for message in messages[-8:]
        if message["role"] == "user"
    ]
    masked = mask_sensitive(question)
    with st.chat_message("user"):
        st.text(masked)
    with st.chat_message("assistant"):
        try:
            with st.spinner("正在查找依据并核验结论…"):
                state = get_app().invoke(
                    {"question": question, "city": "上海", "store": store, "history": history, "trace": []}
                )
        except Exception:
            st.error("本次查询未完成。请稍后重试，或使用证照自查和台账校验。")
            return
        render_answer(state)

    if state.get("blocked"):
        return
    messages.append({"role": "user", "content": masked})
    visible_state = {
        key: state[key] for key in ("answer", "answer_mode", "verify", "hits", "trace", "intent") if key in state
    }
    messages.append({"role": "assistant", "state": visible_state})
    st.session_state.messages = messages[-16:]
    st.rerun()


def page_team():
    from agent.team import Case, EXAMPLE, ROLES

    st.header("联合自查")
    st.caption("证照、台账、财税可以一起问。系统只读核查，不提交材料。")
    st.caption("拆分问题　→　确认分工　→　并行核查　→　证据复核")
    ss = st.session_state
    if not ss.get("case") and (not ss.get("team_report") or ss.team_report.get("cancelled")):
        with st.form("team_plan"):
            question = st.text_area("每行一个问题，最多四个。请勿输入姓名、证件号或真实经营数据。",
                                    EXAMPLE.replace("？", "？\n").strip(), height=122, max_chars=800)
            sample = st.checkbox("同时核对虚构门店证照和合成进货台账", value=True)
            online = st.checkbox("启用在线模型选工具与复核（确认后发送脱敏问题及公开条文，每题最多 5 次模型调用）")
            submit = st.form_submit_button("生成分工计划", type="primary")
        if submit:
            ss.pop("team_report", None)
            try:
                class LazyModel:
                    def invoke(self, messages):
                        from agent.llm import get_llm
                        model = get_llm()
                        if model is None:
                            raise RuntimeError("model unavailable")
                        return model.invoke(messages)

                ss.case = Case(question, sample, get_retriever(), LazyModel() if online else None)
                ss.team_online = online
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
    if ss.get("case"):
        case = ss.case
        st.subheader("待确认的任务")
        st.caption(("在线模型复核" if ss.team_online else "离线核对 · 政策摘录须人工复核")
                   + ("　/　使用虚构档案及合成台账" if case.pending["sample"] else "　/　不加载门店数据"))
        for task in case.pending["tasks"]:
            with st.container(border=True, key=f"assignment{task['id']}"):
                st.markdown(f"**{task['id']:02}　{ROLES[task['role']][0]}**")
                st.text(task["question"])
                st.caption({"license": "证照日期核算或许可条款检索", "ledger": "进货查验记录与政策依据", "tax": "仅核对公开财税政策"}[task["role"]])
        with st.container(horizontal=True):
            yes = st.button("确认并执行", type="primary")
            no = st.button("取消计划")
        if yes or no:
            ss.pop("case")
            with st.spinner("正在处理任务…"):
                try:
                    ss.team_report = case.resume(yes)
                except Exception:
                    st.error("任务未完成，请重新生成计划。")
                    return
            st.rerun()
        return
    report = ss.get("team_report")
    if not report:
        return
    if report["cancelled"]:
        st.info("已取消，未执行核查。")
        return
    st.subheader("联合自查结果")
    st.caption(f"共 {len(report['items'])} 项　·　需人工复核 {report['review']} 项　·　模型调用尝试 {report['calls']} 次")
    labels = {"review": "需人工复核", "calculated": "日期已计算", "supported": "引用已核验"}
    for item in report["items"]:
        with st.container(border=True):
            st.markdown(f"**{item['id']:02}　{ROLES[item['role']][0]}　·　{labels[item['status']]}**")
            st.text(item["question"])
            if item["local"]:
                st.text(item["local"])
            st.caption(" → ".join(item["steps"]) + f"　·　{item['ms']} ms")
            render_answer(item)
    st.caption("结果仅供自查。证据编号在每个任务内独立，样例数据不能代表实际门店。")
    if st.button("清除结果并重新自查"):
        ss.pop("team_report")
        st.rerun()


def page_store() -> None:
    st.header("证照自查")
    st.caption("根据录入日期计算剩余时间与提醒等级。先用样例走一遍，也可以输入一个模拟到期日。")
    source = st.radio("档案来源", ("样例门店", "输入模拟日期"), horizontal=True, key="store_source")
    with st.form("store_check"):
        left, right = st.columns(2)
        with left:
            today = st.date_input("基准日", value=local_date(), key="store_date")
        if source == "输入模拟日期":
            with right:
                kind = st.selectbox("证照类型", ("食品经营许可证", "从业人员健康证明"))
            expiry = st.date_input("证照到期日", value=None, key="store_expiry")
        submitted = st.form_submit_button("生成自查报告", type="primary", use_container_width=True)

    if submitted:
        if source == "输入模拟日期":
            if expiry is None:
                st.warning("请填写模拟到期日。")
                return
            raw = {"name": "模拟门店", "licenses": [{"type": kind, "expire_date": expiry.isoformat()}]}
        else:
            raw = demo_store()
        if not raw:
            st.warning("样例档案不可用。请选择「输入模拟日期」。")
            return
        profile = StoreProfile.from_dict(raw)
        risks = assess(profile, today)
        st.session_state.store_result = profile, risks, today, source

    result = st.session_state.get("store_result")
    if not result or result[-1] != source:
        return
    profile, risks, as_of, _ = result
    st.text(f"{profile.name} · 基准日 {as_of:%Y-%m-%d}")
    high = sum(risk.level in {LEVEL_HIGH, LEVEL_EXPIRED} for risk in risks)
    mid = sum(risk.level == LEVEL_MID for risk in risks)
    review = sum(risk.level == LEVEL_REVIEW for risk in risks)
    columns = st.columns(3)
    for column, (label, value) in zip(columns, (("优先处理", high), ("中风险", mid), ("需复核", review))):
        column.metric(label, value)

    st.caption("工作日由工具按现有日历口径计算。涉及法定节假日、调休和办理期限，请核对官方安排。")
    for risk in risks:
        with st.container(border=True):
            st.text(f"{risk.name}  ·  {risk.level}")
            if risk.expire_date and risk.days_left is not None:
                days = f"剩余 {risk.days_left} 天" if risk.days_left >= 0 else f"已过期 {-risk.days_left} 天"
                st.text(f"到期日 {risk.expire_date} · {days}")
            st.text(risk.action)
            if risk.basis:
                with st.expander("查看提醒依据"):
                    st.text(risk.basis)
                    if risk.quote:
                        st.text(risk.quote)
                    for index, url in enumerate(risk.source_urls, start=1):
                        source = _source_link({"source_url": url})
                        if source:
                            st.markdown(f"[打开官方来源 {index}]({source})")

    st.download_button(
        "下载证照自查报告",
        data=build_report(profile, risks, as_of),
        file_name=f"{as_of:%Y%m%d}-证照自查报告.md",
        mime="text/markdown",
        use_container_width=True,
    )


def _read_upload(uploaded):
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in LEDGER_SUFFIXES:
        raise ValueError("请选择 CSV、XLSX 或 XLSM 文件。")
    if uploaded.size > MAX_UPLOAD_BYTES:
        raise ValueError("文件超过 5 MB。请拆分后再上传。")
    if suffix != ".csv":
        try:
            with ZipFile(uploaded) as workbook:
                if sum(part.file_size for part in workbook.infolist()) > MAX_WORKBOOK_BYTES:
                    raise ValueError("工作簿展开后超过 40 MB。请拆分后再上传。")
        except BadZipFile as exc:
            raise ValueError("无法识别工作簿。请重新另存为 XLSX。") from exc

    with TemporaryDirectory(prefix="foodguard-ledger-") as workdir:
        temporary_file = Path(workdir) / f"上传台账{suffix}"
        temporary_file.write_bytes(uploaded.getvalue())
        return load_ledger(temporary_file)


def page_ledger() -> None:
    st.header("台账校验")
    st.caption("检查进货查验记录的缺项、日期逻辑与保存期限。上传文件会在服务器临时读取，处理后删除。")
    mode = st.radio("文件来源", ("合成样本", "上传文件"), horizontal=True, key="ledger_source")
    sample_paths = sorted(path for path in SAMPLE_DIR.glob("*") if path.is_file() and path.suffix.lower() in LEDGER_SUFFIXES)
    if mode == "合成样本" and not sample_paths:
        st.warning("样本暂不可用。可在本地运行 python -m scripts.make_sample_ledger 生成。")
        return

    with st.form("ledger_check"):
        columns = st.columns(2)
        with columns[0]:
            today = st.date_input("基准日", value=local_date(), key="ledger_date")
        with columns[1]:
            if mode == "上传文件":
                uploaded = st.file_uploader("CSV / XLSX / XLSM，最大 5 MB", type=["csv", "xlsx", "xlsm"])
            else:
                picked = st.selectbox("样本文件", sample_paths, format_func=lambda path: path.name)
        submitted = st.form_submit_button("检查台账", type="primary", use_container_width=True)

    if submitted:
        if mode == "上传文件" and uploaded is None:
            st.warning("请先选择文件。")
            return
        try:
            if mode == "上传文件":
                table = _read_upload(uploaded)
                display_name = "上传台账"
            else:
                table = load_ledger(picked)
                display_name = picked.name
            issues = check_ledger(table, today)
        except ValueError as exc:
            st.warning(mask_sensitive(str(exc)).split("：", 1)[0])
            return
        except Exception:
            st.error("未能读取此台账。请重新导出 CSV 或 XLSX 后重试。")
            return

        st.session_state.ledger_result = {
            "mode": mode,
            "report": build_ledger_report(display_name, table, issues, today),
            "date": today,
            "name": display_name,
            "header": table.header_row + 1,
            "rows": table.total,
            "issues": issues,
        }

    result = st.session_state.get("ledger_result")
    if not result or result["mode"] != mode:
        return
    issues = result["issues"]
    as_of = result["date"]
    st.text(f"{result['name']} · 基准日 {as_of:%Y-%m-%d} · 第 {result['header']} 行识别为表头")
    counts = {level: sum(issue.level == level for issue in issues) for level in (LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE)}
    columns = st.columns(4)
    for column, (label, value) in zip(columns, (("数据行", result["rows"]), *counts.items())):
        column.metric(label, value)
    if counts[LEVEL_HIGH]:
        st.error(ledger_verdict(issues))
    elif counts[LEVEL_MID] or counts[LEVEL_NOTICE]:
        st.warning(ledger_verdict(issues))
    else:
        st.success("本次规则校验未发现问题。")

    if issues:
        relevant = st.radio("筛选问题", ("全部", LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE), horizontal=True)
        order = {LEVEL_HIGH: 0, LEVEL_MID: 1, LEVEL_NOTICE: 2}
        filtered = [issue for issue in issues if relevant == "全部" or issue.level == relevant]
        if not filtered:
            st.caption("此等级没有待核对的问题。")
        for issue in sorted(filtered, key=lambda item: order.get(item.level, 9)):
            with st.expander(f"{issue.level} · {issue.title}"):
                st.text(issue.detail)
                if issue.rows:
                    st.text("涉及行：" + "、".join(issue.rows[:30]) + ("，另有其他行" if len(issue.rows) > 30 else ""))
                if issue.is_threshold:
                    st.caption("这是系统提示阈值。")
                elif issue.basis:
                    st.text(issue.basis)
                if issue.quote:
                    st.text(issue.quote)

    st.download_button(
        "下载台账校验清单",
        data=result["report"],
        file_name=f"{as_of:%Y%m%d}-台账校验清单.md",
        mime="text/markdown",
        use_container_width=True,
    )


def page_about() -> None:
    st.header("设计说明")
    st.markdown("**联合自查** · 先由规则分配任务，确认后再并行执行。在线模式下，各专员从限定工具中选择检索策略，复核员可退回补查一次。离线模式只展示本地计算和候选条款。")
    st.markdown(
        """
| 模块 | 如何工作 |
| --- | --- |
| 政策问答 | 识别意图与门店类型，检索上海与适用的全国条文，生成带引用的回答。 |
| 证据核验 | 逐项核对引用、数字和引文，显示通过、需人工复核或未通过。 |
| 证照与台账 | 按日期和字段规则计算结果。页面可下载自查清单。 |
| 执行审计 | 每次问答记录运行状态和执行轨迹。结果卡可展开查看本轮过程。 |
        """
    )
    st.subheader("使用范围")
    st.markdown(
        """
- 面向上海小微餐饮门店，依据已收录的政策资料协助人工自查。
- 政策更新、门店实际资质及个案判断，请通过公开政策发布页或主管部门核对。
- 工具采用只读设计。报告用于自查，不用于代办申报、生成法律文书或判断会否受到处罚。
        """
    )


def switch_chat(index=None):
    ss = st.session_state
    selected = ss.recent.pop(index) if index is not None else []
    if ss.messages:
        ss.recent = [ss.messages, *ss.recent][:6]
    ss.messages = selected
    ss.page = PAGES[0]


def main() -> None:
    st.html(stylesheet())
    ss = st.session_state
    ss.setdefault("page", PAGES[0])
    ss.setdefault("recent", [])
    ss.setdefault("messages", [])
    with st.sidebar:
        st.html("""<div class="brand"><div>FoodGuard<span>Agent</span></div></div>""")
        st.button("新建对话", key="new", icon=":material/add:", width="stretch", on_click=switch_chat)
        st.markdown("**工作台**")
        for i, (name, icon) in enumerate(zip(PAGES, ("chat", "groups", "storefront", "layers", "info"))):
            st.button(name, key=f"nav{i}", icon=f":material/{icon}:", width="stretch",
                      type="primary" if ss.page == name else "tertiary",
                      on_click=ss.update, kwargs={"page": name})
        st.divider()
        st.markdown("**最近对话**")
        if not ss.recent:
            st.caption("新建对话后，可在这里切换本次会话的历史记录。")
        for i, chat in enumerate(ss.recent):
            st.button(chat[0]["content"][:16], key=f"past{i}", icon=":material/chat_bubble_outline:",
                      on_click=switch_chat, args=(i,), width="stretch")
        if ss.messages or ss.recent:
            if st.button("清空全部对话", type="tertiary"):
                ss.messages, ss.recent = [], []
                st.rerun()
        st.divider()
        st.toggle("使用样例门店档案", key="demo", help="仅用于政策问答中的证照日期计算。")
    st.html(f'<div class="crumb"><span>工作台　/　<b>{ss.page}</b></span><span>上海市</span></div>')
    pages = dict(zip(PAGES, (page_chat, page_team, page_store, page_ledger, page_about)))
    pages[ss.page]()


main()
