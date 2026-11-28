"""FoodGuard 演示台（Streamlit 单页）。

为什么是 Streamlit 而不是 FastAPI + 前端：
    这个项目的价值在"看得见的推理过程"——哪几路查询、召回了什么、校验通过了没、报告长什么样。
    这些用一页表单就能完整呈现。FastAPI 要先写接口、再写前端，多出来的工作量不产生新信息。
    **演示台的目标是让人在 3 分钟内看懂，不是让人能对接。**

为什么所有能力都从 agent.graph 调，而不是在这里另写一套逻辑：
    演示台一旦自己写一套"顺手"的判断，就会变成"UI 说的和 CLI 说的不一样"。
    UI 只负责展示，判断一律走图——这样 trace 里看到的就是真实执行路径。

已知限制（写在页面上，不藏着）：
    - 模型额度不足时会自动降级为"证据装配草稿"，页面顶部能看到黄色提示
    - 门店档案只接受 JSON，不支持上传 Excel/图片（见 README 已知缺口）
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.graph import build_graph  # noqa: E402
from agent.verify import classify_subject  # noqa: E402
from ledger import build_report as build_ledger_report  # noqa: E402
from ledger import check as check_ledger  # noqa: E402
from ledger import load as load_ledger  # noqa: E402
from ledger import verdict as ledger_verdict  # noqa: E402
from ledger.schema import LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE  # noqa: E402
from shop.models import StoreProfile  # noqa: E402
from shop.report import build_report  # noqa: E402
from shop.rules import assess  # noqa: E402

STORE_DIR = ROOT / "data" / "stores"
UPLOAD_DIR = ROOT / "data" / "uploads"
SAMPLE_DIR = ROOT / "data" / "samples"

st.set_page_config(page_title="FoodGuard · 小微餐饮合规自查", page_icon="🍜", layout="wide")


@st.cache_resource(show_spinner="正在加载检索库（618 片段）……")
def get_app():
    """图只编译一次：每次提问都重建会重复加载 Qdrant 与 BM25，慢十倍。"""
    return build_graph()


def _banner(state: dict) -> None:
    """把'这次不是真模型'这件事说清楚。

    为什么不静默降级：用户以为在看模型输出，其实在看模板装配的草稿，
    拿去当依据是要出事的。信任靠明示，不靠默认。
    """
    traces = " ".join(state.get("trace") or [])
    if "offline_fallback" in traces:
        st.warning("本次在线模型调用失败（额度/限流），回答由**证据装配草稿**生成，未经语言润色。", icon="⚠️")
    elif any("offline" in t for t in (state.get("trace") or [])):
        st.info("当前为**离线草稿模式**（未配置或不可用的大模型），仅验证检索与引用装配。", icon="🧪")


def _render_answer(state: dict) -> None:
    st.write(state.get("answer", "（无回答）"))

    verify = state.get("verify") or {}
    if verify and not verify.get("skipped"):
        if verify.get("ok"):
            st.success(f"结果校验通过｜引用 {len(verify.get('cited', []))} 条，覆盖率 {verify.get('coverage')}", icon="✅")
        else:
            reason = []
            if verify.get("bad_refs"):
                reason.append(f"越界引用 {verify['bad_refs']}")
            if verify.get("unsupported_numbers"):
                reason.append(f"无支撑数字 {verify['unsupported_numbers'][:3]}")
            if verify.get("quote_mismatch"):
                reason.append(f"引文不符 {verify['quote_mismatch'][:2]}")
            st.error("结果校验未通过：" + "；".join(reason), icon="🚫")

    hits = state.get("hits") or []
    if hits:
        with st.expander(f"依据原文（{len(hits)} 条）", expanded=False):
            for i, h in enumerate(hits, start=1):
                tag = classify_subject(h.get("text", ""))
                label = {"target": "适用", "mixed": "部分适用", "other": "主体不符", "unknown": "未判定"}.get(tag, tag)
                st.markdown(f"**[证据{i}] {h.get('citation', '')}**　`{label}`　{h.get('doc_type', '')}｜{h.get('status', '')}")
                st.caption(h.get("text", "")[:600])

    traces = state.get("trace") or []
    if traces:
        with st.expander("执行轨迹（trace）", expanded=False):
            for t in traces:
                st.text("· " + t)

    expander_titles = state.get("citations") or []
    if expander_titles:
        st.caption("引用到的条文：" + "；".join(expander_titles))


def page_chat() -> None:
    st.subheader("① 问一句，看它怎么答、怎么自证")

    left, right = st.columns([3, 2])
    with left:
        store_files = sorted(STORE_DIR.glob("*.json")) if STORE_DIR.exists() else []
        options = ["（不加载门店档案）"] + [p.name for p in store_files]
        picked = st.selectbox("加载门店档案（证照类问题会走确定性计算）", options, index=0)
        store = None
        if picked != "（不加载门店档案）":
            store = json.loads((STORE_DIR / picked).read_text(encoding="utf-8"))
            st.caption(f"已加载：{store.get('name', '')}｜{store.get('district', '')}｜持证 {len(store.get('licenses', []))} 项")
    with right:
        if st.button("开始新会话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = f"ui-{date.today():%Y%m%d}-{len(st.session_state.get('messages', []))}"
        st.caption(f"会话 ID：`{st.session_state.get('session_id', '')}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"ui-{date.today():%Y%m%d}-1"

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                _render_answer(msg["state"])

    question = st.chat_input("例：许可证快到期了要提前多久换证？ / 那我这个月要不要交税？")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("路由 → 改写 → 检索 → 生成 → 校验……"):
                app = get_app()
                state = app.invoke(
                    {
                        "question": question,
                        "city": "上海",
                        "trace": [],
                        "store": store,
                        "history": [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages
                            if m["role"] == "user"
                        ],
                    }
                )
            _banner(state)
            _render_answer(state)

        st.session_state.messages.append({"role": "assistant", "content": state.get("answer", ""), "state": state})


def page_store() -> None:
    st.subheader("② 门店档案 → 到期自查 → 下载报告")

    store_files = sorted(STORE_DIR.glob("*.json")) if STORE_DIR.exists() else []
    if not store_files:
        st.info("还没有门店档案。先在 `data/stores/` 放一个 JSON（可参考 demo-naicha.json）。")
        return

    picked = st.selectbox("选择门店", [p.name for p in store_files])
    today = st.date_input("基准日（改它能看到风险等级随时间变化）", value=date.today())

    raw = (STORE_DIR / picked).read_text(encoding="utf-8")
    with st.expander("查看/编辑档案 JSON（不写回文件）", expanded=False):
        edited = st.text_area("档案内容", raw, height=240, label_visibility="collapsed")

    try:
        data = json.loads(edited)
        profile = StoreProfile.from_dict(data)
        risks = assess(profile, today)
    except Exception as e:
        st.error(f"档案解析失败：{type(e).__name__}: {e}")
        return

    cols = st.columns(4)
    high = [r for r in risks if "高" in r.level or "过期" in r.level]
    mid = [r for r in risks if r.level == "中风险"]
    cols[0].metric("高风险", len(high))
    cols[1].metric("中风险", len(mid))
    cols[2].metric("持证项", len(profile.licenses))
    cols[3].metric("基准日", f"{today:%m-%d}")

    st.dataframe(
        [
            {
                "项目": r.name,
                "到期日": r.expire_date or "无期限",
                # 统一成字符串：int 与 "—" 混排会让 pyarrow 序列化报类型推断失败
                "剩余天数": str(r.days_left) if r.days_left is not None else "—",
                "剩余工作日": str(r.workdays_left) if r.workdays_left is not None else "—",
                "等级": r.level,
                "下一步": r.action,
            }
            for r in risks
        ],
        use_container_width=True,
        hide_index=True,
    )

    report_md = build_report(profile, risks, today)
    st.download_button(
        "下载自查报告（Markdown）",
        data=report_md,
        file_name=f"{today:%Y%m%d}-{profile.name}-自查报告.md",
        mime="text/markdown",
        use_container_width=True,
    )
    with st.expander("预览报告全文", expanded=False):
        st.markdown(report_md)


def page_ledger() -> None:
    st.subheader("③ 进货台账 → 缺项校验 → 下载整改清单")

    st.caption(
        "只做**字段完整性与日期逻辑**的机器校验，不判断货物真假、不核验供货者资质真伪。"
        "所有结论可复现：同一个文件、同一个基准日，每次都出一样的清单。"
    )

    mode = st.radio(
        "文件来源",
        ["用仓库里的样本（合成数据）", "上传我自己的文件"],
        horizontal=True,
        label_visibility="collapsed",
        index=0,
    )

    target: Path | None = None
    if mode == "上传我自己的文件":
        up = st.file_uploader("支持 .xlsx / .csv（旧版 .xls 请先另存为 .xlsx）", type=["xlsx", "csv", "xlsm"])
        if up is not None:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            target = UPLOAD_DIR / up.name
            target.write_bytes(up.getbuffer())
            st.caption(f"已接收：`{up.name}`（{len(up.getbuffer()) / 1024:.1f} KB）")
        else:
            st.info("还没有选择文件。切到「用仓库里的样本」可以先看一份带问题的演示台账。")
            return
    else:
        samples = sorted(SAMPLE_DIR.glob("*")) if SAMPLE_DIR.exists() else []
        if not samples:
            st.info("样本还没生成。先跑 `python -m scripts.make_sample_ledger`。")
            return
        picked = st.selectbox("样本文件", [p.name for p in samples], index=0)
        target = SAMPLE_DIR / picked

    if target is None:
        return

    today = st.date_input("基准日（影响「未来日期」判定与保存期计算）", value=date.today())

    try:
        table = load_ledger(target)
    except Exception as e:
        st.error(f"读取失败：{type(e).__name__}: {e}")
        return

    issues = check_ledger(table, today)

    cols = st.columns(4)
    high = [i for i in issues if i.level == LEVEL_HIGH]
    mid = [i for i in issues if i.level == LEVEL_MID]
    notice = [i for i in issues if i.level == LEVEL_NOTICE]
    cols[0].metric("高风险", len(high))
    cols[1].metric("中风险", len(mid))
    cols[2].metric("提示", len(notice))
    cols[3].metric("数据行", table.total)

    st.caption(f"表头识别在第 {table.header_row + 1} 行｜识别到 {len(table.columns)} 列：{'、'.join(table.raw_columns[:12])}")

    if high:
        st.error(ledger_verdict(issues), icon="🔴")
    elif mid:
        st.warning(ledger_verdict(issues), icon="🟠")
    else:
        st.success(ledger_verdict(issues), icon="🟢")

    if issues:
        order = {LEVEL_HIGH: 0, LEVEL_MID: 1, LEVEL_NOTICE: 2}
        for issue in sorted(issues, key=lambda i: order.get(i.level, 9)):
            icon = {LEVEL_HIGH: "🔴", LEVEL_MID: "🟠", LEVEL_NOTICE: "🔵"}.get(issue.level, "⚪")
            with st.expander(f"{icon} [{issue.code}] {issue.title}", expanded=issue.level == LEVEL_HIGH):
                st.write(issue.detail)
                if issue.rows:
                    st.caption("涉及行：" + "、".join(issue.rows[:30]) + (" …" if len(issue.rows) > 30 else ""))
                if issue.is_threshold:
                    st.caption("⚠️ 本条依据是**本系统阈值，不是法规原文**。")
                elif issue.basis:
                    st.caption(f"依据：{issue.basis}")
                    if issue.quote:
                        st.caption(f"原文：「{issue.quote}」")

    report_md = build_ledger_report(target, table, issues, today)
    st.download_button(
        "下载整改清单（Markdown）",
        data=report_md,
        file_name=f"{today:%Y%m%d}-{target.stem}-台账校验报告.md",
        mime="text/markdown",
        use_container_width=True,
    )
    with st.expander("预览报告全文", expanded=False):
        st.markdown(report_md)


def page_about() -> None:
    st.subheader("④ 它是怎么想的（把设计摆出来）")
    st.markdown(
        """
**这条链路的关键不在"能答"，在"怎么防止答错"：**

1. **guard（图里第一个节点）**：注入/越权请求在这里被拦，手机号在这里被脱敏。位置在图里，不在入口函数里 —— 因为"只保护某个入口"等于没保护。
2. **route（规则路由，不是模型分类）**：越界判定优先级最高。让模型自己决定"要不要拒绝"，它总有概率答应。
3. **rewrite（口语 → 法条措辞）**：用"命中词长度"排序选子话题，因为"许可证"这种宽词会把"有效期"题带跑偏。
4. **retrieve**：多路加权融合 + **主体过滤**（问餐饮店时，小作坊条款会被剔除）。
5. **answer**：五条铁律，强制 `[证据N]`，禁止补数字。
6. **verify**：引用合法 / 数字逐句有支撑 / 长引文逐字可查 / 主体错配。**只标注，不改写** —— 改写会让错误消失，原因也消失。
7. **audit（图里最后一个节点）**：只记 hash，不记原文（原文里有员工姓名和电话）。

**两类计算从来不经模型：**
- 证照到期（`shop/rules.py`）：改一个基准日就重算，永远是同一个答案。
- 台账校验（`ledger/`）：缺哪列、哪天断档、这批记录还要留多久，全部是规则。
        """
    )
    st.caption("详细设计见 docs/05 ~ docs/11；评测见 eval/reports/。")


def main() -> None:
    st.title("🍜 FoodGuard · 上海小微餐饮合规自查")
    st.caption("ToB 垂直 Agent｜只做合规咨询：查依据、算到期、看台账｜不出法律意见、不代办申报")

    mode = st.sidebar.radio("功能", ["问答", "门店自查报告", "台账校验", "设计说明"], index=0)
    st.sidebar.markdown("---")
    st.sidebar.caption("边界")
    st.sidebar.markdown(
        "- 不出法律意见、不判处罚\n- 不代办申报、不生文书\n- 只读权限，不做任何提交\n- 不与监管系统联网核验"
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("15/60 天是本系统风险阈值，不是法规")

    if mode == "问答":
        page_chat()
    elif mode == "门店自查报告":
        page_store()
    elif mode == "台账校验":
        page_ledger()
    else:
        page_about()


main()
