"""语料采集脚本：把官方公开文件抓进 data/raw_docs。

为什么单独写成脚本而不是手工下载：
    1) 可复现 —— 换台电脑跑一遍就有完整语料，评审/面试现场不用等你去点网页；
    2) 可审计 —— 每个文件的来源 URL 记录在 sources.json，报告里的引用能一路追到官方页面；
    3) PDF 原样落盘（不做二次转换），HTML 只做「去标签取正文」，不修改任何条文内容。

用法：
    uv run python -m scripts.fetch_corpus            # 抓清单里所有能抓的
    uv run python -m scripts.fetch_corpus --only 31654
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import requests

from rag.config import RAW_DOCS_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("fetch")

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
TIMEOUT = 40


@dataclass
class Target:
    filename: str
    url: str
    kind: str  # pdf | html
    note: str = ""


# 全部为官方公开渠道；PDF 为官网附件，HTML 为政府网站正文页
TARGETS: list[Target] = [
    Target(
        "GB31654-2021_餐饮服务通用卫生规范.pdf",
        "https://amr.hainan.gov.cn/ztzl/spaqzxzz/flfg/202505/P020250516568221945681.pdf",
        "pdf",
        "海南省市场监管局官网附件",
    ),
    Target(
        "餐饮服务食品安全操作规范.md",
        "https://www.nlx.gov.cn/openness/grassroots/6603411/33164311.html",
        "html",
        "市监总局2018年第12号公告正文（淮南那份PDF是扫描件、无文字层，弃用；本页为全文3万字符）",
    ),
    Target(
        "食品安全法实施条例.md",
        "https://www.gov.cn/zhengce/content/2019-10/31/content_5447142.htm",
        "html",
        "国务院令第721号，中国政府网政策库全文",
    ),
    Target(
        "食品经营许可和备案管理办法.md",
        "https://www.gov.cn/gongbao/2023/issue_10606/202307/content_6894763.html",
        "html",
        "国务院公报2023年第21号",
    ),
    Target(
        "上海市食品安全条例.md",
        "https://scjgj.sh.gov.cn/903/20230425/b4bd922b0e714d68afc7743143d9656f.html",
        "html",
        "上海市市场监管局公布的条例正文（2023版，2026修改内容另存一份）",
    ),
    Target(
        "上海市食品安全条例_2026修改决定.md",
        "https://www.shrd.gov.cn/shrd/gk/content/9d813f5d-3248-4a08-9ee8-68d5837dc524.html",
        "html",
        "上海市人大常委会公告〔十六届〕第七十一号，2026-01-01施行",
    ),
    Target(
        "上海市食品经营许可和备案管理实施办法.md",
        "https://www.shanghai.gov.cn/202411bmgfxwj/20240612/be911f0c824142288d99719650c3f45e.html",
        "html",
        "上海市政府政策文件库",
    ),
    Target(
        "上海市食品经营许可审查细则.md",
        "https://www.shanghai.gov.cn/gwk/affairs/content/0019@2c984ad69bf3cd47019c0349ac593a31",
        "html",
        "上海市政府政策文件库",
    ),
    Target(
        "增值税优惠政策衔接_2026年第10号.md",
        "https://szs.mof.gov.cn/zhengcefabu/202601/t20260131_3983036.htm",
        "html",
        "财政部税政司，2026-01-01施行",
    ),
    Target(
        "增值税小规模纳税人减免增值税_2023年第19号.md",
        "https://www.gov.cn/zhengce/zhengceku/202308/content_6896287.htm",
        "html",
        "中国政府网政策库，执行至2027-12-31",
    ),
    Target(
        "小规模纳税人月销售额10万元免税指引.md",
        "https://www.chinatax.gov.cn/chinatax/n810356/n3010387/c5211011/content.html",
        "html",
        "国家税务总局政策解读",
    ),
]


# ---------------------------------------------------------------- HTML 取正文


class _TextExtractor(HTMLParser):
    """极简 HTML → 文本：跳过脚本/样式，块级标签转换行。

    踩过的坑：不要把 meta / link 放进 SKIP。它们是**空标签**（只有 <meta>，没有 </meta>），
    跳过的"深度"只加不减，于是 `_skip_depth` 永远 >= 1，整页正文全被丢掉，
    结果就是「状态 200、正文 0 字符」这种假成功。空标签一律走 VOID 分支。
    """

    VOID = {"br", "hr", "meta", "link", "base", "img", "input", "source",
            "area", "col", "embed", "param", "track", "wbr"}
    SKIP = {"script", "style", "title", "noscript", "template"}
    BLOCK = {"p", "div", "br", "hr", "tr", "li", "h1", "h2", "h3", "h4", "h5",
             "h6", "table", "section", "article", "td", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.VOID:          # 空标签：不参与深度计算
            if tag in ("br", "hr"):
                self.parts.append("\n")
            return
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.VOID:
            return
        if tag in self.SKIP:
            if self._skip_depth:
                self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


# 导航/版权类噪声行，法规正文不会出现这些短句
NAV_NOISE = re.compile(
    r"^(首页|返回|打印|分享|收藏|订阅|字体|扫一扫|微信|微博|上一篇|下一篇|网站地图|联系我们|"
    r"版权所有|主办单位|技术支持|ICP备|沪ICP|沪公网安备|当前位置|导航|登录|注册|无障碍|"
    r"适老化|政府信息公开|政务公开|政策解读|相关稿件|附件下载|浏览次数|阅读次数)(.*)$"
)


def _detect_encoding(resp: requests.Response, raw: bytes) -> str:
    """猜编码。

    坑：requests.get().encoding 对 text/html 常常给出 'ISO-8859-1'（HTTP/1.1 的默认值），
    直接按它解码会把中文全部丢掉，正文变成空串。所以顺序是：
        1) 响应头里明确写了 charset 且不是 iso-8859-1 -> 用它
        2) 从页面 <meta charset=...> 里找
        3) 试 utf-8，不行再试 gb18030
    """
    header_enc = (resp.encoding or "").lower()
    if header_enc and header_enc not in ("iso-8859-1", "latin-1", "ascii"):
        return header_enc

    head = raw[:4096].decode("ascii", errors="ignore")
    m = re.search(r'charset=["\']?([a-zA-Z0-9_\-]+)', head, re.I)
    if m:
        enc = m.group(1).lower()
        if enc not in ("iso-8859-1", "latin-1"):
            return enc

    for enc in ("utf-8", "gb18030"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "utf-8"


def _naive_strip(raw: str) -> str:
    """兜底：正则去标签。只在解析器一个字都没抽到时用，保证不会产出空文件。"""
    raw = re.sub(r"<script[\s\S]*?</script>", "\n", raw, flags=re.I)
    raw = re.sub(r"<style[\s\S]*?</style>", "\n", raw, flags=re.I)
    raw = re.sub(r"<!--[\s\S]*?-->", "\n", raw)
    raw = re.sub(r"<[^>]+>", "\n", raw)
    return raw


def html_to_text(raw: str) -> str:
    lines = _lines_from(html_to_text_parts(raw))
    if not lines:  # 解析器抽空时用正则兜底
        lines = _lines_from(_naive_strip(raw))
    return "\n".join(lines)


def html_to_text_parts(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    return parser.text()


def _lines_from(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ").replace("\xa0", " ")

    lines: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue
        if NAV_NOISE.match(line):
            continue
        if len(line) < 4:  # 孤立标点、单字按钮
            continue
        lines.append(line)
    return lines


# ---------------------------------------------------------------- 抓取


def fetch(target: Target, overwrite: bool) -> dict:
    dest = RAW_DOCS_DIR / target.filename
    if dest.exists() and not overwrite:
        log.info("[跳过] %s 已存在", target.filename)
        return {"file": target.filename, "status": "exists", "url": target.url, "note": target.note}

    try:
        resp = requests.get(target.url, headers={"User-Agent": UA}, timeout=TIMEOUT)
        resp.raise_for_status()
    except Exception as e:  # noqa: BLE001
        log.error("[失败] %s -> %s", target.filename, e)
        return {"file": target.filename, "status": f"fail: {type(e).__name__}", "url": target.url, "note": target.note}

    if target.kind == "pdf":
        if not resp.content.startswith(b"%PDF"):
            log.error("[失败] %s 返回的不是 PDF（可能被拦截）", target.filename)
            return {"file": target.filename, "status": "fail: not-pdf", "url": target.url, "note": target.note}
        dest.write_bytes(resp.content)
        chars = _pdf_chars(dest)
    else:
        raw = resp.content
        enc = _detect_encoding(resp, raw)
        text = raw.decode(enc, errors="ignore")
        body = html_to_text(text)
        if len(body) < 1000:  # 编码猜错时中文会被整段丢掉，换 gb18030 再来一次
            alt = html_to_text(raw.decode("gb18030", errors="ignore"))
            if len(alt) > len(body):
                body = alt
        dest.write_text(body, encoding="utf-8")
        chars = len(body)

    size_kb = dest.stat().st_size / 1024
    log.info("[完成] %-46s %6.1f KB  正文 %6d 字符", target.filename, size_kb, chars)
    if chars < 1000:
        log.warning("    正文偏短，可能只抓到摘要页，需要人工看一眼：%s", target.filename)
    return {
        "file": target.filename,
        "status": "ok",
        "url": target.url,
        "note": target.note,
        "bytes": dest.stat().st_size,
        "chars": chars,
    }


def _pdf_chars(path: Path) -> int:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return sum(len(p.extract_text() or "") for p in reader.pages)
    except Exception as e:  # noqa: BLE001
        log.warning("PDF 校验失败：%s", e)
        return -1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="只抓文件名包含该关键字的")
    parser.add_argument("--overwrite", action="store_true", help="已存在也重新下载")
    args = parser.parse_args()

    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    targets = [t for t in TARGETS if args.only in t.filename] if args.only else TARGETS

    results = [fetch(t, args.overwrite) for t in targets]

    sources_path = RAW_DOCS_DIR / "sources.json"
    sources: list[dict] = []
    if sources_path.exists():
        sources = json.loads(sources_path.read_text(encoding="utf-8")).get("sources", [])
    merged = {s["file"]: s for s in sources}
    for r in results:
        if r["status"] in ("ok", "exists"):
            merged[r["file"]] = {"file": r["file"], "url": r["url"], "note": r["note"]}
    sources_path.write_text(
        json.dumps({"sources": list(merged.values())}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ok = sum(1 for r in results if r["status"] in ("ok", "exists"))
    log.info("抓取结束：成功 %d / 共 %d，来源清单 -> %s", ok, len(results), sources_path)
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
