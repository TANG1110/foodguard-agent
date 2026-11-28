"""文本清洗 + 结构感知切片。

设计要点（面试可讲）：
    通用做法是「固定长度 + 重叠」切分，对散文有效，但对法规是灾难：
    一条法条被切成两半，检索命中的那半句恰好缺了主语或例外情形，
    LLM 补全时就会自己编 —— 这是幻觉的重要来源之一。

    法规文本本身自带天然边界：第X条 / 第X章 / 5.1.1 这种条款号。
    所以这里做三级策略：
        1) 条文模式：按「第X条」切，每条一个 chunk，元数据带条号；
        2) 条款号模式：国家标准类（GB 31654 这种 5.3.3 编号）按编号切；
        3) 兜底模式：既没有条也没有编号，才退回滑动窗口。
    超长条文再按句号/分号二次切分，保证不超过 chunk_size。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 一条法条：「第三条」「第十二条」「第一百零三条」「第三条之一」
ARTICLE_RE = re.compile(r"第[〇零一二三四五六七八九十百千0-9]+条(?:之[〇零一二三四五六七八九十]+)?")
# 章 / 节标题
CHAPTER_RE = re.compile(r"第[〇零一二三四五六七八九十百千0-9]+[章节]")
# 国家标准式条款号，如 5.3.3 / 11.1.2
SECTION_RE = re.compile(r"(?m)^\s*([0-9]+(?:\.[0-9]+){1,3})\s+")

# 页码页眉类噪声：— 3 — / 第 3 页 / 共 10 页 / 纯数字行
NOISE_LINE_RE = re.compile(
    r"(?m)^\s*(?:—+\s*[0-9]+\s*—+|第\s*[0-9]+\s*页(?:\s*共\s*[0-9]+\s*页)?|[0-9]+\s*/\s*[0-9]+|-?\s*[0-9]+\s*-?)\s*$"
)
# Markdown 引用块（我们自己的说明性注释、以及外部搬运时留的备注），不进知识库
BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>.*$")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")

# 政府网站页面骨架：抓 HTML 转文本时混进来的导航、栏目标签、版权行。
# 这些不是法规内容，进了知识库会污染检索（问「健康证多久体检」被「本站热词」抢走不是没可能）。
WEB_NAV_MARKERS = (
    "本站热词", "字号：", "字号:", "个人中心", "财政部微信", "财政部视频号", "官方抖音号",
    "移动客户端", "Android下载", "iphone下载", "客户端下载", "无障碍", "适老化", "扫一扫",
    "上一篇", "下一篇", "打印本页", "返回顶部", "当前位置", "您所在的位置", "信息分类",
    "发文机关", "成文日期", "产生日期", "发布日期", "废止时间", "有效性：", "有效性:",
    "索引号", "主题分类", "公开范围", "关键词：", "发布机构", "名 称", "文 号", "效力状态",
    "来 源", "来源：", "发文字号", "附件下载", "浏览次数", "阅读次数", "主办单位", "技术支持",
    "网站地图", "联系我们", "ICP备", "沪ICP", "公网安备", "政府公报", "阅办联动库", "人大首页",
    "信息发布", "政策原文", "总局概况", "信息公开", "新闻发布", "纳税服务", "互动交流",
    "专题专栏", "微博", "微信", "视频号", "http://", "https://",
)
# PDF 字体缺 ToUnicode 映射时的抽取产物，如 /G21 /G22；以及「书 书 书」这类水印
PDF_GLYPH_RE = re.compile(r"/G[0-9A-F]{2}")
TOC_LINE_RE = re.compile(r"\d+(?:\.\d+){1,3}")


def _is_noise_line(line: str) -> bool:
    """判断一整行是否是网页骨架 / PDF 字体乱码 / 目录行。"""
    if not line.strip():
        return True
    # PDF 字体乱码：一行里出现两个以上 /Gxx token
    if len(PDF_GLYPH_RE.findall(line)) >= 2:
        return True
    # 目录行：一行里挤了 3 个以上条款号（2.1 2.2 2.3 ...），正文不会这样
    if len(TOC_LINE_RE.findall(line)) >= 3:
        return True
    # 跨行的目录残片，如「.4餐饮服务场所 2.5食品处理区」
    if re.match(r"^[.．]\d", line.strip()) and len(TOC_LINE_RE.findall(line)) >= 2:
        return True
    # 网页骨架：命中两个以上标记就整行丢掉；只有一个且出现在行首，也丢
    hits = sum(1 for m in WEB_NAV_MARKERS if m in line)
    if hits >= 2:
        return True
    if hits == 1 and any(line.startswith(m) for m in WEB_NAV_MARKERS):
        return True
    return False


TERMINAL_PUNCT_RE = re.compile(r"[。；！？：:]")


def _is_garbage_chunk(text: str) -> bool:
    """片段级兜底过滤。四类垃圾：

    1) PDF 字形码（/Gxx），说明文字层不可用
    2) 中文占比 < 30%，多半是网页骨架或图表残片
    3) markdown 标题残片（以 # 开头）：没有信息量，但 embedding 会给它一个"很像标题"的向量，
       一旦被召回，就会占掉证据位（第 3 步实测：问进货台账时它排到第 2 位）
    4) 短且没有任何句末标点的片段（< 40 字）：正文条款一定带句号/分号，
       不带标点又很短的基本是目录行或小标题
    """
    if len(PDF_GLYPH_RE.findall(text)) >= 3:
        return True
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    if cjk / max(len(text), 1) < 0.30:
        return True
    stripped = text.strip()
    if stripped.startswith("#"):
        return True
    if len(stripped) < 40 and not TERMINAL_PUNCT_RE.search(stripped):
        return True
    return False

# 句子边界：中文句号、分号、问号
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。；！？])")


@dataclass
class Chunk:
    """一个可入库的最小检索单元。"""

    text: str
    article: str = ""          # 条号 / 条款号，用于引用溯源
    chapter: str = ""          # 章标题，用于给 LLM 上下文定位
    page: int | None = None
    meta: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """给报告用的短引用，例如「GB 31654-2021 第 11.1.2 条」。"""
        title = self.meta.get("title", "")
        if self.article:
            return f"{title} {self.article}"
        return title


def clean_text(raw: str) -> str:
    """去掉页眉页脚、页码、网页骨架、PDF 乱码行，保留原有换行结构（条文依赖换行）。"""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    text = NOISE_LINE_RE.sub("", text)
    text = BLOCKQUOTE_RE.sub("", text)
    text = re.sub(r"(?m)^\s*(?:GB\s*31654|ICS\s*[0-9.]+|CCS\s*[A-Z0-9]+)\s*$", "", text)

    kept: list[str] = []
    for line in text.split("\n"):
        if _is_noise_line(line):
            continue
        kept.append(line)
    text = "\n".join(kept)

    text = MULTI_SPACE_RE.sub(" ", text)
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def _split_long(text: str, limit: int) -> list[str]:
    """超长条文按句切分并打包，保证每片不超过 limit。"""
    if len(text) <= limit:
        return [text]
    pieces = [p for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in pieces:
        if len(p) > limit:  # 单句仍超长，硬切
            if buf:
                out.append(buf)
                buf = ""
            out.extend(p[i : i + limit] for i in range(0, len(p), limit))
            continue
        if len(buf) + len(p) <= limit:
            buf += p
        else:
            out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return [o.strip() for o in out if o.strip()]


def _split_by_article(text: str, limit: int) -> list[tuple[str, str]]:
    """按「第X条」切分，返回 [(条号, 条文全文)]。"""
    matches = list(ARTICLE_RE.finditer(text))
    if len(matches) < 3:
        return []
    out: list[tuple[str, str]] = []
    # 第一条之前的序言/目录部分单独保留（通常较短，含制定依据等信息）
    head = text[: matches[0].start()].strip()
    if len(head) > 30:
        for piece in _split_long(head, limit):
            out.append(("", piece))
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        name = m.group(0)
        # 目录行常见形态：只有条名没有内容，跳过
        if len(body) - len(name) < 8:
            continue
        for j, piece in enumerate(_split_long(body, limit)):
            out.append((name if j == 0 else f"{name}（续{j}）", piece))
    return out


def _split_by_section(text: str, limit: int) -> list[tuple[str, str]]:
    """按国标条款号（5.3.3 / 11.1.2）切分。"""
    matches = list(SECTION_RE.finditer(text))
    if len(matches) < 3:
        return []
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body) < 15:
            continue
        code = m.group(1)
        for j, piece in enumerate(_split_long(body, limit)):
            out.append((code if j == 0 else f"{code}（续{j}）", piece))
    return out


def _split_by_window(text: str, limit: int, overlap: int) -> list[tuple[str, str]]:
    """兜底：滑动窗口。"""
    out: list[tuple[str, str]] = []
    step = max(1, limit - overlap)
    for i in range(0, len(text), step):
        piece = text[i : i + limit].strip()
        if len(piece) < 15:
            continue
        out.append(("", piece))
        if i + limit >= len(text):
            break
    return out


def detect_chapter_map(text: str) -> list[tuple[int, str]]:
    """返回 [(字符位置, 章标题)]，用于给 chunk 标注所属章。"""
    return [(m.start(), m.group(0)) for m in CHAPTER_RE.finditer(text)]


def _chapter_at(pos: int, chapter_map: list[tuple[int, str]]) -> str:
    current = ""
    for p, name in chapter_map:
        if p <= pos:
            current = name
        else:
            break
    return current


def split_document(
    pages: list[tuple[int, str]],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """把「(页码, 文本)」列表切成 Chunk 列表。"""
    full_text = "\n\n".join(clean_text(t) for _, t in pages)
    if not full_text:
        return []

    strategy = "article"
    pairs = _split_by_article(full_text, chunk_size)
    if not pairs:
        strategy = "section"
        pairs = _split_by_section(full_text, chunk_size)
    if not pairs:
        strategy = "window"
        pairs = _split_by_window(full_text, chunk_size, chunk_overlap)

    chapter_map = detect_chapter_map(full_text)

    chunks: list[Chunk] = []
    cursor = 0
    for article, body in pairs:
        # 用条文首句回查位置，用于推断页码与所属章
        probe = body[:30]
        pos = full_text.find(probe, cursor)
        if pos < 0:
            pos = full_text.find(probe)
        if pos >= 0:
            cursor = pos
        page = None
        if pos >= 0 and pages:
            acc = 0
            for pno, ptext in pages:
                acc += len(clean_text(ptext)) + 2
                if pos <= acc:
                    page = pno
                    break
        chunks.append(
            Chunk(
                text=body,
                article=article,
                chapter=_chapter_at(pos if pos >= 0 else 0, chapter_map),
                page=page,
                meta={"chunk_strategy": strategy},
            )
        )
    # 片段级兜底：PDF 文字层不可用（整段 /Gxx 或几乎没有中文）的片段不入库
    chunks = [c for c in chunks if not _is_garbage_chunk(c.text)]
    return chunks
