"""语料入库脚本。

用法：
    uv run python -m rag.ingest            # 增量入库（新增/变更文件才处理）
    uv run python -m rag.ingest --rebuild  # 清空重建
    uv run python -m rag.ingest --dry-run  # 只解析不写库，用来检查切片结果

流程：
    扫描 data/raw_docs -> 按清单匹配元数据 -> PDF/MD/TXT 解析 -> 清洗
    -> 结构感知切片 -> FastEmbed 向量化 -> 写 Qdrant -> 重建 BM25 索引
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from rag.config import RAW_DOCS_DIR, settings
from rag.splitter import Chunk, split_document

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("ingest")

SUPPORTED_SUFFIX = {".pdf", ".md", ".txt"}
MIN_TEXT_LEN = 100


# ---------------------------------------------------------------- 元数据匹配


@dataclass
class DocMeta:
    doc_id: str
    title: str
    authority: str
    doc_type: str
    city: str
    effective_date: str
    status: str
    priority: int
    tags: list[str]
    source_path: str
    file_hash: str
    updated_at: str


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        log.warning("未找到语料清单 %s，所有文件将使用兜底元数据", path)
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("docs", [])


def match_manifest(filename: str, entries: list[dict]) -> dict | None:
    """用最长关键词命中，避免「食品安全法」把「上海市食品安全条例」抢走。"""
    best: tuple[int, dict] | None = None
    for entry in entries:
        for kw in entry.get("match", []):
            if kw and kw in filename:
                if best is None or len(kw) > best[0]:
                    best = (len(kw), entry)
    return best[1] if best else None


def build_doc_meta(file_path: Path, entry: dict | None, file_hash: str) -> DocMeta:
    entry = entry or {}
    return DocMeta(
        doc_id=entry.get("id") or hashlib.sha1(file_hash.encode()).hexdigest()[:16],
        title=entry.get("title") or file_path.stem,
        authority=entry.get("authority", "未标注"),
        doc_type=entry.get("doc_type", "规范性文件"),
        city=entry.get("city", "全国"),
        effective_date=entry.get("effective_date", ""),
        status=entry.get("status", "有效"),
        priority=int(entry.get("priority", 2)),
        tags=list(entry.get("tags", [])),
        source_path=str(file_path.relative_to(RAW_DOCS_DIR.parent.parent)),
        file_hash=file_hash,
        updated_at=date.today().isoformat(),
    )


# ---------------------------------------------------------------- 文档解析


def read_pdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append((i, page.extract_text() or ""))
        except Exception as e:  # noqa: BLE001
            log.warning("第 %s 页解析失败：%s", i, e)
            pages.append((i, ""))
    return pages


def read_plain(path: Path) -> list[tuple[int, str]]:
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def read_document(path: Path) -> list[tuple[int, str]]:
    return read_pdf(path) if path.suffix.lower() == ".pdf" else read_plain(path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- 向量化与写库


def get_embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=settings.embedding_model)


def ensure_collection(client, dim: int, rebuild: bool) -> None:
    from qdrant_client.models import Distance, Filter, FilterSelector, VectorParams

    exists = client.collection_exists(settings.collection)
    if exists:
        vectors = client.get_collection(settings.collection).config.params.vectors
        if not isinstance(vectors, VectorParams) or vectors.size != dim:
            raise RuntimeError("索引的向量维度与配置不一致，请为新模型设置新的 QDRANT_PATH。")
        if rebuild:
            # 本地 Qdrant 在 Windows 上可能仍持有集合 SQLite 文件。
            # 通过客户端清除集合内点位，保留集合目录和同路径下的其他集合。
            settings.bm25_index_path.unlink(missing_ok=True)
            client.delete(
                collection_name=settings.collection,
                points_selector=FilterSelector(filter=Filter()),
                wait=True,
            )
            if client.count(collection_name=settings.collection, exact=True).count:
                raise RuntimeError(f"集合 {settings.collection} 中仍有旧向量，重建已中止。")
    if not exists:
        client.create_collection(
            collection_name=settings.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        log.info("已创建集合 %s（dim=%s）", settings.collection, dim)
        # 这些字段是后面做「城市/文档类型/时效性」过滤的关键，必须建 payload 索引
        for field_name in ("city", "doc_type", "status", "doc_id", "priority"):
            try:
                client.create_payload_index(
                    collection_name=settings.collection,
                    field_name=field_name,
                    field_schema="keyword" if field_name != "priority" else "integer",
                )
            except Exception as e:  # noqa: BLE001
                log.debug("payload 索引 %s 创建跳过：%s", field_name, e)


def make_point_id(doc_id: str, idx: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}#{idx}"))


def ingest_file(path: Path, entry: dict | None, embedder, client, dry_run: bool) -> int:
    digest = file_hash(path)
    meta = build_doc_meta(path, entry, digest)

    pages = read_document(path)
    total_chars = sum(len(t) for _, t in pages)
    if total_chars < MIN_TEXT_LEN:
        log.warning(
            "[跳过] %s 提取到的文字只有 %s 字符，疑似扫描件（需要 OCR）。"
            "MVP 阶段不做 OCR，请换文字版 PDF 或手动转 md。",
            path.name,
            total_chars,
        )
        return 0

    chunks: list[Chunk] = split_document(
        pages, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    if not chunks:
        log.warning("[跳过] %s 未切出任何片段", path.name)
        return 0

    log.info("[解析] %-46s 页数=%2d 字符=%6d 片段=%3d", path.name, len(pages), total_chars, len(chunks))

    if dry_run:
        for c in chunks[:3]:
            log.info("    样例 | %s | %s", c.article or "-", c.text[:70].replace("\n", " "))
        return len(chunks)

    vectors = list(embedder.embed([c.text for c in chunks]))
    if len(vectors[0]) != settings.embedding_dim:
        log.warning(
            "嵌入维度 %s 与配置 EMBEDDING_DIM=%s 不一致，请同步修改 .env",
            len(vectors[0]),
            settings.embedding_dim,
        )

    from qdrant_client.models import PointStruct

    points = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        payload = asdict(meta) | {
            "text": chunk.text,
            "article": chunk.article,
            "chapter": chunk.chapter,
            "page": chunk.page,
            "chunk_index": i,
            "chunk_strategy": chunk.meta.get("chunk_strategy", ""),
        }
        points.append(PointStruct(id=make_point_id(meta.doc_id, i), vector=vec.tolist(), payload=payload))

    client.upsert(collection_name=settings.collection, points=points, wait=True)
    log.info("[入库] %-46s 写入 %d 个向量", meta.title[:44], len(points))
    return len(points)


def rebuild_bm25_index(client) -> int:
    """把库里的片段导出成 BM25 索引文件。

    中文不装分词器（jieba）也能跑：用「单字 + 二元组」做 token，
    对法规这种术语密集文本召回效果足够，且零额外依赖。
    """
    records: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.collection,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            records.append(
                {
                    "id": p.id,
                    "text": payload.get("text", ""),
                    "doc_id": payload.get("doc_id", ""),
                    "title": payload.get("title", ""),
                    "article": payload.get("article", ""),
                    "chapter": payload.get("chapter", ""),
                    "city": payload.get("city", ""),
                    "doc_type": payload.get("doc_type", ""),
                    "status": payload.get("status", ""),
                    "priority": payload.get("priority", 2),
                    "source_path": payload.get("source_path", ""),
                    "effective_date": payload.get("effective_date", ""),
                }
            )
        if offset is None:
            break

    settings.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_index = settings.bm25_index_path.with_suffix(".tmp")
    temporary_index.write_text(
        json.dumps({"count": len(records), "chunks": records}, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_index.replace(settings.bm25_index_path)
    log.info("[BM25] 索引已重建，共 %d 条 -> %s", len(records), settings.bm25_index_path)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description="FoodGuard 语料入库")
    parser.add_argument("--rebuild", action="store_true", help="清空目标集合的向量并重建")
    parser.add_argument("--dry-run", action="store_true", help="只解析切片，不写库")
    parser.add_argument("--only", default="", help="只处理文件名包含该关键字的文档")
    args = parser.parse_args()
    if args.rebuild and args.only:
        parser.error("--rebuild 必须使用完整语料，不能与 --only 同时使用")

    files = sorted(p for p in RAW_DOCS_DIR.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIX)
    if args.only:
        files = [p for p in files if args.only in p.name]
    if not files:
        log.error("data/raw_docs 下没有可解析文件（支持 pdf/md/txt）。请先按「语料清单」下载文档。")
        return 2

    entries = load_manifest(settings.manifest_path)

    # 同一 doc_id 被多个文件命中 = 向量点位 id 会重叠，后写的覆盖先写的（静默丢数据）。
    # 这个坑真的踩过：上海条例正文与 2026 修改决定都命中「上海市食品安全条例」，
    # 结果 53 个片段凭空消失，而日志只说「写入 53 个向量」。
    seen: dict[str, list[str]] = {}
    for path in files:
        entry = match_manifest(path.name, entries)
        if entry and entry.get("id"):
            seen.setdefault(entry["id"], []).append(path.name)
    conflicts = {k: v for k, v in seen.items() if len(v) > 1}
    if conflicts:
        log.error("doc_id 冲突，会互相覆盖，请为每个文件单独配 match 关键词：")
        for doc_id, names in conflicts.items():
            log.error("  %s <- %s", doc_id, " / ".join(names))
        return 3

    embedder = None
    client = None
    if not args.dry_run:
        from qdrant_client import QdrantClient

        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(settings.qdrant_path))
        embedder = get_embedder()
        ensure_collection(client, settings.embedding_dim, args.rebuild)

    total = 0
    unmatched: list[str] = []
    for path in files:
        entry = match_manifest(path.name, entries)
        if entry is None:
            unmatched.append(path.name)
        total += ingest_file(path, entry, embedder, client, args.dry_run)

    if unmatched:
        log.warning("以下 %d 个文件未在清单中匹配到，使用了兜底元数据：", len(unmatched))
        for name in unmatched:
            log.warning("  - %s", name)

    if args.dry_run:
        log.info("DRY-RUN 完成：共 %d 个片段（未写库）", total)
        return 0

    rebuild_bm25_index(client)
    count = client.count(collection_name=settings.collection).count
    log.info("完成：集合 %s 当前共 %d 个向量", settings.collection, count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
