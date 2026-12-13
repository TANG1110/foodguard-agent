"""RAG 全局配置。所有可调参数集中在这里，业务代码不散落魔法数字。

读取顺序：.env -> os.environ -> 本文件默认值
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DOCS_DIR = DATA_DIR / "raw_docs"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
UPLOADS_DIR = DATA_DIR / "uploads"


def _env(key: str, default: str) -> str:
    return os.getenv(key, default) or default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _qdrant_path() -> Path:
    configured = Path(_env("QDRANT_PATH", str(VECTOR_DB_DIR))).expanduser()
    return (ROOT / configured).resolve()


@dataclass(frozen=True)
class Settings:
    # 向量库
    qdrant_path: Path = field(default_factory=_qdrant_path)
    collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "food_policy"))

    # 嵌入
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"))
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 512))

    # 切片
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 600))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 80))

    # 检索
    top_k_vector: int = field(default_factory=lambda: _env_int("TOP_K_VECTOR", 6))
    top_k_bm25: int = field(default_factory=lambda: _env_int("TOP_K_BM25", 6))
    rerank_top_n: int = field(default_factory=lambda: _env_int("RERANK_TOP_N", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    # 是否启用 cross-encoder 重排（默认关，开了会额外下载重排模型）
    use_rerank: bool = field(default_factory=lambda: _env("USE_RERANK", "false").lower() == "true")
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "BAAI/bge-reranker-base"))

    # 语料清单
    manifest_path: Path = field(default_factory=lambda: RAW_DOCS_DIR / "doc_manifest.json")
    @property
    def bm25_index_path(self) -> Path:
        return self.qdrant_path / "bm25_index.json"


settings = Settings()

# 城市 / 业态枚举：用于检索时的元数据过滤，避免自由文本导致过滤失效
CITY_SCOPE = ("全国", "上海")
DOC_TYPES = ("法律", "行政法规", "部门规章", "国家标准", "地方性法规", "地方规章", "规范性文件", "操作指引")
DOC_STATUS = ("有效", "已废止")
