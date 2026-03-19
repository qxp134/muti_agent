"""
向量数据库初始化脚本

用于向 ChromaDB 中导入知识数据，支持 RAG 检索。

用法：
    python scripts/seed_knowledge.py --data ./data/knowledge.json
"""

import argparse
import json
from pathlib import Path

from backend.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


def load_knowledge_data(file_path: Path) -> list[dict]:
    """
    加载知识数据

    Args:
        file_path: 知识文件路径（JSON 格式）

    Expected format:
    [
        {
            "id": "doc_001",
            "content": "文档内容...",
            "metadata": {"source": "manual", "category": "faq"}
        },
        ...
    ]
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_chroma(documents: list[dict]) -> int:
    """
    将文档导入 ChromaDB

    Args:
        documents: 文档列表

    Returns:
        导入的文档数量
    """
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from sentence_transformers import SentenceTransformer

    # 初始化 Embedding 模型
    logger.info("loading_embedding_model", model=settings.embedding_model)
    embedding_model = SentenceTransformer(settings.embedding_model)

    # 初始化 ChromaDB
    chroma_settings = ChromaSettings(
        persist_directory=settings.chroma_persist_dir,
        anonymized_telemetry=False,
    )
    client = chromadb.Client(chroma_settings)

    # 创建或获取 collection
    collection = client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"},
    )

    # 批量导入
    ids = [doc["id"] for doc in documents]
    contents = [doc["content"] for doc in documents]
    metadatas = [doc.get("metadata", {}) for doc in documents]

    # 生成 embeddings
    embeddings = embedding_model.encode(contents, show_progress_bar=True).tolist()

    # 添加到 collection
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=contents,
        metadatas=metadatas,
    )

    logger.info("documents_imported", count=len(documents))
    return len(documents)


def main():
    parser = argparse.ArgumentParser(description="向 ChromaDB 导入知识数据")
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="知识数据文件路径（JSON 格式）",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="导入前清空现有数据",
    )

    args = parser.parse_args()

    if not args.data.exists():
        logger.error("file_not_found", path=str(args.data))
        return

    # 加载数据
    documents = load_knowledge_data(args.data)
    logger.info("documents_loaded", count=len(documents))

    # 导入
    count = seed_chroma(documents)
    logger.info("seed_completed", imported_count=count)


if __name__ == "__main__":
    main()
