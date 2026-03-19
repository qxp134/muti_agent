"""
向量存储工具 (ChromaDB)

面试重点：
1. 向量数据库的核心操作：插入、查询、删除
2. Embedding 模型的选择（支持 SentenceTransformers / OpenAI / Ollama）
3. 相似度计算：余弦相似度、欧氏距离
4. 持久化配置
"""

from typing import Any, Optional
import os

import chromadb
from chromadb.config import Settings as ChromaSettings
import httpx

from backend.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

# 设置 Hugging Face 镜像（中国大陆用户）
# 可以通过环境变量 HF_ENDPOINT 设置镜像地址
if os.environ.get("HF_ENDPOINT") is None:
    # 默认使用 hf-mirror.com 镜像
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


class BaseEmbeddingProvider:
    """Embedding 提供者基类"""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class SentenceTransformerEmbedding(BaseEmbeddingProvider):
    """
    Sentence Transformers 本地 Embedding

    面试点：为什么本地加载模型而不是调用 API？
    - 降低延迟
    - 节省 API 调用成本
    - 数据隐私（文本不离开服务器）
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = self._load_model()

    def _load_model(self) -> "SentenceTransformer":
        """加载模型，优先使用本地缓存"""
        from sentence_transformers import SentenceTransformer

        logger.info("loading_embedding_model", model=self.model_name)

        # 尝试使用离线模式加载（仅使用缓存）
        try:
            model = SentenceTransformer(self.model_name, local_files_only=True)
            logger.info("embedding_model_loaded_from_cache", model=self.model_name)
            return model
        except Exception as e:
            logger.warning(
                "embedding_model_cache_miss",
                error=str(e),
                model=self.model_name,
                message="Attempting online download..."
            )
            # 离线模式失败，尝试在线下载
            try:
                model = SentenceTransformer(self.model_name)
                logger.info("embedding_model_loaded_online", model=self.model_name)
                return model
            except Exception as e2:
                logger.error(
                    "embedding_model_load_failed",
                    error=str(e2),
                    model=self.model_name,
                )
                # 使用备用模型（更小更快，通常已缓存）
                logger.info("using_fallback_model", fallback="BAAI/bge-small-en-v1.5")
                try:
                    model = SentenceTransformer('BAAI/bge-small-en-v1.5', local_files_only=True)
                    return model
                except Exception as e3:
                    logger.error("fallback_model_failed", error=str(e3))
                    raise RuntimeError(f"Failed to load embedding model: {e2}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()


class OllamaEmbedding(BaseEmbeddingProvider):
    """
    Ollama 本地 Embedding 服务

    面试点：Ollama 的优势
    - 统一的本地模型管理
    - 支持多种开源模型
    - 简单的 HTTP API
    - 资源占用可控
    """

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # 使用同步客户端（VectorStore 目前是同步设计）
        # 10分钟超时，支持复杂查询
        self.client = httpx.Client(timeout=600.0)
        logger.info("ollama_embedding_initialized", base_url=self.base_url, model=self.model)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        调用 Ollama API 生成嵌入向量

        Ollama API 文档：https://github.com/ollama/ollama/blob/main/docs/api.md
        """
        embeddings = []
        for text in texts:
            # Ollama 的 /api/embeddings 端点
            response = self.client.post(
                f"{self.base_url}/api/embeddings",
                json={
                    "model": self.model,
                    "prompt": text,
                },
            )
            response.raise_for_status()
            data = response.json()
            embeddings.append(data["embedding"])

        logger.debug("ollama_embeddings_generated", count=len(embeddings))
        return embeddings

    def __del__(self):
        """清理 HTTP 客户端"""
        try:
            self.client.close()
        except Exception:
            pass


class OpenAIEmbedding(BaseEmbeddingProvider):
    """
    OpenAI / 兼容 API Embedding 服务
    """

    def __init__(self, api_key: str, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # 10分钟超时，支持复杂查询
        self.client = httpx.Client(
            timeout=600.0,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        logger.info("openai_embedding_initialized", base_url=self.base_url, model=self.model)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """调用 OpenAI 兼容 API 生成嵌入向量"""
        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={
                "model": self.model,
                "input": texts,
            },
        )
        response.raise_for_status()
        data = response.json()

        # 按 index 排序
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in embeddings]

    def __del__(self):
        """清理 HTTP 客户端"""
        try:
            self.client.close()
        except Exception:
            pass


def create_embedding_provider(
    provider: str,
    model: Optional[str] = None,
    **kwargs: Any,
) -> BaseEmbeddingProvider:
    """
    工厂方法：创建 Embedding 提供者

    面试点：工厂模式的应用
    - 根据配置动态创建不同的实现
    - 统一的创建接口
    - 便于扩展新的 Provider
    """
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedding(
            model_name=model or settings.embedding_model
        )
    elif provider == "ollama":
        return OllamaEmbedding(
            base_url=kwargs.get("base_url", settings.ollama_base_url),
            model=model or settings.ollama_embedding_model,
        )
    elif provider == "openai":
        return OpenAIEmbedding(
            api_key=kwargs.get("api_key", settings.openai_api_key),
            base_url=kwargs.get("base_url", settings.openai_base_url),
            model=model or settings.openai_embedding_model,
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


class VectorStore:
    """
    向量存储封装

    面试点：为什么需要封装？
    - 统一接口，便于替换底层实现
    - 集中管理配置
    - 添加日志和错误处理
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        collection_name: str = "knowledge_base",
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.embedding_provider_name = embedding_provider or settings.embedding_provider
        self.embedding_model_name = embedding_model or self._get_default_model()
        self.collection_name = collection_name

        # 初始化 Embedding 提供者
        # 面试点：为什么使用 Provider 抽象？
        # - 支持多种 Embedding 来源（本地/API）
        # - 统一接口，便于切换
        # - 便于测试（可以 mock）
        logger.info(
            "initializing_embedding_provider",
            provider=self.embedding_provider_name,
            model=self.embedding_model_name,
        )

        self.embedding_provider = create_embedding_provider(
            provider=self.embedding_provider_name,
            model=self.embedding_model_name,
        )

        # 初始化 ChromaDB
        chroma_settings = ChromaSettings(
            persist_directory=self.persist_dir,
            anonymized_telemetry=False,
            is_persistent=True,
        )
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=chroma_settings,
        )

        # 获取或创建 collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

        logger.info(
            "vector_store_initialized",
            collection=self.collection_name,
            embedding_provider=self.embedding_provider_name,
            embedding_model=self.embedding_model_name,
            document_count=self.collection.count(),
        )

    def _get_default_model(self) -> str:
        """根据 Provider 获取默认模型"""
        if self.embedding_provider_name == "ollama":
            return settings.ollama_embedding_model
        elif self.embedding_provider_name == "openai":
            return settings.openai_embedding_model
        else:
            return settings.embedding_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        将文本转换为嵌入向量

        Args:
            texts: 文本列表

        Returns:
            嵌入向量列表
        """
        return self.embedding_provider.embed_texts(texts)

    def add_documents(
        self,
        documents: list[str],
        ids: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> int:
        """
        添加文档到向量存储

        面试点：批量插入的优势
        - 减少 API 调用次数
        - 提高性能
        - 事务性更好

        Args:
            documents: 文档内容列表
            ids: 文档 ID 列表（可选，自动生成）
            metadatas: 元数据列表（可选）

        Returns:
            添加的文档数量
        """
        if not documents:
            return 0

        # 生成 ID
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in documents]

        # 生成 embeddings
        embeddings = self.embed_texts(documents)

        # 添加到 collection
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info("documents_added", count=len(documents))
        return len(documents)

    def search(
        self,
        query: str,
        n_results: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """
        搜索相似文档

        面试点：检索参数的选择
        - n_results: 返回结果数量，太多会增加噪音
        - where: 元数据过滤，提高检索精度
        - include: 包含的字段，减少传输量

        Args:
            query: 查询文本
            n_results: 返回结果数量
            where: 元数据过滤条件

        Returns:
            搜索结果列表，包含 content, score, metadata
        """
        # 生成查询向量
        query_embedding = self.embed_texts([query])[0]

        # 执行搜索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "distances", "metadatas"],
        )

        # 格式化结果
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                # ChromaDB 返回的是距离，需要转换为相似度分数
                # 余弦距离 = 1 - 余弦相似度
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # 转换为相似度

                formatted_results.append({
                    "content": doc,
                    "score": score,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                })

        logger.info(
            "search_completed",
            query_length=len(query),
            results_count=len(formatted_results),
        )

        return formatted_results

    def delete_documents(self, ids: list[str]) -> None:
        """删除文档"""
        self.collection.delete(ids=ids)
        logger.info("documents_deleted", count=len(ids))

    def clear_collection(self) -> None:
        """清空 collection"""
        # 删除并重建 collection
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("collection_cleared", name=self.collection_name)

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "embedding_provider": self.embedding_provider_name,
            "embedding_model": self.embedding_model_name,
        }


# 全局实例（懒加载）
_vector_store_instance: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """获取向量存储实例（单例）"""
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore()
    return _vector_store_instance
