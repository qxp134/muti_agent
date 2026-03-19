"""
向量检索节点 (Vector Retriever)

面试重点：
1. 向量检索的原理：嵌入向量 + 相似度计算
2. 检索参数调优：top_k、阈值过滤
3. 结果后处理：去重、重排序
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution, RetrievalResult
from backend.agents.tools import get_vector_store
from backend.core.logging import get_logger

logger = get_logger(__name__)

# 默认检索参数
DEFAULT_TOP_K = 5
MIN_SCORE_THRESHOLD = 0.3  # 最低相似度阈值


async def vector_retriever_node(state: AgentState) -> dict[str, Any]:
    """
    向量检索节点

    输入：rewritten_query / original_query
    输出：vector_results, node_executions

    面试点：节点设计的最佳实践
    - 单一职责：只负责向量检索
    - 无状态：所有数据从 state 获取
    - 可观测：记录详细日志
    """
    node_name = "vector_retriever"
    start_time = time.time()

    query = state.get("rewritten_query") or state["original_query"]
    trace_id = state["trace_id"]

    logger.info(
        "node_started",
        node=node_name,
        trace_id=trace_id,
        query=query[:100],
    )

    try:
        # 获取向量存储实例
        vector_store = get_vector_store()

        # 执行检索
        raw_results = vector_store.search(
            query=query,
            n_results=DEFAULT_TOP_K,
        )

        # 后处理：过滤低分结果
        results = [
            RetrievalResult(
                source="vector",
                content=r["content"],
                score=r["score"],
                metadata=r.get("metadata", {}),
            )
            for r in raw_results
            if r["score"] >= MIN_SCORE_THRESHOLD
        ]

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            results_count=len(results),
            avg_score=sum(r["score"] for r in results) / len(results) if results else 0,
        )

        return {
            "vector_results": results,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "results_count": len(results),
                        "query_length": len(query),
                    },
                )
            ],
        }

    except Exception as e:
        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.error(
            "node_failed",
            node=node_name,
            trace_id=trace_id,
            error=str(e),
        )

        return {
            "vector_results": [],
            "errors": [f"Vector retriever failed: {str(e)}"],
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="failed",
                    error_message=str(e),
                    metadata={},
                )
            ],
        }
