"""
知识图谱查询节点 (Knowledge Graph Query)

面试重点：
1. 知识图谱与向量检索的互补性
2. 图遍历算法（BFS/DFS）
3. 实体识别和关系抽取
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution, RetrievalResult
from backend.agents.tools import get_knowledge_graph
from backend.core.logging import get_logger

logger = get_logger(__name__)


async def kg_query_node(state: AgentState) -> dict[str, Any]:
    """
    知识图谱查询节点

    输入：rewritten_query / original_query
    输出：kg_results, node_executions

    面试点：知识图谱在 RAG 中的作用
    - 处理关系查询（如"A和B的关系"）
    - 多跳推理
    - 结构化知识存储
    """
    node_name = "kg_query"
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
        # 获取知识图谱实例
        kg = get_knowledge_graph()

        # 执行搜索
        raw_results = kg.search(query=query, top_k=5)

        # 转换为统一格式
        results = [
            RetrievalResult(
                source="kg",
                content=r["relation"],
                score=r["score"],
                metadata={
                    "subject": r["subject"],
                    "predicate": r["predicate"],
                    "object": r["object"],
                },
            )
            for r in raw_results
        ]

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            results_count=len(results),
        )

        return {
            "kg_results": results,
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
            "kg_results": [],
            "errors": [f"KG query failed: {str(e)}"],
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
