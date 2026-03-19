"""
Web 搜索节点 (Web Searcher)

面试重点：
1. 多搜索引擎适配
2. 异步并发请求
3. 结果去重和排序
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution, RetrievalResult
from backend.agents.tools import get_web_searcher
from backend.core.logging import get_logger

logger = get_logger(__name__)


async def web_searcher_node(state: AgentState) -> dict[str, Any]:
    """
    Web 搜索节点

    输入：rewritten_query / original_query
    输出：web_results, node_executions

    面试点：外部 API 调用的注意事项
    - 超时控制
    - 错误处理
    - 速率限制
    - 结果缓存（可选）
    """
    node_name = "web_searcher"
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
        # 获取 Web 搜索器
        searcher = get_web_searcher()

        # 执行搜索
        raw_results = await searcher.search(query=query, max_results=5)

        # 转换为统一格式
        results = [
            RetrievalResult(
                source="web",
                content=r.snippet or r.title,
                score=r.score,
                metadata={
                    "title": r.title,
                    "url": r.url,
                    "search_provider": r.source,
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
            "web_results": results,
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
            "web_results": [],
            "errors": [f"Web searcher failed: {str(e)}"],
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
