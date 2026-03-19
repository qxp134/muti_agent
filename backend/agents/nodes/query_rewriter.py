"""
查询重写节点 (Query Rewriter)

面试重点：
1. 为什么需要查询重写？
   - 用户输入可能模糊或不完整
   - 增加上下文信息，提高检索召回率
   - 纠正拼写错误和语法问题
2. 重写策略：扩展、澄清、规范化
3. 保留原始查询用于后续分析
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution
from backend.core.logging import get_logger
from backend.llm import get_llm_provider, ChatMessage

logger = get_logger(__name__)

# 查询重写的系统提示词
QUERY_REWRITER_SYSTEM_PROMPT = """你是一个专业的查询优化助手。你的任务是优化用户的搜索查询，使其更适合信息检索系统。

请遵循以下原则：
1. **保持原意**：不要改变用户的核心意图
2. **补充上下文**：添加必要的背景信息
3. **扩展关键词**：添加同义词和相关术语
4. **纠正错误**：修正拼写和语法问题
5. **结构化输出**：直接输出优化后的查询，不要解释

输出格式：直接输出优化后的查询文本，不要包含任何前缀或解释。"""


async def query_rewriter_node(state: AgentState) -> dict[str, Any]:
    """
    查询重写节点

    输入：original_query
    输出：rewritten_query, node_executions

    面试点：节点函数的设计模式
    - 输入是完整状态，输出是部分状态更新
    - LangGraph 会自动合并返回的字典
    - 节点应该幂等（相同输入产生相同输出）
    """
    node_name = "query_rewriter"
    start_time = time.time()

    original_query = state["original_query"]
    trace_id = state["trace_id"]

    logger.info(
        "node_started",
        node=node_name,
        trace_id=trace_id,
        original_query=original_query[:100],
    )

    try:
        # 获取 LLM Provider
        llm = get_llm_provider()

        # 调用 LLM 重写查询
        response = await llm.chat(
            messages=[ChatMessage(role="user", content=original_query)],
            system_prompt=QUERY_REWRITER_SYSTEM_PROMPT,
        )

        rewritten_query = response.content.strip()

        # 如果重写结果为空或过短，使用原始查询
        if len(rewritten_query) < len(original_query) * 0.5:
            logger.warning(
                "rewrite_too_short",
                original=len(original_query),
                rewritten=len(rewritten_query),
            )
            rewritten_query = original_query

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            rewritten_query=rewritten_query[:100],
        )

        return {
            "rewritten_query": rewritten_query,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "original_length": len(original_query),
                        "rewritten_length": len(rewritten_query),
                        "model": response.model,
                        "tokens": response.total_tokens,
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
            duration_ms=duration_ms,
        )

        # 降级策略：重写失败时使用原始查询
        return {
            "rewritten_query": original_query,
            "errors": [f"Query rewriter failed: {str(e)}"],
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="failed",
                    error_message=str(e),
                    metadata={"fallback": True},
                )
            ],
        }
