"""
路由节点 (Router)

面试重点：
1. 意图分类：根据查询内容判断需要哪些数据源
2. 条件路由：LangGraph 的条件边（conditional edges）
3. 路由策略：规则 + LLM 结合
"""

import time
import json
import re
from typing import Any, Literal

from backend.agents.state import AgentState, NodeExecution, RouteDecision
from backend.core.logging import get_logger
from backend.llm import get_llm_provider, ChatMessage

logger = get_logger(__name__)

# 路由决策的系统提示词
ROUTER_SYSTEM_PROMPT = """你是一个智能路由器，负责分析用户查询并决定最佳的信息检索策略。

根据查询内容，选择最合适的检索路径：
- **vector_only**：查询涉及已知的静态知识（如概念解释、技术文档）
- **web_only**：查询涉及实时信息（如新闻、最新动态、实时数据）
- **kg_only**：查询涉及实体关系（如"A和B的关系"、"X属于哪个类别"）
- **vector_web**：综合问题，需要结合知识库和最新信息
- **all_sources**：复杂问题，需要全面检索所有来源

分析用户查询，只输出一个 JSON 格式的结果：
{"decision": "vector_only/web_only/kg_only/vector_web/all_sources", "reason": "简短理由"}

不要包含任何其他内容。"""


def _parse_route_decision(content: str) -> tuple[str, str]:
    """解析 LLM 返回的路由决策"""
    try:
        # 尝试解析 JSON
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            decision = result.get("decision", "vector_only")
            reason = result.get("reason", "")
            return decision, reason
    except (json.JSONDecodeError, KeyError):
        pass

    # 尝试直接匹配关键词
    content_lower = content.lower()
    if "vector_only" in content_lower:
        return "vector_only", "detected from response"
    elif "web_only" in content_lower:
        return "web_only", "detected from response"
    elif "kg_only" in content_lower:
        return "kg_only", "detected from response"
    elif "vector_web" in content_lower:
        return "vector_web", "detected from response"
    elif "all_sources" in content_lower:
        return "all_sources", "detected from response"

    # 默认使用 vector_only
    return "vector_only", "default fallback"


async def router_node(state: AgentState) -> dict[str, Any]:
    """
    路由节点

    输入：rewritten_query
    输出：route_decision, node_executions

    面试点：条件边的实现
    - 节点返回路由决策
    - 图根据决策选择下一个节点
    - 支持多路并行（返回列表）
    """
    node_name = "router"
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
        # 获取 LLM Provider
        llm = get_llm_provider()

        # 调用 LLM 进行路由决策
        response = await llm.chat(
            messages=[ChatMessage(role="user", content=query)],
            system_prompt=ROUTER_SYSTEM_PROMPT,
        )

        # 解析路由决策
        decision, reason = _parse_route_decision(response.content)

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            decision=decision,
            reason=reason,
        )

        return {
            "route_decision": decision,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "decision": decision,
                        "reason": reason,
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

        # 降级策略：路由失败时使用默认路径
        return {
            "route_decision": "vector_only",
            "errors": [f"Router failed: {str(e)}"],
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="failed",
                    error_message=str(e),
                    metadata={"fallback": True, "default_decision": "vector_only"},
                )
            ],
        }
