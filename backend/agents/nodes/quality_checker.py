"""
质量检查节点 (Quality Checker)

面试重点：
1. Self-Reflection 模式：Agent 自我评估
2. 质量评估维度：相关性、准确性、完整性
3. 迭代优化策略
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution
from backend.config import settings
from backend.core.logging import get_logger
from backend.llm import get_llm_provider, ChatMessage

logger = get_logger(__name__)

# 质量检查的系统提示词
QUALITY_CHECKER_SYSTEM_PROMPT = """你是一个专业的答案质量评估员。请评估生成的答案质量。

评估维度：
1. **相关性**：答案是否直接回答了用户的问题（0-1分）
2. **准确性**：答案是否基于检索到的事实（0-1分）
3. **完整性**：答案是否充分回答了问题（0-1分）
4. **清晰度**：答案是否表达清晰、结构合理（0-1分）

输出格式（必须严格遵循）：
```json
{
    "score": 0.85,
    "relevance": 0.9,
    "accuracy": 0.8,
    "completeness": 0.85,
    "clarity": 0.9,
    "feedback": "简短的改进建议，如果有问题请指出"
}
```

只输出 JSON，不要包含任何其他文字。"""


async def quality_checker_node(state: AgentState) -> dict[str, Any]:
    """
    质量检查节点

    输入：synthesized_answer, original_query
    输出：quality_score, quality_feedback, iteration_count, node_executions

    面试点：Self-Reflection 的实现
    - Agent 评估自己的输出
    - 根据反馈决定是否重新生成
    - 防止无限循环（最大迭代次数）
    """
    node_name = "quality_checker"
    start_time = time.time()

    query = state["original_query"]
    answer = state.get("synthesized_answer", "")
    current_iteration = state.get("iteration_count", 0)
    trace_id = state["trace_id"]

    logger.info(
        "node_started",
        node=node_name,
        trace_id=trace_id,
        iteration=current_iteration + 1,
    )

    try:
        # 构建评估消息
        user_message = f"""用户问题：{query}

生成的答案：
{answer}

请评估这个答案的质量。"""

        # 调用 LLM 评估
        llm = get_llm_provider()
        response = await llm.chat(
            messages=[ChatMessage(role="user", content=user_message)],
            system_prompt=QUALITY_CHECKER_SYSTEM_PROMPT,
        )

        # 解析评估结果
        import json
        import re

        content = response.content.strip()

        # 尝试提取 JSON
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            eval_result = json.loads(json_match.group())
        else:
            eval_result = {"score": 0.5, "feedback": "无法解析评估结果"}

        quality_score = float(eval_result.get("score", 0.5))
        quality_feedback = eval_result.get("feedback", "")

        # 确保分数在 0-1 范围内
        quality_score = max(0.0, min(1.0, quality_score))

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            quality_score=quality_score,
            iteration=current_iteration + 1,
        )

        return {
            "quality_score": quality_score,
            "quality_feedback": quality_feedback,
            "iteration_count": current_iteration + 1,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "quality_score": quality_score,
                        "iteration": current_iteration + 1,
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
        )

        # 降级策略：评估失败时给一个中等分数
        return {
            "quality_score": 0.5,
            "quality_feedback": f"Quality check failed: {str(e)}",
            "iteration_count": current_iteration + 1,
            "errors": [f"Quality checker failed: {str(e)}"],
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


def should_iterate(state: AgentState) -> str:
    """
    决定是否需要迭代优化

    面试点：LangGraph 条件边函数
    - 返回值是下一个节点的名称
    - 可以基于状态做出复杂决策

    Returns:
        "human_approval": 质量达标，进入人工审批
        "query_rewriter": 质量不足，需要重新优化查询
        "parallel_tools": 质量不足，需要更多检索
        "final_output": 迭代超限，强制输出
    """
    quality_score = state.get("quality_score", 0)
    iteration_count = state.get("iteration_count", 0)
    feedback = state.get("quality_feedback", "")

    max_iterations = settings.max_iterations
    threshold = settings.quality_threshold

    # 质量达标
    if quality_score >= threshold:
        logger.info(
            "quality_passed",
            score=quality_score,
            threshold=threshold,
        )
        return "human_approval"

    # 迭代超限，强制输出
    if iteration_count >= max_iterations:
        logger.warning(
            "max_iterations_reached",
            iteration=iteration_count,
            max=max_iterations,
        )
        return "final_output"

    # 根据反馈决定回退点
    if "query" in feedback.lower() or "unclear" in feedback.lower():
        return "query_rewriter"
    else:
        return "parallel_tools"
