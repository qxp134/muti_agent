"""
人工审批节点 (Human Approval)

面试重点：
1. Human-in-the-Loop 的必要性
2. interrupt_before 机制
3. 人工干预点的设计
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution
from backend.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


async def human_approval_node(state: AgentState) -> dict[str, Any]:
    """
    人工审批节点

    输入：synthesized_answer, quality_score
    输出：approved, human_feedback, node_executions

    面试点：Human-in-the-Loop 的实现
    - 在关键决策点设置中断
    - 允许人工审核和修改
    - 支持审批通过/拒绝

    注意：这个节点需要配合 LangGraph 的 interrupt_before 使用
    """
    node_name = "human_approval"
    start_time = time.time()

    trace_id = state["trace_id"]
    answer = state.get("synthesized_answer", "")
    auto_approve = settings.auto_approve

    logger.info(
        "node_started",
        node=node_name,
        trace_id=trace_id,
        auto_approve=auto_approve,
    )

    # 开发模式下自动审批
    if auto_approve:
        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "auto_approved",
            trace_id=trace_id,
        )

        return {
            "approved": True,
            "human_feedback": None,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={"auto_approved": True},
                )
            ],
        }

    # 生产模式：等待人工审批
    # 这里只是标记状态，实际的等待由 LangGraph interrupt 处理
    end_time = time.time()
    duration_ms = (end_time - start_time) * 1000

    # 检查是否已经有人工反馈
    human_feedback = state.get("human_feedback")
    approved = state.get("approved")

    if approved is not None:
        logger.info(
            "human_approval_completed",
            trace_id=trace_id,
            approved=approved,
            has_feedback=human_feedback is not None,
        )

        return {
            "approved": approved,
            "human_feedback": human_feedback,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "approved": approved,
                        "has_feedback": human_feedback is not None,
                    },
                )
            ],
        }

    # 还没有人工审批，标记为需要审批
    return {
        "requires_approval": True,
        "node_executions": [
            NodeExecution(
                node_name=node_name,
                start_time=start_time,
                end_time=end_time,
                duration_ms=duration_ms,
                status="pending",
                error_message=None,
                metadata={"waiting_for_approval": True},
            )
        ],
    }


def check_human_decision(state: AgentState) -> str:
    """
    检查人工决策

    Returns:
        "final_output": 审批通过，输出结果
        "query_rewriter": 审批拒绝，重新处理
    """
    approved = state.get("approved")

    if approved is True:
        return "final_output"
    elif approved is False:
        return "query_rewriter"
    else:
        # 还没有审批，保持等待状态
        return "wait"
