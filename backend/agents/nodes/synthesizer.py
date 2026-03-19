"""
答案综合节点 (Synthesizer)

面试重点：
1. 多源信息融合
2. 答案生成的 prompt 设计
3. 引用来源追踪
"""

import time
from typing import Any

from backend.agents.state import AgentState, NodeExecution, get_all_retrieval_results
from backend.core.logging import get_logger
from backend.llm import get_llm_provider, ChatMessage

logger = get_logger(__name__)

# 综合答案生成的系统提示词
SYNTHESIZER_SYSTEM_PROMPT = """你是一个专业的信息综合助手。你的任务是基于检索到的信息，生成准确、全面的答案。

要求：
1. **基于事实**：只使用提供的检索结果中的信息
2. **综合多源**：整合来自不同来源的信息
3. **结构清晰**：使用段落和要点组织答案
4. **引用来源**：在答案末尾标注信息来源（用 [1], [2] 等标记）
5. **承认不确定**：如果信息不足，诚实说明

如果没有找到相关信息，请回答"抱歉，我没有找到与您问题相关的信息。"
"""


def _format_context(results: list[dict[str, Any]]) -> str:
    """格式化检索结果为上下文"""
    context_parts = []

    for i, result in enumerate(results, 1):
        source = result.get("source", "unknown")
        content = result.get("content", "")
        score = result.get("score", 0)

        context_parts.append(f"[{i}] 来源: {source} (相关度: {score:.2f})\n{content}\n")

    return "\n".join(context_parts)


async def synthesizer_node(state: AgentState) -> dict[str, Any]:
    """
    答案综合节点

    输入：vector_results, web_results, kg_results
    输出：synthesized_answer, answer_sources, node_executions

    面试点：答案生成的最佳实践
    - 使用 RAG 模式：检索 + 生成
    - Prompt Engineering：清晰的任务描述
    - 来源追踪：便于验证和引用
    """
    node_name = "synthesizer"
    start_time = time.time()

    query = state.get("rewritten_query") or state["original_query"]
    trace_id = state["trace_id"]

    logger.info(
        "node_started",
        node=node_name,
        trace_id=trace_id,
    )

    try:
        # 获取所有检索结果
        all_results = get_all_retrieval_results(state)

        if not all_results:
            # 没有检索结果，返回默认回答
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000

            return {
                "synthesized_answer": "抱歉，我没有找到与您问题相关的信息。请尝试换一种方式提问。",
                "answer_sources": [],
                "node_executions": [
                    NodeExecution(
                        node_name=node_name,
                        start_time=start_time,
                        end_time=end_time,
                        duration_ms=duration_ms,
                        status="success",
                        error_message=None,
                        metadata={"no_results": True},
                    )
                ],
            }

        # 格式化上下文
        context = _format_context(all_results)

        # 构建用户消息
        user_message = f"""用户问题：{query}

检索到的相关信息：
{context}

请基于以上信息，回答用户的问题。"""

        # 调用 LLM 生成答案
        llm = get_llm_provider()
        response = await llm.chat(
            messages=[ChatMessage(role="user", content=user_message)],
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        )

        synthesized_answer = response.content.strip()

        # 提取来源
        answer_sources = [
            f"{r.get('source', 'unknown')}: {r.get('metadata', {}).get('title', r.get('content', '')[:50])}"
            for r in all_results
        ]

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000

        logger.info(
            "node_completed",
            node=node_name,
            trace_id=trace_id,
            duration_ms=duration_ms,
            answer_length=len(synthesized_answer),
            sources_count=len(answer_sources),
        )

        return {
            "synthesized_answer": synthesized_answer,
            "answer_sources": answer_sources,
            "node_executions": [
                NodeExecution(
                    node_name=node_name,
                    start_time=start_time,
                    end_time=end_time,
                    duration_ms=duration_ms,
                    status="success",
                    error_message=None,
                    metadata={
                        "answer_length": len(synthesized_answer),
                        "sources_count": len(answer_sources),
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

        return {
            "synthesized_answer": "抱歉，生成答案时出现错误。请稍后重试。",
            "errors": [f"Synthesizer failed: {str(e)}"],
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
