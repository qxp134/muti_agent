"""
Query Rewriter 节点单元测试

面试重点：
1. 单元测试的最佳实践
2. Mock 外部依赖（LLM）
3. 测试边界条件
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from backend.agents.state import create_initial_state
from backend.agents.nodes.query_rewriter import query_rewriter_node


class TestQueryRewriterNode:
    """Query Rewriter 节点测试"""

    @pytest.mark.asyncio
    async def test_rewrite_simple_query(self):
        """测试简单查询的重写"""
        # 准备测试数据
        state = create_initial_state(
            query="什么是 RAG",
            trace_id="test-trace-001",
        )

        # Mock LLM 响应
        mock_response = MagicMock()
        mock_response.content = "RAG（Retrieval-Augmented Generation）检索增强生成是什么技术原理"
        mock_response.model = "glm-4"
        mock_response.total_tokens = 50

        with patch(
            "backend.agents.nodes.query_rewriter.get_llm_provider"
        ) as mock_get_llm:
            mock_llm = AsyncMock()
            mock_llm.chat.return_value = mock_response
            mock_get_llm.return_value = mock_llm

            # 执行节点
            result = await query_rewriter_node(state)

        # 验证结果
        assert "rewritten_query" in result
        assert len(result["rewritten_query"]) > 0
        assert "node_executions" in result
        assert len(result["node_executions"]) == 1
        assert result["node_executions"][0]["status"] == "success"

    @pytest.mark.asyncio
    async def test_rewrite_with_llm_failure(self):
        """测试 LLM 调用失败时的降级策略"""
        state = create_initial_state(
            query="测试查询",
            trace_id="test-trace-002",
        )

        with patch(
            "backend.agents.nodes.query_rewriter.get_llm_provider"
        ) as mock_get_llm:
            mock_llm = AsyncMock()
            mock_llm.chat.side_effect = Exception("LLM API Error")
            mock_get_llm.return_value = mock_llm

            # 执行节点
            result = await query_rewriter_node(state)

        # 验证降级策略：使用原始查询
        assert result["rewritten_query"] == "测试查询"
        assert "errors" in result
        assert result["node_executions"][0]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_rewrite_empty_query(self):
        """测试空查询的处理"""
        state = create_initial_state(
            query="",
            trace_id="test-trace-003",
        )

        mock_response = MagicMock()
        mock_response.content = ""
        mock_response.model = "glm-4"
        mock_response.total_tokens = 10

        with patch(
            "backend.agents.nodes.query_rewriter.get_llm_provider"
        ) as mock_get_llm:
            mock_llm = AsyncMock()
            mock_llm.chat.return_value = mock_response
            mock_get_llm.return_value = mock_llm

            result = await query_rewriter_node(state)

        # 空查询应该被处理
        assert "rewritten_query" in result
