"""
Router 节点单元测试
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from backend.agents.state import create_initial_state
from backend.agents.nodes.router import router_node, _rule_based_routing


class TestRouterNode:
    """Router 节点测试"""

    def test_rule_based_routing_web_keywords(self):
        """测试规则路由：Web 关键词"""
        result = _rule_based_routing("最新的 AI 新闻")
        assert result == "web_only"

        result = _rule_based_routing("2024年最新的技术趋势")
        assert result == "all_sources"  # 复杂 + 实时

    def test_rule_based_routing_kg_keywords(self):
        """测试规则路由：知识图谱关键词"""
        result = _rule_based_routing("Python 和 Java 的关系")
        assert result == "kg_only"

        result = _rule_based_routing("LangChain 属于哪个类别")
        assert result == "kg_only"

    def test_rule_based_routing_no_match(self):
        """测试规则路由：无匹配"""
        result = _rule_based_routing("什么是 RAG 技术")
        assert result is None  # 需要使用 LLM 路由

    @pytest.mark.asyncio
    async def test_router_with_rule_match(self):
        """测试规则匹配时的路由"""
        state = create_initial_state(
            query="最新的 AI 新闻",
            trace_id="test-trace-001",
        )

        # 规则匹配，不需要调用 LLM
        result = await router_node(state)

        assert result["route_decision"] == "web_only"
        assert result["node_executions"][0]["status"] == "success"

    @pytest.mark.asyncio
    async def test_router_with_llm(self):
        """测试 LLM 路由"""
        state = create_initial_state(
            query="解释一下量子计算的原理",  # 规则无法匹配
            trace_id="test-trace-002",
        )

        mock_response = MagicMock()
        mock_response.content = "vector_only"

        with patch(
            "backend.agents.nodes.router.get_llm_provider"
        ) as mock_get_llm:
            mock_llm = AsyncMock()
            mock_llm.chat.return_value = mock_response
            mock_get_llm.return_value = mock_llm

            result = await router_node(state)

        assert result["route_decision"] == "vector_only"
