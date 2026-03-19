"""
Agent 模块导出

面试重点：模块化设计
- 清晰的导出接口
- 便于外部调用
- 支持按需导入
"""
from backend.agents.state import (
    AgentState,
    Message,
    NodeExecution,
    RetrievalResult,
    RouteDecision,
    create_initial_state,
    get_all_retrieval_results,
)
from backend.agents.graph import (
    create_agent_graph,
    compile_agent_graph,
    get_compiled_graph,
    run_agent,
    stream_agent,
)

__all__ = [
    # State
    "AgentState",
    "Message",
    "NodeExecution",
    "RetrievalResult",
    "RouteDecision",
    "create_initial_state",
    "get_all_retrieval_results",
    # Graph
    "create_agent_graph",
    "compile_agent_graph",
    "get_compiled_graph",
    "run_agent",
    "stream_agent",
]
