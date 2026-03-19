"""
LangGraph StateGraph 定义

面试重点：
1. StateGraph 是 LangGraph 的核心，用于定义状态机工作流
2. 节点（Node）：执行具体任务的函数
3. 边（Edge）：节点之间的连接，包括普通边和条件边
4. Checkpointer：状态持久化，支持 Human-in-the-Loop
5. interrupt_before：在指定节点前暂停执行

这是整个 Multi-Agent 系统的核心编排文件。
"""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END

from backend.agents.state import AgentState, create_initial_state
from backend.agents.nodes import (
    query_rewriter_node,
    router_node,
    vector_retriever_node,
    web_searcher_node,
    kg_query_node,
    synthesizer_node,
    quality_checker_node,
    should_iterate,
    human_approval_node,
    check_human_decision,
)
from backend.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


def route_by_intent(state: AgentState) -> list[str]:
    """
    基于意图的路由函数（条件边）

    面试点：条件边返回列表时表示并行执行
    - 返回单个节点名：串行执行
    - 返回节点名列表：并行执行所有节点

    Returns:
        要执行的节点名称列表
    """
    decision = state.get("route_decision", "vector_only")

    # 路由映射表
    route_map = {
        "vector_only": ["vector_retriever"],
        "web_only": ["web_searcher"],
        "kg_only": ["kg_query"],
        "vector_web": ["vector_retriever", "web_searcher"],  # 并行
        "all_sources": ["vector_retriever", "web_searcher", "kg_query"],  # 全并行
    }

    nodes = route_map.get(decision, ["vector_retriever"])

    logger.info(
        "routing_decision",
        decision=decision,
        nodes=nodes,
        parallel=len(nodes) > 1,
    )

    return nodes


def create_agent_graph() -> StateGraph:
    """
    创建 Agent 工作流图

    面试点：StateGraph 的构建步骤
    1. 创建 StateGraph 实例，指定状态类型
    2. 添加节点（add_node）
    3. 设置入口点（set_entry_point）
    4. 添加边（add_edge / add_conditional_edges）
    5. 编译图（compile）

    Returns:
        编译好的 StateGraph
    """
    # 1. 创建 StateGraph
    # 面试点：AgentState 定义了所有节点共享的状态结构
    graph = StateGraph(AgentState)

    # 2. 添加节点
    # 每个节点是一个异步函数，接收状态，返回状态更新
    graph.add_node("query_rewriter", query_rewriter_node)
    graph.add_node("router", router_node)
    graph.add_node("vector_retriever", vector_retriever_node)
    graph.add_node("web_searcher", web_searcher_node)
    graph.add_node("kg_query", kg_query_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("quality_checker", quality_checker_node)
    graph.add_node("human_approval", human_approval_node)

    # 3. 设置入口点
    graph.set_entry_point("query_rewriter")

    # 4. 添加边

    # Query Rewriter -> Router（普通边，固定连接）
    graph.add_edge("query_rewriter", "router")

    # Router -> 检索节点（条件边，根据路由决策分发）
    # 面试点：add_conditional_edges 实现动态路由
    graph.add_conditional_edges(
        "router",
        route_by_intent,
        {
            "vector_retriever": "vector_retriever",
            "web_searcher": "web_searcher",
            "kg_query": "kg_query",
        },
    )

    # 检索节点 -> Synthesizer（所有检索完成后汇聚）
    graph.add_edge("vector_retriever", "synthesizer")
    graph.add_edge("web_searcher", "synthesizer")
    graph.add_edge("kg_query", "synthesizer")

    # Synthesizer -> Quality Checker
    graph.add_edge("synthesizer", "quality_checker")

    # Quality Checker -> 条件路由（Self-Reflection）
    # 面试点：循环和回退的实现
    graph.add_conditional_edges(
        "quality_checker",
        should_iterate,
        {
            "human_approval": "human_approval",
            "query_rewriter": "query_rewriter",  # 回退到查询重写
            "parallel_tools": "router",           # 回退到路由（重新检索）
            "final_output": END,                  # 强制输出
        },
    )

    # Human Approval -> 条件路由
    # 面试点：interrupt_before 在这里配置
    graph.add_conditional_edges(
        "human_approval",
        check_human_decision,
        {
            "final_output": END,
            "query_rewriter": "query_rewriter",  # 拒绝后重新处理
            "wait": "human_approval",            # 继续等待
        },
    )

    logger.info("agent_graph_created")

    return graph


def compile_agent_graph(
    with_checkpointer: bool = True,
    interrupt_before: list[str] | None = None,
) -> StateGraph:
    """
    编译 Agent 图

    Args:
        with_checkpointer: 是否启用 Checkpointer（用于状态持久化）
        interrupt_before: 在哪些节点前中断（Human-in-the-Loop）

    Returns:
        编译好的可执行图

    面试点：Checkpointer 的作用
    - 保存每个节点的执行状态
    - 支持断点续传
    - 实现 Human-in-the-Loop（interrupt + resume）
    """
    graph = create_agent_graph()

    # 配置中断点
    if interrupt_before is None:
        if settings.hitl_enabled and not settings.auto_approve:
            interrupt_before = ["human_approval"]
        else:
            interrupt_before = []

    # 配置 Checkpointer
    # 使用 MemorySaver 作为简单实现（生产环境可替换为 SqliteSaver 或 PostgresSaver)
    checkpointer = None
    if with_checkpointer:
        checkpointer = MemorySaver()

    # 编译图
    compiled_graph = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
    )

    logger.info(
        "agent_graph_compiled",
        with_checkpointer=with_checkpointer,
        interrupt_before=interrupt_before,
    )

    return compiled_graph


# 全局编译好的图实例
_compiled_graph = None


def get_compiled_graph() -> StateGraph:
    """获取编译好的图实例（单例）"""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_agent_graph()
    return _compiled_graph


async def run_agent(
    query: str,
    thread_id: str | None = None,
    config: dict | None = None,
) -> dict:
    """
    运行 Agent 工作流

    Args:
        query: 用户查询
        thread_id: 会话 ID（用于状态持久化）
        config: 额外配置

    Returns:
        最终状态

    面试点：异步执行和流式输出
    - ainvoke: 一次性执行，返回最终结果
    - astream: 流式执行，返回每个节点的中间状态
    - astream_events: 返回详细的事件流
    """
    from backend.core.tracing import generate_trace_id

    # 生成 Trace ID
    trace_id = generate_trace_id()

    # 创建初始状态
    initial_state = create_initial_state(query, trace_id)

    # 配置
    if config is None:
        config = {}

    config.setdefault("configurable", {})["thread_id"] = thread_id or trace_id

    # 获取编译好的图
    graph = get_compiled_graph()

    logger.info(
        "agent_execution_started",
        trace_id=trace_id,
        thread_id=config["configurable"]["thread_id"],
        query=query[:100],
    )

    # 执行图
    result = await graph.ainvoke(initial_state, config)

    logger.info(
        "agent_execution_completed",
        trace_id=trace_id,
        iteration_count=result.get("iteration_count", 0),
    )

    return result


async def stream_agent(
    query: str,
    thread_id: str | None = None,
    config: dict | None = None,
):
    """
    流式运行 Agent 工作流

    Yields:
        每个节点执行后的状态更新

    面试点：流式输出的优势
    - 实时反馈用户
    - 前端可以展示中间状态
    - 便于调试和监控
    """
    from backend.core.tracing import generate_trace_id

    # 生成 Trace ID
    trace_id = generate_trace_id()

    # 创建初始状态
    initial_state = create_initial_state(query, trace_id)

    # 配置
    if config is None:
        config = {}

    config.setdefault("configurable", {})["thread_id"] = thread_id or trace_id

    # 获取编译好的图
    graph = get_compiled_graph()

    logger.info(
        "agent_stream_started",
        trace_id=trace_id,
        query=query[:100],
    )

    # 流式执行
    async for event in graph.astream_events(initial_state, config, version="v2"):
        yield event

    logger.info(
        "agent_stream_completed",
        trace_id=trace_id,
    )
