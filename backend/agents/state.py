"""
LangGraph State 定义

面试重点：
1. TypedDict 提供类型安全，IDE 自动补全
2. Annotated + reducer 函数实现状态合并策略
3. add_messages 是 LangGraph 内置 reducer，支持消息增量更新
4. operator.add 用于并行节点结果自动合并
5. 状态必须可序列化（支持 Checkpointer 持久化）

面试常问：为什么 State 设计成 TypedDict 而不是 dataclass？
- LangGraph 要求 State 是 dict 子类
- TypedDict 与 Annotated 配合更自然
- 序列化/反序列化更简单
"""

from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph import add_messages
from operator import add as operator_add


# ========== 枚举类型定义 ==========

RouteDecision = Literal[
    "vector_only",      # 仅向量检索（适合知识库内问题）
    "web_only",         # 仅 Web 搜索（适合实时信息）
    "kg_only",          # 仅知识图谱（适合关系查询）
    "vector_web",       # 向量 + Web 并行（综合问题）
    "all_sources",      # 全部并行（复杂问题）
]

NodeStatus = Literal["pending", "running", "success", "failed", "skipped"]


# ========== 子结构定义 ==========

class Message(TypedDict):
    """聊天消息结构"""
    role: Literal["user", "assistant", "system"]
    content: str


class NodeExecution(TypedDict):
    """
    单个节点的执行记录

    面试点：可观测性设计
    - 记录每个节点的执行耗时，便于性能分析
    - 记录执行状态，便于问题排查
    - 与 Trace ID 关联，实现全链路追踪
    """
    node_name: str
    start_time: float      # Unix 时间戳（秒）
    end_time: float
    duration_ms: float     # 执行耗时（毫秒）
    status: NodeStatus
    error_message: Optional[str]
    metadata: Optional[dict[str, Any]]  # 额外元数据


class RetrievalResult(TypedDict):
    """检索结果结构"""
    source: str            # 来源：vector / web / kg
    content: str           # 检索到的内容
    score: Optional[float] # 相关性分数
    metadata: Optional[dict[str, Any]]  # 来源元数据


# ========== 核心状态定义 ==========

class AgentState(TypedDict):
    """
    Multi-Agent RAG 系统的全局状态

    设计原则：
    1. 单一数据源：所有节点共享同一状态
    2. 不可变更新：节点返回部分状态，由 LangGraph 合并
    3. 可序列化：支持 Checkpointer 持久化到数据库

    面试重点：reducer 函数的选择
    - add_messages：消息追加（不会覆盖历史）
    - operator_add：列表追加（并行节点结果合并）
    - 默认（无 Annotated）：直接覆盖
    """

    # ========== 输入层 ==========
    original_query: str                              # 用户原始查询
    rewritten_query: Optional[str]                   # Query Rewriter 优化后的查询

    # ========== 消息历史 ==========
    # 面试点：add_messages reducer 的作用
    # - 新消息追加到列表末尾
    # - 相同 ID 的消息会被更新
    # - 支持 HumanMessage, AIMessage, SystemMessage 等
    messages: Annotated[list[Message], add_messages]

    # ========== 路由决策 ==========
    # 使用 Literal 类型限制可选值，增强类型安全
    route_decision: Optional[RouteDecision]

    # ========== 检索结果 ==========
    # 面试点：并行执行时如何合并结果？
    # - 使用 operator.add reducer
    # - 多个并行节点各自返回列表，自动合并成一个大列表
    # - 例如：VectorRetriever 返回 [r1, r2]，WebSearcher 返回 [r3]
    #   最终 vector_results = [r1, r2, r3]
    vector_results: Annotated[list[RetrievalResult], operator_add]
    web_results: Annotated[list[RetrievalResult], operator_add]
    kg_results: Annotated[list[RetrievalResult], operator_add]

    # ========== 综合输出 ==========
    synthesized_answer: Optional[str]                # Synthesizer 生成的综合答案
    answer_sources: Annotated[list[str], operator_add]  # 答案引用的来源

    # ========== 质量检查 (Self-Reflection) ==========
    quality_score: Optional[float]                   # 质量评分 0.0 - 1.0
    quality_feedback: Optional[str]                  # 质量反馈（用于迭代优化）
    iteration_count: int                             # 当前迭代次数

    # ========== Human-in-the-Loop ==========
    # 面试点：interrupt_before 机制
    # - LangGraph 在执行到指定节点前暂停
    # - 等待人工输入后继续执行
    # - 使用 Checkpointer 保存中间状态
    requires_approval: bool                          # 是否需要人工审批
    human_feedback: Optional[str]                    # 人工反馈内容
    approved: Optional[bool]                         # 是否已审批通过

    # ========== 可观测性 ==========
    trace_id: str                                    # 全链路追踪 ID
    node_executions: Annotated[list[NodeExecution], operator_add]  # 节点执行记录

    # ========== 错误处理 ==========
    errors: Annotated[list[str], operator_add]       # 错误信息列表


# ========== 状态初始化函数 ==========

def create_initial_state(query: str, trace_id: str) -> AgentState:
    """
    创建初始状态

    面试点：为什么需要初始化函数？
    - 确保所有必需字段都有默认值
    - 类型提示完整，IDE 友好
    - 便于测试时创建 mock 状态
    """
    return AgentState(
        original_query=query,
        rewritten_query=None,
        messages=[],
        route_decision=None,
        vector_results=[],
        web_results=[],
        kg_results=[],
        synthesized_answer=None,
        answer_sources=[],
        quality_score=None,
        quality_feedback=None,
        iteration_count=0,
        requires_approval=False,
        human_feedback=None,
        approved=None,
        trace_id=trace_id,
        node_executions=[],
        errors=[],
    )


# ========== 状态辅助函数 ==========

def get_all_retrieval_results(state: AgentState) -> list[RetrievalResult]:
    """
    获取所有检索结果（合并三个来源）

    面试点：为什么封装这个函数？
    - Synthesizer 需要统一处理所有来源的结果
    - 便于按相关性分数排序
    - 便于去重
    """
    all_results = (
        state.get("vector_results", []) +
        state.get("web_results", []) +
        state.get("kg_results", [])
    )

    # 按分数降序排序（如果有分数）
    return sorted(
        all_results,
        key=lambda x: x.get("score") or 0,
        reverse=True
    )


def has_sufficient_results(state: AgentState, min_results: int = 1) -> bool:
    """检查是否有足够的检索结果"""
    all_results = get_all_retrieval_results(state)
    return len(all_results) >= min_results
