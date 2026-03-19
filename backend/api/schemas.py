"""
API 请求/响应模型定义

面试重点：
1. Pydantic 模型用于请求验证和响应序列化
2. 类型提示完整，自动生成 OpenAPI 文档
3. 分离请求模型和响应模型，职责清晰
"""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ========== 通用模型 ==========

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: Literal["healthy", "unhealthy"] = "healthy"
    version: str = "0.1.0"
    timestamp: datetime = Field(default_factory=datetime.now)


class ErrorResponse(BaseModel):
    """错误响应"""
    error: str
    detail: Optional[str] = None
    trace_id: Optional[str] = None


# ========== 查询相关 ==========

class QueryRequest(BaseModel):
    """
    查询请求

    面试点：请求验证的设计
    - 使用 Field 添加约束和描述
    - 必填字段 vs 可选字段的区分
    - 默认值的合理设置
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户查询内容",
        examples=["什么是 RAG 技术？"],
    )
    thread_id: Optional[str] = Field(
        None,
        description="会话 ID，用于多轮对话和状态持久化",
    )
    config: Optional[dict[str, Any]] = Field(
        default=None,
        description="额外配置参数",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "什么是 LangGraph？",
                    "thread_id": "session-001",
                }
            ]
        }
    }


class NodeExecutionResponse(BaseModel):
    """节点执行记录"""
    node_name: str
    start_time: float
    end_time: float
    duration_ms: float
    status: Literal["pending", "running", "success", "failed", "skipped"]
    error_message: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


class RetrievalResultResponse(BaseModel):
    """检索结果"""
    source: str
    content: str
    score: Optional[float] = None
    metadata: Optional[dict[str, Any]] = None


class QueryResponse(BaseModel):
    """
    查询响应

    面试点：响应模型的设计
    - 包含完整的状态信息，便于前端展示
    - 可观测性数据（trace_id, node_executions）
    - 分层结构清晰
    """
    # 核心结果
    answer: Optional[str] = Field(None, description="生成的答案")
    sources: list[str] = Field(default_factory=list, description="答案来源")

    # 查询处理
    original_query: str = Field(..., description="原始查询")
    rewritten_query: Optional[str] = Field(None, description="重写后的查询")
    route_decision: Optional[str] = Field(None, description="路由决策")

    # 检索结果
    vector_results: list[RetrievalResultResponse] = Field(
        default_factory=list,
        description="向量检索结果",
    )
    web_results: list[RetrievalResultResponse] = Field(
        default_factory=list,
        description="Web 搜索结果",
    )
    kg_results: list[RetrievalResultResponse] = Field(
        default_factory=list,
        description="知识图谱结果",
    )

    # 质量评估
    quality_score: Optional[float] = Field(None, description="质量评分 0-1")
    quality_feedback: Optional[str] = Field(None, description="质量反馈")
    iteration_count: int = Field(0, description="迭代次数")

    # 可观测性
    trace_id: str = Field(..., description="全链路追踪 ID")
    thread_id: Optional[str] = Field(None, description="会话 ID")
    node_executions: list[NodeExecutionResponse] = Field(
        default_factory=list,
        description="节点执行记录",
    )

    # 状态
    status: Literal["completed", "pending_approval", "failed"] = "completed"
    requires_approval: bool = Field(False, description="是否需要人工审批")

    # 错误信息
    errors: list[str] = Field(default_factory=list, description="错误信息")


# ========== Human-in-the-Loop ==========

class ApprovalRequest(BaseModel):
    """审批请求"""
    thread_id: str = Field(..., description="会话 ID")
    approved: bool = Field(..., description="是否审批通过")
    feedback: Optional[str] = Field(None, description="反馈内容")


class ApprovalResponse(BaseModel):
    """审批响应"""
    success: bool
    message: str
    thread_id: str


# ========== WebSocket 消息 ==========

class WSMessage(BaseModel):
    """
    WebSocket 消息格式

    面试点：WebSocket 消息设计
    - 统一的消息格式
    - 类型字段用于区分不同消息
    - 时间戳用于排序
    """
    type: Literal[
        "node_started",
        "node_completed",
        "node_failed",
        "quality_check",
        "approval_required",
        "final_result",
        "error",
    ]
    trace_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    data: dict[str, Any] = Field(default_factory=dict)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "type": "node_completed",
                    "trace_id": "abc-123",
                    "data": {
                        "node_name": "query_rewriter",
                        "duration_ms": 150.5,
                    }
                }
            ]
        }
    }


# ========== 系统状态 ==========

class SystemStatsResponse(BaseModel):
    """系统统计信息"""
    total_queries: int = 0
    active_sessions: int = 0
    avg_response_time_ms: float = 0.0
    vector_store_docs: int = 0
    kg_triples: int = 0


class SessionInfo(BaseModel):
    """会话信息"""
    thread_id: str
    created_at: datetime
    last_activity: datetime
    query_count: int
    status: Literal["active", "waiting_approval", "completed"]
