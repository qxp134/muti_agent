"""
API 路由定义

面试重点：
1. RESTful API 设计原则
2. 异步处理和流式响应
3. 错误处理和 HTTP 状态码
4. WebSocket 实时通信
"""

import asyncio
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.responses import StreamingResponse

from backend.agents import (
    run_agent,
    stream_agent,
    get_compiled_graph,
    AgentState,
)
from backend.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ApprovalRequest,
    ApprovalResponse,
    WSMessage,
    SystemStatsResponse,
    ErrorResponse,
    NodeExecutionResponse,
    RetrievalResultResponse,
)
from backend.config import settings
from backend.core.logging import get_logger
from backend.core.tracing import generate_trace_id, set_trace_id, TraceContext

logger = get_logger(__name__)

# 创建路由器
router = APIRouter()


# ========== 健康检查 ==========

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    健康检查端点

    面试点：健康检查的作用
    - K8s/Docker 健康探测
    - 负载均衡器判断服务状态
    - 监控系统检查服务可用性
    """
    return HealthResponse(
        status="healthy",
        version="0.1.0",
    )


# ========== 查询接口 ==========

@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def query(request: QueryRequest):
    """
    执行查询（同步接口）

    面试点：同步 vs 异步 API
    - 同步：简单直接，适合快速查询
    - 异步：适合长时间任务，配合 WebSocket
    """
    with TraceContext() as trace_id:
        try:
            logger.info(
                "query_received",
                trace_id=trace_id,
                query=request.query[:100],
                thread_id=request.thread_id,
            )

            # 执行 Agent
            result = await run_agent(
                query=request.query,
                thread_id=request.thread_id,
                config=request.config,
            )

            # 构建响应
            response = _build_query_response(result, trace_id)

            logger.info(
                "query_completed",
                trace_id=trace_id,
                iteration_count=result.get("iteration_count", 0),
            )

            return response

        except Exception as e:
            logger.error(
                "query_failed",
                trace_id=trace_id,
                error=str(e),
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "Query processing failed", "trace_id": trace_id},
            )


@router.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    执行查询（流式接口）

    面试点：流式响应的实现
    - Server-Sent Events (SSE)
    - 实时反馈用户
    - 前端可以展示中间状态
    """
    trace_id = generate_trace_id()
    set_trace_id(trace_id)

    async def event_generator():
        try:
            async for event in stream_agent(
                query=request.query,
                thread_id=request.thread_id,
                config=request.config,
            ):
                # 格式化为 SSE
                import json
                yield f"data: {json.dumps(event)}\n\n"

        except Exception as e:
            logger.error("stream_failed", trace_id=trace_id, error=str(e))
            yield f"data: {json.dumps({'error': str(e), 'trace_id': trace_id})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Trace-ID": trace_id,
        },
    )


# ========== Human-in-the-Loop ==========

@router.post(
    "/approval",
    response_model=ApprovalResponse,
    responses={
        404: {"model": ErrorResponse},
    },
)
async def submit_approval(request: ApprovalRequest):
    """
    提交人工审批结果

    面试点：Human-in-the-Loop 的实现
    - 从 Checkpointer 恢复状态
    - 更新状态后继续执行
    """
    try:
        graph = get_compiled_graph()

        # 获取当前状态
        current_state = await graph.aget_state(
            config={"configurable": {"thread_id": request.thread_id}}
        )

        if not current_state or not current_state.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {request.thread_id}",
            )

        # 更新状态
        update_data = {
            "approved": request.approved,
            "human_feedback": request.feedback,
            "requires_approval": False,
        }

        # 继续执行
        await graph.aupdate_state(
            config={"configurable": {"thread_id": request.thread_id}},
            values=update_data,
        )

        logger.info(
            "approval_submitted",
            thread_id=request.thread_id,
            approved=request.approved,
        )

        return ApprovalResponse(
            success=True,
            message="Approval submitted successfully",
            thread_id=request.thread_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("approval_failed", error=str(e), thread_id=request.thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Failed to process approval", "trace_id": request.thread_id},
        )


@router.get("/approval/{thread_id}")
async def get_approval_status(thread_id: str):
    """获取审批状态"""
    try:
        graph = get_compiled_graph()

        state = await graph.aget_state(
            config={"configurable": {"thread_id": thread_id}}
        )

        if not state or not state.values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session not found: {thread_id}",
            )

        values = state.values

        return {
            "thread_id": thread_id,
            "requires_approval": values.get("requires_approval", False),
            "synthesized_answer": values.get("synthesized_answer"),
            "quality_score": values.get("quality_score"),
            "approved": values.get("approved"),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("get_approval_status_failed", error=str(e), thread_id=thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Failed to get approval status", "trace_id": thread_id},
        )


# ========== WebSocket ==========

class ConnectionManager:
    """
    WebSocket 连接管理器

    面试点：连接管理的设计
    - 维护活跃连接
    - 广播消息
    - 处理连接断开
    """

    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info("websocket_connected", client_id=client_id)

    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]
        logger.info("websocket_disconnected", client_id=client_id)

    async def send_message(self, client_id: str, message: WSMessage):
        if client_id in self.active_connections:
            await self.active_connections[client_id].send_json(
                message.model_dump(mode="json")
            )

    async def broadcast(self, message: WSMessage):
        for connection in self.active_connections.values():
            await connection.send_json(message.model_dump(mode="json"))


manager = ConnectionManager()


@router.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """
    WebSocket 端点

    面试点：WebSocket 的使用场景
    - 实时状态推送
    - 双向通信
    - 比 HTTP 轮询更高效
    """
    await manager.connect(websocket, client_id)

    try:
        while True:
            # 接收客户端消息
            data = await websocket.receive_json()

            # 处理查询请求
            if data.get("type") == "query":
                query_text = data.get("query")
                thread_id = data.get("thread_id")

                trace_id = generate_trace_id()

                # 发送开始消息
                await manager.send_message(
                    client_id,
                    WSMessage(
                        type="node_started",
                        trace_id=trace_id,
                        data={"node": "workflow", "query": query_text},
                    ),
                )

                # 流式执行
                try:
                    async for event in stream_agent(
                        query=query_text,
                        thread_id=thread_id,
                    ):
                        event_type = event.get("event", "")

                        if event_type == "on_chain_start":
                            await manager.send_message(
                                client_id,
                                WSMessage(
                                    type="node_started",
                                    trace_id=trace_id,
                                    data={
                                        "node": event.get("name", "unknown"),
                                    },
                                ),
                            )

                        elif event_type == "on_chain_end":
                            await manager.send_message(
                                client_id,
                                WSMessage(
                                    type="node_completed",
                                    trace_id=trace_id,
                                    data={
                                        "node": event.get("name", "unknown"),
                                        "output": event.get("data", {}).get("output"),
                                    },
                                ),
                            )

                    # 发送完成消息
                    await manager.send_message(
                        client_id,
                        WSMessage(
                            type="final_result",
                            trace_id=trace_id,
                            data={"status": "completed"},
                        ),
                    )

                except Exception as e:
                    await manager.send_message(
                        client_id,
                        WSMessage(
                            type="error",
                            trace_id=trace_id,
                            data={"error": str(e)},
                        ),
                    )

    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as e:
        logger.error("websocket_error", client_id=client_id, error=str(e))
        manager.disconnect(client_id)


# ========== 系统状态 ==========

@router.get("/stats", response_model=SystemStatsResponse)
async def get_system_stats():
    """获取系统统计信息"""
    from backend.agents.tools import get_vector_store, get_knowledge_graph

    try:
        vector_store = get_vector_store()
        kg = get_knowledge_graph()

        vector_stats = vector_store.get_stats()
        kg_stats = kg.get_stats()

        return SystemStatsResponse(
            vector_store_docs=vector_stats.get("document_count", 0),
            kg_triples=kg_stats.get("triple_count", 0),
        )
    except Exception as e:
        logger.error("stats_error", error=str(e))
        return SystemStatsResponse()


# ========== 辅助函数 ==========

def _build_query_response(result: dict, trace_id: str) -> QueryResponse:
    """构建查询响应"""
    # 确定状态
    if result.get("requires_approval"):
        status_val = "pending_approval"
    elif result.get("errors"):
        status_val = "failed"
    else:
        status_val = "completed"

    return QueryResponse(
        answer=result.get("synthesized_answer"),
        sources=result.get("answer_sources", []),
        original_query=result.get("original_query", ""),
        rewritten_query=result.get("rewritten_query"),
        route_decision=result.get("route_decision"),
        vector_results=[
            RetrievalResultResponse(**r) for r in result.get("vector_results", [])
        ],
        web_results=[
            RetrievalResultResponse(**r) for r in result.get("web_results", [])
        ],
        kg_results=[
            RetrievalResultResponse(**r) for r in result.get("kg_results", [])
        ],
        quality_score=result.get("quality_score"),
        quality_feedback=result.get("quality_feedback"),
        iteration_count=result.get("iteration_count", 0),
        trace_id=trace_id,
        thread_id=result.get("thread_id"),
        node_executions=[
            NodeExecutionResponse(**n) for n in result.get("node_executions", [])
        ],
        status=status_val,
        requires_approval=result.get("requires_approval", False),
        errors=result.get("errors", []),
    )
