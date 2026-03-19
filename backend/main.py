"""
FastAPI 应用入口

面试重点：
1. 应用生命周期管理（startup/shutdown）
2. 中间件配置（CORS、日志）
3. 异常处理
4. API 文档自动生成
"""

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from backend.api.routes import router as api_router
from backend.api.schemas import ErrorResponse
from backend.config import settings
from backend.core.logging import get_logger, setup_logging
from backend.core.tracing import TraceContext, get_trace_id, set_trace_id

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    应用生命周期管理

    面试点：lifespan 的作用
    - startup: 初始化资源（数据库连接、模型加载等）
    - shutdown: 清理资源（关闭连接、保存状态等）
    - 比 on_event("startup") 更现代的方式
    """
    # Startup
    logger.info(
        "application_starting",
        app_name=settings.app_name,
        env=settings.app_env,
    )

    # 预加载模型和资源
    # 面试点：预加载 vs 懒加载
    # - 预加载：首次请求响应快，但启动慢
    # - 懒加载：启动快，但首次请求慢
    try:
        # 预加载向量存储（可选，首次使用时会自动加载）
        # from backend.agents.tools import get_vector_store
        # get_vector_store()
        logger.info("resources_initialized")
    except Exception as e:
        logger.warning("resource_initialization_warning", error=str(e))

    yield

    # Shutdown
    logger.info("application_shutting_down")


# 创建 FastAPI 应用
app = FastAPI(
    title=settings.app_name,
    description="""
## Multi-Agent RAG System

基于 LangGraph 的生产级多智能体检索增强生成系统。

### 核心特性
- **查询重写**：优化用户查询，提高检索召回率
- **智能路由**：根据意图动态选择数据源
- **并行检索**：向量检索 / Web 搜索 / 知识图谱并行执行
- **答案综合**：多源信息融合生成答案
- **质量检查**：Self-Reflection 模式确保答案质量
- **人工干预**：Human-in-the-Loop 支持关键决策审批

### 技术栈
- **Orchestration**: LangGraph
- **Vector DB**: ChromaDB
- **LLM**: 智谱 AI / OpenAI
- **Backend**: FastAPI
    """,
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ========== 中间件配置 ==========

# CORS 配置
# 面试点：CORS 的作用和配置
# - 允许前端跨域访问
# - 生产环境应该限制 allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 请求追踪中间件
@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    """
    请求追踪中间件

    面试点：中间件的作用
    - 请求前：生成 Trace ID
    - 请求后：记录日志
    - 异常处理
    """
    # 生成 Trace ID
    trace_id = get_trace_id() or ""
    if not trace_id:
        trace_id = set_trace_id()

    start_time = time.time()

    # 记录请求
    logger.info(
        "request_started",
        method=request.method,
        path=request.url.path,
        trace_id=trace_id,
    )

    try:
        response = await call_next(request)

        # 计算耗时
        duration_ms = (time.time() - start_time) * 1000

        # 记录响应
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
            trace_id=trace_id,
        )

        # 添加追踪头
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Response-Time"] = f"{duration_ms:.2f}ms"

        return response

    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000

        logger.error(
            "request_failed",
            method=request.method,
            path=request.url.path,
            duration_ms=duration_ms,
            trace_id=trace_id,
            error=str(e),
        )

        raise


# ========== 异常处理 ==========

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """请求验证错误处理"""
    trace_id = get_trace_id() or ""

    logger.warning(
        "validation_error",
        trace_id=trace_id,
        path=request.url.path,
        errors=exc.errors(),
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation error",
            "detail": exc.errors(),
            "trace_id": trace_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """HTTP 异常处理"""
    trace_id = get_trace_id() or ""

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail if isinstance(exc.detail, str) else exc.detail.get("error", "Error"),
            "trace_id": trace_id,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """通用异常处理"""
    trace_id = get_trace_id() or ""

    logger.error(
        "unhandled_exception",
        trace_id=trace_id,
        path=request.url.path,
        error=str(exc),
        exc_info=True,
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "trace_id": trace_id,
        },
    )


# ========== 注册路由 ==========

app.include_router(api_router, prefix="/api/v1")


# ========== 根路由 ==========

@app.get("/", tags=["Root"])
async def root():
    """根路由"""
    return {
        "name": settings.app_name,
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


# ========== 开发入口 ==========

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
