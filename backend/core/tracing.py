"""
链路追踪模块

面试重点：
1. Trace ID 的作用：全链路追踪，问题定位
2. UUID6：时间排序的 UUID，便于索引和查询
3. 上下文传播：跨服务、跨线程传递 Trace ID
"""

from contextvars import ContextVar
from typing import Optional

import structlog
from uuid6 import uuid7

# 上下文变量：存储当前请求的 Trace ID
# 面试点：ContextVar 是 Python 3.7+ 的协程安全上下文存储
_trace_id_var: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)

# 日志器
_logger = structlog.get_logger(__name__)


def generate_trace_id() -> str:
    """
    生成 Trace ID

    面试点：为什么用 UUID7 而不是 UUID4？
    - UUID7 基于时间戳，自然有序
    - 数据库索引友好（避免页分裂）
    - 可从 ID 推断创建时间
    """
    return str(uuid7())


def set_trace_id(trace_id: str | None = None) -> str:
    """
    设置当前上下文的 Trace ID

    Args:
        trace_id: 指定的 Trace ID，不传则自动生成

    Returns:
        设置的 Trace ID
    """
    if trace_id is None:
        trace_id = generate_trace_id()

    _trace_id_var.set(trace_id)

    # 同时设置到 structlog 上下文，自动绑定到日志
    structlog.contextvars.bind_contextvars(trace_id=trace_id)

    return trace_id


def get_trace_id() -> Optional[str]:
    """
    获取当前上下文的 Trace ID

    Returns:
        当前 Trace ID，未设置则返回 None
    """
    return _trace_id_var.get()


def clear_trace_id() -> None:
    """
    清除当前上下文的 Trace ID

    注意：请求结束时调用，防止上下文污染
    """
    _trace_id_var.set(None)
    structlog.contextvars.unbind_contextvars("trace_id")


class TraceContext:
    """
    Trace 上下文管理器

    面试点：上下文管理器的应用
    - 自动管理 Trace ID 生命周期
    - 确保请求结束后清理上下文
    - 支持 with 语法和装饰器两种用法

    用法示例：
        with TraceContext():
            # 在此块内，所有日志自动带上 Trace ID
            logger.info("processing request")

        # 或作为装饰器
        @TraceContext.decorator
        async def handle_request():
            logger.info("handling request")
    """

    def __init__(self, trace_id: str | None = None):
        self.trace_id = trace_id
        self._created_trace_id: str | None = None

    def __enter__(self) -> str:
        self._created_trace_id = set_trace_id(self.trace_id)
        return self._created_trace_id

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        clear_trace_id()

    @classmethod
    def decorator(cls, func):
        """装饰器用法"""
        import functools

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            with cls():
                return await func(*args, **kwargs)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            with cls():
                return func(*args, **kwargs)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
