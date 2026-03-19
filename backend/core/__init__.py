"""
核心基础设施模块
"""
from backend.core.logging import get_logger
from backend.core.tracing import generate_trace_id

__all__ = ["get_logger", "generate_trace_id"]
