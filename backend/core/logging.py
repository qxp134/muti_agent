"""
结构化日志模块

面试重点：
1. 结构化日志 vs 传统日志：便于日志聚合和搜索
2. Trace ID 贯穿全链路：实现分布式追踪
3. 日志级别和采样：生产环境性能优化
"""

import logging
import os
import sys
from datetime import datetime
from typing import Any

import structlog
from structlog.types import Processor

from backend.config import settings

# 日志文件路径
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "app.log")


def setup_logging() -> None:
    """
    配置结构化日志

    面试点：日志处理链（Processor Chain）设计
    - 每个处理器负责一个转换步骤
    - 可插拔架构，便于扩展
    """
    # 确保日志目录存在
    os.makedirs(LOG_DIR, exist_ok=True)

    # 共享的处理器列表
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,  # 合并上下文变量
        structlog.stdlib.add_log_level,           # 添加日志级别
        structlog.stdlib.add_logger_name,         # 添加日志器名称
        structlog.processors.TimeStamper(fmt="iso"),  # ISO 格式时间戳
        structlog.processors.StackInfoRenderer(),  # 堆栈信息
        structlog.processors.format_exc_info,     # 异常信息格式化
    ]

    if settings.is_production:
        # 生产环境：JSON 格式，便于 ELK 等日志系统解析
        shared_processors.append(structlog.processors.JSONRenderer())
    else:
        # 开发环境：彩色控制台输出，便于阅读
        shared_processors.extend([
            structlog.dev.ConsoleRenderer(colors=True),
        ])

    # 配置 structlog
    structlog.configure(
        processors=shared_processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # 配置标准库 logging - 同时输出到控制台和文件
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level.upper()))

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(console_handler)

    # 文件处理器
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(file_handler)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """
    获取结构化日志器

    Args:
        name: 日志器名称，通常使用 __name__

    Returns:
        配置好的结构化日志器

    面试点：为什么封装 get_logger？
    - 统一日志配置入口
    - 自动添加公共上下文（如服务名）
    - 类型提示完整，IDE 友好
    """
    logger = structlog.get_logger(name)

    # 自动绑定公共上下文
    return logger.bind(
        service=settings.app_name,
        env=settings.app_env,
    )


class LoggerMixin:
    """
    日志混入类

    面试点：混入模式（Mixin）的应用
    - 为类添加日志能力，无需继承
    - 自动使用类名作为日志器名称
    """

    @property
    def logger(self) -> structlog.stdlib.BoundLogger:
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger


# 初始化日志配置
setup_logging()
