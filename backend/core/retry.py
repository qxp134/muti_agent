"""
重试策略模块

面试重点：
1. 重试策略设计：指数退避、抖动
2. 可重试错误的判断
3. 与 LangGraph 节点的集成
"""

from typing import Any, Callable, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from backend.core.logging import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# 可重试的异常类型
RETRYABLE_EXCEPTIONS = (
    ConnectionError,      # 网络连接错误
    TimeoutError,         # 超时错误
    # 可根据需要添加更多，如：
    # openai.RateLimitError,
    # openai.APITimeoutError,
)


def get_retry_policy(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 30.0,
    jitter: float = 1.0,
) -> AsyncRetrying:
    """
    获取重试策略

    Args:
        max_attempts: 最大重试次数
        min_wait: 最小等待时间（秒）
        max_wait: 最大等待时间（秒）
        jitter: 抖动范围（秒）

    Returns:
        配置好的 AsyncRetrying 实例

    面试点：指数退避 + 抖动的作用
    - 指数退避：避免重试风暴
    - 抖动：防止多个客户端同时重试（惊群效应）
    - 最大等待时间：避免无限等待
    """
    return AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(
            initial=min_wait,
            max=max_wait,
            jitter=jitter,
        ),
        retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
        reraise=True,
    )


def with_retry(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 30.0,
) -> Callable[[F], F]:
    """
    重试装饰器

    用法示例：
        @with_retry(max_attempts=3)
        async def call_llm(prompt: str) -> str:
            return await llm.invoke(prompt)

    面试点：装饰器模式的优势
    - 非侵入式：不修改原函数逻辑
    - 可配置：不同函数可使用不同重试策略
    - 可组合：可与其他装饰器叠加
    """

    def decorator(func: F) -> F:
        import asyncio
        import functools

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                retry_policy = get_retry_policy(
                    max_attempts=max_attempts,
                    min_wait=min_wait,
                    max_wait=max_wait,
                )
                try:
                    async for attempt in retry_policy:
                        with attempt:
                            logger.debug(
                                "retry_attempt",
                                function=func.__name__,
                                attempt_number=attempt.retry_state.attempt_number,
                            )
                            return await func(*args, **kwargs)
                except RetryError as e:
                    logger.error(
                        "retry_exhausted",
                        function=func.__name__,
                        attempts=max_attempts,
                        error=str(e),
                    )
                    raise

            return async_wrapper  # type: ignore
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                from tenacity import Retrying

                retry_policy = Retrying(
                    stop=stop_after_attempt(max_attempts),
                    wait=wait_exponential_jitter(
                        initial=min_wait,
                        max=max_wait,
                        jitter=1.0,
                    ),
                    retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
                    reraise=True,
                )

                try:
                    for attempt in retry_policy:
                        with attempt:
                            logger.debug(
                                "retry_attempt",
                                function=func.__name__,
                                attempt_number=attempt.retry_state.attempt_number,
                            )
                            return func(*args, **kwargs)
                except RetryError as e:
                    logger.error(
                        "retry_exhausted",
                        function=func.__name__,
                        attempts=max_attempts,
                        error=str(e),
                    )
                    raise

            return sync_wrapper  # type: ignore

    return decorator
