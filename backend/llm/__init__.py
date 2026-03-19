"""
LLM Provider 工厂

面试重点：
1. 工厂模式：根据配置创建不同的 Provider
2. 单例模式：避免重复创建连接
3. 依赖注入：便于测试时 mock
"""

from typing import Optional

from backend.config import settings
from backend.core.logging import get_logger
from backend.llm.base import BaseLLMProvider, ChatMessage, LLMResponse
from backend.llm.zhipu import ZhipuProvider
from backend.llm.openai_compatible import OpenAICompatibleProvider

logger = get_logger(__name__)

# 全局 Provider 实例（单例）
_provider_instance: Optional[BaseLLMProvider] = None


def get_llm_provider(
    provider: Optional[str] = None,
    **kwargs,
) -> BaseLLMProvider:
    """
    获取 LLM Provider 实例

    面试点：工厂模式的优势
    - 调用方不需要知道具体实现
    - 便于切换 Provider
    - 集中管理配置

    Args:
        provider: Provider 类型（zhipu / openai），不传则使用配置
        **kwargs: 传递给 Provider 的额外参数

    Returns:
        配置好的 LLM Provider 实例
    """
    global _provider_instance

    if _provider_instance is not None:
        return _provider_instance

    provider_type = provider or settings.llm_provider

    if provider_type == "zhipu":
        _provider_instance = ZhipuProvider(**kwargs)
    elif provider_type == "openai":
        _provider_instance = OpenAICompatibleProvider(**kwargs)
    else:
        raise ValueError(f"Unknown LLM provider: {provider_type}")

    logger.info("llm_provider_created", provider=provider_type)
    return _provider_instance


def reset_provider() -> None:
    """
    重置 Provider 实例

    用于测试时清理状态
    """
    global _provider_instance
    _provider_instance = None


__all__ = [
    "BaseLLMProvider",
    "ChatMessage",
    "LLMResponse",
    "ZhipuProvider",
    "OpenAICompatibleProvider",
    "get_llm_provider",
    "reset_provider",
]
