"""
LLM Provider 抽象基类

面试重点：
1. 抽象基类（ABC）的作用：定义统一接口，强制子类实现
2. 为什么需要 Provider 层？
   - 模型可替换性：方便切换不同 LLM
   - 统一错误处理：重试、降级策略
   - 成本控制：统一 token 计数和限流
3. 异步设计：所有方法都是 async，支持高并发
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional


@dataclass
class LLMResponse:
    """
    LLM 响应结构

    面试点：为什么用 dataclass 而不是 TypedDict？
    - dataclass 支持默认值和方法
    - TypedDict 更适合 JSON 结构
    - 这里需要一些计算属性（如 total_tokens）
    """
    content: str                          # 生成的文本内容
    model: str                            # 使用的模型名称
    prompt_tokens: int = 0                # 输入 token 数
    completion_tokens: int = 0            # 输出 token 数
    finish_reason: str = "stop"           # 结束原因
    metadata: Optional[dict[str, Any]] = None

    @property
    def total_tokens(self) -> int:
        """总 token 数"""
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ChatMessage:
    """聊天消息"""
    role: str  # system, user, assistant
    content: str


class BaseLLMProvider(ABC):
    """
    LLM Provider 抽象基类

    面试重点：接口设计原则
    - 单一职责：每个方法只做一件事
    - 可测试性：依赖注入，便于 mock
    - 扩展性：新模型只需实现这个接口
    """

    def __init__(
        self,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_params = kwargs

    @abstractmethod
    async def invoke(self, prompt: str) -> LLMResponse:
        """
        同步生成文本（单轮对话）

        Args:
            prompt: 输入提示词

        Returns:
            LLMResponse 包含生成内容和元数据
        """
        pass

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        多轮对话

        Args:
            messages: 对话历史
            system_prompt: 系统提示词

        Returns:
            LLMResponse 包含生成内容和元数据
        """
        pass

    @abstractmethod
    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """
        流式生成文本

        面试点：为什么需要流式输出？
        - 提升用户体验（逐字显示）
        - 减少首字延迟（TTFT）
        - 便于长文本生成时的进度展示

        Args:
            prompt: 输入提示词

        Yields:
            生成文本的每个片段
        """
        pass

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        生成文本嵌入向量

        Args:
            texts: 待嵌入的文本列表

        Returns:
            嵌入向量列表，每个向量是 float 列表
        """
        pass

    def _build_messages(
        self,
        messages: list[ChatMessage],
        system_prompt: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """
        构建消息列表（内部辅助方法）

        将 ChatMessage 列表转换为 API 所需的格式
        """
        result = []

        if system_prompt:
            result.append({"role": "system", "content": system_prompt})

        for msg in messages:
            result.append({"role": msg.role, "content": msg.content})

        return result
