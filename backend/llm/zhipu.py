"""
智谱 AI (ZhipuAI) Provider 实现

面试重点：
1. 官方 SDK 的使用
2. 错误处理和重试策略
3. Token 计数和成本控制
4. 流式输出的实现
"""

from typing import Any, AsyncIterator, Optional

from zhipuai import ZhipuAI

from backend.config import settings
from backend.core.logging import get_logger
from backend.core.retry import with_retry
from backend.llm.base import BaseLLMProvider, ChatMessage, LLMResponse

logger = get_logger(__name__)


class ZhipuProvider(BaseLLMProvider):
    """
    智谱 AI Provider

    支持的模型：
    - glm-4: 旗舰模型，能力强
    - glm-4-flash: 快速模型，成本低
    - glm-3-turbo: 上一代模型

    面试点：为什么选择智谱 AI？
    - 国产模型，合规性好
    - 性价比高
    - 中文能力强
    - API 兼容 OpenAI 格式
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ):
        # 使用配置文件中的默认值
        self.api_key = api_key or settings.zhipu_api_key
        model = model or settings.zhipu_model

        super().__init__(model=model, **kwargs)

        # 初始化客户端
        self.client = ZhipuAI(api_key=self.api_key)

        logger.info(
            "zhipu_provider_initialized",
            model=self.model,
        )

    @with_retry(max_attempts=3)
    async def invoke(self, prompt: str) -> LLMResponse:
        """
        单轮对话生成

        面试点：@with_retry 装饰器的作用
        - 自动重试网络错误
        - 指数退避策略
        - 避免重试风暴
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            choice = response.choices[0]

            return LLMResponse(
                content=choice.message.content or "",
                model=response.model,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                finish_reason=choice.finish_reason,
            )

        except Exception as e:
            logger.error(
                "zhipu_invoke_error",
                error=str(e),
                model=self.model,
            )
            raise

    @with_retry(max_attempts=3)
    async def chat(
        self,
        messages: list[ChatMessage],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        多轮对话

        面试点：system_prompt 的作用
        - 定义 AI 的角色和行为
        - 提供上下文信息
        - 约束输出格式
        """
        formatted_messages = self._build_messages(messages, system_prompt)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=formatted_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            choice = response.choices[0]

            return LLMResponse(
                content=choice.message.content or "",
                model=response.model,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                finish_reason=choice.finish_reason,
            )

        except Exception as e:
            logger.error(
                "zhipu_chat_error",
                error=str(e),
                model=self.model,
            )
            raise

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """
        流式生成

        面试点：流式输出的实现原理
        - 使用 SSE (Server-Sent Events)
        - 逐 chunk 返回
        - 需要用 yield 生成器
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )

            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(
                "zhipu_stream_error",
                error=str(e),
                model=self.model,
            )
            raise

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        生成嵌入向量

        智谱 AI 的嵌入模型：embedding-3
        """
        try:
            response = self.client.embeddings.create(
                model="embedding-3",
                input=texts,
            )

            return [item.embedding for item in response.data]

        except Exception as e:
            logger.error(
                "zhipu_embed_error",
                error=str(e),
            )
            raise
