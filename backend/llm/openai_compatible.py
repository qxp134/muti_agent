"""
OpenAI 兼容 Provider 实现

面试重点：
1. 为什么需要 OpenAI 兼容层？
   - 很多国产模型兼容 OpenAI API 格式
   - 便于切换不同模型
   - 统一的错误处理
2. httpx 异步客户端的使用
3. 流式输出的实现
"""

from typing import Any, AsyncIterator, Optional

import httpx

from backend.config import settings
from backend.core.logging import get_logger
from backend.core.retry import with_retry
from backend.llm.base import BaseLLMProvider, ChatMessage, LLMResponse

logger = get_logger(__name__)


class OpenAICompatibleProvider(BaseLLMProvider):
    """
    OpenAI 兼容 Provider

    支持所有兼容 OpenAI API 的服务：
    - OpenAI 官方
    - Azure OpenAI
    - 国产模型（如 DeepSeek、Moonshot）
    - 本地模型（如 Ollama、vLLM）

    面试点：适配器模式的应用
    - 统一不同 API 的差异
    - 提供一致的接口
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ):
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")
        model = model or settings.openai_model

        super().__init__(model=model, **kwargs)

        # 使用 httpx 异步客户端（10分钟超时，支持复杂查询）
        self.client = httpx.AsyncClient(
            timeout=600.0,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        logger.info(
            "openai_provider_initialized",
            model=self.model,
            base_url=self.base_url,
        )

    @with_retry(max_attempts=3)
    async def invoke(self, prompt: str) -> LLMResponse:
        """单轮对话生成"""
        response = await self.client.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
        )

        response.raise_for_status()
        data = response.json()

        choice = data["choices"][0]
        usage = data.get("usage", {})

        return LLMResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    @with_retry(max_attempts=3)
    async def chat(
        self,
        messages: list[ChatMessage],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """多轮对话"""
        formatted_messages = self._build_messages(messages, system_prompt)

        response = await self.client.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": formatted_messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
        )

        response.raise_for_status()
        data = response.json()

        choice = data["choices"][0]
        usage = data.get("usage", {})

        return LLMResponse(
            content=choice["message"]["content"],
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """流式生成"""
        async with self.client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": True,
            },
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]  # 去掉 "data: " 前缀
                    if data_str == "[DONE]":
                        break

                    try:
                        import json
                        data = json.loads(data_str)
                        if data["choices"] and data["choices"][0].get("delta", {}).get("content"):
                            yield data["choices"][0]["delta"]["content"]
                    except json.JSONDecodeError:
                        continue

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """生成嵌入向量"""
        response = await self.client.post(
            f"{self.base_url}/embeddings",
            json={
                "model": settings.openai_embedding_model,
                "input": texts,
            },
        )

        response.raise_for_status()
        data = response.json()

        # 按 index 排序
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in embeddings]

    async def close(self) -> None:
        """关闭客户端连接"""
        await self.client.aclose()
