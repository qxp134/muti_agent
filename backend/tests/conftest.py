"""
Pytest 配置和 Fixtures

面试重点：
1. Fixture 的作用：测试依赖注入
2. 共享测试资源：数据库连接、Mock 对象等
3. 测试隔离：每个测试独立的环境
"""

import asyncio
from typing import Generator

import pytest


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """
    创建会话级别的事件循环

    面试点：为什么需要这个 fixture？
    - pytest-asyncio 需要事件循环
    - scope="session" 确保整个测试会话使用同一循环
    """
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_settings():
    """
    Mock 配置对象

    用于测试时覆盖真实配置，避免依赖外部服务
    """
    from unittest.mock import MagicMock

    settings = MagicMock()
    settings.zhipu_api_key = "test_key"
    settings.zhipu_model = "glm-5"
    settings.openai_api_key = "test_key"
    settings.openai_model = "gpt-4o-mini"
    settings.llm_provider = "zhipu"
    settings.max_iterations = 3
    settings.quality_threshold = 0.7
    settings.hitl_enabled = True
    settings.auto_approve = False
    return settings
