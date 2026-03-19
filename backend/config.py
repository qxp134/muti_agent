"""
应用配置管理

面试重点：
1. 使用 Pydantic Settings 实现类型安全的配置管理
2. 支持从 .env 文件和环境变量加载配置
3. 配置验证和默认值处理
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    应用配置类

    面试点：为什么用 Pydantic Settings 而不是直接读 .env？
    - 类型安全：自动类型转换和验证
    - 环境变量优先级：.env < 环境变量 < 代码默认值
    - IDE 支持：自动补全和类型提示
    - 验证逻辑：可以在加载时进行复杂验证
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ========== 应用配置 ==========
    app_name: str = "Multi-Agent RAG System"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # ========== 服务器配置 ==========
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173"

    @property
    def cors_origins_list(self) -> list[str]:
        """将逗号分隔的 CORS 源转换为列表"""
        return [origin.strip() for origin in self.cors_origins.split(",")]

    # ========== LLM 配置 ==========
    llm_provider: Literal["zhipu", "openai"] = "zhipu"
    zhipu_api_key: str = ""
    zhipu_model: str = "glm-4"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # ========== 向量数据库配置 ==========
    chroma_persist_dir: str = "./data/chroma"

    # Embedding Provider 选择: sentence_transformers | openai | ollama
    embedding_provider: Literal["sentence_transformers", "openai", "ollama"] = "ollama"

    # Sentence Transformers 配置（本地模型）
    embedding_model: str = "BAAI/bge-small-zh-v1.5"

    # OpenAI Embedding 配置
    openai_embedding_model: str = "text-embedding-3-small"

    # Ollama Embedding 配置（本地部署）
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "qwen3-embedding:0.6b"

    # ========== Web 搜索配置 ==========
    web_search_provider: Literal["duckduckgo", "tavily", "serper"] = "duckduckgo"
    tavily_api_key: str = ""
    serper_api_key: str = ""

    # ========== LangGraph 配置 ==========
    max_iterations: int = Field(default=3, ge=1, le=10)
    quality_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    checkpointer_db: str = "./data/checkpointer.db"

    # ========== Human-in-the-Loop 配置 ==========
    hitl_enabled: bool = True
    auto_approve: bool = False  # 开发模式下自动审批

    @field_validator("zhipu_api_key", "openai_api_key", mode="before")
    @classmethod
    def validate_api_keys(cls, v: str) -> str:
        """移除 API Key 中的空格和引号"""
        if v:
            return v.strip().strip('"').strip("'")
        return v

    @property
    def is_production(self) -> bool:
        """是否为生产环境"""
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    """
    获取配置单例

    面试点：为什么用 lru_cache？
    - 单例模式：确保整个应用使用同一份配置
    - 性能优化：避免重复解析 .env 文件
    - 线程安全：lru_cache 是线程安全的
    """
    return Settings()


# 便捷导出
settings = get_settings()
