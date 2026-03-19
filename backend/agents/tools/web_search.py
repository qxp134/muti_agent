"""
Web 搜索工具

面试重点：
1. 多搜索引擎适配
2. 结果去重和排序
3. 错误处理和降级策略
4. 速率限制
5. 代理支持（中国大陆用户）
"""

import os
from abc import ABC, abstractmethod
from typing import Any, Optional
from urllib.parse import unquote

import httpx

from backend.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


def get_proxy_config() -> Optional[dict[str, str]]:
    """
    获取代理配置

    面试点：如何支持代理？
    - 从环境变量读取 HTTP_PROXY / HTTPS_PROXY
    - 支持常见代理软件（Clash、V2Ray 等）
    - 返回 httpx 兼容的代理配置
    """
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")

    if https_proxy or proxy:
        return {
            "http://": proxy or https_proxy,
            "https://": https_proxy or proxy,
        }
    return None


class WebSearchResult:
    """Web 搜索结果"""
    def __init__(
        self,
        title: str,
        url: str,
        snippet: str,
        source: str = "web",
        score: float = 0.0,
    ):
        self.title = title
        self.url = url
        self.snippet = snippet
        self.source = source
        self.score = score

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source,
            "score": self.score,
        }


class BaseWebSearcher(ABC):
    """Web 搜索基类"""

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """执行搜索"""
        pass


class DuckDuckGoSearcher(BaseWebSearcher):
    """
    DuckDuckGo 搜索（免费，无需 API Key）

    面试点：为什么选择 DuckDuckGo？
    - 免费使用，无需注册
    - 不追踪用户
    - 结果质量不错
    - 适合开发测试

    注意：中国大陆用户可能需要配置代理
    """

    def __init__(self):
        self.base_url = "https://api.duckduckgo.com"
        # 支持代理配置（从环境变量读取）
        proxy_config = get_proxy_config()
        if proxy_config:
            logger.info("duckduckgo_using_proxy", proxy=list(proxy_config.values()))
        # 支持代理配置（从环境变量读取）
        # 10分钟超时，支持复杂查询和模型调用
        proxy_config = get_proxy_config()
        if proxy_config:
            logger.info("duckduckgo_using_proxy", proxy=list(proxy_config.values()))
        self.client = httpx.AsyncClient(
            timeout=600.0,
            proxy=proxy_config,  # type: ignore[arg-type]
            follow_redirects=True,
        )

    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """
        使用 DuckDuckGo Instant Answer API 搜索

        注意：这个 API 主要返回即时答案，不是完整搜索结果
        生产环境建议使用 Tavily 或 Serper
        """
        try:
            # 使用 DuckDuckGo HTML 搜索（模拟）
            response = await self.client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                },
            )

            results = self._parse_html_results(response.text, max_results)

            logger.info(
                "duckduckgo_search_completed",
                query=query[:50],
                results_count=len(results),
            )

            return results

        except httpx.ConnectError as e:
            # 连接错误，可能是网络问题或被防火墙阻止
            logger.error(
                "duckduckgo_connection_failed",
                error=str(e),
                hint="请检查网络连接，中国大陆用户可能需要配置代理 (HTTPS_PROXY 环境变量)",
            )
            return []
        except httpx.TimeoutException as e:
            logger.error("duckduckgo_timeout", error=str(e))
            return []
        except Exception as e:
            logger.error("duckduckgo_search_error", error=str(e))
            return []

    def _parse_html_results(self, html: str, max_results: int) -> list[WebSearchResult]:
        """解析 HTML 搜索结果"""
        results = []

        # 简单的正则解析（生产环境建议用 BeautifulSoup）
        import re

        # 匹配搜索结果链接和标题
        pattern = r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>([^<]+)</a>'
        matches = re.findall(pattern, html)

        for i, (url, title) in enumerate(matches[:max_results]):
            # DuckDuckGo 使用重定向 URL，需要提取实际 URL
            if "uddg=" in url:
                actual_url = url.split("uddg=")[-1].split("&")[0]
                actual_url = unquote(actual_url)
            else:
                actual_url = url

            results.append(WebSearchResult(
                title=title.strip(),
                url=actual_url,
                snippet="",  # DuckDuckGo HTML 需要更复杂的解析
                source="duckduckgo",
                score=1.0 - (i * 0.1),  # 简单的排名分数
            ))

        return results


class TavilySearcher(BaseWebSearcher):
    """
    Tavily 搜索（专为 AI 设计的搜索 API）

    面试点：Tavily 的优势
    - 专为 AI 应用优化
    - 返回结构化结果
    - 包含内容摘要
    - 支持深度搜索
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.tavily_api_key
        self.base_url = "https://api.tavily.com"
        # 10分钟超时，支持复杂搜索
        self.client = httpx.AsyncClient(timeout=600.0)

    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """使用 Tavily API 搜索"""
        if not self.api_key:
            logger.warning("tavily_api_key_not_set")
            return []

        try:
            response = await self.client.post(
                f"{self.base_url}/search",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "query": query,
                    "max_results": max_results,
                    "include_raw_content": False,
                    "search_depth": "basic",
                },
            )

            response.raise_for_status()
            data = response.json()

            results = []
            for i, item in enumerate(data.get("results", [])):
                results.append(WebSearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                    source="tavily",
                    score=item.get("score", 1.0 - i * 0.1),
                ))

            logger.info(
                "tavily_search_completed",
                query=query[:50],
                results_count=len(results),
            )

            return results

        except Exception as e:
            logger.error("tavily_search_error", error=str(e))
            return []


class SerperSearcher(BaseWebSearcher):
    """
    Serper (Google 搜索 API)

    面试点：Google 搜索的优势
    - 结果质量最高
    - 索引最全
    - 支持多种搜索类型
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.serper_api_key
        self.base_url = "https://google.serper.dev"
        # 10分钟超时，支持复杂搜索
        self.client = httpx.AsyncClient(timeout=600.0)

    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """使用 Serper API 搜索"""
        if not self.api_key:
            logger.warning("serper_api_key_not_set")
            return []

        try:
            response = await self.client.post(
                f"{self.base_url}/search",
                headers={"X-API-KEY": self.api_key},
                json={"q": query, "num": max_results},
            )

            response.raise_for_status()
            data = response.json()

            results = []
            # 解析 organic 结果
            for i, item in enumerate(data.get("organic", [])):
                results.append(WebSearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source="serper",
                    score=1.0 - i * 0.1,
                ))

            logger.info(
                "serper_search_completed",
                query=query[:50],
                results_count=len(results),
            )

            return results

        except Exception as e:
            logger.error("serper_search_error", error=str(e))
            return []


def get_web_searcher() -> BaseWebSearcher:
    """
    获取 Web 搜索器实例

    面试点：工厂模式 + 策略模式
    - 工厂模式：根据配置创建不同搜索器
    - 策略模式：不同搜索器实现相同接口，可互换
    """
    provider = settings.web_search_provider

    if provider == "tavily":
        return TavilySearcher()
    elif provider == "serper":
        return SerperSearcher()
    else:
        return DuckDuckGoSearcher()
