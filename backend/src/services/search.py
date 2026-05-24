from __future__ import annotations

import logging
import os
from typing import Any

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool

from config import Configuration
from utils import (
    deduplicate_and_format_sources,
    format_sources,
    get_config_value,
)

logger = logging.getLogger(__name__)

MAX_TOKENS_PER_SOURCE = 2000


@tool
def duckduckgo_search(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search the web using DuckDuckGo and return structured results."""
    from ddgs import DDGS

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", r.get("url", "")),
                "content": r.get("body", r.get("content", "")),
            })
    return results


@tool
def tavily_search_tool(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search the web using Tavily API and return structured results."""
    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable is required for Tavily search")

    tavily = TavilySearchResults(max_results=max_results, tavily_api_key=api_key)
    raw_results = tavily.invoke(query)

    results = []
    for r in raw_results:
        if isinstance(r, dict):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", ""),
            })
    return results


@tool
def searxng_search(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search the web using SearXNG instance and return structured results."""
    import requests as req

    searxng_url = os.getenv("SEARXNG_URL", "http://localhost:8888")
    params = {"q": query, "format": "json", "limit": max_results}

    try:
        response = req.get(f"{searxng_url}/search", params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.exception("SearXNG search failed: %s", exc)
        return []

    results = []
    for item in data.get("results", [])[:max_results]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
        })
    return results


def _fetch_page_content(url: str, max_chars: int = 8000) -> str:
    """Fetch and extract text content from a web page."""
    try:
        import requests as req
        from bs4 import BeautifulSoup

        resp = req.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        return text[:max_chars] if len(text) > max_chars else text
    except Exception as exc:
        logger.debug("Failed to fetch page %s: %s", url, exc)
        return ""


def dispatch_search(
    query: str,
    config: Configuration,
    loop_count: int,
) -> tuple[dict[str, Any] | None, list[str], str | None, str]:
    search_api = get_config_value(config.search_api)
    notices: list[str] = []
    results: list[dict[str, Any]] = []

    try:
        if search_api == "tavily":
            results = tavily_search_tool.invoke({"query": query, "max_results": 5})
        elif search_api == "duckduckgo":
            results = duckduckgo_search.invoke({"query": query, "max_results": 5})
        elif search_api == "searxng":
            results = searxng_search.invoke({"query": query, "max_results": 5})
        else:
            results = duckduckgo_search.invoke({"query": query, "max_results": 5})
            notices.append(f"未识别的搜索后端 '{search_api}'，已回退到 DuckDuckGo")
    except Exception as exc:
        logger.exception("Search backend %s failed: %s", search_api, exc)
        raise

    if config.fetch_full_page:
        for result in results:
            url = result.get("url", "")
            if url and not result.get("raw_content"):
                result["raw_content"] = _fetch_page_content(url)

    payload: dict[str, Any] = {
        "results": results,
        "backend": search_api,
        "answer": None,
        "notices": notices,
    }

    backend_label = search_api
    answer_text = None

    if notices:
        for notice in notices:
            logger.info("Search notice (%s): %s", backend_label, notice)

    logger.info(
        "Search backend=%s resolved_backend=%s answer=%s results=%s",
        search_api,
        backend_label,
        bool(answer_text),
        len(results),
    )

    return payload, notices, answer_text, backend_label


def prepare_research_context(
    search_result: dict[str, Any] | None,
    answer_text: str | None,
    config: Configuration,
) -> tuple[str, str]:
    sources_summary = format_sources(search_result)
    context = deduplicate_and_format_sources(
        search_result or {"results": []},
        max_tokens_per_source=MAX_TOKENS_PER_SOURCE,
        fetch_full_page=config.fetch_full_page,
    )

    if answer_text:
        context = f"AI直接答案：\n{answer_text}\n\n{context}"

    return sources_summary, context
