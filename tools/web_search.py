"""
StoicLM — Web Search Tool
============================
Provides web search capability to worker agents using the DuckDuckGo
search API. No API key required.

Usage:
    tool = WebSearchTool()
    results = tool.execute({"query": "PyTorch 2.0 features"})
"""

from __future__ import annotations

from typing import Any

from tools.tool_registry import Tool


class WebSearchTool(Tool):
    """
    Web search using DuckDuckGo (no API key required).
    
    Returns a formatted string of search results with titles, URLs,
    and snippets.
    """

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for current information. "
            "Input: a search query string or a dict with 'query' key. "
            "Returns: formatted search results with titles, URLs, and snippets."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return (default 5)",
                    "default": 5,
                }
            },
            "required": ["query"],
        }

    def execute(self, input_data: Any) -> str:
        """Execute a web search."""
        # Parse input
        if isinstance(input_data, str):
            query = input_data
            max_results = 5
        elif isinstance(input_data, dict):
            query = input_data.get("query", str(input_data))
            max_results = input_data.get("max_results", 5)
        else:
            query = str(input_data)
            max_results = 5

        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))

            if not results:
                return f"No results found for: {query}"

            # Format results
            formatted = [f"## Search Results for: {query}\n"]
            for i, result in enumerate(results, 1):
                title = result.get("title", "No title")
                url = result.get("href", result.get("link", ""))
                body = result.get("body", result.get("snippet", ""))
                formatted.append(f"### {i}. {title}\nURL: {url}\n{body}\n")

            return "\n".join(formatted)

        except ImportError:
            return "[Error] duckduckgo-search package not installed. Run: pip install duckduckgo-search"
        except Exception as e:
            return f"[Error] Web search failed: {e}"
