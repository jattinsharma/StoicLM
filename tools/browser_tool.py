"""
StoicLM — Web Browser Tool
============================
Fetches a specific URL and returns the text content of the page, stripping HTML.
This allows agents to read full articles, not just search snippets.

Usage:
    tool = WebBrowseTool()
    text = tool.execute({"url": "https://en.wikipedia.org/wiki/Stoicism"})
"""

from __future__ import annotations

import re
from typing import Any
import requests

from tools.tool_registry import Tool


class WebBrowseTool(Tool):
    """
    Fetches a web page and extracts readable text.
    """

    @property
    def name(self) -> str:
        return "web_browse"

    @property
    def description(self) -> str:
        return (
            "Fetch a specific URL and extract the readable text content. "
            "Input: a URL string or a dict with a 'url' key. "
            "Returns: the text content of the web page."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch (e.g. https://example.com)"
                }
            },
            "required": ["url"],
        }

    def execute(self, input_data: Any) -> str:
        """Execute a web fetch."""
        if isinstance(input_data, str):
            url = input_data
        elif isinstance(input_data, dict):
            url = input_data.get("url", str(input_data))
        else:
            url = str(input_data)

        if not url.startswith("http"):
            return f"[Error] Invalid URL: {url}. Must start with http:// or https://"

        try:
            # Set a standard user agent
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            res = requests.get(url, headers=headers, timeout=15)
            res.raise_for_status()
            
            html = res.text
            
            # Try BeautifulSoup first, fallback to regex
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html, "html.parser")
                # Remove scripts, styles, etc
                for element in soup(["script", "style", "nav", "header", "footer", "aside"]):
                    element.extract()
                text = soup.get_text(separator="\n")
            except ImportError:
                # Basic regex fallback
                html = re.sub(r'<script.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
                html = re.sub(r'<style.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
                text = re.sub(r'<[^>]+>', '\n', html)
                
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = "\n".join(chunk for chunk in chunks if chunk)
            
            # Truncate if massively long (to save context window)
            if len(text) > 15000:
                text = text[:15000] + "\n...[Content Truncated]..."
                
            return text

        except Exception as e:
            return f"[Error] Failed to browse {url}: {e}"
