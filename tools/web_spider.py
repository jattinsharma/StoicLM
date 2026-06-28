"""
StoicLM — Autonomous Web Spider (Infinite RAG) 🕸️
===================================================
A small model has limited internal parameters. To simulate "Claude Mythos" 
levels of knowledge, we give the model an autonomous web spider.

When the model doesn't know something (e.g., a new library's API), it 
triggers the Web Spider with a seed URL (like official docs). 
The Spider recursively crawls the site, extracts text, and injects 
everything directly into the ChromaDB vector store. 

Now, the small model has instant RAG access to the entire framework.
"""

from __future__ import annotations

import json
import urllib.parse
from collections import deque
from typing import Any, Dict

import requests
from bs4 import BeautifulSoup

from tools.base import Tool


class WebSpiderTool(Tool):
    name = "web_spider"
    description = "Recursively scrapes a website and injects the text into your memory vector store."
    parameters_schema = {
        "type": "object",
        "properties": {
            "seed_url": {
                "type": "string",
                "description": "The starting URL to scrape (e.g., official docs)."
            },
            "max_pages": {
                "type": "integer",
                "description": "Maximum number of pages to scrape (default 5, max 20)."
            }
        },
        "required": ["seed_url"]
    }

    def __init__(self, memory_manager=None):
        """Pass the MemoryManager so the spider can inject directly into RAG."""
        self.memory_manager = memory_manager

    def execute(self, input_data: Any) -> str:
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError:
                return "[Error] Invalid JSON input."
                
        seed_url = input_data.get("seed_url")
        max_pages = min(input_data.get("max_pages", 5), 20)
        
        if not seed_url:
            return "[Error] seed_url is required."
            
        print(f"\n[WebSpider] Starting infinite RAG crawl at: {seed_url} (max {max_pages} pages)")
        
        visited = set()
        queue = deque([seed_url])
        base_domain = urllib.parse.urlparse(seed_url).netloc
        pages_scraped = 0
        total_chars = 0
        
        try:
            while queue and pages_scraped < max_pages:
                current_url = queue.popleft()
                if current_url in visited:
                    continue
                    
                visited.add(current_url)
                
                try:
                    response = requests.get(current_url, timeout=5)
                    if response.status_code != 200:
                        continue
                        
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Extract text
                    for script in soup(["script", "style", "nav", "footer"]):
                        script.decompose()
                    
                    text = soup.get_text(separator="\n", strip=True)
                    if not text:
                        continue
                        
                    # Inject into RAG
                    if self.memory_manager:
                        # Chunk the text
                        chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                        for i, chunk in enumerate(chunks):
                            doc_id = f"spider_{pages_scraped}_{i}"
                            # Add to ChromaDB vector store
                            self.memory_manager.collection.add(
                                documents=[chunk],
                                metadatas=[{"source": current_url}],
                                ids=[doc_id]
                            )
                            
                    total_chars += len(text)
                    pages_scraped += 1
                    print(f"  [WebSpider] Scraped {current_url} ({len(text)} chars)")
                    
                    # Find new links on the same domain
                    for link in soup.find_all('a', href=True):
                        href = link['href']
                        full_url = urllib.parse.urljoin(current_url, href)
                        
                        # Only follow links on the same domain
                        if urllib.parse.urlparse(full_url).netloc == base_domain:
                            # Remove fragments
                            full_url = full_url.split('#')[0]
                            if full_url not in visited and full_url not in queue:
                                queue.append(full_url)
                                
                except Exception as e:
                    print(f"  [WebSpider] Failed to scrape {current_url}: {e}")
                    
            return f"[Success] Web Spider crawled {pages_scraped} pages from {base_domain}. Injected {total_chars} characters into Vector Memory."
            
        except Exception as e:
            return f"[Error] Web Spider failed: {e}"
