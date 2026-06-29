"""
Stoic — Base Agent Class
========================
All specialized agents inherit from this. Provides:
- LLM inference (via ollama)
- Tool access
- Structured output
- Progress reporting
"""

from __future__ import annotations
import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config


class AgentResult:
    """Structured output from any agent."""
    def __init__(self, content: str = "", artifacts: dict = None, success: bool = True):
        self.content = content
        self.artifacts = artifacts or {}
        self.success = success

    def __repr__(self):
        return f"AgentResult(success={self.success}, len={len(self.content)})"


class StoicAgent(ABC):
    """
    Base class for all Stoic agents. Each agent is a specialist worker
    with a specific role, system prompt, and set of available tools.
    """

    name: str = "base"
    description: str = "Base agent"

    def __init__(self, inference_engine=None, tool_registry=None, channel=None):
        self.engine = inference_engine
        self.tools = tool_registry
        self.channel = channel
        self.config = get_config()

    def _llm(self, prompt: str, system: str = None, temperature: float = 0.7) -> str:
        """Call the inference engine."""
        if not self.engine or not hasattr(self.engine, "chat"):
            return self._mock_response(prompt)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.engine.chat(messages, temperature=temperature)

    def _mock_response(self, prompt: str) -> str:
        """Fallback when no engine is available."""
        return f"[Mock] Agent would process: {prompt[:100]}..."

    @abstractmethod
    def run(self, goal: str, context: dict = None) -> AgentResult:
        """Execute the agent's task. Must be overridden."""
        pass
