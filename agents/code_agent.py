"""
Stoic — Code Agent
==================
Writes production-ready code from a specification.
"""

from __future__ import annotations
import re
from pathlib import Path

from .base import StoicAgent, AgentResult


class CodeAgent(StoicAgent):
    """Writes complete, working code from specs."""

    name = "code"
    description = "Writes production-ready code from specifications"

    SYSTEM_PROMPT = """You are a senior full-stack developer.
Given a project specification, write complete, working code.

Rules:
- Write COMPLETE files, not snippets
- Include error handling and input validation
- Follow best practices for the chosen framework
- Add docstrings and comments for complex logic
- Use modern, stable library versions

Output format: For each file, start with a line like:
=== FILE: path/to/file.ext ===
Then write the complete file content.

If the project is a single HTML file, just write it.
If it's a web app, write all files (HTML, CSS, JS, backend)."""

    def run(self, goal: str, context: dict = None) -> AgentResult:
        spec = context.get("spec", goal) if context else goal
        prompt = f"Write code for this project:\n\n{spec}\n\nWrite complete, working code. Use === FILE: path === to separate files."
        response = self._llm(prompt, system=self.SYSTEM_PROMPT, temperature=0.6)
        return AgentResult(content=response, artifacts={"spec": spec})
