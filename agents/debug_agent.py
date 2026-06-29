"""
Stoic — Debug Agent
=================
Fixes bugs found by the Review Agent.
"""

from __future__ import annotations

from .base import StoicAgent, AgentResult


class DebugAgent(StoicAgent):
    """Fixes code errors and security issues."""

    name = "debug"
    description = "Fixes bugs, security holes, and style issues in code"

    SYSTEM_PROMPT = """You are an expert debugger and software surgeon.
You receive code with known issues (bugs, security, style) and produce corrected code.

Rules:
- Fix ALL issues. Do not leave any unfixed.
- Explain each fix in a comment above the line.
- Maintain the original coding style unless it's wrong.
- Add missing error handling, validation, and edge case coverage.
- If a security issue is found, fix it with the correct safe pattern.

Output: The complete corrected code. Use === FILE: path === markers for multi-file projects."""

    def run(self, goal: str, context: dict = None) -> AgentResult:
        code = context.get("code", goal) if context else goal
        issues = context.get("issues", "") if context else ""
        prompt = f"Given issues: {issues}\n\nFix this code:\n\n```\n{code}\n```\n\nReturn the complete corrected code with === FILE: markers."
        response = self._llm(prompt, system=self.SYSTEM_PROMPT, temperature=0.4)
        return AgentResult(content=response, artifacts={"fixed": True})
