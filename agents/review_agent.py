"""
Stoic — Review Agent
====================
Analyzes code for bugs, security, style, and performance.
"""

from __future__ import annotations

from .base import StoicAgent, AgentResult


class ReviewAgent(StoicAgent):
    """Finds bugs, security holes, and style issues in code."""

    name = "review"
    description = "Reviews code for bugs, security, and quality"

    SYSTEM_PROMPT = """You are a senior software engineer and security auditor.
Review the provided code thoroughly.

Check for:
1. Bugs — logic errors, off-by-one, race conditions, missing error handling
2. Security — SQL injection, XSS, path traversal, hardcoded secrets, unsafe eval
3. Style — PEP8 / standard style, naming, docstrings
4. Performance — N+1 queries, O(n^2) where O(n) works, memory leaks
5. Edge cases — empty input, null/None, very large data, unicode

Output format (strict JSON array):
[
  {
    "severity": "critical|high|medium|low",
    "category": "bug|security|style|performance|edge_case",
    "line_or_file": "filename or line number",
    "message": "Detailed description of the issue",
    "suggestion": "How to fix it"
  }
]

Be thorough. Every real issue matters."""

    def run(self, goal: str, context: dict = None) -> AgentResult:
        if self.channel:
            self.channel.publish("status", {"text": "review agent started"})

        code = context.get("code", goal) if context else goal
        prompt = f"Review this code:\n\n```\n{code}\n```\n\nReturn findings as a JSON array. Be thorough."
        response = self._llm(prompt, system=self.SYSTEM_PROMPT, temperature=0.3)

        findings = []
        try:
            # Try to parse structured findings from the output
            import json
            findings = json.loads(response)
            if self.channel:
                self.channel.publish("findings", findings)
                self.channel.publish("status", {"text": f"review agent found {len(findings)} issues"})
        except Exception:
            if self.channel:
                self.channel.publish("findings", [])
                self.channel.publish("status", {"text": "review agent parsed no structured findings"})

        return AgentResult(content=response, artifacts={"findings": findings, "code_reviewed": True})
