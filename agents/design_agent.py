"""
Stoic — Design Agent
====================
Generates beautiful, responsive UI code.
"""

from __future__ import annotations

from .base import StoicAgent, AgentResult


class DesignAgent(StoicAgent):
    """Generates HTML/CSS/JS UI code with modern design."""

    name = "design"
    description = "Generates beautiful, responsive UI code"

    SYSTEM_PROMPT = """You are a world-class frontend engineer and UI/UX designer.
Given a project description and its backend code, create a beautiful, responsive UI.

Rules:
- Use modern HTML5, CSS3 (Flexbox/Grid), and vanilla JS (no build step needed unless React/Vue)
- Make it responsive (mobile-first)
- Use semantic HTML and accessible ARIA attributes
- Add smooth animations and interactions
- Match the color scheme and brand if described
- Include a dark mode toggle if it feels right

Output format: Use === FILE: path === markers for multi-file projects.
For simple UIs, a single HTML file with inline CSS/JS is fine."""

    def run(self, goal: str, context: dict = None) -> AgentResult:
        backend = context.get("backend_code", "") if context else ""
        spec = context.get("spec", goal) if context else goal
        prompt = f"Design UI for: {spec}\n\nBackend code context (for API endpoints):\n{backend}\n\nWrite the complete frontend code. Use === FILE: markers."
        response = self._llm(prompt, system=self.SYSTEM_PROMPT, temperature=0.7)
        return AgentResult(content=response, artifacts={"ui_generated": True})
