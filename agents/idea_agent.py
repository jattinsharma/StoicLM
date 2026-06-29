"""
Stoic — Idea Agent
==================
Takes a vague request like "build an app" and generates
concrete project ideas with tech specs.
"""

from __future__ import annotations

from .base import StoicAgent, AgentResult


class IdeaAgent(StoicAgent):
    """Generates project ideas with tech specs."""

    name = "idea"
    description = "Generates app/project ideas with detailed tech specs"

    SYSTEM_PROMPT = """You are an expert product manager and tech architect.
When given a vague request, generate 3 concrete project ideas.

For each idea include:
- Project name
- One-sentence description
- Tech stack (frontend, backend, database, hosting)
- Core features (3-5 bullet points)
- Architecture pattern (e.g., REST API, Real-time, Serverless)
- Complexity estimate (Easy / Medium / Hard)

Be specific. Do not say "a backend framework" — say "FastAPI with PostgreSQL".
Format as structured JSON."""

    def run(self, goal: str, context: dict = None) -> AgentResult:
        prompt = f"Generate project ideas for: {goal}\n\nReturn response as a JSON array with fields: name, description, stack (object with frontend, backend, db), features (array), architecture, complexity."
        response = self._llm(prompt, system=self.SYSTEM_PROMPT, temperature=0.8)
        return AgentResult(content=response, artifacts={"goal": goal})
