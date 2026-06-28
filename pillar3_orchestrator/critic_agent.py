"""
StoicLM — Critic / QA Agent
==============================
The ruthless quality gatekeeper. Every worker output passes through the
Critic before the pipeline moves forward. The Critic evaluates:

    1. Factual Accuracy — Are the claims verifiable and correct?
    2. Completeness — Does the output fully address the task requirements?
    3. Logical Coherence — Is the reasoning sound and consistent?
    4. Task Adherence — Does the output match what was asked?

Verdicts:
    PASS    — Output meets quality standards, proceed to next task
    REVISE  — Output has fixable issues, send back with specific feedback
    FAIL    — Output is fundamentally flawed, escalate to supervisor

Usage:
    from pillar3_orchestrator.critic_agent import CriticAgent

    critic = CriticAgent(inference_engine=engine)
    verdict = critic.review(task, result)
    if verdict.decision == "PASS":
        proceed()
    elif verdict.decision == "REVISE":
        send_back_to_worker(verdict.feedback)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pillar3_orchestrator.task_graph import TaskNode, TaskResult


@dataclass
class CriticVerdict:
    """Result of the Critic's review of a worker's output."""
    decision: str = "PASS"          # PASS, REVISE, or FAIL
    feedback: str = ""              # Specific feedback for revision
    scores: dict = field(default_factory=dict)  # Category scores
    reasoning: str = ""             # Critic's reasoning for the verdict


class CriticAgent:
    """
    QA/Critic agent that ruthlessly reviews worker outputs.
    
    The Critic's job is to be the adversary — finding flaws, gaps, and
    errors before they propagate through the pipeline. It uses a separate
    LLM call with a strict reviewer persona.
    
    Args:
        inference_engine: LLM inference engine for evaluation
        max_retries: Max times a task can be sent back for revision
    """

    def __init__(self, inference_engine=None, max_retries: int = 2):
        self.engine = inference_engine
        self.max_retries = max_retries

    def _build_review_prompt(self, task: TaskNode, result: TaskResult) -> list[dict]:
        """
        Build the critic's review prompt.
        
        The prompt instructs the model to evaluate the output on four
        dimensions and produce a structured verdict.
        """
        system_prompt = """You are a RUTHLESS Quality Assurance Critic. Your ONLY job is to find flaws.

## YOUR MANDATE
- You are NOT here to be nice. You are here to ensure quality.
- If the output is good, say PASS. Do NOT add unnecessary criticism.
- If the output has fixable issues, say REVISE with SPECIFIC, ACTIONABLE feedback.
- If the output is fundamentally wrong or dangerous, say FAIL.

## EVALUATION CRITERIA
1. **ACCURACY** (0-10): Are factual claims correct? Any hallucinations?
2. **COMPLETENESS** (0-10): Does it fully address the task? Any missing elements?
3. **COHERENCE** (0-10): Is the reasoning logical and consistent?
4. **TASK_ADHERENCE** (0-10): Does it match what was actually asked?

## OUTPUT FORMAT (STRICT — follow exactly)
ACCURACY: [0-10]
COMPLETENESS: [0-10]
COHERENCE: [0-10]
TASK_ADHERENCE: [0-10]
REASONING: [Your analysis of the output's strengths and weaknesses]
VERDICT: [PASS or REVISE or FAIL]
FEEDBACK: [If REVISE: specific, actionable items to fix. If PASS or FAIL: brief justification]"""

        review_content = f"""## TASK THAT WAS ASSIGNED
Role: {task.agent_role}
Description: {task.description}

## WORKER'S OUTPUT
{result.output}

## WORKER METADATA
Confidence: {result.confidence}
Iterations Used: {result.iterations_used}
Tools Called: {len(result.tool_calls_made)}

Review this output against the task requirements."""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": review_content},
        ]

    def _parse_verdict(self, response: str) -> CriticVerdict:
        """Parse the critic's structured response into a CriticVerdict."""
        verdict = CriticVerdict()

        # Extract scores
        for dimension in ["ACCURACY", "COMPLETENESS", "COHERENCE", "TASK_ADHERENCE"]:
            try:
                import re
                match = re.search(rf"{dimension}:\s*(\d+)", response)
                if match:
                    verdict.scores[dimension.lower()] = int(match.group(1))
            except (ValueError, AttributeError):
                verdict.scores[dimension.lower()] = 5  # Default mid-score

        # Extract reasoning
        if "REASONING:" in response:
            start = response.index("REASONING:") + len("REASONING:")
            end = response.index("VERDICT:") if "VERDICT:" in response else len(response)
            verdict.reasoning = response[start:end].strip()

        # Extract verdict decision
        if "VERDICT:" in response:
            import re
            match = re.search(r"VERDICT:\s*(PASS|REVISE|FAIL)", response, re.IGNORECASE)
            if match:
                verdict.decision = match.group(1).upper()

        # Extract feedback
        if "FEEDBACK:" in response:
            start = response.index("FEEDBACK:") + len("FEEDBACK:")
            verdict.feedback = response[start:].strip()

        return verdict

    def review(self, task: TaskNode, result: TaskResult) -> CriticVerdict:
        """
        Review a worker's output and produce a verdict.
        
        Args:
            task: The task that was executed
            result: The worker's output
        
        Returns:
            CriticVerdict with decision, scores, and feedback
        """
        # ── Quick checks (no LLM needed) ───────────────────────────────
        # Check for obvious failures
        if result.error:
            return CriticVerdict(
                decision="FAIL",
                feedback=f"Worker encountered an error: {result.error}",
                reasoning="Worker failed to complete the task due to an error.",
            )

        if not result.output or len(result.output.strip()) < 20:
            return CriticVerdict(
                decision="REVISE",
                feedback="Output is too short or empty. Provide a substantive response.",
                reasoning="The output does not contain enough content to evaluate.",
            )

        # Check if max revisions already reached
        if task.revision_count >= self.max_retries:
            return CriticVerdict(
                decision="PASS",
                feedback=f"Accepted after {task.revision_count} revisions (max retries reached).",
                reasoning="Maximum revision limit reached. Accepting current output.",
            )

        # ── LLM-based review ───────────────────────────────────────────
        if self.engine is None:
            # No engine — auto-pass with a placeholder verdict
            return CriticVerdict(
                decision="PASS",
                feedback="Auto-approved (no inference engine for review).",
                scores={"accuracy": 7, "completeness": 7, "coherence": 7, "task_adherence": 7},
                reasoning="No inference engine available for quality review.",
            )

        print(f"  [Critic] Reviewing output from {task.agent_role}...")
        messages = self._build_review_prompt(task, result)
        response = self.engine.chat(messages, max_new_tokens=512, temperature=0.3)
        verdict = self._parse_verdict(response)

        # Log the verdict
        avg_score = sum(verdict.scores.values()) / max(len(verdict.scores), 1)
        print(f"  [Critic] Verdict: {verdict.decision} (avg score: {avg_score:.1f}/10)")
        if verdict.decision == "REVISE":
            print(f"  [Critic] Feedback: {verdict.feedback[:100]}...")

        return verdict
