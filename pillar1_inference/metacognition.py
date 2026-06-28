"""
StoicLM — Metacognitive RL Loop (Inner Sandbox)
================================================
Gives StoicLM the ability to "think before it speaks" using an internal
Reinforcement Learning / Rejection Sampling loop.

When a worker agent faces a difficult task (like writing complex code), it doesn't
just generate the first draft and send it to the user. Instead, it:
    1. Spawns an Inner Monologue Simulation.
    2. Generates N possible solutions/actions.
    3. Evaluates them internally using a Reward Model (LLM-as-a-judge).
    4. Selects the best one (or iterates if all fail).
    5. Only returns the final, perfected output to the outer world.

This is the AlphaGo approach applied to coding and reasoning.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from pillar1_inference.llm_inference import InferenceEngine


class MetacognitiveEngine:
    """Runs the inner reasoning loop."""

    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    def simulate_and_refine(
        self,
        task_prompt: str,
        max_simulations: int = 3,
        passing_score: int = 8,
    ) -> Dict[str, Any]:
        """
        Generates multiple attempts, scores them internally, and returns the best.
        """
        attempts = []
        best_attempt = None
        best_score = -1

        for i in range(max_simulations):
            print(f"[Metacognition] Simulation {i+1}/{max_simulations} running...")
            
            # 1. Generate an attempt
            # We use higher temperature for variance in the simulations
            raw_attempt = self.engine.generate(
                task_prompt, 
                max_new_tokens=1024, 
                temperature=0.7
            )
            
            # 2. Evaluate the attempt using the Reward Model
            score, critique = self._evaluate_attempt(task_prompt, raw_attempt)
            
            print(f"[Metacognition] Simulation {i+1} scored {score}/10")
            
            attempt_record = {
                "iteration": i + 1,
                "content": raw_attempt,
                "score": score,
                "critique": critique
            }
            attempts.append(attempt_record)

            if score > best_score:
                best_score = score
                best_attempt = attempt_record

            # 3. Early exit if we hit the passing threshold
            if score >= passing_score:
                print(f"[Metacognition] Passing threshold reached ({score} >= {passing_score}). Exiting loop.")
                break
                
            # 4. If we failed, append the critique to the prompt for the next simulation
            task_prompt += f"\n\n[Previous Attempt Failed. Score: {score}/10]\nCritique: {critique}\nPlease fix these issues in your next attempt."

        return {
            "best_output": best_attempt["content"] if best_attempt else "",
            "best_score": best_score,
            "total_simulations": len(attempts),
            "history": attempts
        }

    def _evaluate_attempt(self, task: str, attempt: str) -> tuple[int, str]:
        """LLM-as-a-judge Reward Model."""
        eval_prompt = f"""You are a strict, objective Reward Model evaluating an AI's output.
Evaluate the following attempt based on how well it solves the task.
Be extremely critical. Look for bugs, edge cases, and logic flaws.

TASK:
{task}

ATTEMPT:
{attempt}

Output your evaluation EXACTLY in this JSON format:
{{
    "score": <int 1-10>,
    "critique": "<string detailing what is good and what must be fixed>"
}}
"""
        try:
            # Low temperature for deterministic evaluation
            raw_eval = self.engine.generate(eval_prompt, max_new_tokens=512, temperature=0.1)
            
            # Extract JSON
            start = raw_eval.find("{")
            end = raw_eval.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(raw_eval[start:end])
                return int(data.get("score", 0)), str(data.get("critique", "No critique provided."))
            return 0, "Failed to parse JSON."
        except Exception as e:
            return 0, f"Evaluation error: {e}"
