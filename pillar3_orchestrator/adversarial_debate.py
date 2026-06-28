"""
StoicLM — Adversarial Multi-Agent Debate ⚖️
=============================================
Forces three instances of the same model to argue with each other.

Why? A single small model (like Llama 3 8B) is bad at catching its own logic 
flaws. But if you prompt one instance to be aggressively hostile (the Attacker), 
it becomes highly skilled at finding edge cases.

The Flow:
1. Builder creates an initial solution.
2. Attacker looks for security holes, edge cases, and algorithmic inefficiencies.
3. Judge reviews both and either forces the Builder to revise or declares consensus.
"""

from __future__ import annotations

from typing import Optional

from pillar1_inference.llm_inference import InferenceEngine


class AdversarialDebate:
    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    def debate(self, task: str, max_rounds: int = 3) -> str:
        """
        Runs a multi-agent debate loop until consensus is reached or max_rounds hit.
        """
        print(f"\n[Debate] Starting Adversarial Debate for task: {task[:60]}...")

        # Initial Build
        builder_prompt = f"You are the Builder. Write a comprehensive solution to this task.\nTASK: {task}\nProvide only the solution."
        solution = self.engine.generate(builder_prompt, max_new_tokens=1024, temperature=0.3)
        print("\n[Debate] Builder completed initial solution.")

        for round_num in range(1, max_rounds + 1):
            print(f"\n[Debate] --- Round {round_num} ---")
            
            # The Attacker attacks
            attacker_prompt = f"""You are the Attacker. Your goal is to ruthlessly destroy the Builder's solution.
Find security exploits, logic flaws, off-by-one errors, or inefficiencies. Do NOT hold back.

TASK: {task}
BUILDER'S SOLUTION: {solution}

Output your attacks and critiques."""
            critique = self.engine.generate(attacker_prompt, max_new_tokens=1024, temperature=0.7)
            print("[Debate] Attacker launched critique.")

            # The Judge evaluates
            judge_prompt = f"""You are the Judge. 
The Builder has proposed a solution. The Attacker has critiqued it.
Evaluate if the Attacker's points are valid. 
If the Attacker found genuine flaws, say 'REVISE' and list what the Builder must fix.
If the Attacker's points are invalid or the solution is flawless, say 'PASS'.

BUILDER'S SOLUTION: {solution}
ATTACKER'S CRITIQUE: {critique}

Output format:
Start with either [REVISE] or [PASS], followed by your reasoning."""
            
            verdict = self.engine.generate(judge_prompt, max_new_tokens=512, temperature=0.1)
            print(f"[Debate] Judge Verdict: {verdict[:50]}...")

            if "[PASS]" in verdict.upper():
                print("[Debate] Judge declared consensus. Debate complete.")
                break

            # The Builder revises based on Judge's feedback
            revise_prompt = f"""You are the Builder. Your previous solution had flaws.
The Judge has ordered you to revise it based on this feedback:
{verdict}

PREVIOUS SOLUTION: {solution}

Write a new, flawless solution that addresses all points."""
            
            solution = self.engine.generate(revise_prompt, max_new_tokens=1024, temperature=0.3)
            print("[Debate] Builder submitted revised solution.")

        return solution
