"""
StoicLM — Tree of Thoughts (ToT) Search 🌳
==========================================
Scales up test-time compute. Instead of generating a single path to a 
solution (Chain of Thought), ToT prompts the model to generate multiple 
possible steps (branches), evaluates each state, and searches through 
them using Breadth-First Search (BFS) or Depth-First Search (DFS).

This turns reasoning into a classical search problem, allowing a small
model to solve complex logic puzzles by exploring and backtracking.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

from pillar1_inference.llm_inference import InferenceEngine


@dataclass
class ThoughtNode:
    state: str
    step: str
    score: float = 0.0
    is_terminal: bool = False
    children: List[ThoughtNode] = field(default_factory=list)


class TreeOfThoughtsEngine:
    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    def solve(self, task: str, max_depth: int = 5, beam_width: int = 2) -> Optional[str]:
        """
        Solve a complex task using Breadth-First Search over thought states.
        
        Args:
            task: The problem to solve.
            max_depth: Maximum number of steps to reach the solution.
            beam_width: How many top branches to keep at each step.
        """
        print(f"\n[ToT] Starting Tree of Thoughts Search for: {task[:60]}...")
        
        # Initial state is just the task description
        current_layer = [ThoughtNode(state=task, step="INITIAL")]

        for depth in range(1, max_depth + 1):
            print(f"\n[ToT] Exploring Depth {depth}/{max_depth} (Active branches: {len(current_layer)})")
            
            next_layer = []
            
            # 1. Expand all active nodes
            for node in current_layer:
                if node.is_terminal:
                    # If we found a terminal state (solution), we can stop early
                    print(f"[ToT] Solution found at depth {depth-1}!")
                    return node.state

                # Generate possible next steps
                candidate_steps = self._generate_candidates(node.state, num_candidates=3)
                
                # Create child nodes with the new combined state
                for step in candidate_steps:
                    new_state = f"{node.state}\n\nStep {depth}: {step}"
                    child = ThoughtNode(state=new_state, step=step)
                    node.children.append(child)
                    next_layer.append(child)

            # 2. Evaluate all generated child nodes
            for child in next_layer:
                score, is_terminal = self._evaluate_state(child.state)
                child.score = score
                child.is_terminal = is_terminal
                print(f"  [Eval] Step: '{child.step[:40]}...' -> Score: {score}/10")

            # 3. Prune the tree (keep only top 'beam_width' nodes)
            next_layer.sort(key=lambda x: x.score, reverse=True)
            current_layer = next_layer[:beam_width]

            if not current_layer or current_layer[0].score < 2.0:
                print("[ToT] All branches failed (scores too low).")
                break

        # Return the best state found
        if current_layer:
            return current_layer[0].state
        return None

    def _generate_candidates(self, current_state: str, num_candidates: int = 3) -> List[str]:
        """Ask the LLM to generate N distinct possible next steps."""
        prompt = f"""You are solving a complex problem step-by-step.
Here is the current state of the problem and the steps taken so far:
{current_state}

Generate {num_candidates} completely distinct and different possible NEXT steps you could take to advance towards the solution.

Output format MUST be strict JSON array of strings:
[
  "Possible step 1...",
  "Possible step 2...",
  "Possible step 3..."
]"""
        try:
            raw_response = self.engine.generate(prompt, max_new_tokens=512, temperature=0.7)
            
            start = raw_response.find("[")
            end = raw_response.rfind("]") + 1
            if start >= 0 and end > start:
                candidates = json.loads(raw_response[start:end])
                return candidates[:num_candidates]
            return [raw_response.strip()]
        except Exception:
            return []

    def _evaluate_state(self, state: str) -> tuple[float, bool]:
        """
        Ask the LLM to score the current state based on how close it is to solving the problem.
        Returns: (score 1-10, is_terminal)
        """
        prompt = f"""Evaluate the current state of this problem-solving process.

STATE:
{state}

Analyze if the current sequence of steps is logical and heading towards a correct solution.
If the problem is COMPLETELY SOLVED, set is_terminal to true.

Output strictly in JSON:
{{
  "score": <float from 1 to 10>,
  "is_terminal": <boolean true or false>
}}"""
        try:
            raw_eval = self.engine.generate(prompt, max_new_tokens=128, temperature=0.1)
            
            start = raw_eval.find("{")
            end = raw_eval.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(raw_eval[start:end])
                return float(data.get("score", 0.0)), bool(data.get("is_terminal", False))
            return 0.0, False
        except Exception:
            return 0.0, False
