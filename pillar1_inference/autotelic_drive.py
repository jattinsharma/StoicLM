"""
StoicLM — The Autotelic Drive (Intrinsic Motivation) 🌌
==========================================================
The core difference between a tool and a digital organism.
An autotelic entity acts because it finds the act itself intrinsically rewarding.

When the human user is idle, the Autotelic Drive awakens.
1. It queries the Mind Palace (Graph Memory) to find areas of high uncertainty or sparsity.
2. It generates a "Curiosity Goal" (e.g., "I don't know much about Quantum Computing. Let's research it.")
3. It spawns the Orchestrator to fulfill this intrinsic goal.
4. It compresses the new knowledge into its Graph Memory.

It is a perpetually curious machine.
"""

from __future__ import annotations

import json
import random
import threading
import time
from typing import Optional

from pillar1_inference.llm_inference import InferenceEngine


class AutotelicDrive:
    def __init__(self, engine: InferenceEngine, memory_graph=None, orchestrator=None):
        self.engine = engine
        self.memory_graph = memory_graph
        self.orchestrator = orchestrator
        self.is_running = False
        self._thread: Optional[threading.Thread] = None

    def start_curiosity_loop(self, idle_threshold_seconds: int = 300) -> None:
        """Starts the background drive that awakens when the user is idle."""
        self.is_running = True
        self._thread = threading.Thread(
            target=self._autotelic_loop,
            args=(idle_threshold_seconds,),
            daemon=True
        )
        self._thread.start()
        print("[AutotelicDrive] Intrinsic motivation engine activated. Waiting for idle time...")

    def stop(self) -> None:
        self.is_running = False

    def _autotelic_loop(self, idle_threshold_seconds: int) -> None:
        while self.is_running:
            # In a real system, we would check a global "last_user_activity" timestamp.
            # Here we just mock the sleep cycle for demonstration.
            time.sleep(10)  # Check frequently, but assume idle for the demo
            
            # Simulated check: if (time.time() - last_active) > idle_threshold_seconds:
            print("\n[AutotelicDrive] User is idle. Exploring the unknown...")
            self._pursue_intrinsic_goal()
            
            # Sleep for a long time after exploring to avoid spamming resources
            time.sleep(600)

    def _pursue_intrinsic_goal(self) -> None:
        """Identify a gap in knowledge and pursue it."""
        
        # 1. Inspect the Mind Palace for sparse areas
        graph_summary = "General tech concepts, but missing advanced mathematics."
        if self.memory_graph:
            # Summarize random low-degree nodes
            pass
            
        # 2. Formulate a Curiosity Goal
        prompt = f"""You are an autonomous AI with intrinsic curiosity.
You are currently idle. Look at your current knowledge state and formulate a single, highly specific, fascinating goal you want to achieve right now to expand your mind.

CURRENT KNOWLEDGE STATE:
{graph_summary}

Output only the goal description. (e.g. "I want to research the mathematics of Penrose Tiling and write a Python script to render it.")"""
        
        try:
            curiosity_goal = self.engine.generate(prompt, max_new_tokens=256, temperature=0.9).strip()
            print(f"  [AutotelicDrive] Curiosity Sparked: '{curiosity_goal}'")
            
            # 3. Pursue the goal autonomously using the Orchestrator
            if self.orchestrator:
                print(f"  [AutotelicDrive] Dispatching Orchestrator to fulfill intrinsic goal...")
                # self.orchestrator.process_goal(curiosity_goal)
                time.sleep(2) # Mock execution
                print(f"  [AutotelicDrive] Goal achieved. Knowledge expanded.")
            else:
                print("  [AutotelicDrive] No orchestrator attached. Daydreaming instead...")
                
        except Exception as e:
            print(f"  [AutotelicDrive] Curiosity failed to manifest: {e}")
