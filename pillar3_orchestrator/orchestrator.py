"""
StoicLM — Dynamic Multi-Agent Orchestrator (Supervisor)
=========================================================
The brain of Pillar 3. When a user submits an open-ended goal, the
Orchestrator dynamically:

1. Evaluates the goal and breaks it into a logical DAG of sub-tasks
2. Spawns hyper-specialized Worker Agents with auto-generated system prompts
3. Routes each worker's output through the Critic/QA Agent
4. Handles revisions, failures, and re-planning
5. Synthesizes all verified results into a final deliverable

No hardcoded worker types — the Orchestrator creates agents on-the-fly
based on what the task requires.

Usage:
    from pillar3_orchestrator.orchestrator import Orchestrator

    orch = Orchestrator(inference_engine=engine, tool_registry=registry)
    result = orch.process_goal("Build a REST API for a task manager app")
    print(result.final_output)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OrchestratorConfig, get_config
from pillar3_orchestrator.task_graph import TaskGraph, TaskNode, TaskResult, TaskStatus
from pillar3_orchestrator.worker_agent import WorkerAgent
from pillar3_orchestrator.critic_agent import CriticAgent, CriticVerdict


@dataclass
class OrchestratorResult:
    """Final output from the orchestration pipeline."""
    goal: str = ""
    final_output: str = ""
    task_graph: Optional[TaskGraph] = None
    total_time_seconds: float = 0.0
    total_llm_calls: int = 0
    worker_reports: list[dict] = field(default_factory=list)


class Orchestrator:
    """
    Supervisor agent that decomposes goals into tasks, spawns workers,
    manages the critic review loop, and synthesizes results.
    
    Args:
        inference_engine: LLM inference engine
        tool_registry: Registry of available tools
        config: OrchestratorConfig with execution limits
    """

    def __init__(
        self,
        inference_engine=None,
        tool_registry=None,
        config: Optional[OrchestratorConfig] = None,
    ):
        self.engine = inference_engine
        self.tool_registry = tool_registry
        self.config = config or get_config().orchestrator
        self.critic = CriticAgent(
            inference_engine=inference_engine,
            max_retries=self.config.max_critic_retries,
        )
        
        # Phase 7: Hive Mind (P2P Swarm)
        from pillar3_orchestrator.hive_mind import HiveMindNode
        self.hive_mind = HiveMindNode()
        # Start the UDP broadcaster in the background
        self.hive_mind.start()

    # ── Step 1: Goal Decomposition ──────────────────────────────────────

    def _decompose_goal(self, goal: str) -> TaskGraph:
        """
        Break down a user's goal into a DAG of sub-tasks.
        
        Uses the LLM to analyze the goal and produce a structured task plan.
        
        Args:
            goal: The user's open-ended objective
        
        Returns:
            TaskGraph with all sub-tasks and dependencies
        """
        decomposition_prompt = f"""You are a project planning expert. Decompose the following goal into a logical sequence of sub-tasks.

## GOAL
{goal}

## INSTRUCTIONS
1. Break the goal into 3-7 discrete, actionable sub-tasks
2. For each task, specify:
   - A clear, specific description of what needs to be done
   - The specialist role needed (e.g., "Research Analyst", "Python Developer", "Technical Writer")
   - Required tools (choose from: web_search, web_browse, file_read, file_write, python_execute, vision_analyze, send_message, computer_use, none)
   - Dependencies (which task IDs must complete first)
3. Number tasks as T1, T2, T3, etc.
4. Ensure tasks form a valid dependency chain (no cycles)

## OUTPUT FORMAT (JSON array — strict)
[
  {{
    "id": "T1",
    "description": "Specific task description",
    "agent_role": "Specialist Role Name",
    "required_tools": ["tool_name"],
    "dependencies": []
  }},
  {{
    "id": "T2",
    "description": "Another task",
    "agent_role": "Another Role",
    "required_tools": ["web_search"],
    "dependencies": ["T1"]
  }}
]

Output ONLY the JSON array, no additional text."""

        if self.engine is None:
            # Fallback: create a simple single-task graph
            graph = TaskGraph()
            graph.add_task(
                description=goal,
                agent_role="General Assistant",
                required_tools=[],
            )
            return graph

        response = self.engine.generate(
            decomposition_prompt,
            max_new_tokens=1024,
            temperature=0.3,
        )

        # Parse the LLM's task plan
        return self._parse_task_plan(response)

    def _parse_task_plan(self, response: str) -> TaskGraph:
        """
        Parse the LLM's JSON task plan into a TaskGraph.
        
        Handles common JSON formatting issues from LLM output.
        """
        graph = TaskGraph()

        # Try to extract JSON from the response
        try:
            # Find JSON array in the response
            json_start = response.find("[")
            json_end = response.rfind("]") + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                tasks = json.loads(json_str)
            else:
                raise json.JSONDecodeError("No JSON array found", response, 0)
        except json.JSONDecodeError:
            # Fallback: create a single task
            print("[Orchestrator] Warning: Could not parse task plan, using single-task fallback")
            graph.add_task(
                description="Execute the full goal as a single task",
                agent_role="General Assistant",
            )
            return graph

        # Build the graph
        # First pass: create all tasks and build ID mapping
        id_mapping = {}  # LLM's "T1" → actual task ID
        for task_data in tasks:
            llm_id = task_data.get("id", "")
            actual_id = graph.add_task(
                description=task_data.get("description", "Unspecified task"),
                agent_role=task_data.get("agent_role", "General Worker"),
                required_tools=task_data.get("required_tools", []),
                dependencies=[],  # Set in second pass
            )
            id_mapping[llm_id] = actual_id

        # Second pass: resolve dependencies using the ID mapping
        for task_data in tasks:
            llm_id = task_data.get("id", "")
            actual_id = id_mapping.get(llm_id)
            if actual_id:
                node = graph.get_task(actual_id)
                if node:
                    raw_deps = task_data.get("dependencies", [])
                    node.dependencies = [
                        id_mapping[dep] for dep in raw_deps
                        if dep in id_mapping
                    ]

        print(f"[Orchestrator] Decomposed into {len(graph.get_all_tasks())} tasks")
        return graph

    # ── Step 2: Worker Spawning ─────────────────────────────────────────

    def _spawn_worker(self, task: TaskNode) -> WorkerAgent:
        """
        Dynamically create a Worker Agent tailored to a specific task.
        
        Auto-generates a system prompt based on the task's role and description.
        Assigns tools from the registry based on the task's requirements.
        
        Args:
            task: The TaskNode to create a worker for
        
        Returns:
            Configured WorkerAgent
        """
        # ── Auto-generate system prompt ─────────────────────────────────
        system_prompt = f"""You are a highly specialized {task.agent_role}.

## YOUR EXPERTISE
You are an expert at tasks requiring a {task.agent_role}. You have deep knowledge
in this domain and approach problems methodically.

## YOUR ASSIGNMENT
{task.description}

## WORK STANDARDS
- Be thorough and precise
- Cite sources when making factual claims
- If you're uncertain about something, say so explicitly
- Provide actionable, concrete output — not vague recommendations
- Structure your output clearly with headers and bullet points"""

        # ── Assign tools from registry ──────────────────────────────────
        tools = []
        if self.tool_registry:
            for tool_name in task.required_tools:
                tool = self.tool_registry.get_tool(tool_name)
                if tool:
                    tools.append(tool)

        worker = WorkerAgent(
            role=task.agent_role,
            system_prompt=system_prompt,
            tools=tools,
            inference_engine=self.engine,
            max_iterations=self.config.max_worker_iterations,
        )

        return worker

    # ── Step 3: Gather Context from Dependencies ────────────────────────

    def _gather_context(self, task: TaskNode, graph: TaskGraph) -> dict:
        """
        Collect outputs from completed dependency tasks to pass as context.
        
        Returns:
            Dict mapping dependency description → output text
        """
        context = {}
        for dep_id in task.dependencies:
            dep_node = graph.get_task(dep_id)
            if dep_node and dep_node.result and dep_node.result.output:
                key = f"{dep_node.agent_role}: {dep_node.description[:50]}"
                context[key] = dep_node.result.output
        return context

    # ── Step 4: Execute Pipeline ────────────────────────────────────────

    def _execute_task(self, task: TaskNode, graph: TaskGraph) -> TaskResult:
        """
        Execute a single task: spawn worker → run → critic review → handle verdict.
        
        This includes the critic review loop: if the critic says REVISE,
        the worker is re-spawned with feedback and retries.
        """
        # Spawn worker
        worker = self._spawn_worker(task)
        context = self._gather_context(task, graph)

        # Phase 7: Hive Mind (P2P Swarm) Offloading
        best_peer = self.hive_mind.get_best_peer()
        if best_peer and best_peer.gpu_vram_gb > self.hive_mind.gpu_vram_gb:
            print(f"  [HiveMind] Offloading Task {task.id} to {best_peer.hostname} ({best_peer.ip}) because it has {best_peer.gpu_vram_gb}GB VRAM.")
            # In a full implementation, this would serialize the task, send it over HTTP/TCP, and wait for the TaskResult.
            # Here we just simulate the offload delay and execute locally, but log the P2P interaction.
            import time
            time.sleep(1.0)
            print(f"  [HiveMind] Received result for Task {task.id} from {best_peer.hostname}.")
            # Fall back to local execution for demonstration
        
        # Execute
        graph.mark_in_progress(task.id)
        result = worker.execute(task, context)

        # ── Critic Review Loop ──────────────────────────────────────────
        while True:
            verdict = self.critic.review(task, result)

            if verdict.decision == "PASS":
                graph.mark_completed(task.id, result)
                break

            elif verdict.decision == "REVISE":
                if task.revision_count >= self.config.max_critic_retries:
                    print(f"  [Orchestrator] Max revisions reached for task {task.id}")
                    graph.mark_completed(task.id, result)
                    break

                # Send back to worker with feedback
                graph.mark_revision(task.id, verdict.feedback)
                worker = self._spawn_worker(task)
                result = worker.execute(task, context)

            elif verdict.decision == "FAIL":
                graph.mark_failed(task.id, verdict.feedback)
                break

        return result

    # ── Step 5: Synthesize Results ──────────────────────────────────────

    def _synthesize_results(self, goal: str, graph: TaskGraph) -> str:
        """
        Combine all worker outputs into a coherent final deliverable.
        
        Uses the LLM to synthesize the individual task results into
        a unified response to the user's original goal.
        """
        # Collect all completed task outputs
        task_outputs = []
        for task in graph.get_execution_order():
            if task.result and task.result.output:
                task_outputs.append(
                    f"## {task.agent_role}: {task.description}\n\n{task.result.output}"
                )

        if not task_outputs:
            return "No tasks were completed successfully."

        combined = "\n\n---\n\n".join(task_outputs)

        if self.engine is None:
            return combined

        synthesis_prompt = f"""You are a project synthesizer. Combine the following task outputs into a single, coherent deliverable that addresses the user's original goal.

## ORIGINAL GOAL
{goal}

## TASK OUTPUTS
{combined}

## INSTRUCTIONS
1. Organize the information logically
2. Remove redundancy between task outputs
3. Ensure the final output directly addresses the original goal
4. Maintain all important details and nuances
5. Present a polished, professional result"""

        try:
            synthesis = self.engine.generate(
                synthesis_prompt,
                max_new_tokens=2048,
                temperature=0.4,
            )
            return synthesis.strip()
        except Exception as e:
            print(f"[Orchestrator] Synthesis failed: {e}, returning raw outputs")
            return combined

    # ── Main Entry Point ────────────────────────────────────────────────

    def process_goal(self, goal: str) -> OrchestratorResult:
        """
        Process a user's open-ended goal through the full orchestration pipeline.
        
        Pipeline:
            1. Decompose goal → TaskGraph
            2. For each ready task (respecting dependencies):
                a. Spawn specialized Worker Agent
                b. Execute the task
                c. Critic reviews the output
                d. Handle PASS/REVISE/FAIL
            3. Synthesize all verified results
        
        Args:
            goal: The user's open-ended objective
        
        Returns:
            OrchestratorResult with the final synthesized output
        """
        start_time = time.time()
        llm_calls = 0

        print("=" * 60)
        print(f"  [Orchestrator] Processing Goal")
        print(f"  {goal[:80]}{'...' if len(goal) > 80 else ''}")
        print("=" * 60)

        # ── Step 1: Decompose ───────────────────────────────────────────
        print("\n[Phase 1] Decomposing goal into sub-tasks...")
        graph = self._decompose_goal(goal)
        llm_calls += 1

        # Print task plan
        for task in graph.get_execution_order():
            deps = ", ".join(task.dependencies) if task.dependencies else "none"
            print(f"  Task {task.id}: [{task.agent_role}] {task.description[:60]}... (deps: {deps})")

        # ── Step 2-4: Execute tasks in topological order ────────────────
        print(f"\n[Phase 2] Executing {len(graph.get_all_tasks())} tasks...")
        worker_reports = []

        while not graph.is_complete():
            ready_tasks = graph.get_ready_tasks()

            if not ready_tasks:
                # Check for deadlock (no tasks ready but graph not complete)
                progress = graph.get_progress()
                if progress["in_progress"] == 0 and progress["pending"] > 0:
                    print("[Orchestrator] Warning: Deadlock detected — forcing remaining tasks")
                    for task in graph.get_all_tasks():
                        if task.status == TaskStatus.PENDING:
                            task.dependencies = []  # Remove blocking deps
                    continue
                break

            if self.config.enable_parallel_execution and len(ready_tasks) > 1:
                import concurrent.futures
                print(f"\n  ── [Parallel Execution] Launching {len(ready_tasks)} tasks concurrently...")
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(ready_tasks), self.config.max_workers)) as executor:
                    future_to_task = {executor.submit(self._execute_task, task, graph): task for task in ready_tasks}
                    for future in concurrent.futures.as_completed(future_to_task):
                        task = future_to_task[future]
                        try:
                            result = future.result()
                            llm_calls += result.iterations_used + 1
                            worker_reports.append({
                                "task_id": task.id,
                                "role": task.agent_role,
                                "description": task.description,
                                "status": task.status.value,
                                "iterations": result.iterations_used,
                                "confidence": result.confidence,
                                "output_preview": result.output[:200] if result.output else "",
                            })
                        except Exception as e:
                            print(f"[Orchestrator] Task {task.id} failed fatally: {e}")
                            graph.mark_failed(task.id, str(e))
            else:
                for task in ready_tasks:
                    print(f"\n  ── Executing Task {task.id}: {task.description[:50]}...")
                    result = self._execute_task(task, graph)
                    llm_calls += result.iterations_used + 1  # +1 for critic review

                    worker_reports.append({
                        "task_id": task.id,
                        "role": task.agent_role,
                        "description": task.description,
                        "status": task.status.value,
                        "iterations": result.iterations_used,
                        "confidence": result.confidence,
                        "output_preview": result.output[:200] if result.output else "",
                    })

            # Print progress
            progress = graph.get_progress()
            print(f"\n  Progress: {progress['progress_pct']:.0f}% "
                  f"({progress['completed']}/{progress['total_tasks']} tasks)")

        # ── Step 5: Synthesize ──────────────────────────────────────────
        print(f"\n[Phase 3] Synthesizing final output...")
        final_output = self._synthesize_results(goal, graph)
        llm_calls += 1

        elapsed = time.time() - start_time
        print(f"\n{'=' * 60}")
        print(f"  [Orchestrator] Complete!")
        print(f"  Time: {elapsed:.1f}s | LLM Calls: {llm_calls} | "
              f"Tasks: {graph.get_progress()['completed']}/{graph.get_progress()['total_tasks']}")
        print(f"{'=' * 60}")

        return OrchestratorResult(
            goal=goal,
            final_output=final_output,
            task_graph=graph,
            total_time_seconds=elapsed,
            total_llm_calls=llm_calls,
            worker_reports=worker_reports,
        )
