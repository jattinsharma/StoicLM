"""
StoicLM — Dynamic Worker Agent
=================================
A single-purpose agent dynamically configured at runtime by the Orchestrator.
Each worker is spawned for ONE specific sub-task with a tailored system prompt,
assigned tools, and a clear objective.

Execution Model: ReAct (Reason → Act → Observe)
    1. REASON: Analyze the task and decide what action to take
    2. ACT: Call a tool or generate content
    3. OBSERVE: Process the result
    4. REPEAT until the task is done or max iterations reached

Workers are ephemeral — they're created, execute their task, return results,
and are discarded. No persistent state across tasks.

Usage:
    from pillar3_orchestrator.worker_agent import WorkerAgent

    worker = WorkerAgent(
        role="Security Auditor",
        system_prompt="You are a security expert...",
        tools=[web_search_tool, file_read_tool],
        inference_engine=engine,
    )
    result = worker.execute(task_node, context={"prior_research": "..."})
"""

from __future__ import annotations

import json
import time
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pillar3_orchestrator.task_graph import TaskNode, TaskResult


class WorkerAgent:
    """
    A dynamically-configured, single-purpose agent that executes one task.
    
    The worker uses a ReAct-style loop: it reasons about the task, decides
    whether to use a tool or generate content directly, observes the result,
    and repeats until done.
    
    Args:
        role: The agent's persona (e.g., "Data Analyst", "Code Reviewer")
        system_prompt: Auto-generated system prompt tailored to this task
        tools: List of tool instances available to this worker
        inference_engine: The LLM inference engine for generation
        max_iterations: Safety limit on ReAct loop iterations
    """

    def __init__(
        self,
        role: str,
        system_prompt: str,
        tools: Optional[list] = None,
        inference_engine=None,
        max_iterations: int = 10,
    ):
        self.role = role
        self.system_prompt = system_prompt
        self.tools = {tool.name: tool for tool in (tools or [])}
        self.engine = inference_engine
        self.max_iterations = max_iterations

    def _build_tool_descriptions(self) -> str:
        """Format available tools for the system prompt."""
        if not self.tools:
            return "No tools available. Generate your response using only your knowledge."

        descriptions = []
        for name, tool in self.tools.items():
            params = json.dumps(tool.parameters_schema, indent=2) if hasattr(tool, 'parameters_schema') else "{}"
            descriptions.append(
                f"### {name}\n"
                f"Description: {tool.description}\n"
                f"Parameters: {params}"
            )
        return "\n\n".join(descriptions)

    def _build_react_prompt(
        self,
        task: TaskNode,
        context: dict,
        history: list[dict],
    ) -> list[dict]:
        """
        Build the ReAct prompt for one iteration.
        
        The prompt instructs the model to either:
            - Call a tool: output TOOL_CALL: {tool_name}({params})
            - Provide final answer: output FINAL_ANSWER: {content}
        """
        tool_descriptions = self._build_tool_descriptions()

        react_system = f"""{self.system_prompt}

## YOUR TASK
{task.description}

## AVAILABLE TOOLS
{tool_descriptions}

## RESPONSE FORMAT
You must respond in ONE of these formats:

1. To use a tool:
THOUGHT: [Your reasoning about what to do next]
TOOL_CALL: [tool_name]
TOOL_INPUT: [input as JSON string]

2. To provide your final answer:
THOUGHT: [Your reasoning about why you're done]
FINAL_ANSWER: [Your complete response to the task]

## RULES
- Always start with THOUGHT to explain your reasoning
- Use tools when you need external information or actions
- For math, data analysis, or logic, ALWAYS use python_execute. If your code fails, read the error output and correct it!
- Provide FINAL_ANSWER when you have enough information to complete the task
- Be thorough but concise"""

        if task.critic_feedback:
            react_system += f"""

## REVISION REQUIRED
The QA Critic sent this task back with the following feedback:
{task.critic_feedback}

Address ALL of the critic's concerns in your revised output."""

        messages = [{"role": "system", "content": react_system}]

        # Add upstream context from completed dependencies
        if context:
            context_str = "\n\n".join(
                f"### Context from: {k}\n{v}" for k, v in context.items()
            )
            messages.append({
                "role": "user",
                "content": f"## CONTEXT FROM PRIOR TASKS\n{context_str}"
            })

        # Add ReAct history (previous iterations in this execution)
        for entry in history:
            messages.append(entry)

        # Current instruction
        if not history:
            messages.append({
                "role": "user",
                "content": f"Execute the task: {task.description}"
            })

        return messages

    def _parse_response(self, response: str) -> dict:
        """
        Parse a ReAct-formatted response.
        
        Returns:
            Dict with keys: 'type' ('tool_call' or 'final_answer'),
            'thought', and either 'tool_name'+'tool_input' or 'answer'
        """
        result = {
            "type": "final_answer",
            "thought": "",
            "answer": response,  # Default: treat whole response as answer
        }

        # Extract THOUGHT
        if "THOUGHT:" in response:
            thought_start = response.index("THOUGHT:") + len("THOUGHT:")
            thought_end = len(response)
            for marker in ["TOOL_CALL:", "FINAL_ANSWER:"]:
                if marker in response:
                    marker_pos = response.index(marker)
                    if marker_pos > thought_start:
                        thought_end = min(thought_end, marker_pos)
            result["thought"] = response[thought_start:thought_end].strip()

        # Check for TOOL_CALL
        if "TOOL_CALL:" in response:
            result["type"] = "tool_call"
            tool_start = response.index("TOOL_CALL:") + len("TOOL_CALL:")

            # Extract tool name
            tool_section = response[tool_start:]
            tool_name = tool_section.split("\n")[0].strip()
            result["tool_name"] = tool_name

            # Extract tool input
            if "TOOL_INPUT:" in response:
                input_start = response.index("TOOL_INPUT:") + len("TOOL_INPUT:")
                tool_input = response[input_start:].strip()
                # Try to parse as JSON
                try:
                    result["tool_input"] = json.loads(tool_input)
                except json.JSONDecodeError:
                    result["tool_input"] = tool_input

        # Check for FINAL_ANSWER
        elif "FINAL_ANSWER:" in response:
            answer_start = response.index("FINAL_ANSWER:") + len("FINAL_ANSWER:")
            result["answer"] = response[answer_start:].strip()
            result["type"] = "final_answer"

        return result

    def execute(
        self,
        task: TaskNode,
        context: Optional[dict] = None,
    ) -> TaskResult:
        """
        Execute a task using the ReAct loop.
        
        Args:
            task: The TaskNode to execute
            context: Outputs from upstream dependency tasks
        
        Returns:
            TaskResult with the worker's output
        """
        context = context or {}
        history = []
        reasoning_trace = []
        tool_calls = []

        print(f"  [Worker:{self.role}] Starting task: {task.description[:60]}...")

        for iteration in range(self.max_iterations):
            # ── Build prompt and generate ───────────────────────────────
            messages = self._build_react_prompt(task, context, history)

            if self.engine is None:
                # No inference engine — return a placeholder
                return TaskResult(
                    output=f"[Placeholder] Task '{task.description}' would be executed by a {self.role} agent.",
                    confidence=0.5,
                    reasoning_trace=["No inference engine available"],
                    iterations_used=1,
                )

            # Phase 7: Metacognitive Simulation
            # If the QA critic rejected this task, use the inner sandbox to simulate and score
            # before outputting the next ReAct step.
            if task.critic_feedback:
                from pillar1_inference.metacognition import MetacognitiveEngine
                meta_engine = MetacognitiveEngine(self.engine)
                
                # Format messages into a single prompt for the sandbox
                task_prompt = "\n".join([m["content"] for m in messages if isinstance(m, dict) and "content" in m])
                
                print(f"  [Worker:{self.role}] Critic feedback detected. Engaging Metacognitive Sandbox...")
                meta_result = meta_engine.simulate_and_refine(task_prompt, max_simulations=3)
                response = meta_result["best_output"]
            else:
                response = self.engine.chat(messages, max_new_tokens=1024)

            parsed = self._parse_response(response)
            reasoning_trace.append(f"Iteration {iteration + 1}: {parsed.get('thought', 'N/A')}")

            # ── Handle TOOL_CALL ────────────────────────────────────────
            if parsed["type"] == "tool_call":
                tool_name = parsed.get("tool_name", "")
                tool_input = parsed.get("tool_input", "")

                if tool_name in self.tools:
                    try:
                        tool_result = self.tools[tool_name].execute(tool_input)
                        tool_calls.append({
                            "tool": tool_name,
                            "input": str(tool_input)[:200],
                            "output": str(tool_result)[:500],
                        })
                        # Add to history as observation
                        history.append({
                            "role": "assistant", "content": response
                        })
                        history.append({
                            "role": "user",
                            "content": f"OBSERVATION: Tool '{tool_name}' returned:\n{tool_result}"
                        })
                        continue  # Next iteration
                    except Exception as e:
                        history.append({
                            "role": "assistant", "content": response
                        })
                        history.append({
                            "role": "user",
                            "content": f"OBSERVATION: Tool '{tool_name}' failed with error: {e}"
                        })
                        continue
                else:
                    # Tool not found — tell the model
                    history.append({
                        "role": "assistant", "content": response
                    })
                    history.append({
                        "role": "user",
                        "content": f"OBSERVATION: Tool '{tool_name}' is not available. Available tools: {list(self.tools.keys())}"
                    })
                    continue

            # ── Handle FINAL_ANSWER ─────────────────────────────────────
            elif parsed["type"] == "final_answer":
                answer = parsed.get("answer", response)
                print(f"  [Worker:{self.role}] Completed in {iteration + 1} iterations")

                return TaskResult(
                    output=answer,
                    confidence=0.8,  # Default confidence; could be self-assessed
                    reasoning_trace=reasoning_trace,
                    tool_calls_made=tool_calls,
                    iterations_used=iteration + 1,
                )

        # Max iterations exceeded
        print(f"  [Worker:{self.role}] Hit max iterations ({self.max_iterations})")
        return TaskResult(
            output="Task could not be completed within the iteration limit.",
            confidence=0.3,
            reasoning_trace=reasoning_trace,
            tool_calls_made=tool_calls,
            iterations_used=self.max_iterations,
            error="Max iterations exceeded",
        )
