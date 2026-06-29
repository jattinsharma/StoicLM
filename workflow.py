"""
Stoic — Workflow Engine
=======================
Chains agents together into predefined pipelines.
The user says a goal, a workflow runs, agents do the work.
"""

from __future__ import annotations
import json
from typing import Any, Callable
from pathlib import Path
import time

from agents import IdeaAgent, CodeAgent, ReviewAgent, DebugAgent, DesignAgent
from file_parser import FileParser


class WorkflowStep:
    """A single step in a workflow (one agent call)."""
    def __init__(self, name: str, agent_cls, input_key: str = "goal", output_key: str = "result",
                 condition: Callable = None, auto_continue: bool = True):
        self.name = name
        self.agent_cls = agent_cls
        self.input_key = input_key  # Which key in context to pass as goal
        self.output_key = output_key  # Which key to store the result under
        self.condition = condition  # Optional: function(context) -> bool
        self.auto_continue = auto_continue


class Workflow:
    """
    A workflow is a list of WorkflowSteps.
    The orchestrator runs them in order, passing context forward.
    """

    def __init__(self, name: str, steps: list[WorkflowStep], inference_engine=None, tool_registry=None):
        self.name = name
        self.steps = steps
        self.engine = inference_engine
        self.tools = tool_registry
        self.results = []

    def run(self, initial_goal: str, verbose: bool = True) -> dict:
        """
        Execute the workflow step by step.
        Returns the final context dict with all outputs.
        """
        context = {"goal": initial_goal}
        if verbose:
            print(f"\n{'':>2}[Workflow] '{self.name}' starting...")
            print(f"{'':>2}Goal: {initial_goal[:60]}{'...' if len(initial_goal) > 60 else ''}\n")

        for i, step in enumerate(self.steps, 1):
            if step.condition and not step.condition(context):
                if verbose:
                    print(f"{'':>4}[{i}/{len(self.steps)}] {step.name}: skipped (condition not met)")
                continue

            # Build the agent
            agent = step.agent_cls(inference_engine=self.engine, tool_registry=self.tools)

            # Get input
            if isinstance(step.input_key, str):
                goal_input = context.get(step.input_key, initial_goal)
            elif callable(step.input_key):
                goal_input = step.input_key(context)
            else:
                goal_input = str(step.input_key)

            if verbose:
                print(f"{'':>4}[{i}/{len(self.steps)}] {agent.name}: {step.name}...")

            # Execute
            t0 = time.time()
            result = agent.run(goal=goal_input, context=context)
            elapsed = time.time() - t0

            # Store result
            context[step.output_key] = result.content
            self.results.append({"step": step.name, "agent": agent.name, "time": elapsed, "success": result.success})

            # Auto-extract and write files if agent output has === FILE: markers
            files_written = []
            if result.content and isinstance(result.content, str):
                base_dir = Path("output") / "files"
                try:
                    files_written = FileParser.write_files(result.content, base_dir)
                except Exception:
                    pass

            if verbose:
                print(f"{'':>6}Done in {elapsed:.1f}s")
                if files_written:
                    for fp in files_written:
                        print(f"{'':>8}  -> {fp}")

            # Pause if user wants to review
            if not step.auto_continue:
                print(f"{'':>6}[Paused] Review the output above. Press Enter to continue...")
                try:
                    input()
                except EOFError:
                    pass

        if verbose:
            print(f"\n{'':>2}[Workflow] '{self.name}' complete.")

        return context


# ── Predefined Workflows ──────────────────────────────────────────────────

def make_app_workflow(engine=None, tools=None) -> Workflow:
    """
    make_app: Idea -> Code -> Review -> Debug -> Design
    """
    steps = [
        WorkflowStep("Generate ideas", IdeaAgent, input_key="goal", output_key="ideas",
                     auto_continue=False),  # Pause to let user pick
        WorkflowStep("Write code", CodeAgent, input_key="ideas", output_key="code"),
        WorkflowStep("Review code", ReviewAgent, input_key="code", output_key="review"),
        WorkflowStep("Fix bugs", DebugAgent,
                     input_key=lambda c: f"Code:\n{c['code']}\n\nIssues:\n{c['review']}",
                     output_key="fixed_code"),
        WorkflowStep("Design UI", DesignAgent,
                     input_key=lambda c: c["ideas"],
                     output_key="ui_code"),
    ]
    return Workflow("make_app", steps, engine, tools)


def fix_code_workflow(engine=None, tools=None) -> Workflow:
    """fix_code: Review -> Debug (takes existing code)."""
    steps = [
        WorkflowStep("Review code", ReviewAgent, input_key="goal", output_key="review"),
        WorkflowStep("Fix bugs", DebugAgent,
                     input_key=lambda c: f"Code:\n{c['goal']}\n\nIssues:\n{c['review']}",
                     output_key="fixed_code"),
    ]
    return Workflow("fix_code", steps, engine, tools)


def design_ui_workflow(engine=None, tools=None) -> Workflow:
    """design_ui: Just design."""
    steps = [
        WorkflowStep("Design UI", DesignAgent, input_key="goal", output_key="ui_code"),
    ]
    return Workflow("design_ui", steps, engine, tools)
