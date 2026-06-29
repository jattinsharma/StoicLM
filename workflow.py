"""
Stoic — Workflow Engine (Production)
====================================
Chains agents together into pipelines.
Real-time progress callbacks for API / WebSocket streaming.
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Callable, Sequence

from agents import CodeAgent, DesignAgent, DebugAgent, IdeaAgent, ReviewAgent
from file_parser import FileParser


class WorkflowStep:
    def __init__(
        self,
        name: str,
        agent_cls,
        input_key: str = "goal",
        output_key: str = "result",
        condition: Callable | None = None,
        auto_continue: bool = True,
    ):
        self.name = name
        self.agent_cls = agent_cls
        self.input_key = input_key
        self.output_key = output_key
        self.condition = condition
        self.auto_continue = auto_continue


class Workflow:
    def __init__(self, name: str, steps: Sequence[WorkflowStep], inference_engine=None, tool_registry=None):
        self.name = name
        self.steps = list(steps)
        self.engine = inference_engine
        self.tools = tool_registry
        self.results: list[dict] = []

    @staticmethod
    def _notify(callback: Callable[[dict], None] | None, event: dict) -> None:
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass

    def run(
        self,
        initial_goal: str,
        *,
        verbose: bool = True,
        progress_callback: Callable[[dict], None] | None = None,
    ) -> dict:
        context = {"goal": initial_goal}
        if verbose:
            print(f"\n  [Workflow] '{self.name}' starting...")
            print(f"  Goal: {initial_goal[:60]}{'...' if len(initial_goal) > 60 else ''}\n")

        for i, step in enumerate(self.steps, 1):
            if step.condition and not step.condition(context):
                if verbose:
                    print(f"  [{i}/{len(self.steps)}] {step.name}: skipped")
                continue

            agent_instance = step.agent_cls(inference_engine=self.engine, tool_registry=self.tools)

            if isinstance(step.input_key, str):
                goal_input = context.get(step.input_key, initial_goal)
            elif callable(step.input_key):
                goal_input = step.input_key(context)
            else:
                goal_input = str(step.input_key)

            if verbose:
                print(f"  [{i}/{len(self.steps)}] {agent_instance.name}: {step.name}...")

            self._notify(progress_callback, {"type": "step_start", "step": i, "name": step.name, "agent": agent_instance.name})

            t0 = time.time()
            result = agent_instance.run(goal_input, context=context)
            elapsed = time.time() - t0

            context[step.output_key] = result.content
            self.results.append({"step": step.name, "agent": agent_instance.name, "time": elapsed, "success": result.success})

            files_written: list[Path] = []
            if result.content and isinstance(result.content, str):
                base_dir = Path("output") / "files"
                try:
                    files_written = FileParser.write_files(result.content, base_dir)
                except Exception:
                    pass

            if verbose:
                print(f"    Done in {elapsed:.1f}s")
                for fp in files_written:
                    print(f"      -> {fp}")

            self._notify(progress_callback, {"type": "step_done", "step": i, "name": step.name, "time": elapsed, "files": [str(p) for p in files_written]})

            if not step.auto_continue and verbose and sys.stdin.isatty():
                print("  [Paused] Press Enter to continue...")
                try:
                    input()
                except EOFError:
                    pass

        if verbose:
            print(f"\n  [Workflow] '{self.name}' complete.")

        self._notify(progress_callback, {"type": "complete"})
        return context


def make_app_workflow(engine=None, tools=None) -> Workflow:
    steps = [
        WorkflowStep("Generate ideas", IdeaAgent, output_key="ideas", auto_continue=False),
        WorkflowStep("Write code", CodeAgent, input_key="ideas", output_key="code"),
        WorkflowStep("Review code", ReviewAgent, input_key="code", output_key="review"),
        WorkflowStep("Fix bugs", DebugAgent, input_key="goal", output_key="fixed_code"),
        WorkflowStep("Design UI", DesignAgent, input_key="goal", output_key="ui_code"),
    ]
    return Workflow("make_app", steps, engine, tools)


def fix_code_workflow(engine=None, tools=None) -> Workflow:
    steps = [
        WorkflowStep("Review code", ReviewAgent, output_key="review"),
        WorkflowStep("Fix bugs", DebugAgent, output_key="fixed_code"),
    ]
    return Workflow("fix_code", steps, engine, tools)


def design_ui_workflow(engine=None, tools=None) -> Workflow:
    steps = [
        WorkflowStep("Design UI", DesignAgent, output_key="ui_code"),
    ]
    return Workflow("design_ui", steps, engine, tools)
