"""
StoicLM — Orchestrator Tests
================================
Tests for Pillar 3: Task graph, worker agents, critic agent, and the
Orchestrator supervisor.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================================
# Task Graph Tests
# ============================================================================

class TestTaskGraph:
    """Test the DAG-based task decomposition system."""

    def test_add_tasks(self):
        from pillar3_orchestrator.task_graph import TaskGraph
        graph = TaskGraph()
        t1 = graph.add_task("Research topic", agent_role="Researcher")
        t2 = graph.add_task("Write report", agent_role="Writer", dependencies=[t1])
        
        assert len(graph.get_all_tasks()) == 2
        task2 = graph.get_task(t2)
        assert t1 in task2.dependencies

    def test_topological_order(self):
        from pillar3_orchestrator.task_graph import TaskGraph
        graph = TaskGraph()
        t1 = graph.add_task("First", agent_role="A")
        t2 = graph.add_task("Second", agent_role="B", dependencies=[t1])
        t3 = graph.add_task("Third", agent_role="C", dependencies=[t2])
        
        order = graph.get_execution_order()
        ids = [t.id for t in order]
        assert ids.index(t1) < ids.index(t2), "T1 must come before T2"
        assert ids.index(t2) < ids.index(t3), "T2 must come before T3"

    def test_ready_tasks(self):
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult, TaskStatus
        graph = TaskGraph()
        t1 = graph.add_task("First", agent_role="A")
        t2 = graph.add_task("Second", agent_role="B", dependencies=[t1])
        t3 = graph.add_task("Independent", agent_role="C")

        ready = graph.get_ready_tasks()
        ready_ids = [t.id for t in ready]
        # T1 and T3 should be ready (no deps); T2 should NOT (depends on T1)
        assert t1 in ready_ids
        assert t3 in ready_ids
        assert t2 not in ready_ids

    def test_ready_after_completion(self):
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult
        graph = TaskGraph()
        t1 = graph.add_task("First", agent_role="A")
        t2 = graph.add_task("Second", agent_role="B", dependencies=[t1])

        # Complete T1
        graph.mark_completed(t1, TaskResult(output="Done"))
        
        ready = graph.get_ready_tasks()
        ready_ids = [t.id for t in ready]
        assert t2 in ready_ids, "T2 should be ready after T1 completes"

    def test_parallel_ready_tasks(self):
        from pillar3_orchestrator.task_graph import TaskGraph
        graph = TaskGraph()
        t1 = graph.add_task("A", agent_role="Worker")
        t2 = graph.add_task("B", agent_role="Worker")
        t3 = graph.add_task("C", agent_role="Worker")
        
        ready = graph.get_ready_tasks()
        assert len(ready) == 3, "All independent tasks should be ready"

    def test_diamond_dependency(self):
        """Test diamond-shaped dependency: A → (B, C) → D"""
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult
        graph = TaskGraph()
        a = graph.add_task("A", agent_role="Worker")
        b = graph.add_task("B", agent_role="Worker", dependencies=[a])
        c = graph.add_task("C", agent_role="Worker", dependencies=[a])
        d = graph.add_task("D", agent_role="Worker", dependencies=[b, c])

        # Initially only A is ready
        assert len(graph.get_ready_tasks()) == 1

        # Complete A → B and C become ready
        graph.mark_completed(a, TaskResult(output="A done"))
        ready = graph.get_ready_tasks()
        assert len(ready) == 2

        # Complete B → D not ready yet (needs C)
        graph.mark_completed(b, TaskResult(output="B done"))
        ready = graph.get_ready_tasks()
        ready_ids = [t.id for t in ready]
        assert d not in ready_ids

        # Complete C → D becomes ready
        graph.mark_completed(c, TaskResult(output="C done"))
        ready = graph.get_ready_tasks()
        ready_ids = [t.id for t in ready]
        assert d in ready_ids

    def test_is_complete(self):
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult
        graph = TaskGraph()
        t1 = graph.add_task("Only task", agent_role="Worker")
        
        assert not graph.is_complete()
        graph.mark_completed(t1, TaskResult(output="Done"))
        assert graph.is_complete()

    def test_progress_tracking(self):
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult
        graph = TaskGraph()
        t1 = graph.add_task("A", agent_role="Worker")
        t2 = graph.add_task("B", agent_role="Worker")

        progress = graph.get_progress()
        assert progress["total_tasks"] == 2
        assert progress["pending"] == 2
        assert progress["progress_pct"] == 0.0

        graph.mark_completed(t1, TaskResult(output="Done"))
        progress = graph.get_progress()
        assert progress["completed"] == 1
        assert progress["progress_pct"] == 50.0

    def test_revision_workflow(self):
        from pillar3_orchestrator.task_graph import TaskGraph, TaskResult, TaskStatus
        graph = TaskGraph()
        t1 = graph.add_task("A", agent_role="Worker")
        
        graph.mark_in_progress(t1)
        assert graph.get_task(t1).status == TaskStatus.IN_PROGRESS

        graph.mark_revision(t1, "Fix the formatting")
        assert graph.get_task(t1).status == TaskStatus.REVISION
        assert graph.get_task(t1).critic_feedback == "Fix the formatting"
        assert graph.get_task(t1).revision_count == 1

    def test_serialization(self):
        from pillar3_orchestrator.task_graph import TaskGraph
        graph = TaskGraph()
        graph.add_task("A", agent_role="Worker")
        graph.add_task("B", agent_role="Worker")
        
        json_str = graph.to_json()
        import json
        data = json.loads(json_str)
        assert len(data) == 2


# ============================================================================
# Worker Agent Tests
# ============================================================================

class TestWorkerAgent:
    """Test the dynamic worker agent."""

    def test_creation(self):
        from pillar3_orchestrator.worker_agent import WorkerAgent
        worker = WorkerAgent(
            role="Python Developer",
            system_prompt="You are a Python expert.",
            max_iterations=5,
        )
        assert worker.role == "Python Developer"
        assert worker.max_iterations == 5

    def test_execute_without_engine(self):
        """Workers should return placeholder results when no engine is available."""
        from pillar3_orchestrator.worker_agent import WorkerAgent
        from pillar3_orchestrator.task_graph import TaskNode
        
        worker = WorkerAgent(
            role="Tester",
            system_prompt="You are a tester.",
            inference_engine=None,
        )
        task = TaskNode(description="Write unit tests")
        result = worker.execute(task)
        assert result.output != ""
        assert "Placeholder" in result.output

    def test_parse_final_answer(self):
        from pillar3_orchestrator.worker_agent import WorkerAgent
        worker = WorkerAgent(role="Test", system_prompt="Test")
        
        response = "THOUGHT: I have enough information.\nFINAL_ANSWER: The result is 42."
        parsed = worker._parse_response(response)
        assert parsed["type"] == "final_answer"
        assert parsed["answer"] == "The result is 42."
        assert "enough information" in parsed["thought"]

    def test_parse_tool_call(self):
        from pillar3_orchestrator.worker_agent import WorkerAgent
        worker = WorkerAgent(role="Test", system_prompt="Test")
        
        response = 'THOUGHT: I need to search.\nTOOL_CALL: web_search\nTOOL_INPUT: {"query": "test"}'
        parsed = worker._parse_response(response)
        assert parsed["type"] == "tool_call"
        assert parsed["tool_name"] == "web_search"
        assert parsed["tool_input"]["query"] == "test"


# ============================================================================
# Critic Agent Tests
# ============================================================================

class TestCriticAgent:
    """Test the QA/Critic agent."""

    def test_auto_fail_on_error(self):
        from pillar3_orchestrator.critic_agent import CriticAgent
        from pillar3_orchestrator.task_graph import TaskNode, TaskResult
        
        critic = CriticAgent()
        task = TaskNode(description="Test task")
        result = TaskResult(error="Something broke")
        
        verdict = critic.review(task, result)
        assert verdict.decision == "FAIL"

    def test_revise_on_empty_output(self):
        from pillar3_orchestrator.critic_agent import CriticAgent
        from pillar3_orchestrator.task_graph import TaskNode, TaskResult
        
        critic = CriticAgent()
        task = TaskNode(description="Test task")
        result = TaskResult(output="OK")  # Too short
        
        verdict = critic.review(task, result)
        assert verdict.decision == "REVISE"

    def test_auto_pass_without_engine(self):
        from pillar3_orchestrator.critic_agent import CriticAgent
        from pillar3_orchestrator.task_graph import TaskNode, TaskResult
        
        critic = CriticAgent(inference_engine=None)
        task = TaskNode(description="Test task")
        result = TaskResult(output="A comprehensive and detailed answer about the topic at hand with plenty of substance.")
        
        verdict = critic.review(task, result)
        assert verdict.decision == "PASS"

    def test_max_revisions_forces_pass(self):
        from pillar3_orchestrator.critic_agent import CriticAgent
        from pillar3_orchestrator.task_graph import TaskNode, TaskResult
        
        critic = CriticAgent(max_retries=2)
        task = TaskNode(description="Test task", revision_count=3)  # Exceeds max
        result = TaskResult(output="A decent output that has been revised multiple times already.")
        
        verdict = critic.review(task, result)
        assert verdict.decision == "PASS", "Should auto-pass after max revisions"


# ============================================================================
# Orchestrator Tests
# ============================================================================

class TestOrchestrator:
    """Test the supervisor orchestrator."""

    def test_process_goal_without_engine(self):
        from pillar3_orchestrator.orchestrator import Orchestrator
        
        orch = Orchestrator(inference_engine=None)
        result = orch.process_goal("Write a hello world program")
        
        assert result.goal == "Write a hello world program"
        assert result.task_graph is not None
        assert result.total_time_seconds >= 0

    def test_parse_task_plan_valid_json(self):
        from pillar3_orchestrator.orchestrator import Orchestrator
        
        orch = Orchestrator()
        json_response = '''[
            {"id": "T1", "description": "Research", "agent_role": "Researcher", "required_tools": ["web_search"], "dependencies": []},
            {"id": "T2", "description": "Write", "agent_role": "Writer", "required_tools": [], "dependencies": ["T1"]}
        ]'''
        
        graph = orch._parse_task_plan(json_response)
        tasks = graph.get_all_tasks()
        assert len(tasks) == 2

    def test_parse_task_plan_invalid_json(self):
        from pillar3_orchestrator.orchestrator import Orchestrator
        
        orch = Orchestrator()
        graph = orch._parse_task_plan("This is not valid JSON at all")
        # Should fallback to single task
        tasks = graph.get_all_tasks()
        assert len(tasks) == 1


# ============================================================================
# Tool Registry Tests
# ============================================================================

class TestToolRegistry:
    """Test the tool registry and built-in tools."""

    def test_file_read_tool(self, tmp_path):
        from tools.file_ops import FileReadTool
        
        # Create a test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello, StoicLM!")
        
        tool = FileReadTool()
        result = tool.execute(str(test_file))
        assert "Hello, StoicLM!" in result

    def test_file_read_missing(self):
        from tools.file_ops import FileReadTool
        tool = FileReadTool()
        result = tool.execute("/nonexistent/path/file.txt")
        assert "[Error]" in result

    def test_file_write_tool(self, tmp_path):
        from tools.file_ops import FileWriteTool
        
        tool = FileWriteTool()
        target = str(tmp_path / "output.txt")
        result = tool.execute({"path": target, "content": "Written by StoicLM"})
        assert "[Success]" in result
        assert Path(target).read_text() == "Written by StoicLM"

    def test_python_execute_tool(self):
        from tools.file_ops import PythonExecuteTool
        
        tool = PythonExecuteTool()
        result = tool.execute({"code": "print(2 + 2)"})
        assert "4" in result

    def test_python_execute_error(self):
        from tools.file_ops import PythonExecuteTool
        
        tool = PythonExecuteTool()
        result = tool.execute({"code": "raise ValueError('test')"})
        assert "ValueError" in result or "Error" in result

    def test_registry_singleton(self):
        from tools.tool_registry import ToolRegistry
        
        r1 = ToolRegistry()
        r2 = ToolRegistry()
        assert r1 is r2, "Registry should be a singleton"
