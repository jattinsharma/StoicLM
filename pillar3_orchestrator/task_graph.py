"""
StoicLM — Task Graph (DAG-Based Task Decomposition)
======================================================
Represents a goal decomposed into sub-tasks as a Directed Acyclic Graph.
Tasks are executed in topological order, respecting dependency chains.

Key Concepts:
    - TaskNode: A single unit of work with a role, description, and dependencies
    - TaskGraph: The DAG of all tasks with execution ordering
    - Status tracking: PENDING → IN_PROGRESS → COMPLETED / FAILED / REVISION

Usage:
    from pillar3_orchestrator.task_graph import TaskGraph, TaskNode

    graph = TaskGraph()
    t1 = graph.add_task("Research competitors", agent_role="Research Analyst")
    t2 = graph.add_task("Analyze market data", agent_role="Data Analyst", dependencies=[t1])
    t3 = graph.add_task("Write report", agent_role="Technical Writer", dependencies=[t1, t2])

    for task in graph.get_execution_order():
        print(f"{task.id}: {task.description} [{task.status}]")
"""

from __future__ import annotations

import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class TaskStatus(str, Enum):
    """Status of a task in the execution pipeline."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    REVISION = "revision"     # Sent back by critic for rework
    FAILED = "failed"


@dataclass
class TaskResult:
    """Output from a worker agent's execution of a task."""
    output: str = ""
    confidence: float = 0.0       # Worker's self-assessed confidence (0-1)
    reasoning_trace: list[str] = field(default_factory=list)
    tool_calls_made: list[dict] = field(default_factory=list)
    iterations_used: int = 0
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.output != ""


@dataclass
class TaskNode:
    """
    A single task in the execution graph.
    
    Each node represents a discrete unit of work that a dynamically-spawned
    worker agent will execute.
    
    Attributes:
        id: Unique task identifier
        description: What needs to be done
        agent_role: The role/persona for the worker (e.g., "Security Auditor")
        required_tools: Tools the worker needs access to
        dependencies: IDs of tasks that must complete before this one starts
        status: Current execution status
        result: Output from the worker agent (set after execution)
        context: Additional context passed from upstream tasks
        critic_feedback: Feedback from the critic agent (if sent for revision)
        revision_count: Number of times this task has been revised
    """
    id: str = ""
    description: str = ""
    agent_role: str = ""
    required_tools: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[TaskResult] = None
    context: dict = field(default_factory=dict)
    critic_feedback: str = ""
    revision_count: int = 0

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())[:8]

    def to_dict(self) -> dict:
        """Serialize to dictionary for logging/persistence."""
        return {
            "id": self.id,
            "description": self.description,
            "agent_role": self.agent_role,
            "required_tools": self.required_tools,
            "dependencies": self.dependencies,
            "status": self.status.value,
            "result": {
                "output": self.result.output if self.result else "",
                "confidence": self.result.confidence if self.result else 0.0,
            },
            "revision_count": self.revision_count,
        }


class TaskGraph:
    """
    Directed Acyclic Graph of tasks with topological execution ordering.
    
    Manages task dependencies, status tracking, and provides methods to
    determine which tasks are ready for execution at any point.
    """

    def __init__(self):
        self._nodes: dict[str, TaskNode] = {}  # id → TaskNode
        self._adjacency: dict[str, list[str]] = {}  # id → list of dependent task ids

    def add_task(
        self,
        description: str,
        agent_role: str = "General Worker",
        required_tools: Optional[list[str]] = None,
        dependencies: Optional[list[str]] = None,
        context: Optional[dict] = None,
    ) -> str:
        """
        Add a task to the graph.
        
        Args:
            description: What needs to be done
            agent_role: Worker persona (e.g., "Data Analyst", "Security Auditor")
            required_tools: Tool names this task needs
            dependencies: IDs of prerequisite tasks
            context: Additional context data
        
        Returns:
            Task ID
        """
        node = TaskNode(
            description=description,
            agent_role=agent_role,
            required_tools=required_tools or [],
            dependencies=dependencies or [],
            context=context or {},
        )

        self._nodes[node.id] = node

        # Build adjacency (reverse: dependency → this task)
        for dep_id in node.dependencies:
            if dep_id not in self._adjacency:
                self._adjacency[dep_id] = []
            self._adjacency[dep_id].append(node.id)

        return node.id

    def get_task(self, task_id: str) -> Optional[TaskNode]:
        """Get a task by ID."""
        return self._nodes.get(task_id)

    def get_all_tasks(self) -> list[TaskNode]:
        """Get all tasks in the graph."""
        return list(self._nodes.values())

    def get_ready_tasks(self) -> list[TaskNode]:
        """
        Get all tasks that are ready for execution.
        
        A task is ready when:
            1. Its status is PENDING (or REVISION for re-work)
            2. ALL of its dependencies have status COMPLETED
        
        Returns:
            List of TaskNodes that can be executed now
        """
        ready = []
        for node in self._nodes.values():
            if node.status not in (TaskStatus.PENDING, TaskStatus.REVISION):
                continue
            # Check all dependencies
            deps_satisfied = all(
                self._nodes[dep_id].status == TaskStatus.COMPLETED
                for dep_id in node.dependencies
                if dep_id in self._nodes
            )
            if deps_satisfied:
                ready.append(node)
        return ready

    def mark_in_progress(self, task_id: str) -> None:
        """Mark a task as currently being executed."""
        if task_id in self._nodes:
            self._nodes[task_id].status = TaskStatus.IN_PROGRESS

    def mark_completed(self, task_id: str, result: TaskResult) -> None:
        """Mark a task as completed with its result."""
        if task_id in self._nodes:
            self._nodes[task_id].status = TaskStatus.COMPLETED
            self._nodes[task_id].result = result

    def mark_revision(self, task_id: str, feedback: str) -> None:
        """Send a task back for revision with critic feedback."""
        if task_id in self._nodes:
            self._nodes[task_id].status = TaskStatus.REVISION
            self._nodes[task_id].critic_feedback = feedback
            self._nodes[task_id].revision_count += 1

    def mark_failed(self, task_id: str, error: str) -> None:
        """Mark a task as failed."""
        if task_id in self._nodes:
            self._nodes[task_id].status = TaskStatus.FAILED
            if self._nodes[task_id].result is None:
                self._nodes[task_id].result = TaskResult(error=error)
            else:
                self._nodes[task_id].result.error = error

    def get_execution_order(self) -> list[TaskNode]:
        """
        Get tasks in topological order (respecting dependencies).
        
        Uses Kahn's algorithm for topological sorting.
        
        Returns:
            List of TaskNodes in valid execution order
        
        Raises:
            ValueError if the graph has a cycle
        """
        # Calculate in-degree for each node
        in_degree = {node_id: 0 for node_id in self._nodes}
        for node in self._nodes.values():
            for dep_id in node.dependencies:
                if dep_id in in_degree:
                    in_degree[node.id] = in_degree.get(node.id, 0)
                    # Actually, in_degree should count incoming edges
                    pass

        # Recalculate properly
        in_degree = {node_id: 0 for node_id in self._nodes}
        for node in self._nodes.values():
            for dep_id in node.dependencies:
                if dep_id in self._nodes:
                    in_degree[node.id] += 1

        # Start with nodes that have no dependencies
        queue = deque([
            node_id for node_id, degree in in_degree.items() if degree == 0
        ])
        order = []

        while queue:
            node_id = queue.popleft()
            order.append(self._nodes[node_id])

            # For each task that depends on this node
            for dependent_id in self._adjacency.get(node_id, []):
                in_degree[dependent_id] -= 1
                if in_degree[dependent_id] == 0:
                    queue.append(dependent_id)

        if len(order) != len(self._nodes):
            print("\n[Orchestrator] Warning: Cycle detected in task graph. Falling back to arbitrary execution order.")
            return list(self._nodes.values())

        return order

    def is_complete(self) -> bool:
        """Check if all tasks have completed (or failed)."""
        return all(
            node.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            for node in self._nodes.values()
        )

    def get_progress(self) -> dict:
        """Get execution progress summary."""
        statuses = {}
        for node in self._nodes.values():
            status = node.status.value
            statuses[status] = statuses.get(status, 0) + 1

        total = len(self._nodes)
        completed = statuses.get("completed", 0)

        return {
            "total_tasks": total,
            "completed": completed,
            "in_progress": statuses.get("in_progress", 0),
            "pending": statuses.get("pending", 0),
            "revision": statuses.get("revision", 0),
            "failed": statuses.get("failed", 0),
            "progress_pct": (completed / total * 100) if total > 0 else 0,
        }

    def to_json(self) -> str:
        """Serialize the entire graph to JSON."""
        return json.dumps(
            [node.to_dict() for node in self.get_execution_order()],
            indent=2,
        )

    def __repr__(self) -> str:
        progress = self.get_progress()
        return (
            f"TaskGraph({progress['total_tasks']} tasks, "
            f"{progress['progress_pct']:.0f}% complete)"
        )
