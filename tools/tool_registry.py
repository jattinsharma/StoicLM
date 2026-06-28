"""
StoicLM — Tool Registry
=========================
Provides a pluggable tool system for worker agents. Tools are registered
with the registry and can be discovered and dispatched by the orchestrator.

Architecture:
    - Tool: Abstract base class — all tools implement `execute()`
    - ToolRegistry: Singleton that manages tool discovery and dispatch
    - Tools auto-register when the module is imported

Usage:
    from tools.tool_registry import ToolRegistry

    registry = ToolRegistry()
    registry.register_defaults()

    tool = registry.get_tool("web_search")
    result = tool.execute({"query": "Python best practices 2026"})
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional


class Tool(ABC):
    """
    Abstract base class for all StoicLM tools.
    
    Every tool must define:
        - name: Unique identifier
        - description: What the tool does (shown to the LLM)
        - parameters_schema: JSON-like schema of expected inputs
        - execute(): The actual implementation
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description for the LLM."""
        ...

    @property
    def parameters_schema(self) -> dict:
        """JSON schema for expected input parameters."""
        return {}

    @abstractmethod
    def execute(self, input_data: Any) -> str:
        """
        Execute the tool with the given input.
        
        Args:
            input_data: Tool-specific input (string, dict, or JSON)
        
        Returns:
            String result
        """
        ...


class ToolRegistry:
    """
    Singleton registry that manages all available tools.
    
    Tools are stored by name and can be looked up by the orchestrator
    when spawning worker agents.
    """

    _instance: Optional["ToolRegistry"] = None

    def __new__(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools = {}
            cls._instance._initialized = False
        return cls._instance

    def register(self, tool: Tool) -> None:
        """Register a tool with the registry."""
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict]:
        """List all registered tools with their descriptions."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters_schema,
            }
            for tool in self._tools.values()
        ]

    def get_tools_for_task(self, tool_names: list[str]) -> list[Tool]:
        """Get multiple tools by name, filtering out missing ones."""
        return [
            self._tools[name] for name in tool_names
            if name in self._tools
        ]

    def register_defaults(self) -> None:
        """Register all built-in tools."""
        if self._initialized:
            return

        from tools.web_search import WebSearchTool
        from tools.file_ops import FileReadTool, FileWriteTool, PythonExecuteTool
        from tools.browser_tool import WebBrowseTool
        from tools.vision_tool import VisionTool
        from tools.message_tools import SendMessageTool
        from tools.computer_use_tool import ComputerUseTool

        self.register(WebSearchTool())
        self.register(WebBrowseTool())
        self.register(FileReadTool())
        self.register(FileWriteTool())
        self.register(PythonExecuteTool())
        self.register(VisionTool())
        self.register(SendMessageTool())
        self.register(ComputerUseTool())

        # Auto-discover any dynamically created tools
        self.auto_discover()

        self._initialized = True

    def auto_discover(self) -> None:
        """
        Scan the tools/ directory for any .py files that haven't been
        registered yet and attempt to load them. This supports the
        Recursive Self-Improvement engine: any tool StoicLM writes
        for itself will be picked up automatically on next startup.
        """
        import importlib
        import inspect

        tools_dir = Path(__file__).parent
        skip_files = {
            "__init__", "tool_registry", "tool_creator",
            "web_search", "file_ops", "browser_tool",
            "vision_tool", "message_tools", "base_tool",
        }

        for py_file in tools_dir.glob("*.py"):
            module_name = py_file.stem
            if module_name in skip_files or module_name.startswith("_"):
                continue

            full_module = f"tools.{module_name}"
            try:
                mod = importlib.import_module(full_module)
                # Find any Tool subclass in the module
                for attr_name in dir(mod):
                    attr = getattr(mod, attr_name)
                    if (
                        inspect.isclass(attr)
                        and issubclass(attr, Tool)
                        and attr is not Tool
                        and attr_name not in [type(t).__name__ for t in self._tools.values()]
                    ):
                        instance = attr()
                        if instance.name not in self._tools:
                            self.register(instance)
                            print(f"[ToolRegistry] Auto-discovered tool: {instance.name}")
            except Exception as e:
                print(f"[ToolRegistry] Skipping {module_name}: {e}")

