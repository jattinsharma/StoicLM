"""
StoicLM — File Operations Tools
==================================
Provides file read, write, and Python code execution tools for worker agents.

Security: PythonExecuteTool runs code in a sandboxed subprocess with
a timeout to prevent runaway execution.
"""

from __future__ import annotations

import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tools.tool_registry import Tool


class FileReadTool(Tool):
    """Read the contents of a local file."""

    @property
    def name(self) -> str:
        return "file_read"

    @property
    def description(self) -> str:
        return (
            "Read the contents of a file on the local filesystem. "
            "Input: file path string or dict with 'path' key. "
            "Returns: file contents as a string."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative file path to read"
                }
            },
            "required": ["path"],
        }

    def execute(self, input_data: Any) -> str:
        if isinstance(input_data, str):
            filepath = input_data
        elif isinstance(input_data, dict):
            filepath = input_data.get("path", str(input_data))
        else:
            filepath = str(input_data)

        try:
            path = Path(filepath).resolve()
            if not path.exists():
                return f"[Error] File not found: {filepath}"
            if not path.is_file():
                return f"[Error] Path is not a file: {filepath}"
            # Safety: limit file size to 1MB
            if path.stat().st_size > 1_000_000:
                return f"[Error] File too large (>{1_000_000} bytes): {filepath}"

            content = path.read_text(encoding="utf-8", errors="replace")
            return f"## Contents of {path.name}\n```\n{content}\n```"
        except Exception as e:
            return f"[Error] Failed to read file: {e}"


class FileWriteTool(Tool):
    """Write content to a local file."""

    @property
    def name(self) -> str:
        return "file_write"

    @property
    def description(self) -> str:
        return (
            "Write content to a file on the local filesystem. "
            "Creates parent directories if needed. "
            "Input: dict with 'path' and 'content' keys."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to write to"
                },
                "content": {
                    "type": "string",
                    "description": "Content to write"
                }
            },
            "required": ["path", "content"],
        }

    def execute(self, input_data: Any) -> str:
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError:
                return "[Error] Input must be a valid JSON string containing 'file_path' and 'content'."

        if not isinstance(input_data, dict):
            return "[Error] Input must be a dictionary."

        path_str = input_data.get("path")
        content = input_data.get("content")

        if not path_str or content is None:
            return "[Error] 'path' and 'content' are required."

        try:
            # Phase 8: Semantic Time Travel Interceptor
            from pillar2_memory.time_travel import TimeMachine
            TimeMachine().snapshot_before_write(path_str, content, semantic_goal="FileWriteTool modification")
            
            path = Path(path_str).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return f"[Success] Wrote to {path}"
        except Exception as e:
            return f"[Error] Failed to write file: {e}"


class PythonExecuteTool(Tool):
    """
    Execute Python code in a sandboxed subprocess.
    
    Security measures:
        - Runs in a separate subprocess (not in the main process)
        - Hard timeout of 30 seconds
        - Captures stdout and stderr
        - Does NOT have access to the main process's memory or state
    """

    @property
    def name(self) -> str:
        return "python_execute"

    @property
    def description(self) -> str:
        return (
            "Execute Python code and return the output. "
            "Code runs in a sandboxed subprocess with a 30-second timeout. "
            "Input: Python code string or dict with 'code' key."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute"
                },
                "dependencies": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of pip packages to install before running (e.g. ['pandas', 'requests'])"
                }
            },
            "required": ["code"],
        }

    def execute(self, input_data: Any) -> str:
        dependencies = []
        if isinstance(input_data, str):
            code = input_data
        elif isinstance(input_data, dict):
            code = input_data.get("code", str(input_data))
            dependencies = input_data.get("dependencies", [])
        else:
            code = str(input_data)

        # Install dependencies if requested
        if dependencies:
            if isinstance(dependencies, str):
                dependencies = [dependencies]
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q"] + dependencies,
                    check=True,
                    timeout=60,
                    capture_output=True
                )
            except subprocess.CalledProcessError as e:
                return f"[Error] Failed to install dependencies {dependencies}: {e.stderr.decode()}"
            except Exception as e:
                return f"[Error] Failed to install dependencies {dependencies}: {e}"

        try:
            # Write code to a temporary file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                temp_path = f.name

            # Execute in subprocess with timeout
            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=tempfile.gettempdir(),
            )

            # Clean up
            os.unlink(temp_path)

            # Format output
            output_parts = []
            if result.stdout:
                output_parts.append(f"## STDOUT\n```\n{result.stdout.strip()}\n```")
            if result.stderr:
                output_parts.append(f"## STDERR\n```\n{result.stderr.strip()}\n```")
            if result.returncode != 0:
                output_parts.append(f"## Exit Code: {result.returncode}")

            if not output_parts:
                return "[Success] Code executed with no output"

            return "\n\n".join(output_parts)

        except subprocess.TimeoutExpired:
            return "[Error] Code execution timed out (30 second limit)"
        except Exception as e:
            return f"[Error] Failed to execute code: {e}"
