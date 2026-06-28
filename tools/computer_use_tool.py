"""
StoicLM — Computer Use Tool (Full OS Control)
================================================
Gives StoicLM the ability to control the user's operating system like a human:
    - Move the mouse to coordinates
    - Click (left, right, double)
    - Type text on the keyboard
    - Press hotkeys (Ctrl+C, Alt+Tab, etc.)
    - Take screenshots (delegates to VisionTool)
    - Scroll up/down

Combined with the VisionTool, this creates a full "Computer Use" agent loop:
    1. VisionTool captures a screenshot
    2. The LLM analyzes the screenshot and decides what to click/type
    3. ComputerUseTool executes the action
    4. Repeat until the goal is achieved

Safety:
    - A 0.5s delay is added before every action so the user can observe
    - The FAILSAFE is enabled: moving the mouse to the top-left corner
      (0, 0) will immediately abort all actions via pyautogui.FailSafeException

Dependencies:
    pip install pyautogui
"""

from __future__ import annotations

import json
import time
from typing import Any

from tools.tool_registry import Tool


class ComputerUseTool(Tool):
    """
    Executes OS-level actions: mouse movement, clicking, typing, hotkeys, scrolling.
    """

    @property
    def name(self) -> str:
        return "computer_use"

    @property
    def description(self) -> str:
        return (
            "Control the user's computer like a human. "
            "Actions: move_mouse, click, double_click, right_click, type_text, hotkey, scroll. "
            "Input: dict with 'action' key and action-specific parameters. "
            "Example: {\"action\": \"click\", \"x\": 500, \"y\": 300} "
            "Example: {\"action\": \"type_text\", \"text\": \"Hello world\"} "
            "Example: {\"action\": \"hotkey\", \"keys\": [\"ctrl\", \"s\"]} "
            "Example: {\"action\": \"scroll\", \"clicks\": -3} (negative = down) "
            "IMPORTANT: Always use vision_screen_capture first to see the screen, "
            "then decide coordinates before acting."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["move_mouse", "click", "double_click", "right_click", "type_text", "hotkey", "scroll"],
                    "description": "The OS action to perform"
                },
                "x": {
                    "type": "integer",
                    "description": "X coordinate for mouse actions"
                },
                "y": {
                    "type": "integer",
                    "description": "Y coordinate for mouse actions"
                },
                "text": {
                    "type": "string",
                    "description": "Text to type (for type_text action)"
                },
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keys for hotkey action (e.g. ['ctrl', 'c'])"
                },
                "clicks": {
                    "type": "integer",
                    "description": "Number of scroll clicks (negative = down, positive = up)"
                },
            },
            "required": ["action"],
        }

    def execute(self, input_data: Any) -> str:
        """Execute an OS-level action."""
        try:
            import pyautogui
        except ImportError:
            return "[Error] pyautogui is not installed. Run: pip install pyautogui"

        # Ensure failsafe is on (move mouse to 0,0 to abort)
        pyautogui.FAILSAFE = True
        # Add a small pause before every action for safety/observability
        pyautogui.PAUSE = 0.5

        # Parse input
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError:
                return "[Error] Input must be a JSON dict with 'action' key."

        if not isinstance(input_data, dict):
            return "[Error] Input must be a dict with 'action' key."

        action = input_data.get("action", "").lower()

        try:
            if action == "move_mouse":
                x = input_data.get("x", 0)
                y = input_data.get("y", 0)
                pyautogui.moveTo(x, y, duration=0.3)
                return f"[Success] Mouse moved to ({x}, {y})"

            elif action == "click":
                x = input_data.get("x")
                y = input_data.get("y")
                if x is not None and y is not None:
                    pyautogui.click(x, y)
                    return f"[Success] Clicked at ({x}, {y})"
                else:
                    pyautogui.click()
                    return "[Success] Clicked at current position"

            elif action == "double_click":
                x = input_data.get("x")
                y = input_data.get("y")
                if x is not None and y is not None:
                    pyautogui.doubleClick(x, y)
                    return f"[Success] Double-clicked at ({x}, {y})"
                else:
                    pyautogui.doubleClick()
                    return "[Success] Double-clicked at current position"

            elif action == "right_click":
                x = input_data.get("x")
                y = input_data.get("y")
                if x is not None and y is not None:
                    pyautogui.rightClick(x, y)
                    return f"[Success] Right-clicked at ({x}, {y})"
                else:
                    pyautogui.rightClick()
                    return "[Success] Right-clicked at current position"

            elif action == "type_text":
                text = input_data.get("text", "")
                if not text:
                    return "[Error] No 'text' provided for type_text action."
                pyautogui.typewrite(text, interval=0.03) if text.isascii() else pyautogui.write(text)
                return f"[Success] Typed: '{text[:50]}{'...' if len(text) > 50 else ''}'"

            elif action == "hotkey":
                keys = input_data.get("keys", [])
                if not keys:
                    return "[Error] No 'keys' provided for hotkey action."
                pyautogui.hotkey(*keys)
                return f"[Success] Pressed hotkey: {' + '.join(keys)}"

            elif action == "scroll":
                clicks = input_data.get("clicks", -3)
                x = input_data.get("x")
                y = input_data.get("y")
                if x is not None and y is not None:
                    pyautogui.scroll(clicks, x=x, y=y)
                else:
                    pyautogui.scroll(clicks)
                direction = "up" if clicks > 0 else "down"
                return f"[Success] Scrolled {direction} by {abs(clicks)} clicks"

            else:
                return f"[Error] Unknown action: '{action}'. Valid: move_mouse, click, double_click, right_click, type_text, hotkey, scroll"

        except pyautogui.FailSafeException:
            return "[ABORT] Failsafe triggered — mouse moved to corner (0, 0). All actions stopped."
        except Exception as e:
            return f"[Error] Action '{action}' failed: {e}"
