"""
StoicLM — Vision Tool
=======================
Captures a screenshot of the user's active screen and returns it as a 
base64-encoded string, allowing multi-modal models to "see".
"""

from __future__ import annotations

import base64
import io
from typing import Any

from tools.tool_registry import Tool


class VisionTool(Tool):
    """
    Takes a screenshot and returns a base64 encoded image.
    """

    @property
    def name(self) -> str:
        return "vision_screen_capture"

    @property
    def description(self) -> str:
        return (
            "Capture a screenshot of the user's current screen to analyze UI, "
            "charts, or errors. "
            "Input: empty dictionary or string."
            "Returns: base64 encoded image string."
        )

    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {},
        }

    def execute(self, input_data: Any) -> str:
        """Capture screenshot and encode to base64."""
        try:
            from PIL import ImageGrab
        except ImportError:
            return "[Error] Pillow package not installed. Run: pip install Pillow"

        try:
            # Capture the entire screen
            screenshot = ImageGrab.grab()
            
            # Resize if too large to save tokens and inference time
            max_size = (1024, 1024)
            screenshot.thumbnail(max_size)

            # Convert to base64
            buffered = io.BytesIO()
            screenshot.save(buffered, format="JPEG", quality=85)
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            return f"__IMAGE_BASE64__:{img_str}"

        except Exception as e:
            return f"[Error] Failed to capture screen: {e}"
