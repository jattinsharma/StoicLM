import json
from tools.tool_registry import Tool
from pillar3_orchestrator.message_bus import MessageBus

class SendMessageTool(Tool):
    """Tool for sending messages to other agents via the pub/sub message bus."""
    
    name = "send_message"
    description = (
        "Send a real-time message to another worker agent running in parallel. "
        "Useful for coordinating tasks, sharing API keys, or notifying other agents that a dependency is met."
    )
    parameters = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "The topic or agent role to send to (e.g., 'frontend', 'database', 'global')"
            },
            "message": {
                "type": "string",
                "description": "The message content"
            }
        },
        "required": ["topic", "message"]
    }

    def execute(self, topic: str, message: str) -> str:
        try:
            bus = MessageBus()
            bus.publish(topic, message, sender="WorkerAgent")
            return f"Message sent to '{topic}' successfully."
        except Exception as e:
            return f"Error sending message: {e}"
