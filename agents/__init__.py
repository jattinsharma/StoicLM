# Stoic Agents — Specialized AI workers for end-to-end project execution

from .base import StoicAgent, AgentResult
from .idea_agent import IdeaAgent
from .code_agent import CodeAgent
from .review_agent import ReviewAgent
from .debug_agent import DebugAgent
from .design_agent import DesignAgent

__all__ = ["StoicAgent", "AgentResult", "IdeaAgent", "CodeAgent", "ReviewAgent", "DebugAgent", "DesignAgent"]
