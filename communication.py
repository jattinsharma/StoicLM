"""
Stoic — Agent Communication Bus
===============================
A pub/sub message bus that agents use to communicate with each other.
Structured event passing instead of flat string chains.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from collections import defaultdict
import json


@dataclass
class Event:
    """A single message on the bus."""
    sender: str          # e.g., "review"
    topic: str           # e.g., "findings", "status", "request_help"
    payload: Any         # structured data (dict, list, etc.)
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "topic": self.topic,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }

    def __repr__(self):
        return f"Event({self.sender}→{self.topic}, {len(str(self.payload))}b)"


class MessageBus:
    """
    Central pub/sub message bus for all agents.
    Agents publish events and subscribe to topics.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._messages = defaultdict(list)
            cls._instance._subscribers = defaultdict(list)
            cls._instance._history = []
        return cls._instance

    def publish(self, sender: str, topic: str, payload: Any, metadata: dict = None):
        """Publish an event to a topic."""
        event = Event(sender=sender, topic=topic, payload=payload, metadata=metadata or {})
        self._messages[topic].append(event)
        self._history.append(event)
        for callback in self._subscribers[topic]:
            callback(event)
        return event

    def subscribe(self, topic: str, callback: Callable):
        """Subscribe to a topic. Callback receives Event objects."""
        self._subscribers[topic].append(callback)

    def get_messages(self, topic: str, limit: int = None) -> list[Event]:
        """Get messages on a topic."""
        msgs = self._messages[topic]
        return msgs[-limit:] if limit else msgs

    def get_history(self) -> list[Event]:
        """All events ever published."""
        return self._history

    def clear_topic(self, topic: str):
        """Clear messages on a topic."""
        self._messages[topic].clear()

    def get_status(self, agent_name: str = None) -> list[dict]:
        """Get status events. If agent_name, filter by that sender."""
        status_events = self.get_messages("status")
        if agent_name:
            status_events = [e for e in status_events if e.sender == agent_name]
        return [e.to_dict() for e in status_events]


class AgentChannel:
    """
    Per-agent interface to the MessageBus.
    Each agent gets its own channel with their name baked in.
    """

    def __init__(self, agent_name: str):
        self.name = agent_name
        self.bus = MessageBus()

    def publish(self, topic: str, payload: Any, metadata: dict = None):
        """Publish an event to the bus."""
        return self.bus.publish(self.name, topic, payload, metadata)

    def subscribe(self, topic: str, callback: Callable):
        """Subscribe to a topic."""
        self.bus.subscribe(topic, callback)

    def get_messages(self, topic: str, limit: int = None) -> list[Event]:
        """Get messages from a topic."""
        return self.bus.get_messages(topic, limit)

    def status(self, status_str: str, data: dict = None):
        """Publish a status update."""
        self.bus.publish(self.name, "status", {
            "text": status_str,
            "data": data or {},
        })
