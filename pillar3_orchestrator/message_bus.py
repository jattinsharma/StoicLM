"""
StoicLM — Agent Message Bus (PubSub)
=====================================
Allows parallel worker agents to communicate with each other in real-time
while executing tasks. This turns the orchestrator from a simple parallel
executor into a true Swarm.

Usage:
    bus = MessageBus()
    bus.subscribe("frontend", lambda msg: print("Frontend received:", msg))
    bus.publish("frontend", "Backend is ready on port 8080")
"""

import queue
import threading
from typing import Callable, Dict, List

class MessageBus:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(MessageBus, cls).__new__(cls)
                cls._instance._init()
        return cls._instance

    def _init(self):
        self.topics: Dict[str, List[Callable[[str], None]]] = {}
        self.message_history: List[dict] = []
        self.lock = threading.Lock()

    def subscribe(self, topic: str, callback: Callable[[str], None]):
        with self.lock:
            if topic not in self.topics:
                self.topics[topic] = []
            self.topics[topic].append(callback)

    def publish(self, topic: str, message: str, sender: str = "System"):
        with self.lock:
            self.message_history.append({"topic": topic, "sender": sender, "message": message})
            if topic in self.topics:
                for callback in self.topics[topic]:
                    # In a fully async system this would be scheduled, 
                    # but simple direct call works for our thread-pool
                    try:
                        callback(message)
                    except Exception as e:
                        print(f"[MessageBus] Error in callback: {e}")

    def get_history(self, topic: str = None) -> List[dict]:
        with self.lock:
            if topic:
                return [m for m in self.message_history if m["topic"] == topic]
            return list(self.message_history)
