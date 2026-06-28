"""
StoicLM — Memory Engine (Top-Level Orchestrator)
===================================================
Unifies the Static Profile and Chat Timeline into a single interface.
This is the memory system's public API — all other components interact
with memory through this class.

Responsibilities:
    - Ingest messages and extract facts automatically
    - Query context for system prompt injection
    - Manage sessions (start, end, summarize)
    - Route recall queries ("What did we talk about?")
    - Apply memory decay to stale entries

Usage:
    from pillar2_memory.memory_engine import MemoryManager

    memory = MemoryManager(config)
    memory.start_session()
    memory.ingest_message("user", "I just switched to Neovim")
    context = memory.get_context_for_prompt()
"""

from __future__ import annotations

import re
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import StoicConfig, MemoryConfig, get_config
from pillar2_memory.static_profile import StaticProfile
from pillar2_memory.chat_timeline import ChatTimeline
from pillar2_memory.cross_chat_router import CrossChatRouter
from pillar2_memory.graph_memory import GraphMemory


class MemoryManager:
    """
    Top-level orchestrator for the StoicLM memory system.
    
    Combines:
        - StaticProfile: Stable user facts (tech stack, preferences)
        - ChatTimeline: Session history with semantic search
        - CrossChatRouter: New-session context injection
        - GraphMemory: The Mind Palace for multi-hop semantic reasoning
    
    Args:
        config: StoicConfig (uses the memory section)
        inference_engine: Optional InferenceEngine for summarization
    """

    def __init__(
        self,
        config: Optional[StoicConfig] = None,
        inference_engine=None,
    ):
        self.config = config or get_config()
        mem_cfg = self.config.memory

        # ── Initialize storage backends ─────────────────────────────────
        self.profile = StaticProfile(mem_cfg.sqlite_db_path)
        self.timeline = ChatTimeline(
            sqlite_path=mem_cfg.sqlite_db_path,
            chroma_path=mem_cfg.chroma_db_path,
            embedding_model=mem_cfg.embedding_model,
        )
        self.graph = GraphMemory(
            engine=inference_engine,
            storage_path=mem_cfg.sqlite_db_path.replace("stoic.db", "mind_palace.json")
        )
        self.router = CrossChatRouter(
            timeline=self.timeline,
            profile=self.profile,
            inference_engine=inference_engine,
            config=mem_cfg,
        )

        # Current session state
        self._current_session_id: Optional[str] = None
        self._message_buffer: list[dict] = []

    # ── Session Lifecycle ───────────────────────────────────────────────

    def start_session(self, title: str = "") -> str:
        """
        Start a new chat session.
        
        Returns:
            Session ID
        """
        self._current_session_id = self.timeline.start_session(title)
        self._message_buffer = []
        return self._current_session_id

    def end_session(self) -> None:
        """
        End the current session, generate a summary, and store it.
        """
        if self._current_session_id is None:
            return

        # Generate summary
        summary = self.router.generate_session_summary(self._current_session_id)
        
        # Extract permanent facts about the user
        self.extract_facts(self._current_session_id)
        
        # Auto-generate title from first user message
        title = ""
        if self._message_buffer:
            first_user = next(
                (m for m in self._message_buffer if m["role"] == "user"),
                None
            )
            if first_user:
                # Take first 60 chars of first user message as title
                title = first_user["content"][:60].strip()
                if len(first_user["content"]) > 60:
                    title += "..."

        self.timeline.end_session(self._current_session_id, summary=summary)

        # Update session title
        if title:
            with self.timeline._connect() as conn:
                conn.execute(
                    "UPDATE sessions SET title = ? WHERE id = ?",
                    (title, self._current_session_id)
                )

        self._current_session_id = None
        self._message_buffer = []

    @property
    def current_session_id(self) -> Optional[str]:
        """Get the current active session ID."""
        return self._current_session_id

    def extract_facts(self, session_id: str) -> None:
        """Extract factual statements about the user from a session and store them."""
        if not self.router.engine:
            return

        with self.timeline._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY timestamp ASC LIMIT 20",
                (session_id,)
            ).fetchall()
            
        if not rows:
            return
            
        chat_log = ""
        for r in rows:
            chat_log += f"{r['role'].capitalize()}: {r['content']}\n"
            
        prompt = f"""Extract 1-3 permanent, factual statements about the user from this conversation. 
Only extract facts about the user's identity, preferences, ongoing projects, or environment.
Ignore temporary states (e.g. "user is tired") and focus on permanent facts (e.g. "user is a Python developer").

CONVERSATION:
{chat_log}

OUTPUT FORMAT (JSON array of strings):
["Fact 1", "Fact 2"]

If no facts are present, output an empty array [].
Output ONLY the JSON array."""
        
        response = self.router.engine.generate(
            prompt,
            max_new_tokens=256,
            temperature=0.1
        )
        
        import json
        try:
            start = response.find("[")
            end = response.rfind("]") + 1
            if start >= 0 and end > start:
                facts = json.loads(response[start:end])
                for fact in facts:
                    if isinstance(fact, str) and len(fact) > 5:
                        self.timeline.add_fact(fact.strip())
                        print(f"\n[Memory] Extracted permanent fact: {fact.strip()}")
        except Exception as e:
            pass

    # ── Message Ingestion ───────────────────────────────────────────────

    def ingest_message(self, role: str, content: str) -> str:
        """
        Ingest a message into the memory system.
        
        This:
        1. Stores the message in the timeline
        2. Indexes it for semantic search
        3. Attempts to extract profile-worthy facts
        
        Args:
            role: "user" or "assistant"
            content: Message text
        
        Returns:
            Message ID
        """
        if self._current_session_id is None:
            self.start_session()

        # Store in timeline
        msg_id = self.timeline.add_message(
            self._current_session_id, role, content
        )

        # Buffer for session summary
        self._message_buffer.append({
            "role": role,
            "content": content,
            "id": msg_id,
        })

        # Extract facts from user messages
        if role == "user":
            self._extract_facts(content, msg_id)
            
            # Phase 7: Extract Mind Palace entities/relations via LLM
            if self.router.engine:
                # Fire and forget graph extraction
                import threading
                threading.Thread(
                    target=self.graph.extract_and_store,
                    args=(content,),
                    daemon=True
                ).start()

        return msg_id

    def _extract_facts(self, content: str, message_id: str) -> None:
        """
        Extract profile-worthy facts from user messages using pattern matching.
        
        This is a lightweight, rule-based extractor. For production, you'd
        supplement this with LLM-based extraction.
        
        Patterns detected:
            - "I use X" / "I'm using X" / "I switched to X"
            - "My name is X" / "I'm X" / "Call me X"
            - "I work at X" / "I'm a X (role)"
            - "I prefer X" / "I like X over Y"
        """
        # ── Tech stack patterns ─────────────────────────────────────────
        tech_patterns = [
            (r"(?i)I(?:'m| am) (?:now )?using (\w[\w\s.+-]*\w)", "current_tool"),
            (r"(?i)I (?:just )?switched (?:from \w+ )?to (\w[\w\s.+-]*\w)", "switched_to"),
            (r"(?i)I use (\w[\w\s.+-]*\w) (?:for|as|in)", "uses"),
            (r"(?i)my (?:main |primary )?(?:language|framework|editor|IDE|stack) is (\w[\w\s.+-]*\w)", "primary_tool"),
        ]

        for pattern, fact_type in tech_patterns:
            match = re.search(pattern, content)
            if match:
                value = match.group(1).strip()
                key = f"tech_{fact_type}_{value.lower().replace(' ', '_')}"
                
                # Check for conflict
                existing = self.profile.get_fact(key)
                if existing and existing["value"] != value:
                    self.timeline.resolve_conflict(
                        key=key,
                        old_value=existing["value"],
                        new_value=value,
                        old_timestamp=existing["updated_at"],
                        new_timestamp="now",
                        source_message_id=message_id,
                    )

                self.profile.update_fact(key, value, "tech_stack")

        # ── Identity patterns ───────────────────────────────────────────
        identity_patterns = [
            (r"(?i)my name is (\w[\w\s]*\w)", "name"),
            (r"(?i)(?:call me|I'm|I am) (\w+)(?:\s|$|,|\.)", "name"),
            (r"(?i)I (?:work|am working) at (\w[\w\s&.]*\w)", "company"),
            (r"(?i)I(?:'m| am) an? (\w[\w\s]*(?:developer|engineer|designer|scientist|manager|analyst|architect))", "role"),
        ]

        for pattern, key in identity_patterns:
            match = re.search(pattern, content)
            if match:
                value = match.group(1).strip()
                if len(value) > 1:  # Avoid single-char matches
                    self.profile.update_fact(key, value, "identity")

        # ── Preference patterns ─────────────────────────────────────────
        pref_patterns = [
            (r"(?i)I prefer (\w[\w\s]*\w) over (\w[\w\s]*\w)", "preference"),
            (r"(?i)I (?:really )?(?:like|love|enjoy) (\w[\w\s]*\w)", "likes"),
        ]

        for pattern, fact_type in pref_patterns:
            match = re.search(pattern, content)
            if match:
                value = match.group(1).strip()
                key = f"pref_{value.lower().replace(' ', '_')}"
                self.profile.update_fact(key, value, "preferences")

    # ── Context Retrieval ───────────────────────────────────────────────

    def get_context_for_prompt(self) -> str:
        """
        Build the complete memory context for injection into the system prompt.
        
        This is the main entry point called during new session initialization.
        
        Returns:
            Formatted context string (may be empty if no memory exists)
        """
        return self.router.build_new_session_context()

    def handle_user_message(self, message: str) -> Optional[str]:
        """
        Check if the user's message is a recall query and handle it.
        
        Args:
            message: User's message text
        
        Returns:
            Recall response if detected, None otherwise
        """
        return self.router.handle_recall_query(message)

    def search_memory(self, query: str, n_results: int = 5) -> list[dict]:
        """
        Semantic search across all stored conversations.
        
        Args:
            query: Natural language search query
            n_results: Max results
        
        Returns:
            List of relevant memory entries
        """
        return self.timeline.search(query, n_results=n_results)

    # ── Profile Management ──────────────────────────────────────────────

    def update_profile(self, key: str, value: str, category: str = "preferences") -> None:
        """Manually update a profile fact."""
        self.profile.update_fact(key, value, category)

    def get_profile(self) -> dict:
        """Get the full user profile."""
        return self.profile.get_full_profile()

    # ── Diagnostics ─────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Get comprehensive memory system statistics."""
        timeline_stats = self.timeline.get_stats()
        return {
            **timeline_stats,
            "profile_facts": self.profile.count(),
            "current_session_active": self._current_session_id is not None,
            "current_session_id": self._current_session_id,
            "buffered_messages": len(self._message_buffer),
        }
