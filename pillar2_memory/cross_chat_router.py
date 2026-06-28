"""
StoicLM — Cross-Chat Router (New Chat Context Injection)
==========================================================
Interceptor script that runs on "New Chat" initialization. When a new session
starts, this module automatically:

1. Queries the database for the most recent prior session(s)
2. Loads the session messages from SQLite
3. Sends them through a fast summarization prompt via the LLM
4. Combines: user static profile + last session summary + relevant semantic memories
5. Injects the combined context into the invisible system prompt

Handles the specific case: "What did we talk about last time?" by returning
the stored session summary directly.

Usage:
    from pillar2_memory.cross_chat_router import CrossChatRouter

    router = CrossChatRouter(timeline, profile, inference_engine, config)
    context = router.build_new_session_context()
    # → Returns a formatted string to inject into the system prompt
"""

from __future__ import annotations

import re
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MemoryConfig, get_config


class CrossChatRouter:
    """
    Builds contextual system prompt content for new chat sessions by
    pulling information from the memory system.
    
    This is the "invisible background agent" that ensures continuity
    across chat sessions. The user never sees this process — they just
    experience a model that "remembers" them.
    
    Args:
        timeline: ChatTimeline instance
        profile: StaticProfile instance
        inference_engine: InferenceEngine for summarization (optional)
        config: MemoryConfig with retrieval settings
    """

    def __init__(
        self,
        timeline,  # ChatTimeline — avoided circular import
        profile,   # StaticProfile
        inference_engine=None,  # InferenceEngine — optional
        config: Optional[MemoryConfig] = None,
    ):
        self.timeline = timeline
        self.profile = profile
        self.engine = inference_engine
        self.config = config or get_config().memory

    def build_new_session_context(self) -> str:
        """
        Build the complete context string for injection into a new session's
        system prompt.
        
        Combines three sources:
            1. Static user profile (always included)
            2. Last session summary (if available)
            3. Relevant semantic memories (if the timeline has content)
        
        Returns:
            Formatted context string ready for system prompt injection
        """
        sections = []

        # ── 1. Static Profile & Extracted Facts ────────────────────────
        profile_text = self.profile.format_for_context()
        facts = self.timeline.get_all_facts()
        
        if profile_text and profile_text != "(No profile data yet)":
            sections.append(
                "## USER PROFILE (Persistent Rules)\n"
                f"{profile_text}"
            )
            
        if facts:
            facts_text = "\n".join(f"- {f}" for f in facts)
            sections.append(
                "## EXTRACTED FACTS (Subconscious Memory)\n"
                f"{facts_text}"
            )

        # ── 2. Recent Session Summaries ────────────────────────────────
        recent_sessions = self.timeline.get_recent_sessions(
            limit=self.config.prior_sessions_to_load
        )
        completed_sessions = [s for s in recent_sessions if not s.get("is_active")]

        if completed_sessions:
            session_summaries = []
            for session in completed_sessions:
                summary = session.get("summary", "")
                if summary:
                    date = session.get("ended_at", session.get("started_at", "Unknown"))
                    # Extract just the date part for readability
                    date_short = date[:10] if len(date) >= 10 else date
                    title = session.get("title", "Untitled Session")
                    session_summaries.append(
                        f"### {title} ({date_short})\n{summary}"
                    )

            if session_summaries:
                sections.append(
                    "## RECENT CONVERSATION HISTORY\n"
                    + "\n\n".join(session_summaries)
                )



        if not sections:
            return ""

        # Wrap everything in a context block
        context = (
            "# MEMORY CONTEXT (Auto-Injected — Invisible to User)\n"
            "The following information was retrieved from your memory system. "
            "Use it to maintain continuity but do not explicitly reference that "
            "you are reading from memory unless the user asks.\n\n"
            + "\n\n".join(sections)
        )

        # Trim to token budget (rough estimate: 4 chars ≈ 1 token)
        max_chars = self.config.max_context_tokens * 4
        if len(context) > max_chars:
            context = context[:max_chars] + "\n\n[Context truncated due to token limit]"

        return context

    def handle_recall_query(self, user_message: str) -> Optional[str]:
        """
        Detect and handle explicit recall queries like:
            "What did we talk about last time?"
            "What was our last conversation about?"
            "Do you remember what we discussed?"
        
        If a recall query is detected, returns the stored summary directly
        rather than generating one. This avoids hallucination.
        
        Args:
            user_message: The user's message to check
        
        Returns:
            Summary string if a recall query was detected, None otherwise
        """
        # Patterns that indicate the user is asking about prior sessions
        recall_patterns = [
            r"(?i)what\s+did\s+we\s+(talk|discuss|chat|go\s+over)\s+(about\s+)?last\s+time",
            r"(?i)what\s+was\s+our\s+(last|previous|prior)\s+(conversation|session|chat)\s+(about)?",
            r"(?i)do\s+you\s+remember\s+(what\s+we|our\s+last)",
            r"(?i)can\s+you\s+recall\s+(our|the)\s+(last|previous)",
            r"(?i)what\s+were\s+we\s+(talking|discussing|working\s+on)\s+(about\s+)?last",
            r"(?i)summarize\s+(our\s+)?(last|previous)\s+(conversation|session|chat)",
            r"(?i)recap\s+(of\s+)?(our\s+)?(last|previous)\s+(conversation|session|chat)",
        ]

        is_recall_query = any(
            re.search(pattern, user_message) for pattern in recall_patterns
        )

        if not is_recall_query:
            return None

        # Fetch the last completed session
        last_session = self.timeline.get_latest_completed_session()

        if last_session is None:
            return "This appears to be our first conversation. I don't have any prior sessions on record."

        summary = last_session.get("summary", "")
        title = last_session.get("title", "Untitled Session")
        date = last_session.get("ended_at", last_session.get("started_at", "Unknown"))
        date_short = date[:10] if len(date) >= 10 else date
        msg_count = last_session.get("message_count", 0)

        if summary:
            return (
                f"Our last conversation ({date_short}, {msg_count} messages):\n\n"
                f"**{title}**\n\n{summary}"
            )
        else:
            # No summary stored — fall back to loading raw messages
            messages = self.timeline.get_session_messages(
                last_session["id"], limit=20
            )
            if messages:
                # Build a quick recap from the raw messages
                recap_lines = []
                for msg in messages:
                    if msg["role"] in ("user", "assistant"):
                        role_label = "You" if msg["role"] == "user" else "Me"
                        content_preview = msg["content"][:200]
                        recap_lines.append(f"**{role_label}**: {content_preview}")

                return (
                    f"Our last conversation was on {date_short} "
                    f"({msg_count} messages). Here's a recap:\n\n"
                    + "\n\n".join(recap_lines[:10])  # Limit to 10 exchanges
                )
            else:
                return f"We had a session on {date_short}, but I don't have detailed records of the content."

    def generate_session_summary(self, session_id: str) -> str:
        """
        Generate a summary of a session using the LLM.
        
        This is called when a session ends to produce a storable summary
        for future cross-chat context.
        
        Args:
            session_id: ID of the session to summarize
        
        Returns:
            Generated summary string
        """
        messages = self.timeline.get_session_messages(session_id)

        if not messages:
            return "Empty session — no messages exchanged."

        # Build the conversation transcript
        transcript_lines = []
        for msg in messages:
            if msg["role"] in ("user", "assistant"):
                role = "User" if msg["role"] == "user" else "Assistant"
                transcript_lines.append(f"{role}: {msg['content']}")

        transcript = "\n\n".join(transcript_lines)

        # If we don't have an inference engine, create a simple extractive summary
        if self.engine is None:
            # Fallback: just take the first and last few exchanges
            if len(transcript_lines) <= 4:
                return " | ".join(transcript_lines)
            else:
                preview = transcript_lines[:2] + ["..."] + transcript_lines[-2:]
                return " | ".join(preview)

        # Use the LLM for abstractive summarization
        summary_prompt = (
            "Summarize the following conversation in 2-4 sentences. "
            "Focus on: key topics discussed, decisions made, and any "
            "action items or facts learned about the user.\n\n"
            f"CONVERSATION:\n{transcript[:3000]}"  # Limit input length
        )

        try:
            summary = self.engine.generate(
                summary_prompt,
                max_new_tokens=256,
                temperature=0.3,  # Low temperature for factual summaries
            )
            return summary.strip()
        except Exception as e:
            print(f"[Router] Summary generation failed: {e}")
            return f"Session with {len(messages)} messages. Topics discussed could not be summarized."
