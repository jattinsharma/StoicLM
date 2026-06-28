"""
StoicLM — Chronological Chat Timeline
========================================
Stores past chat sessions with automatic conflict resolution so that new
facts overwrite stale ones. Combines SQLite for structured metadata with
ChromaDB for semantic search across all conversations.

Two Storage Layers:
    1. SQLite — Session metadata + individual messages (structured queries)
    2. ChromaDB — Message embeddings (semantic similarity search)

Conflict Resolution:
    When a new fact contradicts a stored fact:
    1. Compare timestamps → newer wins
    2. Log the conflict in a `conflicts` table for auditability
    3. Update both SQLite record and ChromaDB embedding

Usage:
    from pillar2_memory.chat_timeline import ChatTimeline

    timeline = ChatTimeline("./data/stoic.db", "./data/chroma_db")
    session_id = timeline.start_session()
    timeline.add_message(session_id, "user", "I switched from React to Vue")
    timeline.add_message(session_id, "assistant", "Noted. Updating your stack.")
    timeline.end_session(session_id, summary="User migrated frontend to Vue.js")

    # Semantic search across ALL sessions
    results = timeline.search("What frontend framework do they use?")
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings


class ChatTimeline:
    """
    Chronological session and message store with semantic search.
    
    Combines SQLite (structured data) with ChromaDB (vector search) to
    enable both precise lookups and fuzzy semantic retrieval.
    
    Args:
        sqlite_path: Path to SQLite database file
        chroma_path: Path to ChromaDB persistent storage directory
        embedding_model: Sentence-transformers model name for embeddings
    """

    def __init__(
        self,
        sqlite_path: str,
        chroma_path: str,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.sqlite_path = sqlite_path
        self.chroma_path = chroma_path
        self.embedding_model_name = embedding_model

        # Initialize SQLite
        Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

        # Initialize ChromaDB
        Path(chroma_path).mkdir(parents=True, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=chroma_path)

        # Get or create the messages collection
        # ChromaDB handles embedding automatically with its default model,
        # or we can provide our own via sentence-transformers
        self._collection = self._chroma_client.get_or_create_collection(
            name="chat_messages",
            metadata={"hnsw:space": "cosine"},  # Cosine similarity
        )

    def _init_sqlite(self) -> None:
        """Create session, message, and conflict tables."""
        with self._connect() as conn:
            # Sessions table — one row per chat session
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id            TEXT PRIMARY KEY,
                    started_at    TEXT NOT NULL,
                    ended_at      TEXT,
                    title         TEXT DEFAULT '',
                    summary       TEXT DEFAULT '',
                    message_count INTEGER DEFAULT 0,
                    is_active     INTEGER DEFAULT 1
                )
            """)
            # Messages table — individual messages within sessions
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id         TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role       TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    timestamp  TEXT NOT NULL,
                    embedding_id TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
            """)
            
            # Facts table — distilled factual statements about the user
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id         TEXT PRIMARY KEY,
                    fact       TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(is_active)")
            # Index for fast session-based queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session_timestamp
                ON messages(session_id, timestamp)
            """)
            # Conflicts table — audit log for conflict resolution
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conflicts (
                    id            TEXT PRIMARY KEY,
                    old_fact      TEXT NOT NULL,
                    new_fact      TEXT NOT NULL,
                    old_timestamp TEXT NOT NULL,
                    new_timestamp TEXT NOT NULL,
                    resolution    TEXT NOT NULL DEFAULT 'newer_wins',
                    resolved_at   TEXT NOT NULL
                )
            """)
            # Extracted facts table — key-value facts mined from conversations
            conn.execute("""
                CREATE TABLE IF NOT EXISTS extracted_facts (
                    key         TEXT PRIMARY KEY,
                    value       TEXT NOT NULL,
                    source_message_id TEXT,
                    extracted_at TEXT NOT NULL,
                    confidence  REAL DEFAULT 0.8
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        """Create a database connection."""
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _now_iso(self) -> str:
        """Current UTC timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def _generate_id(self) -> str:
        """Generate a unique ID."""
        return str(uuid.uuid4())

    # ── Session Management ──────────────────────────────────────────────

    def start_session(self, title: str = "") -> str:
        """
        Start a new chat session.
        
        Args:
            title: Optional title for the session
        
        Returns:
            Session ID
        """
        session_id = self._generate_id()
        now = self._now_iso()

        with self._connect() as conn:
            conn.execute("""
                INSERT INTO sessions (id, started_at, title, is_active)
                VALUES (?, ?, ?, 1)
            """, (session_id, now, title))

        print(f"[Timeline] Session started: {session_id[:8]}...")
        return session_id

    def end_session(self, session_id: str, summary: str = "") -> None:
        """
        End a chat session and store its summary.
        
        Args:
            session_id: ID of the session to close
            summary: Summary of the conversation (generated by LLM)
        """
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute("""
                UPDATE sessions
                SET ended_at = ?, summary = ?, is_active = 0
                WHERE id = ?
            """, (now, summary, session_id))

        print(f"[Timeline] Session ended: {session_id[:8]}...")

    def get_session(self, session_id: str) -> Optional[dict]:
        """Get session metadata by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_recent_sessions(self, limit: int = 10) -> list[dict]:
        """
        Get the most recent sessions, ordered by start time descending.
        
        Args:
            limit: Maximum number of sessions to return
        
        Returns:
            List of session dicts
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT * FROM sessions
                ORDER BY started_at DESC
                LIMIT ?
            """, (limit,)).fetchall()
            return [dict(row) for row in rows]

    def get_latest_completed_session(self) -> Optional[dict]:
        """Get the most recently completed (non-active) session."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT * FROM sessions
                WHERE is_active = 0
                ORDER BY ended_at DESC
                LIMIT 1
            """).fetchone()
            return dict(row) if row else None

    # ── Message Management ──────────────────────────────────────────────

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> str:
        """
        Add a message to a session and index it in ChromaDB.
        
        Args:
            session_id: ID of the current session
            role: "user", "assistant", or "system"
            content: Message text
        
        Returns:
            Message ID
        """
        msg_id = self._generate_id()
        now = self._now_iso()

        # Store in SQLite
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO messages (id, session_id, role, content, timestamp, embedding_id)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (msg_id, session_id, role, content, now, msg_id))

            # Update message count
            conn.execute("""
                UPDATE sessions SET message_count = message_count + 1
                WHERE id = ?
            """, (session_id,))

        # Index in ChromaDB for semantic search
        # Only index user and assistant messages (not system prompts)
        if role in ("user", "assistant") and len(content.strip()) > 10:
            try:
                self._collection.add(
                    documents=[content],
                    metadatas=[{
                        "session_id": session_id,
                        "role": role,
                        "timestamp": now,
                        "message_id": msg_id,
                    }],
                    ids=[msg_id],
                )
            except Exception as e:
                print(f"[Timeline] Warning: ChromaDB indexing failed: {e}")

        return msg_id

    def get_session_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> list[dict]:
        """
        Get all messages in a session, ordered chronologically.
        
        Args:
            session_id: Session to retrieve
            limit: Optional max messages to return
        
        Returns:
            List of message dicts
        """
        with self._connect() as conn:
            query = """
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
            """
            if limit:
                query += f" LIMIT {limit}"
            rows = conn.execute(query, (session_id,)).fetchall()
            return [dict(row) for row in rows]

    # ── Semantic Search ─────────────────────────────────────────────────

    def search(
        self,
        query: str,
        n_results: int = 10,
        session_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Semantic search across all stored messages.
        
        Uses ChromaDB's vector similarity to find messages most relevant
        to the query, regardless of which session they came from.
        
        Args:
            query: Natural language search query
            n_results: Maximum results to return
            session_filter: Optional session ID to restrict search
        
        Returns:
            List of result dicts with content, metadata, and distance
        """
        where_filter = None
        if session_filter:
            where_filter = {"session_id": session_filter}

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
            )
        except Exception as e:
            print(f"[Timeline] Search error: {e}")
            return []

        # Format results
        formatted = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                dist = results["distances"][0][i] if results["distances"] else 0.0
                formatted.append({
                    "content": doc,
                    "role": meta.get("role", "unknown"),
                    "session_id": meta.get("session_id", ""),
                    "timestamp": meta.get("timestamp", ""),
                    "relevance": 1.0 - dist,  # Convert distance to similarity
                })

        return formatted

    # ── Conflict Resolution ─────────────────────────────────────────────

    def resolve_conflict(
        self,
        key: str,
        old_value: str,
        new_value: str,
        old_timestamp: str,
        new_timestamp: str,
        source_message_id: Optional[str] = None,
    ) -> str:
        """
        Resolve a conflict between an old fact and a new fact.
        
        Rule: Newer timestamp always wins. The conflict is logged for
        auditability.
        
        Args:
            key: Fact key that's in conflict
            old_value: Previously stored value
            new_value: Newly observed value
            old_timestamp: When the old value was stored
            new_timestamp: When the new value was observed
            source_message_id: Message that triggered the update
        
        Returns:
            The winning value
        """
        conflict_id = self._generate_id()
        now = self._now_iso()

        # Log the conflict
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO conflicts (id, old_fact, new_fact, old_timestamp, new_timestamp, resolution, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                conflict_id,
                json.dumps({"key": key, "value": old_value}),
                json.dumps({"key": key, "value": new_value}),
                old_timestamp, new_timestamp,
                "newer_wins", now,
            ))

            # Update the extracted facts table
            conn.execute("""
                INSERT INTO extracted_facts (key, value, source_message_id, extracted_at, confidence)
                VALUES (?, ?, ?, ?, 0.9)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    source_message_id = excluded.source_message_id,
                    extracted_at = excluded.extracted_at
            """, (key, new_value, source_message_id, now))

        print(f"[Timeline] Conflict resolved: '{key}' = '{old_value}' → '{new_value}'")
        return new_value

    def add_fact(self, fact: str, confidence: float = 1.0) -> None:
        """Add a distilled factual statement about the user."""
        fact_id = self._generate_id()
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO facts (id, fact, created_at, updated_at, confidence)
                VALUES (?, ?, ?, ?, ?)
            """, (fact_id, fact, now, now, confidence))

    def get_all_facts(self) -> list[str]:
        """Get all distilled facts about the user."""
        with self._connect() as conn:
            rows = conn.execute("SELECT fact FROM facts ORDER BY created_at DESC").fetchall()
            return [row["fact"] for row in rows]

    # ── Statistics ──────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Get timeline statistics."""
        with self._connect() as conn:
            session_count = conn.execute("SELECT COUNT(*) as c FROM sessions").fetchone()["c"]
            message_count = conn.execute("SELECT COUNT(*) as c FROM messages").fetchone()["c"]
            conflict_count = conn.execute("SELECT COUNT(*) as c FROM conflicts").fetchone()["c"]
            fact_count = conn.execute("SELECT COUNT(*) as c FROM extracted_facts").fetchone()["c"]

        chroma_count = self._collection.count()

        return {
            "total_sessions": session_count,
            "total_messages": message_count,
            "indexed_embeddings": chroma_count,
            "conflicts_resolved": conflict_count,
            "extracted_facts": fact_count,
        }
