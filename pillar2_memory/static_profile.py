"""
StoicLM — Static Profile Store
=================================
Manages stable, long-lived facts about the user: their tech stack preferences,
identity, constraints, and goals. Backed by SQLite for structured queries
and fast key-value lookups.

Design Principles:
    - Facts are key-value pairs with categories and confidence scores
    - Upsert semantics: new facts overwrite old facts on the same key
    - Every mutation is timestamped for auditability
    - Categories enable targeted retrieval (e.g., "give me only tech_stack facts")

Categories:
    identity     — Name, role, location, bio
    preferences  — Communication style, formatting preferences
    tech_stack   — Languages, frameworks, tools, databases
    constraints  — Hardware limits, privacy requirements, team size
    goals        — Current projects, learning objectives, career goals

Usage:
    from pillar2_memory.static_profile import StaticProfile

    profile = StaticProfile("./data/stoic.db")
    profile.update_fact("primary_language", "Python", "tech_stack")
    profile.update_fact("name", "Alex", "identity")

    all_facts = profile.get_full_profile()
    stack = profile.get_by_category("tech_stack")
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class StaticProfile:
    """
    SQLite-backed user profile store for stable, long-lived facts.
    
    Each fact is a key-value pair with:
        - key: Unique identifier (e.g., "primary_language")
        - value: The fact content (e.g., "Python")
        - category: Grouping (identity, preferences, tech_stack, constraints, goals)
        - confidence: How certain we are (0.0–1.0), defaults to 1.0 for explicit facts
        - updated_at: Last modification timestamp (ISO 8601)
    
    Args:
        db_path: Path to the SQLite database file
    """

    VALID_CATEGORIES = {"identity", "preferences", "tech_stack", "constraints", "goals"}

    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create the profile table if it doesn't exist."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS static_profile (
                    key         TEXT PRIMARY KEY,
                    value       TEXT NOT NULL,
                    category    TEXT NOT NULL DEFAULT 'preferences',
                    confidence  REAL NOT NULL DEFAULT 1.0,
                    created_at  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL
                )
            """)
            # Index for category-based queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_profile_category
                ON static_profile(category)
            """)

    def _connect(self) -> sqlite3.Connection:
        """Create a database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")  # Better concurrent read perf
        return conn

    def _now_iso(self) -> str:
        """Current UTC timestamp in ISO 8601 format."""
        return datetime.now(timezone.utc).isoformat()

    def update_fact(
        self,
        key: str,
        value: str,
        category: str = "preferences",
        confidence: float = 1.0,
    ) -> None:
        """
        Insert or update a fact in the profile.
        
        If the key already exists, the value, category, confidence, and
        updated_at timestamp are all overwritten.
        
        Args:
            key: Unique fact identifier (e.g., "primary_language")
            value: Fact content (e.g., "Python")
            category: One of: identity, preferences, tech_stack, constraints, goals
            confidence: Certainty score (0.0–1.0)
        """
        if category not in self.VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}'. Must be one of: {self.VALID_CATEGORIES}"
            )
        
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO static_profile (key, value, category, confidence, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
            """, (key, value, category, confidence, now, now))

    def get_fact(self, key: str) -> Optional[dict]:
        """
        Retrieve a single fact by key.
        
        Returns:
            Dict with key, value, category, confidence, timestamps — or None
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM static_profile WHERE key = ?", (key,)
            ).fetchone()
            return dict(row) if row else None

    def get_by_category(self, category: str) -> list[dict]:
        """
        Retrieve all facts in a category.
        
        Args:
            category: Category to filter by
        
        Returns:
            List of fact dicts, sorted by key
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM static_profile WHERE category = ? ORDER BY key",
                (category,)
            ).fetchall()
            return [dict(row) for row in rows]

    def get_full_profile(self) -> dict[str, list[dict]]:
        """
        Retrieve the entire profile, grouped by category.
        
        Returns:
            Dict mapping category → list of fact dicts
        """
        profile = {cat: [] for cat in self.VALID_CATEGORIES}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM static_profile ORDER BY category, key"
            ).fetchall()
            for row in rows:
                row_dict = dict(row)
                category = row_dict["category"]
                if category in profile:
                    profile[category].append(row_dict)
        return profile

    def delete_fact(self, key: str) -> bool:
        """
        Delete a fact by key.
        
        Returns:
            True if a fact was deleted, False if key not found
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM static_profile WHERE key = ?", (key,)
            )
            return cursor.rowcount > 0

    def format_for_context(self) -> str:
        """
        Format the entire profile as a human-readable string for injection
        into the system prompt.
        
        Returns:
            Formatted profile string
        """
        profile = self.get_full_profile()
        sections = []

        for category, facts in profile.items():
            if not facts:
                continue
            header = category.replace("_", " ").title()
            lines = [f"## {header}"]
            for fact in facts:
                conf = fact["confidence"]
                conf_label = "" if conf >= 0.9 else f" (confidence: {conf:.0%})"
                lines.append(f"- **{fact['key']}**: {fact['value']}{conf_label}")
            sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else "(No profile data yet)"

    def count(self) -> int:
        """Return total number of stored facts."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) as cnt FROM static_profile").fetchone()
            return row["cnt"]
