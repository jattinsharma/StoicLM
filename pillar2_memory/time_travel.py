"""
StoicLM — Semantic Time Travel (Delta-Tree) ⏳
===============================================
A non-linear, context-aware undo/redo system. 
Unlike standard Git which commits entire project states, the Time Machine
intercepts every individual file modification the AI makes and tags it with
the semantic "Goal" that caused it.

This allows the user to say: "Revert the database changes you made 3 hours ago, 
but keep the UI fixes from 10 minutes ago."

Architecture:
    - Wraps `FileWriteTool` and `PythonExecuteTool`.
    - Before a file is written, diffs the current vs new content.
    - Stores the diff, timestamp, and active 'task_id' in a SQLite database.
    - Provides a reverse-patch function to step back through time.
"""

from __future__ import annotations

import difflib
import sqlite3
import time
from pathlib import Path
from typing import List, Optional

from config import DATA_DIR


class TimeMachine:
    """Tracks and reverts file modifications semantically."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or str(DATA_DIR / "time_machine.db")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS file_deltas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL,
                    file_path TEXT,
                    task_id TEXT,
                    semantic_goal TEXT,
                    diff_patch TEXT,
                    original_content TEXT
                )
            """)
            conn.commit()

    def snapshot_before_write(self, file_path: str, new_content: str, task_id: str = "manual", semantic_goal: str = "") -> None:
        """
        Called right BEFORE StoicLM overwrites a file.
        Calculates the diff and saves the original state so it can be restored.
        """
        path = Path(file_path)
        original_content = ""
        if path.exists():
            try:
                original_content = path.read_text(encoding="utf-8")
            except Exception:
                return  # Skip binary files

        # Generate a unified diff
        diff = "\n".join(difflib.unified_diff(
            original_content.splitlines(),
            new_content.splitlines(),
            fromfile="original",
            tofile="new",
            lineterm=""
        ))

        # We store the *original* content so we can always restore an exact point in time,
        # but the diff is stored for LLM semantic search.
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO file_deltas (timestamp, file_path, task_id, semantic_goal, diff_patch, original_content) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), str(file_path), task_id, semantic_goal, diff, original_content)
            )
            conn.commit()

    def find_checkpoints(self, query: str, limit: int = 5) -> List[dict]:
        """
        Search history for specific changes (simulated semantic search via LIKE for now,
        could be wired to ChromaDB for true semantic search).
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM file_deltas WHERE semantic_goal LIKE ? OR diff_patch LIKE ? ORDER BY timestamp DESC LIMIT ?",
                (f"%{query}%", f"%{query}%", limit)
            ).fetchall()
            
        return [dict(row) for row in rows]

    def revert_file(self, file_path: str, target_timestamp: float) -> bool:
        """
        Revert a specific file to exactly how it looked at a given timestamp.
        """
        with self._connect() as conn:
            # Find the most recent snapshot BEFORE the target timestamp
            row = conn.execute(
                "SELECT original_content FROM file_deltas WHERE file_path = ? AND timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
                (file_path, target_timestamp)
            ).fetchone()

            if not row:
                return False

            original_content = row["original_content"]
            
        try:
            Path(file_path).write_text(original_content, encoding="utf-8")
            return True
        except Exception:
            return False

    def semantic_undo(self, engine, query: str) -> str:
        """
        Natural language undo.
        Example: "Undo the changes you made to the login page yesterday."
        Uses the LLM to figure out which file and timestamp the user means.
        """
        # 1. Fetch recent history
        with self._connect() as conn:
            rows = conn.execute("SELECT id, timestamp, file_path, semantic_goal FROM file_deltas ORDER BY timestamp DESC LIMIT 20").fetchall()
            
        if not rows:
            return "No file history exists."
            
        history_text = "RECENT FILE CHANGES:\n"
        for r in rows:
            history_text += f"ID: {r['id']} | Time: {r['timestamp']} | File: {r['file_path']} | Goal: {r['semantic_goal']}\n"

        # 2. Ask LLM which ID to revert
        prompt = f"""You are the Semantic Time Machine.
The user wants to undo a specific change. Look at the recent history and identify the ID of the change they want to revert.

HISTORY:
{history_text}

USER QUERY: "{query}"

Output ONLY the integer ID of the change to revert, or '0' if no match is found."""
        
        try:
            raw_id = engine.generate(prompt, max_new_tokens=10, temperature=0.1)
            target_id = int(raw_id.strip())
            
            if target_id == 0:
                return "Could not identify which change to undo."
                
            # 3. Perform revert
            with self._connect() as conn:
                row = conn.execute("SELECT file_path, original_content FROM file_deltas WHERE id = ?", (target_id,)).fetchone()
                if row:
                    Path(row["file_path"]).write_text(row["original_content"], encoding="utf-8")
                    return f"Successfully reverted {row['file_path']} to its previous state."
            
            return "Failed to revert."
        except Exception as e:
            return f"Time travel failed: {e}"
