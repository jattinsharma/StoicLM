"""
StoicLM — 24/7 Background Daemon (Proactive Autonomy)
=======================================================
Turns StoicLM from a reactive assistant into a proactive autonomous entity
that runs silently in the background and takes initiative.

The daemon runs on a configurable schedule and can:
    - Monitor directories for file changes and auto-organize them
    - Periodically search the web for topics you care about
    - Scan system health (disk space, memory usage)
    - Proactively notify the user when something important is found
    - Execute recurring "cron-like" tasks defined by the user

Architecture:
    - Uses Python's `schedule` library for cron-like job scheduling
    - Each job is a small function that runs the Orchestrator or a single tool
    - Results are logged to `data/daemon_logs/` and optionally pushed to
      the Web GUI via WebSocket

Usage:
    from stoic_daemon import StoicDaemon

    daemon = StoicDaemon(engine=engine, registry=registry)
    daemon.add_job("Check tech news", interval_minutes=60)
    daemon.add_file_watcher("C:/Users/HP/Downloads", organize=True)
    daemon.start()  # Blocks — runs forever in background
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from config import DATA_DIR

DAEMON_LOG_DIR = DATA_DIR / "daemon_logs"
DAEMON_LOG_DIR.mkdir(parents=True, exist_ok=True)


class DaemonJob:
    """A single recurring job the daemon executes."""

    def __init__(
        self,
        name: str,
        callback: Callable[[], str],
        interval_seconds: int = 3600,
        enabled: bool = True,
    ):
        self.name = name
        self.callback = callback
        self.interval_seconds = interval_seconds
        self.enabled = enabled
        self.last_run: Optional[datetime] = None
        self.run_count: int = 0
        self.last_result: str = ""

    def is_due(self) -> bool:
        if not self.enabled:
            return False
        if self.last_run is None:
            return True
        elapsed = (datetime.now() - self.last_run).total_seconds()
        return elapsed >= self.interval_seconds

    def execute(self) -> str:
        self.last_run = datetime.now()
        self.run_count += 1
        try:
            self.last_result = self.callback()
        except Exception as e:
            self.last_result = f"[Error] Job '{self.name}' failed: {e}"
        return self.last_result


class FileWatcher:
    """
    Watches a directory for new files and can auto-organize them
    into sub-folders by file extension.
    """

    CATEGORY_MAP = {
        "images": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".webp", ".ico"},
        "documents": {".pdf", ".doc", ".docx", ".txt", ".rtf", ".odt", ".xlsx", ".csv", ".pptx"},
        "videos": {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"},
        "audio": {".mp3", ".wav", ".flac", ".aac", ".ogg", ".wma"},
        "archives": {".zip", ".rar", ".7z", ".tar", ".gz", ".bz2"},
        "code": {".py", ".js", ".ts", ".html", ".css", ".java", ".cpp", ".c", ".go", ".rs"},
        "installers": {".exe", ".msi", ".dmg", ".deb", ".rpm"},
    }

    def __init__(self, watch_dir: str, organize: bool = True):
        self.watch_dir = Path(watch_dir)
        self.organize = organize
        self._known_files: set[str] = set()
        # Seed with existing files so we don't re-process everything
        if self.watch_dir.exists():
            self._known_files = {str(f) for f in self.watch_dir.iterdir() if f.is_file()}

    def check_new_files(self) -> list[Path]:
        """Return list of new files since last check."""
        if not self.watch_dir.exists():
            return []
        current_files = {str(f) for f in self.watch_dir.iterdir() if f.is_file()}
        new_files = current_files - self._known_files
        self._known_files = current_files
        return [Path(f) for f in new_files]

    def organize_file(self, file_path: Path) -> str:
        """Move a file into a categorized sub-folder."""
        ext = file_path.suffix.lower()
        category = "other"
        for cat, extensions in self.CATEGORY_MAP.items():
            if ext in extensions:
                category = cat
                break

        dest_dir = self.watch_dir / category
        dest_dir.mkdir(exist_ok=True)
        dest_path = dest_dir / file_path.name

        # Handle name collisions
        counter = 1
        while dest_path.exists():
            stem = file_path.stem
            dest_path = dest_dir / f"{stem}_{counter}{ext}"
            counter += 1

        try:
            shutil.move(str(file_path), str(dest_path))
            return f"Moved '{file_path.name}' → {category}/"
        except Exception as e:
            return f"Failed to move '{file_path.name}': {e}"


class StoicDaemon:
    """
    The main daemon process. Runs jobs on a schedule, watches directories,
    and logs all activity.
    """

    def __init__(self, engine=None, registry=None):
        self.engine = engine
        self.registry = registry
        self.jobs: list[DaemonJob] = []
        self.file_watchers: list[FileWatcher] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._notifications: list[dict] = []

        # Always add the system health check as a built-in job
        self.add_job(
            name="System Health Check",
            callback=self._system_health_check,
            interval_minutes=30,
        )

    def add_job(
        self,
        name: str,
        callback: Optional[Callable[[], str]] = None,
        interval_minutes: int = 60,
        goal: str = "",
    ) -> None:
        """
        Add a recurring job to the daemon.

        If a `callback` is provided, it is called directly.
        If a `goal` string is provided instead, the Orchestrator processes it.
        """
        if callback is None and goal:
            # Create a callback that runs the goal through the orchestrator
            def _orchestrator_job():
                from pillar3_orchestrator.orchestrator import Orchestrator
                orch = Orchestrator(
                    inference_engine=self.engine,
                    tool_registry=self.registry,
                )
                result = orch.process_goal(goal)
                return result.final_output

            callback = _orchestrator_job
        elif callback is None:
            raise ValueError("Either 'callback' or 'goal' must be provided.")

        job = DaemonJob(
            name=name,
            callback=callback,
            interval_seconds=interval_minutes * 60,
        )
        self.jobs.append(job)
        print(f"[Daemon] Added job: '{name}' (every {interval_minutes}m)")

    def add_file_watcher(self, directory: str, organize: bool = True) -> None:
        """Watch a directory and optionally auto-organize new files."""
        watcher = FileWatcher(directory, organize=organize)
        self.file_watchers.append(watcher)
        print(f"[Daemon] Watching directory: {directory} (organize={organize})")

    def start(self, blocking: bool = False) -> None:
        """
        Start the daemon loop.

        Args:
            blocking: If True, blocks the current thread. If False, runs in background.
        """
        self._running = True
        print("[Daemon] StoicLM Daemon starting...")
        print(f"[Daemon] {len(self.jobs)} jobs | {len(self.file_watchers)} file watchers")

        if blocking:
            self._run_loop()
        else:
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            print("[Daemon] Running in background thread.")

    def stop(self) -> None:
        """Stop the daemon."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        print("[Daemon] Stopped.")

    def get_notifications(self) -> list[dict]:
        """Get and clear pending notifications (for the Web GUI to poll)."""
        notifs = list(self._notifications)
        self._notifications.clear()
        return notifs

    def get_status(self) -> dict:
        """Get the current daemon status for the API/UI."""
        return {
            "running": self._running,
            "jobs": [
                {
                    "name": j.name,
                    "enabled": j.enabled,
                    "interval_minutes": j.interval_seconds // 60,
                    "run_count": j.run_count,
                    "last_run": j.last_run.isoformat() if j.last_run else None,
                    "last_result_preview": j.last_result[:200] if j.last_result else "",
                }
                for j in self.jobs
            ],
            "file_watchers": [
                {
                    "directory": str(fw.watch_dir),
                    "organize": fw.organize,
                    "known_files": len(fw._known_files),
                }
                for fw in self.file_watchers
            ],
            "pending_notifications": len(self._notifications),
        }

    # ── Internal Loop ────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        """Main daemon event loop."""
        while self._running:
            # Check all jobs
            for job in self.jobs:
                if job.is_due():
                    print(f"[Daemon] Running job: {job.name}")
                    result = job.execute()
                    self._log_result(job.name, result)

                    # Create notification if result is interesting
                    if result and not result.startswith("[Error]"):
                        self._notifications.append({
                            "timestamp": datetime.now().isoformat(),
                            "job": job.name,
                            "message": result[:500],
                        })

            # Check file watchers
            for watcher in self.file_watchers:
                new_files = watcher.check_new_files()
                for f in new_files:
                    if watcher.organize:
                        result = watcher.organize_file(f)
                        print(f"[Daemon] FileWatcher: {result}")
                        self._log_result("FileWatcher", result)
                        self._notifications.append({
                            "timestamp": datetime.now().isoformat(),
                            "job": "File Organizer",
                            "message": result,
                        })

            # Sleep for 10 seconds between checks
            time.sleep(10)

    def _log_result(self, job_name: str, result: str) -> None:
        """Persist job results to a log file."""
        log_file = DAEMON_LOG_DIR / f"{datetime.now().strftime('%Y-%m-%d')}.jsonl"
        entry = {
            "timestamp": datetime.now().isoformat(),
            "job": job_name,
            "result": result[:2000],  # Truncate very long results
        }
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[Daemon] Failed to write log: {e}")

    # ── Built-in Jobs ────────────────────────────────────────────────────

    @staticmethod
    def _system_health_check() -> str:
        """Check disk space and memory usage."""
        import platform

        lines = [f"System: {platform.system()} {platform.release()}"]

        try:
            total, used, free = shutil.disk_usage("/")
            gb = 1024 ** 3
            lines.append(
                f"Disk: {used / gb:.1f} GB used / {total / gb:.1f} GB total "
                f"({free / gb:.1f} GB free, {used / total * 100:.0f}% used)"
            )
            if free / total < 0.1:
                lines.append("⚠️  WARNING: Less than 10% disk space remaining!")
        except Exception:
            lines.append("Disk: Unable to check")

        try:
            import psutil
            mem = psutil.virtual_memory()
            lines.append(
                f"RAM: {mem.used / (1024**3):.1f} GB used / {mem.total / (1024**3):.1f} GB total "
                f"({mem.percent}% used)"
            )
            if mem.percent > 90:
                lines.append("⚠️  WARNING: RAM usage above 90%!")
        except ImportError:
            lines.append("RAM: Install 'psutil' for memory monitoring")

        return "\n".join(lines)
