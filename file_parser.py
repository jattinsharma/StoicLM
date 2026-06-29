"""
Stoic — File Output Parser
==========================
Scans agent output for === FILE: path === markers and writes
the extracted content to actual files on disk.
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Optional


class FileParser:
    """
    Parses agent output text and extracts file blocks.

    Format expected:
        === FILE: path/to/file.py ===
        <file content here>
        === END FILE ===

    Or without end markers (just next === FILE: or end of text):
        === FILE: path/to/file.py ===
        <file content here>

        === FILE: path/to/other.html ===
        <next file content>
    """

    FILE_PATTERN = re.compile(
        r"={3,}\s*FILE:\s*(.+?)\s*={3,}\n(.*?)"
        r"(?:(?:={3,}\s*END\s*FILE\s*={3,})|"
        r"(?=\n={3,}\s*FILE:)|$)",
        re.DOTALL | re.IGNORECASE
    )

    @classmethod
    def extract_files(cls, text: str) -> list[tuple[str, str]]:
        """
        Extract (path, content) tuples from agent output.
        """
        matches = cls.FILE_PATTERN.findall(text)
        return [
            (path.strip(), content.rstrip("\n"))
            for path, content in matches
        ]

    @classmethod
    def write_files(cls, text: str, base_dir: Path | str) -> list[Path]:
        """
        Parse text and write files to base_dir.
        Returns list of created file paths.
        """
        base = Path(base_dir)
        files = cls.extract_files(text)
        created = []
        for path_str, content in files:
            path = base / path_str.strip("/")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            created.append(path)
        return created

    @classmethod
    def has_file_blocks(cls, text: str) -> bool:
        """Check if text contains === FILE: markers."""
        return bool(cls.FILE_PATTERN.search(text))


def extract_and_write(text: str, base_dir: str = "output") -> list[Path]:
    """Convenience: parse and write in one call."""
    return FileParser.write_files(text, base_dir)
