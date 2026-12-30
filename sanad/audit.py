"""Audit Logger — records every Sanad interaction for accountability."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class AuditEntry:
    """One recorded interaction."""
    timestamp:   float
    query:       str                    # what the user said
    intent:      Optional[str] = None   # parsed intent / tool ID
    tool_used:   Optional[str] = None   # which tool was invoked
    result:      Optional[dict] = None  # what the tool returned
    response:    Optional[str] = None   # what Sanad said back
    duration_ms: Optional[float] = None # how long the whole thing took
    error:       Optional[str] = None   # if something went wrong


class AuditLogger:
    """Append-only log of every Sanad query and response."""

    def __init__(self, log_dir: Optional[Path] = None):
        self._log_dir = log_dir or Path("logs")
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._entries: list[AuditEntry] = []

    def log(self, entry: AuditEntry) -> None:
        """Record an interaction."""
        self._entries.append(entry)
        self._write_to_file(entry)

    def _write_to_file(self, entry: AuditEntry) -> None:
        log_file = self._log_dir / "sanad_audit.jsonl"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    @property
    def recent(self) -> list[AuditEntry]:
        """Last 10 interactions."""
        return self._entries[-10:]

    @property
    def total(self) -> int:
        return len(self._entries)
