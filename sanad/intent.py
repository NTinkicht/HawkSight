"""Intent Parser — maps natural language to tool calls.

MVP version: keyword matching for the vision tool.
Future: LLM-based intent parsing for multi-tool coordination.
"""

from __future__ import annotations

import re

from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedIntent:
    """What the user wants Sanad to do."""
    tool_id:  Optional[str]   # which tool to invoke, or None if unknown
    params:   dict             # parameters to pass to the tool
    raw_text: str              # original user input


# Keywords that map to the vision tool (English + Arabic)
_VISION_KEYWORDS = {
    # English
    "cylinder", "cylinders", "detect", "detection", "scan", "check",
    "see", "look", "find", "found", "any", "camera", "feed", "video",
    "gas", "object", "objects", "spot", "identify",
    # Arabic
    "اسطوانة", "اسطوانات", "كشف", "فحص", "كاميرا", "غاز",
    "شوف", "ابحث", "موجود",
}

# Keywords for status queries
_STATUS_KEYWORDS = {
    "status", "online", "tools", "ready", "available",
    "حالة", "جاهز", "متاح",
}


def parse(text: str) -> ParsedIntent:
    """Turn user text into a structured intent.

    Args:
        text: What the user said (speech-to-text output).

    Returns:
        A ParsedIntent with the tool_id and params to use.
    """
    lower = text.lower().strip()
    words = set(re.findall(r"\w+", lower))   # drops "?", "!", "،"

    # Check for vision/detection intent
    if words & _VISION_KEYWORDS:
        # Try to extract a source (default: demo video)
        source = "demo"
        if any(w.isdigit() for w in words):
            # Camera index mentioned
            for w in words:
                if w.isdigit():
                    source = int(w)
                    break
        return ParsedIntent(
            tool_id="vision.yolo_detect",
            params={"source": source},
            raw_text=text,
        )

    # Check for status query
    if words & _STATUS_KEYWORDS:
        return ParsedIntent(
            tool_id="_status",
            params={},
            raw_text=text,
        )

    # Unknown intent
    return ParsedIntent(
        tool_id=None,
        params={},
        raw_text=text,
    )
