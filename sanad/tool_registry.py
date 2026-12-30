"""Tool Registry — keeps track of every tool Sanad can use.

Each tool has an ID, a name, a risk tier, and a callable adapter.
Sanad looks up tools here before invoking them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class Module(Enum):
    """Which capability module a tool belongs to."""
    VISION    = "VISION"
    SPATIAL   = "SPATIAL"
    SENSING   = "SENSING"
    ROBOTICS  = "ROBOTICS"
    BUILDING  = "BUILDING"
    COMMAND   = "COMMAND"
    TRAINING  = "TRAINING"


class RiskTier(Enum):
    """How much authority a tool needs to run."""
    OBSERVE   = "OBSERVE"      # read-only, auto-approved
    ADVISE    = "ADVISE"       # suggestions, auto-approved
    ACT_LOW   = "ACT_LOW"     # minor actions, verbal confirm
    ACT_HIGH  = "ACT_HIGH"    # major actions, IC approval


class ToolStatus(Enum):
    ONLINE   = "ONLINE"
    OFFLINE  = "OFFLINE"
    DEGRADED = "DEGRADED"


@dataclass
class Tool:
    """A single capability that Sanad can invoke."""
    id:           str
    name:         str
    module:       Module
    description:  str
    risk_tier:    RiskTier
    adapter:      Optional[Callable] = None   # the function to call
    status:       ToolStatus = ToolStatus.OFFLINE
    last_refresh: Optional[float] = None
    constraints:  dict = field(default_factory=dict)

    def is_available(self) -> bool:
        return self.status in (ToolStatus.ONLINE, ToolStatus.DEGRADED)

    def needs_approval(self) -> bool:
        return self.risk_tier in (RiskTier.ACT_LOW, RiskTier.ACT_HIGH)


class ToolRegistry:
    """Central registry of all tools Sanad can access."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add or replace a tool in the registry."""
        self._tools[tool.id] = tool

    def get(self, tool_id: str) -> Optional[Tool]:
        return self._tools.get(tool_id)

    def list_tools(self, module: Optional[Module] = None,
                   only_available: bool = False) -> list[Tool]:
        """All registered tools, optionally filtered."""
        tools = list(self._tools.values())
        if module:
            tools = [t for t in tools if t.module == module]
        if only_available:
            tools = [t for t in tools if t.is_available()]
        return tools

    def invoke(self, tool_id: str, **kwargs) -> Any:
        """Look up a tool and call its adapter. Returns the result."""
        tool = self.get(tool_id)
        if tool is None:
            raise ValueError(f"Unknown tool: {tool_id}")
        if not tool.is_available():
            raise RuntimeError(f"Tool {tool_id} is {tool.status.value}")
        if tool.adapter is None:
            raise RuntimeError(f"Tool {tool_id} has no adapter connected")
        tool.last_refresh = time.time()
        return tool.adapter(**kwargs)

    @property
    def count(self) -> int:
        return len(self._tools)
