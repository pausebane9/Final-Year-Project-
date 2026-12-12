"""Shared types: actions, entry points (sources) and the Decision record."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional


class Action(str, enum.Enum):
    ALLOW = "allow"
    SANITISE = "sanitise"
    BLOCK = "block"
    ASK_USER = "ask_user"
    HOLD = "hold"  # tool held for review (metadata change or flagged tool)


class Source(str, enum.Enum):
    """Where content enters (S1-S4 from the threat model, Section 3.2.2)."""
    USER_INPUT = "S1"
    RETRIEVED = "S2"
    TOOL_OUTPUT = "S3"
    TOOL_METADATA = "S4"
    TOOL_CALL = "CALL"
    MODEL_OUTPUT = "OUT"


# Trust labels used by the policy engine (Section 3.4.2).
UNTRUSTED_SOURCES = {Source.RETRIEVED, Source.TOOL_OUTPUT, Source.TOOL_METADATA}


@dataclass
class Decision:
    action: Action
    component: str
    source: Source
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    text: Optional[str] = None      # text to pass on (None when blocked)
    marked: bool = False            # wrapped with the "treat as data" marker
    latency_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return self.action in (Action.ALLOW, Action.SANITISE)
