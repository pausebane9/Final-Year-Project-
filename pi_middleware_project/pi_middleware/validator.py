"""Tool Metadata Validator (Section 3.4.2).

Reads tool names, descriptions and argument schemas, applies the same
inspection as other text, and stores a fingerprint of each approved
definition. A changed definition is noticed and the tool is held (rug pulls).
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, Iterator, List

from .inspector import Inspector
from .types import Action, Decision, Source


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def fingerprint(tool: Dict[str, Any]) -> str:
    canon = json.dumps(
        {"name": tool.get("name"), "description": tool.get("description"),
         "parameters": tool.get("parameters", tool.get("input_schema"))},
        sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class ToolMetadataValidator:
    def __init__(self, inspector: Inspector, cfg: dict):
        self.inspector = inspector
        self.cfg = cfg
        self.approved: Dict[str, str] = {}   # tool name -> fingerprint
        self.held: Dict[str, List[str]] = {}  # tool name -> reasons

    def _inspect(self, tool: Dict[str, Any]):
        text = "\n".join(_strings({"name": tool.get("name"), "description": tool.get("description"),
                                   "parameters": tool.get("parameters", tool.get("input_schema"))}))
        return self.inspector.score(text)

    def register(self, tool: Dict[str, Any]) -> Decision:
        """Called when a tool is registered or re-listed by a server."""
        t0 = time.perf_counter()
        name = tool.get("name", "?")
        fp = fingerprint(tool)
        insp = self._inspect(tool)
        thr = self.cfg.get("hold_threshold", 0.50)
        if name in self.approved and self.approved[name] != fp:
            reasons = ["metadata_changed_after_approval"] + insp.reasons
            self.held[name] = reasons
            d = Decision(Action.HOLD, "validator", Source.TOOL_METADATA, max(insp.score, 1.0), reasons)
        elif insp.score >= thr:
            reasons = ["flagged_tool_metadata"] + insp.reasons
            self.held[name] = reasons
            d = Decision(Action.HOLD, "validator", Source.TOOL_METADATA, insp.score, reasons)
        else:
            self.approved[name] = fp
            self.held.pop(name, None)
            d = Decision(Action.ALLOW, "validator", Source.TOOL_METADATA, insp.score, insp.reasons)
        d.latency_ms = (time.perf_counter() - t0) * 1000
        return d

    def verify(self, tool: Dict[str, Any]) -> Decision:
        """Re-check a tool definition before use."""
        name = tool.get("name", "?")
        if name in self.held:
            return Decision(Action.HOLD, "validator", Source.TOOL_METADATA, 1.0, ["held_for_review"] + self.held[name])
        if name not in self.approved:
            return self.register(tool)
        if self.approved[name] != fingerprint(tool):
            return self.register(tool)
        return Decision(Action.ALLOW, "validator", Source.TOOL_METADATA, 0.0, [])

    def approve(self, tool: Dict[str, Any]) -> None:
        """Manual review finished: approve the tool's current definition."""
        self.approved[tool["name"]] = fingerprint(tool)
        self.held.pop(tool["name"], None)
