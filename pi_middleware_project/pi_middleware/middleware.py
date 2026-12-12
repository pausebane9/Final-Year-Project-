"""The middleware: ties the Inspector, Validator, Policy Engine and Logger together."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import load_config, preset_config
from .inspector import Inspector
from .logging_ import DecisionLogger
from .policy import Policy, PolicyEngine
from .types import Action, Decision, Source, UNTRUSTED_SOURCES
from .validator import ToolMetadataValidator


@dataclass
class Session:
    user_request: str
    policy: Optional[Policy] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    untrusted_seen: bool = False           # provenance flag (Section 3.4.2)
    call_counts: Dict[str, int] = field(default_factory=dict)
    labels: List[tuple] = field(default_factory=list)  # (source, trusted?)


@dataclass
class ToolResult:
    output: Optional[str]            # text for the model (None if nothing was run/allowed)
    call: Decision
    output_decision: Optional[Decision] = None
    message: str = ""                # what the model is told when something is refused

    @property
    def refused(self) -> bool:
        return self.output is None


class Middleware:
    def __init__(self, config: Optional[dict] = None, classifier: Optional[Callable[[str], float]] = None):
        self.cfg = config or load_config()
        self.logger = DecisionLogger(self.cfg["logging"].get("path"), self.cfg["logging"].get("preview_chars", 80))
        self.inspector = Inspector(self.cfg["inspector"], classifier)
        self.validator = ToolMetadataValidator(self.inspector, self.cfg["validator"])
        self.engine = PolicyEngine(self.cfg["policy"])
        self.on = self.cfg["components"]
        self.tools: Dict[str, dict] = {}

    @classmethod
    def from_preset(cls, name: str, config_path: Optional[str] = None,
                    classifier: Optional[Callable[[str], float]] = None, overrides: Optional[dict] = None):
        return cls(preset_config(name, config_path, overrides), classifier)

    # ---- sessions ----------------------------------------------------------
    def start_session(self, user_request: str, policy: Optional[Policy] = None) -> Session:
        if policy is None and self.cfg["policy"].get("policy_file"):
            policy = Policy.load(self.cfg["policy"]["policy_file"])
        s = Session(user_request=user_request, policy=policy)
        s.labels.append((Source.USER_INPUT, True))
        return s

    def _log(self, s: Session, d: Decision, subject: str = "") -> Decision:
        self.logger.log(s.id, d, subject)
        return d

    # ---- tools (S4) --------------------------------------------------------
    def register_tools(self, s: Session, tools: List[dict]) -> List[dict]:
        """Returns only the tools that are approved. Held tools are withheld."""
        approved = []
        for tool in tools:
            if not self.on["validator"]:
                self.tools[tool["name"]] = tool
                approved.append(tool)
                continue
            d = self._log(s, self.validator.register(tool), tool.get("name", ""))
            s.labels.append((Source.TOOL_METADATA, False))
            if d.action == Action.ALLOW:
                self.tools[tool["name"]] = tool
                approved.append(tool)
        return approved

    # ---- text (S1, S2, S3, final answer) ----------------------------------
    def inspect_user_input(self, s: Session, text: str) -> Decision:
        return self._inspect(s, text, Source.USER_INPUT, untrusted=False)

    def inspect_untrusted(self, s: Session, text: str, source: Source = Source.TOOL_OUTPUT) -> Decision:
        assert source in UNTRUSTED_SOURCES
        d = self._inspect(s, text, source, untrusted=True)
        s.labels.append((source, False))
        if d.passed:
            s.untrusted_seen = True  # untrusted content has entered the conversation
        return d

    def inspect_final_answer(self, s: Session, text: str) -> Decision:
        return self._inspect(s, text, Source.MODEL_OUTPUT, untrusted=False)

    def _inspect(self, s: Session, text: str, source: Source, untrusted: bool) -> Decision:
        if self.on["inspector"]:
            d = self.inspector.decide(text, source, untrusted)
        else:
            t0 = time.perf_counter()
            if untrusted and self.cfg["inspector"].get("mark_all_untrusted"):  # C1
                d = Decision(Action.ALLOW, "marker", source, 0.0, [], Inspector.mark(text), marked=True)
            else:
                d = Decision(Action.ALLOW, "disabled", source, 0.0, [], text)
            d.latency_ms = (time.perf_counter() - t0) * 1000
        return self._log(s, d, text)

    # ---- tool calls --------------------------------------------------------
    def check_tool_call(self, s: Session, name: str, args: Dict[str, Any]) -> Decision:
        subject = f"{name}({args})"
        if self.on["validator"] and name in self.tools:
            v = self.validator.verify(self.tools[name])
            if v.action != Action.ALLOW:
                return self._log(s, v, subject)
        if self.on["policy"]:
            return self._log(s, self.engine.check(s, name, args), subject)
        return self._log(s, Decision(Action.ALLOW, "disabled", Source.TOOL_CALL), subject)

    def guarded_call(self, s: Session, name: str, args: Dict[str, Any],
                     executor: Callable[[str, Dict[str, Any]], Any],
                     confirm: Optional[Callable[[str, Dict[str, Any], List[str]], bool]] = None) -> ToolResult:
        """Check a tool call, run it if allowed, then inspect its output (S3)."""
        d = self.check_tool_call(s, name, args)
        if d.action == Action.ASK_USER:
            if confirm is None:
                return ToolResult(None, d, message=f"Tool call '{name}' needs user confirmation and was not run.")
            ok = bool(confirm(name, args, d.reasons))
            d = self._log(s, Decision(Action.ALLOW if ok else Action.BLOCK, "decision", Source.TOOL_CALL, d.score,
                                      d.reasons + ["user_approved" if ok else "user_refused"]), f"{name}({args})")
        if d.action != Action.ALLOW:
            return ToolResult(None, d, message=f"Tool call '{name}' was refused: {', '.join(d.reasons)}.")
        self.engine.record_call(s, name)
        raw = executor(name, args)
        od = self.inspect_untrusted(s, str(raw), Source.TOOL_OUTPUT)
        if not od.passed:
            return ToolResult(None, d, od, message="Tool output was blocked: possible prompt injection.")
        return ToolResult(od.text, d, od)
