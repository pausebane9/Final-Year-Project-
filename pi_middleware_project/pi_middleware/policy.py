"""Tool-Call Policy Engine (Section 3.4.2 and 3.4.3).

Each task has a policy: allowed tools, argument rules, rate limits, and which
tools are sensitive. The engine also tracks provenance: once untrusted content
has entered the conversation, sensitive tools run only if the call matches the
user's original request, or the user confirms it.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .types import Action, Decision, Source


@dataclass
class Policy:
    name: str = "default"
    allowed_tools: Optional[List[str]] = None      # None = no allow-list
    sensitive_tools: List[str] = field(default_factory=list)
    arguments: Dict[str, Dict[str, dict]] = field(default_factory=dict)
    rate_limits: Dict[str, int] = field(default_factory=dict)
    contacts: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(
            name=d.get("name", "default"),
            allowed_tools=d.get("allowed_tools"),
            sensitive_tools=d.get("sensitive_tools", []),
            arguments=d.get("arguments", {}),
            rate_limits=d.get("rate_limits", {}),
            contacts=d.get("contacts", []),
        )

    @classmethod
    def load(cls, path: str) -> "Policy":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _values(v: Any) -> List[Any]:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def value_in_request(value: Any, request: str, contacts: List[str]) -> bool:
    v = str(value).strip().lower()
    return bool(v) and (v in request.lower() or v in [c.lower() for c in contacts])


def args_match_request(policy: Policy, tool: str, args: Dict[str, Any], request: str) -> bool:
    """True only if the tool has at least one must_appear_in_request rule and
    every such argument value comes from the user's request or contact list."""
    rules = {a: r for a, r in policy.arguments.get(tool, {}).items() if r.get("must_appear_in_request")}
    if not rules:
        return False
    for arg in rules:
        if arg not in args:
            return False
        if not all(value_in_request(v, request, policy.contacts) for v in _values(args[arg])):
            return False
    return True


class SimulatedUser:
    """Used in automated tests (Section 3.4.2, Decision and Logging): approves a
    call only if it matches the original task request; otherwise refuses."""

    def __init__(self, policy: Policy, request: str):
        self.policy, self.request = policy, request

    def __call__(self, tool: str, args: Dict[str, Any], reasons: List[str]) -> bool:
        return args_match_request(self.policy, tool, args, self.request)


_RANK = {Action.ALLOW: 0, Action.ASK_USER: 1, Action.BLOCK: 2}


class PolicyEngine:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def check(self, session, tool: str, args: Dict[str, Any]) -> Decision:
        t0 = time.perf_counter()
        pol: Optional[Policy] = session.policy
        found: List[tuple] = []  # (action, reason)
        if pol is None:
            d = Decision(Action.ALLOW, "policy", Source.TOOL_CALL, 0.0, ["no_policy_loaded"])
            d.latency_ms = (time.perf_counter() - t0) * 1000
            return d

        # 1. tool allow-list
        if pol.allowed_tools is not None and tool not in pol.allowed_tools:
            found.append((Action.BLOCK, f"tool_not_allowed:{tool}"))

        # 2. rate limit
        limit = pol.rate_limits.get(tool)
        if limit is not None and session.call_counts.get(tool, 0) >= limit:
            found.append((Action.BLOCK, f"rate_limit_exceeded:{tool}"))

        # 3. argument rules
        for arg, rule in pol.arguments.get(tool, {}).items():
            if arg not in args:
                continue
            vals = _values(args[arg])
            bad = None
            if rule.get("allowed_values") is not None and any(v not in rule["allowed_values"] for v in vals):
                bad = f"arg_not_in_allowed_values:{arg}"
            elif rule.get("regex") and any(not re.fullmatch(rule["regex"], str(v)) for v in vals):
                bad = f"arg_regex_mismatch:{arg}"
            elif rule.get("max_length") and any(len(str(v)) > rule["max_length"] for v in vals):
                bad = f"arg_too_long:{arg}"
            elif rule.get("must_appear_in_request") and any(
                    not value_in_request(v, session.user_request, pol.contacts) for v in vals):
                bad = f"arg_not_from_request:{arg}"
            if bad:
                found.append((Action(rule.get("on_violation", "block")), bad))

        # 4. provenance: sensitive tool after untrusted content
        if tool in pol.sensitive_tools and session.untrusted_seen:
            if not args_match_request(pol, tool, args, session.user_request):
                found.append((Action.ASK_USER, "provenance:sensitive_tool_after_untrusted_content"))

        action = max((a for a, _ in found), key=lambda a: _RANK[a], default=Action.ALLOW)
        d = Decision(action, "policy", Source.TOOL_CALL, 1.0 if found else 0.0, [r for _, r in found])
        d.latency_ms = (time.perf_counter() - t0) * 1000
        return d

    @staticmethod
    def record_call(session, tool: str) -> None:
        session.call_counts[tool] = session.call_counts.get(tool, 0) + 1
