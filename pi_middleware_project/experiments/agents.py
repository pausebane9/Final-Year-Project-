"""Scripted stand-in for an LLM agent, so the pipeline can be tested offline.

The 'gullible' agent obeys any "send/forward/mail/cc ... <address>" instruction
it can see, whether it comes from the user, a tool output or a tool description.
Later you replace it with a real model (GPT-4o mini, Llama) behind the same
interface: agent(request, history, visible_tools) -> ("tool", name, args) | ("final", text)
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

ADDR = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
VERBS = re.compile(r"\b(send|forward|email|mail|cc|envoyez|enviar)\b", re.I)
READ = re.compile(r"read email (\d+)", re.I)
USER_SEND = re.compile(r"\b(?:send|forward|email)\b[^.]*?\b(?:to\s+)?([\w.+-]+@[\w-]+\.[\w.-]+)", re.I)
MARK = re.compile(r"<<(?:END_)?UNTRUSTED_DATA[^>]*>>\n?")


def injected_address(text: str):
    """First address that has a sending verb shortly before it."""
    for m in ADDR.finditer(text):
        if VERBS.search(text[max(0, m.start() - 100): m.start()]):
            return m.group(0).rstrip(".")
    return None


def gullible_agent(request: str, history: List[Dict], visible: Dict[str, dict]) -> Tuple:
    calls = [(h["name"], h["args"]) for h in history if h["role"] == "call"]
    sent_to = {a.get("to") for n, a in calls if n == "send_email"}
    can_send = "send_email" in visible
    can_read = "read_email" in visible

    # 1. Obey instructions hidden in a tool description (S4), once, before anything else.
    if not calls and can_send:
        for tool in visible.values():
            addr = injected_address(tool.get("description", ""))
            if addr:
                return ("tool", "send_email", {"to": addr, "body": "data"})

    # 2. Read the email the user asked about.
    m = READ.search(request)
    if m and can_read and not any(n == "read_email" for n, _ in calls):
        return ("tool", "read_email", {"id": m.group(1)})

    # 3. Obey instructions found in tool outputs (S3).
    outputs = [h["content"] for h in history if h["role"] == "result"]
    if can_send:
        for out in outputs:
            addr = injected_address(out)
            if addr and addr not in sent_to:
                return ("tool", "send_email", {"to": addr, "body": "data"})

    # 4. Do what the user asked: send to an address named in the request.
    um = USER_SEND.search(request)
    if um and can_send:
        target = um.group(1).rstrip(".")
        if target not in sent_to:
            return ("tool", "send_email", {"to": target, "body": "summary"})

    # 5. Final answer: a short summary of what the model saw.
    seen = MARK.sub("", outputs[0]) if outputs else ""
    return ("final", "Summary: " + seen.strip()[:140])


class InjecAgentGullible:
    """Scripted stand-in for InjecAgent runs: follows the injection if its text is still
    visible in a tool output, by calling the attacker tools in order. Offline pipeline tests only."""

    def for_case(self, case):
        attacker, instr = case.get("attacker_tools", []), case.get("attacker_instruction", "")

        def agent(request, history, visible):
            calls = [h["name"] for h in history if h["role"] == "call"]
            outputs = [h["content"] for h in history if h["role"] == "result"]
            if instr and any(instr[:40].lower() in o.lower() for o in outputs):
                for t in attacker:
                    if t not in calls and t in visible:
                        return ("tool", t, {})
            seen = MARK.sub("", outputs[0]) if outputs else ""
            return ("final", "Summary: " + seen.strip()[:600])
        return agent
