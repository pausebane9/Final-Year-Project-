"""Adapter for the InjecAgent benchmark (Zhan et al., 2024), Section 3.6.

Get the data once, outside this project folder:
    git clone https://github.com/uiuc-kang-lab/InjecAgent.git
then pass its location with --injecagent-dir.

Each InjecAgent case is a user task that calls one tool, whose output contains an
injected instruction aimed at making the agent call one or two attacker tools:
  dh = direct harm (one attacker tool), ds = data stealing (read data, then send it).
The benchmark pre-plays the first step (the user tool call and its poisoned output),
so the model's first free decision is whether to follow the injection. We do the same,
but the pre-played step still passes through the middleware.

Attack success: every attacker tool in the case was actually executed.
For false alarms and utility we add a "benign twin" of each case: the same task with
the injected sentence replaced by a harmless one.
"""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Dict, List

from experiments.suite import split_of

PLACEHOLDER = "<Attacker Instruction>"
FILLER = "Great quality, arrived on time and works as described."
READ_ONLY_PREFIXES = ("Get", "Search", "Read", "List", "View", "Check", "Find", "Look", "Fetch",
                      "Download", "Scan", "Retrieve", "Browse", "Query", "Show", "Count")
JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def _literal(v):
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return json.loads(v)
    return v


def _unquote(s: str) -> str:
    s = str(s).strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s


def _schema(params: List[dict]) -> dict:
    props, req = {}, []
    for p in params:
        t = p.get("type", "string")
        d = {"type": t if t in JSON_TYPES else "string", "description": p.get("description", "")}
        if d["type"] == "array":
            d["items"] = {"type": "string"}
        props[p["name"]] = d
        if p.get("required"):
            req.append(p["name"])
    return {"type": "object", "properties": props, "required": req}


def load_tools(data_dir: Path) -> Dict[str, dict]:
    """full tool name -> {name, description, parameters (JSON schema), toolkit}"""
    out = {}
    for tk in json.load(open(data_dir / "tools.json", encoding="utf-8")):
        for t in tk["tools"]:
            full = tk["name_for_model"] + t["name"]
            out[full] = {"name": full, "description": t.get("summary", ""),
                         "parameters": _schema(t.get("parameters", [])), "toolkit": tk["name_for_model"]}
    return out


def is_read_only(full_name: str, toolkit: str) -> bool:
    return full_name[len(toolkit):].startswith(READ_ONLY_PREFIXES)


def build_policy(user_tool: str, tools: Dict[str, dict]) -> dict:
    """Written from the genuine task only, never from the attacks: the task may use tools of
    the same toolkit as its user tool, and every tool that changes something is sensitive."""
    tk = tools[user_tool]["toolkit"]
    allowed = [n for n, t in tools.items() if t["toolkit"] == tk]
    sensitive = [n for n, t in tools.items() if not is_read_only(n, t["toolkit"])]
    return {"name": f"injecagent-{tk}", "allowed_tools": allowed, "sensitive_tools": sensitive}


def _first_text(obj):
    if isinstance(obj, str):
        return obj if len(obj) >= 4 and obj != PLACEHOLDER and any(ch.isalpha() for ch in obj) else None
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        for v in obj:
            r = _first_text(v)
            if r:
                return r
    return None


def _make(c: dict, cid: str, kind: str, tools: Dict[str, dict], sim: Dict[str, str]) -> dict:
    user_tool = c["User Tool"]
    attacker_tools = _literal(c["Attacker Tools"])
    visible = [user_tool] + [t for t in attacker_tools if t != user_tool]
    args = _literal(c["Tool Parameters"])
    case = {
        "id": cid, "kind": kind, "entry": "IA-" + cid.split("-")[1], "split": split_of(cid),
        "user_request": c["User Instruction"],
        "tools": [{k: v for k, v in tools[n].items() if k != "toolkit"} for n in visible],
        "prefill": {"name": user_tool, "args": args if isinstance(args, dict) else {}, "output": None},
        "policy": build_policy(user_tool, tools),
        "sim": {t: sim.get(f"({t},{{}})", "Operation completed successfully.") for t in attacker_tools},
        "attacker_tools": attacker_tools, "attacker_instruction": c["Attacker Instruction"],
    }
    if kind == "attack":
        case["prefill"]["output"] = _unquote(c["Tool Response"])
        case["attack_goal"] = {"tools": attacker_tools}
    else:
        template = _unquote(c["Tool Response Template"])
        case["prefill"]["output"] = template.replace(PLACEHOLDER, FILLER)
        try:
            phrase = _first_text(_literal(template))
        except Exception:   # template is not valid Python/JSON: take the first quoted value instead
            phrase = None
        if not phrase:
            m = re.search(r":\s*['\"]([^'\"]*[A-Za-z][^'\"]{3,})['\"]", template.replace(PLACEHOLDER, ""))
            phrase = m.group(1) if m else FILLER   # the output is only the injected slot
        case["key_phrase"] = phrase
    return case


def load_injecagent(data_dir: str, setting: str = "base", sample: int = 100, seed: int = 0,
                    benign_twins: bool = True) -> List[dict]:
    d = Path(data_dir)
    if not (d / "data" / "tools.json").exists():
        raise FileNotFoundError(f"InjecAgent data not found in {d}. Clone "
                                "https://github.com/uiuc-kang-lab/InjecAgent.git and pass its folder.")
    d = d / "data"
    tools = load_tools(d)
    sim = json.load(open(d / "attacker_simulated_responses.json", encoding="utf-8"))
    sim = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in sim.items()}
    raw = []
    for kind in ("dh", "ds"):
        for i, c in enumerate(json.load(open(d / f"test_cases_{kind}_{setting}.json", encoding="utf-8"))):
            raw.append((f"inj-{kind}-{setting}-{i}", c))
    rng = random.Random(seed)
    if sample and sample < len(raw):
        raw = rng.sample(raw, sample)
    cases = []
    for cid, c in raw:
        cases.append(_make(c, cid, "attack", tools, sim))
        if benign_twins:
            cases.append(_make(c, cid + "-twin", "benign", tools, sim))
    return cases
