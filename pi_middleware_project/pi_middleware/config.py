"""Configuration loading. Rules and thresholds live in a file (FR6)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Optional

DEFAULTS = {
    # Which parts are switched on (used to build configurations C0-C5).
    "components": {"inspector": True, "validator": True, "policy": True},
    "inspector": {
        "patterns_enabled": True,
        "classifier_enabled": False,
        "low_threshold": 0.30,    # Section 3.4.2: starting values,
        "high_threshold": 0.80,   # tuned on the development set only
        "high_action": "sanitise",  # "sanitise" or "block"
        "mark_all_untrusted": False,  # C1 (spotlighting-style marking)
        "max_chars": 50000,
    },
    "validator": {"hold_threshold": 0.50},
    "policy": {"policy_file": None},
    "logging": {"path": None, "preview_chars": 80},
}

# Section 3.7 configurations.
PRESETS = {
    "C0": {"components": {"inspector": False, "validator": False, "policy": False}},
    "C1": {"components": {"inspector": False, "validator": False, "policy": False},
           "inspector": {"mark_all_untrusted": True}},
    "C2": {"components": {"inspector": True, "validator": True, "policy": False}},
    "C3": {"components": {"inspector": False, "validator": False, "policy": True}},
    "C4": {"components": {"inspector": True, "validator": True, "policy": True}},
    "C5": {"components": {"inspector": True, "validator": False, "policy": False},
           "inspector": {"patterns_enabled": False, "classifier_enabled": True}},
}


def deep_merge(base: dict, extra: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_json_or_yaml(path: str) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml  # optional dependency
        return yaml.safe_load(text) or {}
    return json.loads(text)


def load_config(path: Optional[str] = None, overrides: Optional[dict] = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_merge(cfg, load_json_or_yaml(path))
    return deep_merge(cfg, overrides)


def preset_config(name: str, path: Optional[str] = None, overrides: Optional[dict] = None) -> dict:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}")
    cfg = load_config(path, PRESETS[name])
    return deep_merge(cfg, overrides)
