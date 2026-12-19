"""Tiny .env loader (no extra packages). Reads KEY=value lines from <project>/.env
and puts them in the environment, unless the variable is already set in the terminal.
Only the names are ever printed, never the values."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Optional[Path] = None) -> List[str]:
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip().strip('"').strip("'").strip()
        if key and value and key not in os.environ:   # the terminal wins over the file
            os.environ[key] = value
            loaded.append(key)
    return loaded


def gitignore_protects_env(root: Path = ROOT) -> bool:
    gi = root / ".gitignore"
    if not gi.exists():
        return False
    return any(line.strip() in (".env", "/.env", ".env*") for line in gi.read_text(encoding="utf-8").splitlines())
