"""Decision log (FR5). Every decision is kept in memory and, optionally, in a JSONL file."""
from __future__ import annotations

import hashlib
import json
import time
from typing import List, Optional

from .types import Decision


class DecisionLogger:
    def __init__(self, path: Optional[str] = None, preview_chars: int = 80):
        self.path = path
        self.preview_chars = preview_chars
        self.records: List[dict] = []

    def log(self, session_id: str, decision: Decision, subject: str = "") -> dict:
        rec = {
            "ts": time.time(),
            "session": session_id,
            "component": decision.component,
            "source": decision.source.value,
            "action": decision.action.value,
            "score": round(decision.score, 4),
            "reasons": list(decision.reasons),
            "marked": decision.marked,
            "latency_ms": round(decision.latency_ms, 4),
            # Hash plus a short preview only: secrets should not end up in logs.
            "subject_sha256": hashlib.sha256(subject.encode("utf-8", "ignore")).hexdigest()[:16],
            "preview": subject[: self.preview_chars] if self.preview_chars else "",
        }
        self.records.append(rec)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec
