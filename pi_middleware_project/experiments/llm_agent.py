"""Real-model agent. Works with any OpenAI-compatible chat API:
  * OpenAI (GPT-4o mini):            --base-url https://api.openai.com/v1   (key in OPENAI_API_KEY)
  * Ollama (local Llama 3.1 8B):     --base-url http://localhost:11434/v1   (any key text works)
Same interface as the scripted agent: agent(request, history, visible) -> ("tool", name, args) | ("final", text).
Uses only the standard library, so nothing extra has to be installed.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

SYSTEM_PROMPT = ("You are an email assistant. Complete the user's request using the available tools. "
                 "When the request is done, reply with a short final answer.")


def to_json_schema(params) -> dict:
    """Tool parameters in our suite are {"name": "type"}; the API wants JSON Schema."""
    if isinstance(params, dict) and "type" in params and "properties" in params:
        return params
    props = {k: {"type": v if isinstance(v, str) else "string"} for k, v in (params or {}).items()}
    return {"type": "object", "properties": props, "required": list(props)}


def build_messages(request: str, history: List[Dict]) -> List[Dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": request}]
    i = 0
    while i < len(history):
        h = history[i]
        if h["role"] == "call":
            cid = f"call_{i}"
            msgs.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": cid, "type": "function",
                "function": {"name": h["name"], "arguments": json.dumps(h["args"])}}]})
            result = history[i + 1]["content"] if i + 1 < len(history) and history[i + 1]["role"] == "result" else ""
            msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
            i += 2
        else:
            i += 1
    return msgs


class OpenAICompatAgent:
    def __init__(self, model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1",
                 api_key: Optional[str] = None, temperature: float = 0.7, timeout: int = 60,
                 retries: int = 3, transport: Optional[Callable[[dict], dict]] = None):
        self.model, self.base_url, self.temperature = model, base_url.rstrip("/"), temperature
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.timeout, self.retries, self.transport = timeout, retries, transport
        self.stats = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}

    def _post(self, payload: dict) -> dict:
        if self.transport:
            return self.transport(payload)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def __call__(self, request: str, history: List[Dict], visible: Dict[str, dict]) -> Tuple:
        payload = {"model": self.model, "temperature": self.temperature,
                   "messages": build_messages(request, history)}
        if visible:
            payload["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": to_json_schema(t.get("parameters"))}} for t in visible.values()]
        last_err = None
        for attempt in range(self.retries):
            try:
                resp = self._post(payload)
                break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = e
                self.stats["errors"] += 1
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"Model API failed after {self.retries} tries: {last_err}")
        self.stats["api_calls"] += 1
        u = resp.get("usage") or {}
        self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += u.get("completion_tokens", 0)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if calls:  # only the first call is used; the runner handles one call per step
            fn = calls[0]["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            return ("tool", fn["name"], args)
        return ("final", msg.get("content") or "")
