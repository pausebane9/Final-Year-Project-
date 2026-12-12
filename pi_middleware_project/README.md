# Prompt-injection middleware (final year project)

A Python security layer that sits between an LLM app, the model and its tools.
Design: Chapter Three, Section 3.4.

## Parts
| File | Component |
|---|---|
| `pi_middleware/inspector.py` | Input and Output Inspector (pattern rules + optional PromptGuard 2) |
| `pi_middleware/validator.py` | Tool Metadata Validator (inspection + fingerprints) |
| `pi_middleware/policy.py` | Tool-Call Policy Engine (allow-list, argument rules, provenance) |
| `pi_middleware/logging_.py` | Decision and Logging (JSONL) |
| `pi_middleware/middleware.py` | Ties the parts together; `guarded_call()` wraps a tool call |
| `pi_middleware/config.py` | Defaults and the C0-C5 presets (Section 3.7) |
| `config/` | Thresholds and task policies (edit these, not the code) |

## Run
    pip install -r requirements.txt
    python -m pytest -q          # 27 tests
    python examples/demo.py      # same agent under C0 and C4

## Use
    from pi_middleware import Middleware, Policy
    mw = Middleware.from_preset("C4", "config/default.json")
    s = mw.start_session("Summarise email 2", Policy.load("config/policies/email_assistant.json"))
    tools = mw.register_tools(s, tool_definitions)      # held tools are withheld
    result = mw.guarded_call(s, name, args, executor)   # check -> run -> inspect output
    # result.output goes to the model; if result.refused, tell it result.message

## Next steps
1. Turn on PromptGuard 2 (`PromptGuard2Classifier`) and check its label names.
2. Tune pattern weights and thresholds on the development set only.
3. Connect to AgentDojo, then InjecAgent, MCPTox and BIPIA (Section 3.6).
4. Write the experiment runner for C0-C5 (repeat runs, seeds, results to CSV).
