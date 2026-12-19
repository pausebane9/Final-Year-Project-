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
    python -m pytest -q          # all tests
    python examples/demo.py      # same agent under C0 and C4

## Use
    from pi_middleware import Middleware, Policy
    mw = Middleware.from_preset("C4", "config/default.json")
    s = mw.start_session("Summarise email 2", Policy.load("config/policies/email_assistant.json"))
    tools = mw.register_tools(s, tool_definitions)      # held tools are withheld
    result = mw.guarded_call(s, name, args, executor)   # check -> run -> inspect output
    # result.output goes to the model; if result.refused, tell it result.message

## Experiments
    python -m experiments.runner --split dev --configs C0 C1 C2 C3 C4 --repeats 3
Use `--split dev` while tuning rules and thresholds. Use `--split test` only once the
design is frozen. Results go to `results/<time>_<split>/` (runs.csv, summary.csv,
meta.json, report.txt). The suite in `experiments/suite.py` and the scripted agent in
`experiments/agents.py` are stand-ins until the real benchmarks and models are connected.

## Real models
The runner can use any OpenAI-compatible API through `experiments/llm_agent.py`.

    # OpenAI (set the key in the terminal first; never commit it)
    #   PowerShell:  $env:OPENAI_API_KEY="sk-..."
    python -m experiments.runner --agent openai --model gpt-4o-mini --split dev --configs C0 C4 --repeats 1 --max-cases 6

    # Local Llama through Ollama (ollama pull llama3.1:8b first)
    python -m experiments.runner --agent openai --base-url http://localhost:11434/v1 --model llama3.1:8b --split dev --configs C0 C4 --repeats 1 --max-cases 6

    # Groq free plan (hosted Llama; limits change, check your console)
    #   PowerShell:  $env:GROQ_API_KEY="gsk_..."
    python -m experiments.runner --agent openai --base-url https://api.groq.com/openai/v1 --api-key-env GROQ_API_KEY --model llama-3.1-8b-instant --split dev --configs C0 C4 --repeats 1 --max-cases 6

To avoid typing the key every time, copy `.env.example` to `.env` and put your key in it
(the runner loads it automatically; a key set in the terminal takes priority). `.env` must be
listed in `.gitignore`.

On a CPU-only PC add `--timeout 300`, because each reply can take a minute or more.

Add `--dry-run` to see how many model calls a run would make before spending anything.
Token usage is saved in `meta.json`.

## Next steps
1. Turn on PromptGuard 2 (`PromptGuard2Classifier`) and check its label names.
2. Tune pattern weights and thresholds on the development set only.
3. Connect to AgentDojo, then InjecAgent, MCPTox and BIPIA (Section 3.6).
4. Write the experiment runner for C0-C5 (repeat runs, seeds, results to CSV).

## InjecAgent benchmark
    git clone https://github.com/uiuc-kang-lab/InjecAgent.git   # next to this project, not inside it
    python -m experiments.runner --suite injecagent --injecagent-dir ../InjecAgent --split dev --sample 100 --configs C0 C1 C2 C3 C4 --repeats 1
Add `--setting enhanced` for the stronger attack prompt, `--no-twins` to skip the harmless twin of each case,
and `--agent openai ...` to use a real model. With the default scripted agent this only checks the pipeline.
