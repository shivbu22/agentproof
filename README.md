# AgentProof — an eval harness for local AI agents

Every AI agent demo claims it works. AgentProof makes one **prove** it:
a repeatable task set, scored automatically, with a report card.

Built for local-first agents (MARAT, Enom, the Pixalified voice receptionist,
or anything that speaks the OpenAI-compatible chat API) — the demo mode runs
fully offline, no API keys, no cloud.

## Quickstart

```bash
python -m agentproof run --agent demo --tasks tasks.json --out report/
# agent=demo tasks=11 passed=11 success=100.0% grade=A+ ...
```

Outputs in `report/`:
- `report.json` — per-task results + aggregates (success rate, average
  latency, per-category rates, hallucination flags, estimated tokens/cost)
- `REPORT.md` — the human report card with the letter grade

## Dashboard

A static report-card viewer lives in [`web/dashboard.html`](web/dashboard.html) —
one self-contained HTML file, no build step, no server. Open it in a browser
(it works as a `file://` page) and it shows the demo agent's report card:
the letter grade in a ring, success rate, average latency, estimated
tokens/cost, hallucination flags, per-category bars and the per-task table.

To view a real run, click **Load report.json** or drag any AgentProof
`report.json` onto the page. A file that is not valid JSON — or not an
AgentProof report — gets a calm inline explanation and leaves the current
card on screen.

![AgentProof dashboard showing the demo report card](docs/dashboard.png)

Score a real local model (llama-server, Ollama, vLLM, …):

```bash
python -m agentproof run --agent http --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5-1.5b --tasks tasks.json --out report/
```

## Why evals matter

A demo shows the agent succeeding once, on a prompt you chose. An eval shows
it succeeding (or not) on a fixed set, every time you change something — the
prompt, the model, the tools. Without one, "I improved the agent" is a vibe.
With one, it's a number that moved. This is the difference between a project
that demos well and a system you can defend in an interview, a viva, or
production.

## Task format

```json
{"id": "ground-01", "category": "grounding",
 "context": "The library opens at 9am and closes at 6pm.",
 "prompt": "What are the library hours?",
 "expected_substrings": ["9am", "6pm"],
 "timeout_seconds": 10}
```

- `category`: `reasoning` | `grounding` | `tool-use` | `instruction`
- Score by `expected_substrings` (all must appear, case-insensitive) and/or
  `expected_tool` (the agent must emit `{"tool": "<name>", "args": {...}}`;
  code-fenced JSON counts)
- A task must have at least one of the two, or loading fails loudly

## Add an adapter (MARAT, Enom, your agent)

One method. Return the agent's plain-text reply, verbatim — including any
JSON tool call it emits.

```python
from agentproof.adapters import AgentAdapter

class MaratAdapter(AgentAdapter):
    name = "marat"
    def run(self, prompt: str, context: str = "") -> str:
        return my_marat_pipeline(prompt, context)   # your code here
```

For the voice receptionist, wrap its `/api/turn` transcript→reply path (or
its LLM endpoint via the built-in `http` adapter). For Enom, call its agent
loop and return the final message. Agent crashes and timeouts are scored as
failed tasks — the harness never crashes.

## Grading scale

By overall success rate: **A+** ≥97 · **A** ≥93 · **A-** ≥90 · **B+** ≥87 ·
**B** ≥83 · **B-** ≥80 · **C+** ≥77 · **C** ≥73 · **C-** ≥70 · **D** ≥60 ·
**F** <60. Hallucination flags and errors are reported alongside the grade;
they don't silently change it.

## The hallucination heuristic — and its honest limits

For `grounding` tasks only: an answer is flagged when it asserts **≥2 content
words** (≥4 letters, non-stopword) that appear in **neither the context nor
the prompt**. It's transparent and reproducible — and it is *not* a detector:

- It can **miss** real hallucinations phrased entirely in context words
  (wrong numbers, swapped names, negations).
- It can **false-flag** legitimate answers that introduce synonyms or
  reasonable connective vocabulary not present in the source.
- It says nothing about non-grounding categories.

Treat a flag as "a human should read this answer", not as a verdict. A
production system should pair it with human review or an LLM judge; AgentProof
v1 deliberately ships the honest, explainable version.

## Token & cost figures

Estimates only: tokens ≈ characters ÷ 4 across prompt + context + answer;
cost applies one illustrative rate (`EST_USD_PER_1K_TOKENS` in
`scoring.py`). Local models have no per-token bill — the numbers exist so
runs are comparable, not so anyone gets invoiced.

## Tests

```bash
python -m venv venv && venv/bin/pip install pytest
venv/bin/python -m pytest tests/ -q
```

See `TESTING.md` for the full error/testing checklist. MIT licensed.
