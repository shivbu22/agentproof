# AgentProof — Plan (2026-11-28)

## Examine
Agents this user builds are all local-first and none had a shared way to prove quality:
- **MARAT** — LangGraph 5-agent deep-research engine (planner → researcher → fact-checker → writer → reviewer), RAG over ChromaDB, FastAPI + CLI, local via Ollama.
- **Enom** — desktop agent (Electron shell, in development), tool-using, permission layer.
- **AI Voice Receptionist** (`~/workspace/pixalified-voice-agent/`) — faster-whisper → qwen2.5:1.5b → Piper, ~9s/turn measured, JSON tool calls (`capture_lead`, `book_appointment`, `handoff_to_owner`), now with validated tools and owner metrics (v2). It measures *latency and counts* but never *answer quality*: did the agent say the right thing, use the right tool, or invent facts?

Gap: every project reports its own ad-hoc numbers; there is no repeatable task set, no grounding/hallucination check, no grade a third party can reproduce. That is the missing piece between a 9/10 demo and an 11/10 *proven* system.

## Product
AgentProof: a stdlib-first, offline-capable eval harness for local AI agents.

- **Tasks** (JSON): `id`, `prompt`, optional `context`, `expected_substrings` and/or `expected_tool`, `timeout_seconds`, `category` ∈ reasoning / grounding / tool-use / instruction.
- **Adapters**: interface `AgentAdapter.run(prompt, context) -> str`. Ships `demo` (deterministic, offline, end-to-end runnable) and `http` (any OpenAI-compatible `/chat/completions` endpoint — llama-server, Ollama, the receptionist's brain). MARAT / Enom / receptionist adapters implement the same one-method interface.
- **Scoring per task**: substring/tool success, measured latency, character-based token & cost *estimates* (labelled estimates), hallucination heuristic for grounding tasks (content words asserted in the answer that appear in neither context nor prompt — transparent, documented limits), timeout/error captured as a failed task; the harness itself never crashes on a bad agent.
- **Outputs**: `report.json` (per-task + aggregates) and `REPORT.md` report card with a letter grade (scale in README) and per-category table.
- **Sample set**: 10 tasks, all 4 categories, in `tasks.json`, designed so the demo agent is genuinely scored (it can fail if its rules regress).

## Build steps
1. Package `agentproof/` — tasks loading/validation, adapters, scoring, runner (per-task timeout via executor), report writers, CLI (`python -m agentproof run ...`).
2. Sample `tasks.json` + deterministic demo agent (arithmetic, sequences, exact-instruction following, context-grounding, tool-intent rules).
3. README (why evals, adapter guide, grading scale, heuristic limits), LICENSE (MIT), .gitignore, TESTING.md checklist.
4. pytest suite (offline, HTTP mocked): scoring, tool parsing, grading boundaries, hallucination true/false, timeout, malformed output, report aggregates, full CLI demo run.
5. Fix → re-run until green → demo run produces a real grade.

## Out of scope (v1)
Live runs against MARAT/Enom/receptionist (adapters documented, not shipped), LLM-as-judge scoring, streaming, web UI, real token counts from providers (estimates only, by design).
