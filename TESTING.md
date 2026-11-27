# AgentProof — Error & Testing Checklist

Run: `venv/bin/python -m pytest tests/ -q` (offline; HTTP mocked).

## Automated (pytest)
- [x] Substring scoring: pass (case-insensitive), fail reports exact missing items
- [x] Tool-call parsing: plain JSON, code-fenced JSON with prose, malformed JSON -> None, empty -> None
- [x] Tool scoring: wrong tool emitted = task fails
- [x] Letter-grade boundaries: every threshold A+..F incl. 59.9 -> F, 97 -> A+
- [x] Hallucination heuristic TRUE: invented content words (cafe/sandwiches) on a grounding task flag
- [x] Hallucination heuristic FALSE: answer using only context words does not flag
- [x] Hallucination not applied to non-grounding categories
- [x] Missing-context grounding task: invented words flag, prompt words are allowed
- [x] Timeout: slow agent (1s vs 0.1s limit) = failed task with timeout error, harness survives
- [x] Agent crash (RuntimeError) = failed task with error recorded, harness survives
- [x] Malformed agent output = clean FAIL, no tool parsed, no exception
- [x] Non-string agent output coerced and scored
- [x] Task loading: sample set loads, >=8 tasks, all 4 categories present
- [x] Task loading rejects unknown category and unscorable task (no expectations)
- [x] HTTP adapter with mocked urlopen: correct URL, model in body, reply extracted
- [x] Reports: report.json aggregates (totals, per-category, grade) and REPORT.md table correct
- [x] Full CLI run against demo agent: exit 0, all sample tasks pass, grade A+, 0 flags, both files written
- [x] CLI with missing tasks file exits 2 with a clean error (no traceback)
- [x] Demo agent is deterministic (same prompt -> same reply)

## Manual / not automated (and why)
- [ ] Live run against a real local model via `http` adapter — needs a running llama-server/Ollama; the adapter itself is covered by mocked-HTTP tests
- [ ] Live MARAT / Enom / receptionist adapters — documented interface only in v1, no shipped adapters to test
- [ ] Hallucination heuristic quality on real model outputs — heuristic is unit-tested on constructed cases; judging real-world precision/recall needs a labelled corpus (see README limits)
- [ ] Timeout wall-clock precision — the timeout is recorded correctly, but a timed-out agent thread is not killed (Python threads); its latency figure can include executor shutdown wait. Behaviour verified by reading, not asserted in tests
