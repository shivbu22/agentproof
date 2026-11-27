"""Runner: execute tasks against an adapter, never crash on a bad agent."""
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from .scoring import (estimate_cost_usd, estimate_tokens, hallucination_flag,
                      letter_grade, score_task)


def run_one(adapter, task):
    start = time.perf_counter()
    answer, error = "", None
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(adapter.run, task.prompt, task.context)
            answer = fut.result(timeout=task.timeout_seconds)
        if not isinstance(answer, str):
            answer = str(answer)
    except FutureTimeout:
        error = f"timeout after {task.timeout_seconds}s"
    except Exception as e:  # agent crash = failed task, never a harness crash
        error = f"{type(e).__name__}: {e}"
    latency_ms = round((time.perf_counter() - start) * 1000)

    if error:
        scored = {"success": False, "missing": list(task.expected_substrings),
                  "tool_parsed": None, "tool_ok": not task.expected_tool}
        flagged, novel = False, []
    else:
        scored = score_task(task, answer)
        flagged, novel = hallucination_flag(task, answer)

    tokens = estimate_tokens(task.prompt, task.context, answer)
    return {
        "id": task.id, "category": task.category, "prompt": task.prompt,
        "answer": answer, "error": error,
        "success": scored["success"], "missing": scored["missing"],
        "expected_tool": task.expected_tool or None,
        "tool_parsed": scored["tool_parsed"], "tool_ok": scored["tool_ok"],
        "latency_ms": latency_ms,
        "est_tokens": tokens, "est_cost_usd": estimate_cost_usd(tokens),
        "hallucination_flag": flagged, "novel_words": novel,
    }


def run_all(adapter, tasks):
    results = [run_one(adapter, t) for t in tasks]
    total = len(results)
    passed = sum(1 for r in results if r["success"])
    rate = round(passed / total * 100, 2) if total else 0.0
    per_category = {}
    for cat in sorted({r["category"] for r in results}):
        rows = [r for r in results if r["category"] == cat]
        ok = sum(1 for r in rows if r["success"])
        per_category[cat] = {"total": len(rows), "passed": ok,
                             "success_rate": round(ok / len(rows) * 100, 2)}
    aggregate = {
        "agent": getattr(adapter, "name", "unknown"),
        "total": total, "passed": passed, "failed": total - passed,
        "success_rate": rate, "grade": letter_grade(rate),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / total) if total else 0,
        "total_est_tokens": sum(r["est_tokens"] for r in results),
        "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in results), 6),
        "hallucination_flags": sum(1 for r in results if r["hallucination_flag"]),
        "errors": sum(1 for r in results if r["error"]),
        "per_category": per_category,
    }
    return {"aggregate": aggregate, "results": results}
