"""Report writers: report.json + REPORT.md report card."""
import json
import os


def write_reports(report, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    a = report["aggregate"]
    lines = [
        f"# AgentProof Report Card — {a['agent']}",
        "",
        f"## Grade: {a['grade']}  ({a['success_rate']}% — {a['passed']}/{a['total']} tasks passed)",
        "",
        f"- Average latency: {a['avg_latency_ms']} ms",
        f"- Estimated tokens: {a['total_est_tokens']} (character-based estimate, not measured)",
        f"- Estimated cost: ${a['total_est_cost_usd']} (estimate only, illustrative rate)",
        f"- Hallucination flags (grounding heuristic): {a['hallucination_flags']}",
        f"- Agent errors/timeouts: {a['errors']}",
        "",
        "## Per category",
        "",
        "| Category | Passed | Total | Success rate |",
        "|---|---|---|---|",
    ]
    for cat, s in sorted(a["per_category"].items()):
        lines.append(f"| {cat} | {s['passed']} | {s['total']} | {s['success_rate']}% |")
    lines += ["", "## Per task", "",
              "| Task | Category | Result | Latency (ms) | Tool | Hallucination flag |",
              "|---|---|---|---|---|---|"]
    for r in report["results"]:
        result = "ERROR: " + r["error"] if r["error"] else ("PASS" if r["success"] else "FAIL")
        tool = r["tool_parsed"] or "—"
        lines.append(f"| {r['id']} | {r['category']} | {result} | {r['latency_ms']} | "
                     f"{tool} | {'YES' if r['hallucination_flag'] else 'no'} |")
    lines += ["",
              "_Token and cost figures are character-based estimates. The hallucination "
              "flag is a transparent heuristic (see README), not a detector._", ""]
    md_path = os.path.join(out_dir, "REPORT.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    return json_path, md_path
