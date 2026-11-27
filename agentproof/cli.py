"""CLI: python -m agentproof run --agent demo --tasks tasks.json --out report/"""
import argparse
import sys

from .adapters import get_adapter
from .report import write_reports
from .runner import run_all
from .tasks import load_tasks


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentproof",
                                     description="Eval harness for local AI agents")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a task set against an agent")
    run.add_argument("--agent", default="demo", choices=["demo", "http"])
    run.add_argument("--tasks", required=True, help="path to tasks JSON")
    run.add_argument("--out", default="report", help="output directory")
    run.add_argument("--base-url", default=None, help="http agent base URL")
    run.add_argument("--model", default=None, help="http agent model")
    run.add_argument("--api-key", default=None, help="http agent API key (optional, local endpoints need none)")
    args = parser.parse_args(argv)

    try:
        tasks = load_tasks(args.tasks)
    except (OSError, ValueError) as e:
        print(f"error: cannot load tasks: {e}", file=sys.stderr)
        return 2
    kwargs = {}
    if args.base_url:
        kwargs["base_url"] = args.base_url
    if args.model:
        kwargs["model"] = args.model
    if args.api_key:
        kwargs["api_key"] = args.api_key
    adapter = get_adapter(args.agent, **kwargs)

    report = run_all(adapter, tasks)
    json_path, md_path = write_reports(report, args.out)
    a = report["aggregate"]
    print(f"agent={a['agent']} tasks={a['total']} passed={a['passed']} "
          f"success={a['success_rate']}% grade={a['grade']} "
          f"avg_latency={a['avg_latency_ms']}ms flags={a['hallucination_flags']}")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
