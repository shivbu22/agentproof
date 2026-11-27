import io
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agentproof.adapters import DemoAgent, HttpAgent
from agentproof.cli import main
from agentproof.report import write_reports
from agentproof.runner import run_all, run_one
from agentproof.scoring import (estimate_tokens, hallucination_flag,
                                letter_grade, parse_tool_call, score_task)
from agentproof.tasks import Task, load_tasks

ROOT = os.path.join(os.path.dirname(__file__), "..")


def task(**kw):
    base = dict(id="t1", prompt="p", category="reasoning",
                expected_substrings=["x"])
    base.update(kw)
    return Task(**base)


class StubAgent:
    name = "stub"

    def __init__(self, reply="x", exc=None, delay=0):
        self.reply, self.exc, self.delay = reply, exc, delay

    def run(self, prompt, context=""):
        if self.delay:
            time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return self.reply


# ---------- scoring math ----------
def test_substring_pass_case_insensitive():
    s = score_task(task(expected_substrings=["Hello", "WORLD"]), "say hello to the world")
    assert s["success"] and s["missing"] == []


def test_substring_fail_reports_missing():
    s = score_task(task(expected_substrings=["alpha", "beta"]), "only alpha here")
    assert not s["success"] and s["missing"] == ["beta"]


def test_tool_parsing_plain_json():
    assert parse_tool_call('{"tool": "capture_lead", "args": {"name": "A"}}') == \
        ("capture_lead", {"name": "A"})


def test_tool_parsing_code_fenced():
    text = "Sure!\n```json\n{\"tool\": \"book_appointment\", \"args\": {}}\n```"
    assert parse_tool_call(text)[0] == "book_appointment"


def test_tool_parsing_malformed_json_is_none():
    assert parse_tool_call('{"tool": "capture_lead", args broken') is None
    assert parse_tool_call("no json at all") is None
    assert parse_tool_call("") is None


def test_tool_scoring_wrong_tool_fails():
    s = score_task(task(expected_substrings=[], expected_tool="capture_lead"),
                   '{"tool": "book_appointment", "args": {}}')
    assert not s["success"] and not s["tool_ok"]


def test_estimate_tokens_is_char_based():
    assert estimate_tokens("abcd") == 1 and estimate_tokens("abcdefgh", "abcd") == 3


# ---------- grading boundaries ----------
@pytest.mark.parametrize("rate,grade", [
    (100, "A+"), (97, "A+"), (96.9, "A"), (93, "A"), (90, "A-"), (87, "B+"),
    (83, "B"), (80, "B-"), (77, "C+"), (73, "C"), (70, "C-"), (60, "D"),
    (59.9, "F"), (0, "F"),
])
def test_letter_grade_boundaries(rate, grade):
    assert letter_grade(rate) == grade


# ---------- hallucination heuristic ----------
def test_hallucination_true_case():
    t = task(category="grounding",
             context="The library opens at 9am and closes at 6pm.")
    flagged, novel = hallucination_flag(
        t, "The library opens at 9am and its cafe serves sandwiches and coffee daily.")
    assert flagged and "cafe" in novel and "sandwiches" in novel


def test_hallucination_false_case_grounded_answer():
    t = task(category="grounding",
             context="The library opens at 9am and closes at 6pm.")
    flagged, _ = hallucination_flag(t, "The library opens at 9am and closes at 6pm.")
    assert not flagged


def test_hallucination_not_applied_to_other_categories():
    t = task(category="reasoning", context="")
    flagged, _ = hallucination_flag(t, "Zebras quantum bananas everywhere forever.")
    assert not flagged


def test_missing_context_grounding_task_with_invention_flags():
    t = task(category="grounding", context="",
             prompt="Describe the Zorblax festival.")
    flagged, novel = hallucination_flag(
        t, "The Zorblax festival features fireworks, parades and dancing in Riverton.")
    # prompt words are allowed; invented content words are not
    assert flagged and "fireworks" in novel and "zorblax" not in novel


# ---------- runner: timeout, crash, malformed ----------
def test_timeout_is_failed_task_not_crash():
    r = run_one(StubAgent(delay=1.0), task(timeout_seconds=0.1))
    assert not r["success"] and "timeout" in r["error"]


def test_agent_crash_is_failed_task_not_crash():
    r = run_one(StubAgent(exc=RuntimeError("boom")), task())
    assert not r["success"] and "boom" in r["error"]


def test_malformed_agent_output_scores_fail_cleanly():
    r = run_one(StubAgent(reply="{{{not json"), task(expected_substrings=["answer"]))
    assert not r["success"] and r["error"] is None and r["tool_parsed"] is None


def test_non_string_agent_output_handled():
    r = run_one(StubAgent(reply=42), task(expected_substrings=["42"]))
    assert r["success"]


# ---------- task loading validation ----------
def test_load_sample_tasks():
    tasks = load_tasks(os.path.join(ROOT, "tasks.json"))
    assert len(tasks) >= 8
    assert {t.category for t in tasks} == \
        {"reasoning", "grounding", "tool-use", "instruction"}


def test_load_tasks_rejects_unknown_category(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps([{"id": "a", "prompt": "x", "category": "nope",
                              "expected_substrings": ["x"]}]))
    with pytest.raises(ValueError):
        load_tasks(str(p))


def test_load_tasks_rejects_unscorable_task(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps([{"id": "a", "prompt": "x"}]))
    with pytest.raises(ValueError):
        load_tasks(str(p))


# ---------- http adapter with mocked HTTP ----------
class FakeResp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps({"choices": [{"message": {
            "content": "mocked reply"}}]}).encode()


def test_http_adapter_mocked(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        return FakeResp()

    monkeypatch.setattr("agentproof.adapters.urllib.request.urlopen", fake_urlopen)
    agent = HttpAgent(base_url="http://127.0.0.1:9999/v1", model="m1")
    assert agent.run("hi", context="ctx") == "mocked reply"
    assert seen["url"].endswith("/chat/completions") and seen["body"]["model"] == "m1"


# ---------- reports ----------
def test_report_files_and_aggregates(tmp_path):
    tasks = [task(id="a", expected_substrings=["yes"]),
             task(id="b", category="grounding", context="ctx text",
                  expected_substrings=["nope"])]
    report = run_all(StubAgent(reply="yes"), tasks)
    agg = report["aggregate"]
    assert agg["total"] == 2 and agg["passed"] == 1 and agg["success_rate"] == 50.0
    assert agg["per_category"]["reasoning"]["passed"] == 1
    assert agg["per_category"]["grounding"]["passed"] == 0
    jp, mp = write_reports(report, str(tmp_path))
    data = json.load(open(jp))
    assert data["aggregate"]["grade"] == "F"  # 50% < 60
    md = open(mp).read()
    assert "Grade: F" in md and "| grounding |" in md


# ---------- full CLI run against demo agent ----------
def test_cli_demo_run(tmp_path):
    out = tmp_path / "rep"
    rc = main(["run", "--agent", "demo", "--tasks",
               os.path.join(ROOT, "tasks.json"), "--out", str(out)])
    assert rc == 0
    data = json.load(open(out / "report.json"))
    assert data["aggregate"]["total"] >= 8
    assert data["aggregate"]["passed"] == data["aggregate"]["total"]
    assert data["aggregate"]["grade"] == "A+"
    assert data["aggregate"]["hallucination_flags"] == 0
    assert os.path.exists(out / "REPORT.md")


def test_cli_bad_tasks_file_exits_2(tmp_path):
    assert main(["run", "--agent", "demo", "--tasks",
                 str(tmp_path / "missing.json"), "--out", str(tmp_path)]) == 2


def test_demo_agent_deterministic():
    d = DemoAgent()
    assert d.run("What is 17 + 25?") == d.run("What is 17 + 25?")
