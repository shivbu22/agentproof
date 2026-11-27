"""Task loading and validation."""
import json
from dataclasses import dataclass, field

CATEGORIES = ("reasoning", "grounding", "tool-use", "instruction")


@dataclass
class Task:
    id: str
    prompt: str
    category: str = "reasoning"
    context: str = ""
    expected_substrings: list = field(default_factory=list)
    expected_tool: str = ""
    timeout_seconds: float = 30.0

    def validate(self):
        if not self.id:
            raise ValueError("task is missing 'id'")
        if not self.prompt:
            raise ValueError(f"task {self.id!r} is missing 'prompt'")
        if self.category not in CATEGORIES:
            raise ValueError(
                f"task {self.id!r} has unknown category {self.category!r}; "
                f"expected one of {CATEGORIES}")
        if not self.expected_substrings and not self.expected_tool:
            raise ValueError(
                f"task {self.id!r} has neither expected_substrings nor "
                "expected_tool — there is nothing to score")
        if self.timeout_seconds <= 0:
            raise ValueError(f"task {self.id!r} timeout_seconds must be > 0")


def load_tasks(path):
    """Load tasks from a JSON file: a list, or {"tasks": [...]}."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("tasks")
    if not isinstance(data, list):
        raise ValueError("tasks file must be a JSON list or {'tasks': [...]}")
    tasks = []
    seen = set()
    for raw in data:
        if not isinstance(raw, dict):
            raise ValueError(f"task entry is not an object: {raw!r}")
        t = Task(
            id=str(raw.get("id", "")),
            prompt=str(raw.get("prompt", "")),
            category=str(raw.get("category", "reasoning")),
            context=str(raw.get("context", "") or ""),
            expected_substrings=[str(s) for s in raw.get("expected_substrings", [])],
            expected_tool=str(raw.get("expected_tool", "") or ""),
            timeout_seconds=float(raw.get("timeout_seconds", 30.0)),
        )
        t.validate()
        if t.id in seen:
            raise ValueError(f"duplicate task id {t.id!r}")
        seen.add(t.id)
        tasks.append(t)
    if not tasks:
        raise ValueError("tasks file contains no tasks")
    return tasks
