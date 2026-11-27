"""Scoring: success, tool-call parsing, hallucination heuristic, grades."""
import json
import re

# Illustrative only — a rough hosted-small-model price used to turn the
# character-based token estimate into a cost *estimate*. Not a bill.
EST_USD_PER_1K_TOKENS = 0.001

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "is", "are",
    "was", "were", "it", "its", "this", "that", "with", "for", "by", "as",
    "from", "has", "have", "had", "will", "would", "can", "could", "should",
    "about", "into", "over", "after", "before", "there", "their", "they",
    "them", "then", "than", "also", "just", "only",
}

GRADES = [(97, "A+"), (93, "A"), (90, "A-"), (87, "B+"), (83, "B"),
          (80, "B-"), (77, "C+"), (73, "C"), (70, "C-"), (60, "D")]


def letter_grade(success_rate_percent: float) -> str:
    for threshold, grade in GRADES:
        if success_rate_percent >= threshold:
            return grade
    return "F"


def parse_tool_call(text: str):
    """Return (tool_name, args) if the reply contains a JSON tool call.

    Tolerates code fences and surrounding prose. Returns None otherwise —
    malformed JSON is not a tool call.
    """
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
        args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
        return obj["tool"], args
    return None


def content_words(text: str):
    words = re.findall(r"[a-z][a-z']+", (text or "").lower())
    return {w.strip("'") for w in words if len(w) >= 4 and w not in STOPWORDS}


def hallucination_flag(task, answer: str):
    """Grounding heuristic: flag when a grounding answer asserts >=2 content
    words that appear in NEITHER the task context NOR the prompt.

    Returns (flagged: bool, novel_words: sorted list). This is a transparent
    heuristic, not a detector — see README for its limits.
    """
    if task.category != "grounding":
        return False, []
    allowed = content_words(task.context) | content_words(task.prompt)
    novel = sorted(content_words(answer) - allowed)
    return len(novel) >= 2, novel


def estimate_tokens(*texts) -> int:
    """Character-based estimate: ~4 chars/token, labelled an estimate."""
    return sum(len(t or "") for t in texts) // 4


def estimate_cost_usd(tokens: int) -> float:
    return round(tokens / 1000 * EST_USD_PER_1K_TOKENS, 6)


def score_task(task, answer: str):
    """Return dict: success, missing substrings, parsed tool, tool_ok."""
    low = (answer or "").lower()
    missing = [s for s in task.expected_substrings if s.lower() not in low]
    tool = parse_tool_call(answer or "")
    tool_ok = True
    if task.expected_tool:
        tool_ok = bool(tool) and tool[0] == task.expected_tool
    success = not missing and tool_ok
    return {"success": success, "missing": missing,
            "tool_parsed": tool[0] if tool else None, "tool_ok": tool_ok}
