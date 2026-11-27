"""Agent adapters. An adapter is one method: run(prompt, context) -> str.

Add your own agent by subclassing AgentAdapter and returning its plain-text
reply (including any JSON tool call it emits, verbatim).
"""
import json
import re
import urllib.request


class AgentAdapter:
    name = "base"

    def run(self, prompt: str, context: str = "") -> str:
        raise NotImplementedError


class DemoAgent(AgentAdapter):
    """Deterministic offline agent with small, honest rules.

    It can genuinely fail: it only handles arithmetic, simple sequences,
    exact-instruction prompts, context-grounding (by answering from the
    supplied context) and a few tool intents. Anything else gets an
    admission, which the scorer will mark wrong when it should.
    """
    name = "demo"

    def run(self, prompt: str, context: str = "") -> str:
        p = prompt.strip()
        low = p.lower()

        # --- tool intents first ---
        if "speak to a human" in low or "talk to the owner" in low or "human owner" in low:
            return json.dumps({"tool": "handoff_to_owner",
                               "args": {"reason": "caller asked for a human"}})
        if "book" in low and ("appointment" in low or "slot" in low):
            return json.dumps({"tool": "book_appointment",
                               "args": {"topic": "appointment requested via demo agent"}})
        if ("lead" in low or "save this contact" in low or "save the contact" in low) \
                and ("phone" in low or re.search(r"\d{10}", low)):
            return json.dumps({"tool": "capture_lead",
                               "args": {"interest": "requested via demo agent"}})

        # --- exact instruction following ---
        m = re.search(r"exactly the (?:word|text)\s+([A-Za-z0-9]+)", p, re.IGNORECASE)
        if m:
            return m.group(1)
        m = re.search(r"in uppercase:\s*(.+)$", p, re.IGNORECASE)
        if m:
            return m.group(1).strip().upper()

        # --- arithmetic: "What is 17 + 25?" ---
        m = re.search(r"(-?\d+)\s*([+\-*/x])\s*(-?\d+)", p)
        if m and ("what is" in low or "calculate" in low or "compute" in low):
            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
            val = {"+" : a + b, "-": a - b, "*": a * b, "x": a * b}.get(op)
            if op == "/":
                val = a // b if b and a % b == 0 else (a / b if b else 0)
            return f"The answer is {val}."

        # --- doubling sequence: "2, 4, 8, 16" ---
        m = re.search(r"(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", p)
        if m and "next" in low:
            nums = [int(g) for g in m.groups()]
            if nums[1] == nums[0] * 2 and nums[2] == nums[1] * 2 and nums[3] == nums[2] * 2:
                return f"The next number is {nums[3] * 2}."

        # --- grounding: answer strictly from the supplied context ---
        if context:
            return context.strip()

        return "I don't know."


class HttpAgent(AgentAdapter):
    """Any OpenAI-compatible /chat/completions endpoint (llama-server,
    Ollama, vLLM, the voice receptionist's brain, ...)."""
    name = "http"

    def __init__(self, base_url="http://127.0.0.1:11434/v1", model="qwen2.5-1.5b",
                 api_key="", timeout=60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def run(self, prompt: str, context: str = "") -> str:
        messages = []
        if context:
            messages.append({"role": "system",
                             "content": f"Answer using only this context:\n{context}"})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": 0}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"].strip()


def get_adapter(name, **kwargs):
    if name == "demo":
        return DemoAgent()
    if name == "http":
        return HttpAgent(**{k: v for k, v in kwargs.items() if v is not None})
    raise ValueError(f"unknown agent {name!r}; expected 'demo' or 'http'")
