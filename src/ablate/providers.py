"""Model providers: Anthropic, OpenAI-compatible, and an offline Mock.

A provider does three things:
  choose()              - FORCED single tool choice given a menu (the measurement)
  generate_tasks()      - write realistic user requests for a tool
  rewrite_description() - write a compact replacement description

API keys are read from environment variables only and are never logged.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time

import httpx
from collections import Counter

from .config import ModelSpec
from .core import Choice, Tool, menu_names

SYSTEM_PROMPT = (
    "You are an assistant with a set of tools. For the user's request, pick the ONE tool "
    "that best fits and call it with plausible arguments. Always call a tool; do not answer in text."
)


def _retryable(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    code = getattr(exc, "status_code", None)
    if code in (408, 409, 429, 500, 502, 503, 504, 529):
        return True
    return any(s in name for s in ("ratelimit", "timeout", "connection", "overloaded", "internalserver"))


def with_retries(fn, attempts: int = 6):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we re-raise non-retryable
            last = exc
            if not _retryable(exc) or i == attempts - 1:
                raise
            time.sleep(min(30.0, 2.0 ** i) + random.random())
    raise last  # pragma: no cover


class Provider:
    name = "base"
    model = ""
    is_mock = False

    def choose(self, system: str, user: str, tools: list[Tool], seed: int) -> Choice:
        raise NotImplementedError

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        raise NotImplementedError

    # ---- LLM-backed helpers (Mock overrides these with heuristics) ----
    def generate_tasks(self, tool: Tool, siblings: list[Tool], n: int) -> list[str]:
        sib = "\n".join(f"- {s.name}: {s.description[:120]}" for s in siblings if s.qname != tool.qname)[:3000]
        prompt = (
            f"Write {n} DIFFERENT realistic requests that a person might type to an AI assistant, "
            f"where this tool is the right one to use.\n\n"
            f"Tool name: {tool.name}\nTool description: {tool.description}\n"
            f"Tool parameters (JSON schema): {json.dumps(tool.schema_for_model())[:1500]}\n\n"
            f"Other tools that exist (the request must NOT be better served by these):\n{sib or '(none)'}\n\n"
            "Rules: write like a real user (casual, specific, with concrete values). "
            "Never mention the tool name or the word 'tool'. Vary length and phrasing. "
            "Do not copy the description. Output ONLY a JSON array of strings."
        )
        out = self.complete("You write realistic test requests for evaluating AI tool selection.", prompt, 1200)
        return parse_json_list(out)[:n]

    def rewrite_description(self, tool: Tool, siblings: list[Tool], max_chars: int, hints: list[str]) -> str:
        sib = "\n".join(f"- {s.name}: {s.description[:100]}" for s in siblings if s.qname != tool.qname)[:2500]
        hint_txt = ("\nThese other tools are often confused with this one: " + ", ".join(hints)) if hints else ""
        prompt = (
            f"Rewrite the description of this tool so an AI agent picks it exactly when it should.\n\n"
            f"Tool name: {tool.name}\nCurrent description: {tool.description}\n"
            f"Parameters: {json.dumps(tool.schema_for_model())[:1500]}\n"
            f"Sibling tools:\n{sib or '(none)'}{hint_txt}\n\n"
            f"Rules: at most {max_chars} characters. Say what it does and when to use it, and when NOT to "
            "(point to a sibling by name if relevant). Only use facts present in the name, current description or "
            "parameters - do NOT invent capabilities, limits or behaviour. Output ONLY the new description text."
        )
        return clean_text(self.complete("You write precise, compact tool descriptions.", prompt, 400))


def parse_json_list(text: str) -> list[str]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [str(x).strip() for x in data if isinstance(x, str) and x.strip()]


def clean_text(text: str) -> str:
    text = text.strip().strip('"').strip()
    text = re.sub(r"^(description|new description)\s*:\s*", "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


# --------------------------------------------------------------------------- Anthropic
class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, spec: ModelSpec):
        import anthropic  # lazy

        key_env = spec.api_key_env or "ANTHROPIC_API_KEY"
        key = os.environ.get(key_env)
        if not key:
            raise RuntimeError(f"Set the {key_env} environment variable (it is never written to disk or logs).")
        self.client = anthropic.Anthropic(api_key=key, max_retries=0)
        self.model = spec.name
        self.temperature = spec.temperature

    def _create(self, **kw):
        """Send the request; if the model rejects `temperature`, remember that and retry without it."""
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        try:
            return self.client.messages.create(model=self.model, **kw)
        except Exception as exc:  # noqa: BLE001
            if "temperature" in str(exc).lower() and "temperature" in kw:
                self.temperature = None
                kw.pop("temperature")
                return self.client.messages.create(model=self.model, **kw)
            raise

    def choose(self, system, user, tools, seed):
        names = menu_names(tools)
        payload = [
            {"name": names[t.qname], "description": t.description or t.name, "input_schema": t.schema_for_model()}
            for t in tools
        ]

        def call():
            return self._create(
                max_tokens=512, system=system, messages=[{"role": "user", "content": user}],
                tools=payload, tool_choice={"type": "any"},
            )

        try:
            resp = with_retries(call)
        except Exception as exc:  # noqa: BLE001
            return Choice(None, error=f"{type(exc).__name__}: {str(exc)[:200]}")
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", None)
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use":
                return Choice(block.name, dict(block.input or {}), in_tok)
        return Choice(None, {}, in_tok)

    def complete(self, system, user, max_tokens=1024):
        def call():
            return self._create(max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])

        resp = with_retries(call)
        return "".join(getattr(b, "text", "") for b in resp.content)


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, spec: ModelSpec):
        import openai  # lazy

        key_env = spec.api_key_env or "OPENAI_API_KEY"
        key = os.environ.get(key_env)
        if not key:
            raise RuntimeError(f"Set the {key_env} environment variable (it is never written to disk or logs).")
        self.client = openai.OpenAI(api_key=key, base_url=spec.base_url or os.environ.get("OPENAI_BASE_URL"), max_retries=0)
        self.model = spec.name
        self.temperature = spec.temperature
        self.tool_choice = spec.tool_choice

    def _create(self, **kw):
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        try:
            return self.client.chat.completions.create(model=self.model, **kw)
        except Exception as exc:  # noqa: BLE001
            if "temperature" in str(exc).lower() and "temperature" in kw:
                self.temperature = None
                kw.pop("temperature")
                return self.client.chat.completions.create(model=self.model, **kw)
            raise

    def choose(self, system, user, tools, seed):
        names = menu_names(tools)
        payload = [
            {"type": "function", "function": {"name": names[t.qname], "description": t.description or t.name,
                                              "parameters": t.schema_for_model()}}
            for t in tools
        ]

        def call():
            return self._create(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                tools=payload, tool_choice=self.tool_choice,
            )

        try:
            resp = with_retries(call)
        except Exception as exc:  # noqa: BLE001
            return Choice(None, error=f"{type(exc).__name__}: {str(exc)[:200]}")
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None)
        msg = resp.choices[0].message
        calls = getattr(msg, "tool_calls", None) or []
        if calls:
            fn = calls[0].function
            try:
                args = json.loads(fn.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            return Choice(fn.name, args, in_tok)
        return Choice(None, {}, in_tok)

    def complete(self, system, user, max_tokens=1024):
        def call():
            return self._create(
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )

        resp = with_retries(call)
        return resp.choices[0].message.content or ""


# --------------------------------------------------------------------------- Ollama (local, free)
class OllamaProvider(Provider):
    """Local models through Ollama's native API. No key, no cost.

    Ollama cannot FORCE a tool call, so a plain-text answer is recorded as "no tool" (a miss).
    """

    name = "ollama"

    def __init__(self, spec: ModelSpec):
        self.model = spec.name
        self.temperature = spec.temperature
        self.num_ctx = spec.num_ctx
        self.url = (spec.base_url or "http://127.0.0.1:11434").rstrip("/")

    def _chat(self, system, user, seed, max_tokens, tools=None):
        body = {
            "model": self.model, "stream": False, "think": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature, "num_predict": max_tokens},
        }
        if seed is not None:
            body["options"]["seed"] = seed
        if tools:
            body["tools"] = tools

        def call():
            r = httpx.post(f"{self.url}/api/chat", json=body, timeout=600)
            if r.status_code == 400 and "think" in r.text.lower() and "think" in body:
                body.pop("think")  # model has no thinking mode
                r = httpx.post(f"{self.url}/api/chat", json=body, timeout=600)
            r.raise_for_status()
            return r.json()

        return with_retries(call)

    def choose(self, system, user, tools, seed):
        names = menu_names(tools)
        payload = [
            {"type": "function", "function": {"name": names[t.qname], "description": t.description or t.name,
                                              "parameters": t.schema_for_model()}}
            for t in tools
        ]
        needed = len(json.dumps(payload)) // 4 + 800
        if needed > self.num_ctx:
            # Ollama silently truncates long prompts, which would corrupt the measurement.
            return Choice(None, error=f"tool menu needs ~{needed} tokens of context but num_ctx is {self.num_ctx}; raise model.num_ctx")
        try:
            data = self._chat(system, user, seed, 512, payload)
        except Exception as exc:  # noqa: BLE001
            return Choice(None, error=f"{type(exc).__name__}: {str(exc)[:200]}")
        msg = data.get("message") or {}
        in_tok = data.get("prompt_eval_count")
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function") or {}
            return Choice(fn.get("name"), dict(fn.get("arguments") or {}), in_tok)
        return Choice(None, {}, in_tok)

    def complete(self, system, user, max_tokens=1024):
        data = self._chat(system, user, None, max_tokens)
        return (data.get("message") or {}).get("content") or ""


# --------------------------------------------------------------------------- Mock
_STOP = set("a an the to of for and or in on at is are be it this that with my me i you your please can could would "
            "from by as do does what how when where which who".split())


def _tok(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    out = []
    for w in words:
        if w in _STOP or len(w) < 2:
            continue
        for suf in ("ing", "es", "s", "ed"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class MockProvider(Provider):
    """Offline stand-in for an agent: picks tools by word overlap with some noise.

    It exists ONLY to test the Ablate pipeline without API keys. Its numbers say
    nothing about real models and every report built from it is labelled MOCK.
    """

    name = "mock"
    model = "mock-lexical-v1"
    is_mock = True

    def __init__(self, spec: ModelSpec | None = None):
        self.temperature = (spec.temperature if spec else 0.7)

    def choose(self, system, user, tools, seed):
        names = menu_names(tools)
        docs = {t.qname: _tok(f"{t.name} {t.name} {t.description}") for t in tools}
        df = Counter()
        for toks in docs.values():
            df.update(set(toks))
        n = max(1, len(tools))
        q = _tok(user)
        scores = {}
        for qn, toks in docs.items():
            tf = Counter(toks)
            s = 0.0
            for w in q:
                if w in tf:
                    s += (1 + math.log(tf[w])) * (math.log((n + 1) / (df[w] + 0.5)) + 0.1)
            scores[qn] = s
        rng = random.Random(seed)
        temp = max(0.05, self.temperature) * 1.2
        mx = max(scores.values()) if scores else 0.0
        weights = {k: math.exp((v - mx) / temp) for k, v in scores.items()}
        tot = sum(weights.values()) or 1.0
        r = rng.random() * tot
        acc = 0.0
        pick = None
        for k, w in weights.items():
            acc += w
            if r <= acc:
                pick = k
                break
        in_tok = sum(t.tokens() for t in tools) + len(user) // 4 + 40
        return Choice(names[pick] if pick else None, {}, in_tok)

    def complete(self, system, user, max_tokens=1024):
        return "[]"

    def generate_tasks(self, tool, siblings, n):
        words = [w for w in _tok(tool.description) if len(w) > 3][:8] or _tok(tool.name)
        base = [
            "Can you help me with {w}?",
            "I need to {w} right now",
            "please {w} for me today",
            "quick question, how do I {w}?",
            "{w} - can you take care of that",
        ]
        out = []
        for i in range(n):
            w = words[i % len(words)] if words else tool.name
            out.append(base[i % len(base)].format(w=w))
        return out

    def rewrite_description(self, tool, siblings, max_chars, hints):
        # A deterministic, faithful-by-construction rewrite: name words + parameter names.
        params = ", ".join(sorted((tool.schema_for_model().get("properties") or {}).keys())[:5])
        base = tool.name.replace("_", " ")
        text = f"{tool.description.strip().rstrip('.')}. Use to {base}"
        if params:
            text += f" (inputs: {params})"
        if hints:
            text += f". Not for: {hints[0].split('.')[-1].replace('_', ' ')}"
        return text[:max_chars]


def make_provider(spec: ModelSpec) -> Provider:
    p = spec.provider.lower()
    if p == "anthropic":
        return AnthropicProvider(spec)
    if p in ("openai", "openai-compatible", "openai_compat"):
        return OpenAIProvider(spec)
    if p == "ollama":
        return OllamaProvider(spec)
    if p == "mock":
        return MockProvider(spec)
    raise ValueError(f"unknown provider {spec.provider!r} (use anthropic | openai | ollama | mock)")
