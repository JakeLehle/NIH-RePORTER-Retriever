"""Minimal client for a local Ollama server (https://ollama.com).

Only the standard library + requests; talks to the documented REST API:
  GET  /api/tags   list installed models
  POST /api/chat   chat completion (stream=false)
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

import requests

log = logging.getLogger(__name__)

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    pass


class OllamaClient:
    """Ollama chat client.

    Speed-related settings (none of them change what a grant digest is keyed on
    in the cache, see ``content_key``):
      think               False sends ``"think": false`` at the top level of the
                          request, which switches off reasoning ("thinking") output
                          on models such as qwen3 - about 2x faster digests in
                          testing. None leaves the model's default.
      num_ctx             context window for portfolio synthesis calls.
      num_ctx_digest      smaller context window for per-grant digest calls (less
                          GPU memory, faster); raised automatically for long grants.
      num_predict_digest  cap on tokens generated per digest (stops runaway replies).
    """

    def __init__(self, model: str, host: str = "http://localhost", port: int = 11434,
                 temperature: float = 0.2, num_ctx: int = 32768, timeout: float = 900,
                 seed: int | None = 42, keep_alive: str = "30m", max_retries: int = 2,
                 think: bool | None = False, num_ctx_digest: int | None = 8192,
                 num_predict_digest: int | None = 1536,
                 session: requests.Session | None = None):
        host = host.rstrip("/")
        if not host.startswith("http"):
            host = f"http://{host}"
        self.base_url = f"{host}:{port}" if port else host
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = int(num_ctx)
        self.num_ctx_digest = int(num_ctx_digest) if num_ctx_digest else self.num_ctx
        self.num_predict_digest = int(num_predict_digest) if num_predict_digest else None
        self.think = think
        self._think_supported = True
        self._lock = threading.Lock()
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.max_retries = max_retries
        self.session = session or requests.Session()

    @property
    def options(self) -> dict[str, Any]:
        """Options used for synthesis calls (also recorded in summary metadata)."""
        opts: dict[str, Any] = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.seed is not None:
            opts["seed"] = self.seed
        return opts

    def settings(self) -> dict[str, Any]:
        """All model settings, for the summary metadata."""
        return {"model": self.model, "temperature": self.temperature, "seed": self.seed,
                "think": self.think if self._think_supported else None,
                "num_ctx": self.num_ctx, "num_ctx_digest": self.num_ctx_digest,
                "num_predict_digest": self.num_predict_digest}

    def content_key(self) -> list[Any]:
        """Settings that change what the model writes. Speed settings (context size,
        thinking, output cap, parallelism) are deliberately left out so tuning them
        does not invalidate cached digests."""
        return [self.model, self.temperature, self.seed]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "OllamaClient":
        think = cfg.get("think", False)
        return cls(
            model=cfg["model"],
            host=cfg.get("host", "http://localhost"),
            port=cfg.get("port", 11434),
            temperature=float(cfg.get("temperature", 0.2)),
            num_ctx=int(cfg.get("num_ctx", 32768)),
            timeout=float(cfg.get("timeout_seconds", 900)),
            seed=cfg.get("seed", 42),
            keep_alive=str(cfg.get("keep_alive", "30m")),
            think=None if think is None else bool(think),
            num_ctx_digest=cfg.get("num_ctx_digest", 8192),
            num_predict_digest=cfg.get("num_predict_digest", 1536),
        )

    def installed_models(self) -> set[str]:
        try:
            resp = self.session.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
        except requests.RequestException as err:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url} ({err}). Start it with `ollama serve`, "
                f"or fix summarize.ollama.host/port in the config."
            ) from err
        return {m.get("name") for m in resp.json().get("models", []) if m.get("name")}

    def check_model(self, model: str) -> None:
        names = self.installed_models()
        if not names & {model, f"{model}:latest"}:
            raise LLMError(
                f"Model '{model}' is not installed in Ollama at {self.base_url}. "
                f"Run `ollama pull {model}`. Installed: {', '.join(sorted(names)) or 'none'}")

    def embed(self, texts: list[str], model: str, batch: int = 32) -> list[list[float]]:
        """Embedding vectors from Ollama's /api/embed (one per text, same order).

        nomic-embed-text models expect a task prefix; documents get
        "search_document: ". Long texts are truncated by Ollama."""
        prefix = "search_document: " if "nomic" in model else ""
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            chunk = [prefix + (t or " ") for t in texts[i:i + batch]]
            payload = {"model": model, "input": chunk, "truncate": True, "keep_alive": self.keep_alive}
            last: Exception | None = None
            for attempt in range(1, self.max_retries + 2):
                try:
                    resp = self.session.post(f"{self.base_url}/api/embed", json=payload, timeout=self.timeout)
                    if resp.status_code != 200:
                        raise LLMError(f"Ollama embed HTTP {resp.status_code}: {resp.text[:300]}")
                    vecs = resp.json().get("embeddings") or []
                    if len(vecs) != len(chunk):
                        raise LLMError(f"Ollama returned {len(vecs)} embeddings for {len(chunk)} texts")
                    out.extend(vecs)
                    break
                except (requests.RequestException, LLMError, ValueError) as err:
                    last = err
                    log.warning("Ollama embed failed (attempt %d): %s", attempt, err)
                    if attempt <= self.max_retries:
                        time.sleep(min(30, 2 ** attempt))
            else:
                raise LLMError(f"Ollama embed failed after retries: {last}")
        return out

    def check(self) -> None:
        """Fail early with a helpful message if the server or model is missing."""
        try:
            resp = self.session.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
        except requests.RequestException as err:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url} ({err}). Start it with `ollama serve`, "
                f"or fix summarize.ollama.host/port in the config."
            ) from err
        names = {m.get("name") for m in resp.json().get("models", [])}
        wanted = {self.model, f"{self.model}:latest"}
        if not names & wanted:
            raise LLMError(
                f"Model '{self.model}' is not installed in Ollama at {self.base_url}. "
                f"Run `ollama pull {self.model}`. Installed: {', '.join(sorted(n for n in names if n)) or 'none'}"
            )

    def chat(self, system: str, user: str, json_mode: bool = False,
             num_ctx: int | None = None, num_predict: int | None = None) -> str:
        options = dict(self.options)
        if num_ctx:
            options["num_ctx"] = int(num_ctx)
        if num_predict:
            options["num_predict"] = int(num_predict)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if json_mode:
            payload["format"] = "json"
        last: Exception | None = None
        attempt = 0
        while attempt <= self.max_retries:
            if self.think is not None and self._think_supported:
                payload["think"] = self.think
            else:
                payload.pop("think", None)
            try:
                resp = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
                    # Model (or Ollama version) does not support the think switch:
                    # drop it for this client and retry straight away.
                    with self._lock:
                        if self._think_supported:
                            log.warning("Model %s does not accept the 'think' setting (%s); "
                                        "continuing without it", self.model, resp.text[:200])
                        self._think_supported = False
                    continue
                if resp.status_code != 200:
                    raise LLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
                content = resp.json().get("message", {}).get("content", "")
                return THINK_RE.sub("", content).strip()
            except (requests.RequestException, LLMError, ValueError) as err:
                last = err
                attempt += 1
                log.warning("Ollama call failed (attempt %d): %s", attempt, err)
                if attempt <= self.max_retries:
                    time.sleep(min(30, 2 ** attempt))
        raise LLMError(f"Ollama call failed after retries: {last}")

    def digest_ctx(self, system: str, user: str) -> int:
        """Context window for one digest call: num_ctx_digest, raised (up to num_ctx)
        when the prompt plus the output cap would not fit (~3.5 characters/token)."""
        needed = int((len(system) + len(user)) / 3.5) + (self.num_predict_digest or 1024) + 256
        ctx = self.num_ctx_digest
        while ctx < needed and ctx < self.num_ctx:
            ctx *= 2
        return min(ctx, max(self.num_ctx, self.num_ctx_digest))

    def chat_json(self, system: str, user: str, digest: bool = False) -> dict[str, Any]:
        """Chat in JSON mode; one retry with a reminder if the reply does not parse.
        ``digest=True`` uses the per-grant context size and output cap."""
        kw: dict[str, Any] = {}
        if digest:
            kw = {"num_ctx": self.digest_ctx(system, user), "num_predict": self.num_predict_digest}
        reply = self.chat(system, user, json_mode=True, **kw)
        try:
            return parse_json_reply(reply)
        except ValueError:
            reply = self.chat(system, user + "\n\nReply with ONE valid JSON object only.", json_mode=True, **kw)
            return parse_json_reply(reply)


def parse_json_reply(text: str) -> dict[str, Any]:
    text = THINK_RE.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"No JSON object in model reply: {text[:200]}")
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Model reply is JSON but not an object")
    return obj
