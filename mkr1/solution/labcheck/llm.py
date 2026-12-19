"""Мінімальний клієнт OpenAI-сумісного API (llama-server, Ollama, LM Studio, OpenAI).

Лише стандартна бібліотека: викладачу не треба ставити зайві пакети.
"""
from __future__ import annotations

import json
import os
import threading
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class LLMStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    failures: int = 0

    def as_dict(self) -> dict:
        return dict(calls=self.calls, prompt_tokens=self.prompt_tokens,
                    completion_tokens=self.completion_tokens,
                    seconds=round(self.seconds, 1), failures=self.failures)


@dataclass
class LLM:
    base_url: str = field(default_factory=lambda: os.environ.get("LABCHECK_BASE_URL", "http://127.0.0.1:8081/v1"))
    model: str = field(default_factory=lambda: os.environ.get("LABCHECK_MODEL", "qwen3-4b-instruct-2507"))
    api_key: str = field(default_factory=lambda: os.environ.get("LABCHECK_API_KEY", "none"))
    timeout: int = 300
    max_tokens: int = 1500  # для виділення вимог; суддя передає менше
    stats: LLMStats = field(default_factory=LLMStats)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def ping(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url.rstrip("/") + "/models",
                                         headers={"Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status == 200
        except Exception:
            return False

    def chat(self, system: str, user: str, json_mode: bool = True, max_tokens: int | None = None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = json.dumps(body).encode("utf-8")
        last_err = None
        for attempt in range(3):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    self.base_url.rstrip("/") + "/chat/completions", data=data,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                usage = resp.get("usage") or {}
                with self._lock:
                    self.stats.seconds += time.time() - t0
                    self.stats.calls += 1
                    self.stats.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self.stats.completion_tokens += int(usage.get("completion_tokens", 0))
                return resp["choices"][0]["message"].get("content") or ""
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                self.stats.seconds += time.time() - t0
                last_err = e
                time.sleep(2 * (attempt + 1))
        self.stats.failures += 1
        raise RuntimeError(f"LLM недоступна: {last_err}")

    def chat_json(self, system: str, user: str, max_tokens: int | None = None) -> dict:
        """Запит з очікуванням JSON; одна повторна спроба, якщо модель повернула не JSON."""
        for attempt in range(2):
            text = self.chat(system, user, max_tokens=max_tokens)
            obj = parse_json(text)
            if obj is not None:
                return obj
            user = user + "\n\nВідповідь має бути ЛИШЕ валідним JSON-об'єктом."
        self.stats.failures += 1
        return {}


def parse_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None
