"""Anthropic-compatible LLM client.

The client reads credentials from environment variables. Secrets must not be
stored in project files.
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is optional at runtime.
    load_dotenv = None


class LLMClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    auth_token: str
    model: str
    timeout_s: float = 60.0

    @classmethod
    def from_env(cls, timeout_s: float = 60.0) -> "LLMConfig":
        if load_dotenv is not None:
            load_dotenv()
        base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
        auth_token = os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip()
        model = os.getenv("ANTHROPIC_MODEL", "").strip()
        if not base_url:
            raise LLMClientError("ANTHROPIC_BASE_URL is not set.")
        if not auth_token:
            raise LLMClientError("ANTHROPIC_AUTH_TOKEN is not set.")
        if not model:
            raise LLMClientError("ANTHROPIC_MODEL is not set.")
        timeout_text = os.getenv("ANTHROPIC_TIMEOUT_S", "").strip()
        if timeout_text:
            try:
                timeout_s = float(timeout_text)
            except ValueError as exc:
                raise LLMClientError("ANTHROPIC_TIMEOUT_S must be a number.") from exc
        return cls(base_url=base_url.rstrip("/"), auth_token=auth_token, model=model, timeout_s=timeout_s)


class LLMClient:
    def __init__(self, config: LLMConfig | None = None, timeout_s: float = 60.0) -> None:
        self.config = config or LLMConfig.from_env(timeout_s=timeout_s)

    @classmethod
    def from_env_or_none(cls, timeout_s: float = 60.0) -> "LLMClient | None":
        try:
            return cls(timeout_s=timeout_s)
        except LLMClientError:
            return None

    def messages(
        self,
        prompt: str,
        system: str = "You are a careful structured JSON generator.",
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            self._messages_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.config.auth_token,
                "Authorization": f"Bearer {self.config.auth_token}",
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"LLM HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMClientError(f"LLM request timed out after {self.config.timeout_s:g}s.") from exc
        except OSError as exc:
            raise LLMClientError(f"LLM request failed while reading response: {exc}") from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMClientError("LLM response is not valid JSON.") from exc
        return self._extract_text(data)

    def _messages_url(self) -> str:
        base = self.config.base_url
        return base if base.endswith("/v1/messages") else f"{base}/v1/messages"

    def _extract_text(self, data: dict[str, Any]) -> str:
        if "content" in data and isinstance(data["content"], list):
            chunks = []
            for item in data["content"]:
                if isinstance(item, dict) and item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    chunks.append(item)
            text = "".join(chunks).strip()
            if text:
                return text
        if "choices" in data and data["choices"]:
            message = data["choices"][0].get("message", {})
            content = message.get("content")
            if isinstance(content, str):
                return content
        raise LLMClientError("LLM response did not contain text content.")
