"""Provider-aware LLM stage runner with trace output and fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.config import LLMProviderConfig, LLMRuntimeConfig
from roadscene_agent.llm.json_utils import extract_json_object


@dataclass
class LLMStageResult:
    stage: str
    provider: str
    model: str
    source: str
    elapsed_s: float
    raw_text: str = ""
    parsed_json: dict[str, Any] | None = None
    error: str | None = None
    fallback_reason: str | None = None
    trace_files: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "provider": self.provider,
            "model": self.model,
            "source": self.source,
            "elapsed_s": round(self.elapsed_s, 3),
            "error": self.error,
            "fallback_reason": self.fallback_reason,
            "trace_files": self.trace_files,
        }


class LLMStageRunner:
    def __init__(
        self,
        runtime_config: LLMRuntimeConfig,
        lightweight_client: LLMClient | None = None,
        chat_model_factory: Callable[[LLMProviderConfig], Any] | None = None,
        stream_stdout: bool = False,
    ) -> None:
        self.runtime_config = runtime_config
        self.lightweight_client = lightweight_client
        self.chat_model_factory = chat_model_factory
        self.stream_stdout = stream_stdout
        self.results: list[LLMStageResult] = []

    def run_json_stage(
        self,
        stage: str,
        prompt: str,
        system: str = "You are a careful structured JSON generator.",
        max_tokens: int | None = None,
        temperature: float | None = None,
        trace_dir: str | Path | None = None,
    ) -> LLMStageResult:
        provider = self.runtime_config.selected_provider()
        max_tokens = provider.max_tokens if max_tokens is None else max_tokens
        temperature = provider.temperature if temperature is None else temperature
        start = time.perf_counter()
        raw_text = ""
        parsed: dict[str, Any] | None = None
        error: str | None = None
        fallback_reason: str | None = None
        source = "unavailable"

        if self.runtime_config.use_langchain:
            try:
                raw_text = self._invoke_langchain(provider, prompt, system, max_tokens, temperature)
                parsed = extract_json_object(raw_text)
                source = "langchain"
            except Exception as exc:  # noqa: BLE001 - must not crash pipeline.
                fallback_reason = str(exc)

        if parsed is None:
            try:
                client = self.lightweight_client or LLMClient.from_env_or_none(timeout_s=provider.timeout_s)
                if client is None:
                    raise LLMClientError("No lightweight LLM client is configured.")
                raw_text = client.messages(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
                parsed = extract_json_object(raw_text)
                source = "client_fallback" if fallback_reason else "client"
            except Exception as exc:  # noqa: BLE001 - rules fallback happens above this layer.
                error = str(exc)
                source = "failed"

        elapsed_s = time.perf_counter() - start
        result = LLMStageResult(
            stage=stage,
            provider=provider.name,
            model=provider.model,
            source=source,
            elapsed_s=elapsed_s,
            raw_text=raw_text,
            parsed_json=parsed,
            error=error,
            fallback_reason=fallback_reason,
        )
        result.trace_files = self._write_trace(trace_dir, result, prompt)
        self.results.append(result)
        return result

    def _invoke_langchain(
        self,
        provider: LLMProviderConfig,
        prompt: str,
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        model = self._create_chat_model(provider, max_tokens=max_tokens, temperature=temperature)
        messages = self._messages(system, prompt)
        if provider.streaming and self.stream_stdout and hasattr(model, "stream"):
            chunks = []
            for chunk in model.stream(messages):
                text = self._response_content(chunk)
                if text:
                    print(text, end="", flush=True)
                    chunks.append(text)
            if chunks:
                print()
                return "".join(chunks)
        response = model.invoke(messages)
        return self._response_content(response)

    def _create_chat_model(
        self,
        provider: LLMProviderConfig,
        max_tokens: int,
        temperature: float,
    ):
        if self.chat_model_factory is not None:
            return self.chat_model_factory(provider)
        if not provider.api_key:
            raise LLMClientError(f"Environment variable {provider.api_key_env} is not set.")
        if provider.provider_type == "anthropic_compatible":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=provider.model,
                api_key=provider.api_key,
                base_url=provider.base_url,
                timeout=provider.timeout_s,
                streaming=provider.streaming,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=provider.model,
            api_key=provider.api_key,
            base_url=provider.base_url,
            timeout=provider.timeout_s,
            streaming=provider.streaming,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _messages(self, system: str, prompt: str):
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            return [SystemMessage(content=system), HumanMessage(content=prompt)]
        except Exception:  # pragma: no cover - only used when tests inject a fake model without LangChain.
            return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    def _response_content(self, response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict):
                    chunks.append(str(item.get("text") or item.get("content") or ""))
                else:
                    chunks.append(str(item))
            return "".join(chunks)
        return str(content or "")

    def _write_trace(self, trace_dir: str | Path | None, result: LLMStageResult, prompt: str) -> dict[str, str]:
        if trace_dir is None:
            return {}
        target_dir = Path(trace_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = target_dir / f"{result.stage}_prompt.txt"
        raw_path = target_dir / f"{result.stage}_raw_response.txt"
        parsed_path = target_dir / f"{result.stage}_parsed.json"
        error_path = target_dir / f"{result.stage}_error.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        raw_path.write_text(result.raw_text, encoding="utf-8")
        parsed_path.write_text(json.dumps(result.parsed_json or {}, ensure_ascii=False, indent=2), encoding="utf-8")
        errors = []
        if result.fallback_reason:
            errors.append(f"fallback_reason: {result.fallback_reason}")
        if result.error:
            errors.append(f"error: {result.error}")
        error_path.write_text("\n".join(errors), encoding="utf-8")
        return {
            "prompt": str(prompt_path),
            "raw_response": str(raw_path),
            "parsed": str(parsed_path),
            "error": str(error_path),
        }
