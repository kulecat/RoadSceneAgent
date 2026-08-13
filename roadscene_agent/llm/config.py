"""Configuration helpers for provider-aware LLM execution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency.
    load_dotenv = None


@dataclass(frozen=True)
class LLMProviderConfig:
    name: str
    provider_type: str = "openai_compatible"
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key_env_fallbacks: tuple[str, ...] = ("ANTHROPIC_AUTH_TOKEN",)
    model: str = "deepseek-chat"
    timeout_s: float = 120.0
    streaming: bool = True
    max_tokens: int = 4096
    temperature: float = 0.0
    api_key: str = ""
    def with_overrides(
        self,
        model: str | None = None,
        timeout_s: float | None = None,
        streaming: bool | None = None,
    ) -> "LLMProviderConfig":
        return replace(
            self,
            model=model or self.model,
            timeout_s=self.timeout_s if timeout_s is None else timeout_s,
            streaming=self.streaming if streaming is None else streaming,
        )


@dataclass(frozen=True)
class LLMRuntimeConfig:
    provider: str
    providers: dict[str, LLMProviderConfig]
    use_langchain: bool = True

    def selected_provider(self) -> LLMProviderConfig:
        if self.provider not in self.providers:
            available = ", ".join(sorted(self.providers)) or "none"
            raise ValueError(f"Unknown LLM provider '{self.provider}'. Available providers: {available}.")
        return self.providers[self.provider]


def load_llm_runtime_config(
    config_path: str | Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    timeout_s: float | None = None,
    streaming: bool | None = None,
    use_langchain: bool = True,
) -> LLMRuntimeConfig:
    """Load provider config from defaults, optional JSON, env, and CLI overrides."""

    if load_dotenv is not None:
        load_dotenv()

    data = _load_config_data(config_path)
    providers = _default_providers()
    providers.update(_providers_from_data(data.get("providers", {})))

    selected_provider_name = provider or str(data.get("default_provider") or _default_provider_name())
    selected_provider = providers.get(selected_provider_name)
    if selected_provider is None:
        available = ", ".join(sorted(providers)) or "none"
        raise ValueError(f"Unknown LLM provider '{selected_provider_name}'. Available providers: {available}.")

    selected_provider = _apply_env_overrides(selected_provider).with_overrides(
        model=model,
        timeout_s=timeout_s,
        streaming=streaming,
    )
    providers[selected_provider_name] = selected_provider
    return LLMRuntimeConfig(provider=selected_provider_name, providers=providers, use_langchain=use_langchain)


def _load_config_data(config_path: str | Path | None) -> dict[str, Any]:
    if config_path is None:
        default_path = Path("configs/llm_config.json")
        config_path = default_path if default_path.exists() else None
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _default_provider_name() -> str:
    requested = os.getenv("ROADSCENE_LLM_PROVIDER", "").strip()
    if requested:
        return requested
    return "deepseek"


def _default_providers() -> dict[str, LLMProviderConfig]:
    return {
        "deepseek": LLMProviderConfig(
            name="deepseek",
            provider_type="openai_compatible",
            base_url=_deepseek_openai_base_url(),
            api_key_env="DEEPSEEK_API_KEY",
            api_key_env_fallbacks=("ANTHROPIC_AUTH_TOKEN",),
            model=_deepseek_openai_model(),
        ),
        "deepseek_anthropic": LLMProviderConfig(
            name="deepseek_anthropic",
            provider_type="anthropic_compatible",
            base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic").rstrip("/"),
            api_key_env="ANTHROPIC_AUTH_TOKEN",
            model=os.getenv("ANTHROPIC_MODEL", "deepseek-v4-pro[1m]"),
        ),
    }


def _providers_from_data(data: dict[str, Any]) -> dict[str, LLMProviderConfig]:
    providers: dict[str, LLMProviderConfig] = {}
    for name, payload in data.items():
        if not isinstance(payload, dict):
            continue
        providers[name] = LLMProviderConfig(
            name=name,
            provider_type=str(payload.get("provider_type", "openai_compatible")),
            base_url=str(payload.get("base_url", "https://api.deepseek.com/v1")).rstrip("/"),
            api_key_env=str(payload.get("api_key_env", "DEEPSEEK_API_KEY")),
            api_key_env_fallbacks=tuple(str(value) for value in payload.get("api_key_env_fallbacks", [])),
            model=str(payload.get("model", "deepseek-chat")),
            timeout_s=float(payload.get("timeout_s", 120.0)),
            streaming=bool(payload.get("streaming", True)),
            max_tokens=int(payload.get("max_tokens", 4096)),
            temperature=float(payload.get("temperature", 0.0)),
        )
    return providers


def _apply_env_overrides(provider: LLMProviderConfig) -> LLMProviderConfig:
    api_key = _first_env_value((provider.api_key_env, *provider.api_key_env_fallbacks))
    model = os.getenv(f"{provider.name.upper()}_MODEL", "").strip() or provider.model
    timeout_text = os.getenv(f"{provider.name.upper()}_TIMEOUT_S", "").strip()
    timeout_s = provider.timeout_s
    if timeout_text:
        timeout_s = float(timeout_text)
    return replace(provider, api_key=api_key, model=model, timeout_s=timeout_s)


def _deepseek_openai_base_url() -> str:
    configured = os.getenv("DEEPSEEK_BASE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    anthropic_base = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if "api.deepseek.com" in anthropic_base:
        return "https://api.deepseek.com/v1"
    return "https://api.deepseek.com/v1"


def _deepseek_openai_model() -> str:
    return _normalize_openai_compatible_deepseek_model(
        _first_env_value(
            (
                "DEEPSEEK_MODEL",
                "ANTHROPIC_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            ),
            default="deepseek-chat",
        )
    )


def _normalize_openai_compatible_deepseek_model(model: str) -> str:
    aliases = {
        "deepseek-v4-pro[1m]": "deepseek-v4-pro",
        "deepseek-v4-flash[1m]": "deepseek-v4-flash",
    }
    return aliases.get(model, model)


def _first_env_value(names: tuple[str, ...], default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default
