"""LLM providers behind one small interface.

``complete(system, user, json_schema)`` returns the raw text plus token counts, latency and
an estimated cost. Model, temperature and token limit are fixed when the provider is built,
so one prompt can be run side by side on a local and a cloud model by configuring two
strategy instances.

Providers never retry and never interpret the output: the strategy does both.
"""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

from ..config import ConfigError, ProviderConfig, Secrets, Settings
from ..redact import redact

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The call failed (network, HTTP status, or an unusable response body)."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tokens_in: int | None
    tokens_out: int | None
    latency_ms: float
    cost_usd: float | None  # None when the price of the model is not configured
    thinking: str | None = None  # the model's reasoning, when the server returns it separately


def _thinking(*values: Any) -> str | None:
    return next((v for v in values if isinstance(v, str) and v), None)


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) else None


class LLMProvider(ABC):
    type: str = ""

    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        model: str,
        temperature: float | None,
        max_tokens: int,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.config = config
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=config.timeout_seconds)

    @abstractmethod
    def complete(self, system: str, user: str, json_schema: dict[str, Any]) -> LLMResponse:
        """Send one system + user message pair and return the model's raw text."""

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "provider_type": self.type,
            "base_url": self.config.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _post(self, path: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        try:
            response = self._client.post(self.config.base_url + path, json=body, headers=headers or {})
        except httpx.HTTPError as exc:
            raise LLMError(redact(f"{self.name}: request failed: {type(exc).__name__}: {exc}")) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            raise LLMError(redact(f"{self.name}: HTTP {response.status_code}: {response.text[:300]}"))
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"{self.name}: response is not JSON: {response.text[:200]!r}") from exc
        if not isinstance(data, dict):
            raise LLMError(f"{self.name}: unexpected response shape")
        return data, latency_ms

    def _cost(self, tokens_in: int | None, tokens_out: int | None, unknown: float | None) -> float | None:
        price = self.config.pricing.get(self.model)
        if price is None:
            return unknown
        return ((tokens_in or 0) * price.input_per_mtok + (tokens_out or 0) * price.output_per_mtok) / 1_000_000


class OllamaProvider(LLMProvider):
    """Local models through Ollama's ``/api/chat``, using its structured-output ``format`` option."""

    type = "ollama"

    def complete(self, system: str, user: str, json_schema: dict[str, Any]) -> LLMResponse:
        options: dict[str, Any] = {"num_ctx": self.config.num_ctx, "num_predict": self.max_tokens}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": json_schema,
            "options": options,
        }
        extra = dict(self.config.extra_body)
        options.update(extra.pop("options", {}))
        body.update(extra)

        data, latency_ms = self._post("/api/chat", body)
        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise LLMError(f"{self.name}: response has no message content")
        tokens_in, tokens_out = _int(data.get("prompt_eval_count")), _int(data.get("eval_count"))
        thinking = _thinking(message.get("thinking"))
        return LLMResponse(text, tokens_in, tokens_out, latency_ms, self._cost(tokens_in, tokens_out, unknown=0.0), thinking)


class OpenAICompatibleProvider(LLMProvider):
    """Any server that speaks the OpenAI chat-completions API (base_url + api_key + model)."""

    type = "openai_compatible"

    def __init__(self, *args: Any, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._api_key = api_key

    def complete(self, system: str, user: str, json_schema: dict[str, Any]) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.config.max_tokens_field: self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.config.structured_output == "json_schema":
            name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(json_schema.get("title", "output")))[:60] or "output"
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": json_schema, "strict": self.config.strict_schema},
            }
        elif self.config.structured_output == "json_object":
            body["response_format"] = {"type": "json_object"}
        body.update(self.config.extra_body)

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        data, latency_ms = self._post("/chat/completions", body, headers)
        try:
            message = data["choices"][0]["message"]
            text = message["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: response has no choices[0].message.content") from exc
        if not isinstance(text, str):
            raise LLMError(f"{self.name}: the model returned no text (possibly a refusal)")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tokens_in, tokens_out = _int(usage.get("prompt_tokens")), _int(usage.get("completion_tokens"))
        thinking = _thinking(message.get("reasoning_content"), message.get("reasoning"))
        return LLMResponse(text, tokens_in, tokens_out, latency_ms, self._cost(tokens_in, tokens_out, unknown=None), thinking)


def build_provider(
    name: str,
    config: ProviderConfig,
    secrets: Secrets,
    model: str,
    temperature: float | None,
    max_tokens: int,
    client: httpx.Client | None = None,
) -> LLMProvider:
    if config.type == "ollama":
        return OllamaProvider(name, config, model, temperature, max_tokens, client)
    api_key = None
    if config.api_key_env:
        api_key = secrets.get(config.api_key_env)
        if not api_key:
            raise ConfigError(f"provider {name}: {config.api_key_env} is not set in .env")
    return OpenAICompatibleProvider(name, config, model, temperature, max_tokens, client, api_key=api_key)


def warm_up_local_models(settings: Settings, client: httpx.Client | None = None) -> list[str]:
    """Load each Ollama model the enabled LLM strategies use, so decide does not pay the cold start.

    Models are warmed in reverse of decide's order: the one decide needs first is loaded last and
    stays resident (only one fits in a small GPU). Never raises; returns one summary line per model.
    """
    wanted: dict[tuple[str, str], ProviderConfig] = {}
    for strategy in settings.strategies:
        config = settings.providers.get(strategy.provider or "")
        if strategy.enabled and strategy.is_llm and config is not None and config.type == "ollama":
            wanted.setdefault((config.base_url, strategy.model or ""), config)
    http = client or httpx.Client()
    summary: list[str] = []
    try:
        for (base_url, model), config in reversed(list(wanted.items())):
            body = {
                "model": model,
                "messages": [{"role": "user", "content": "ok"}],
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"num_ctx": config.num_ctx, "num_predict": 1},
            }
            started = time.perf_counter()
            try:
                response = http.post(base_url + "/api/chat", json=body, timeout=config.timeout_seconds)
                response.raise_for_status()
            except Exception as exc:  # warming is best effort
                message = redact(f"{model}: warm-up failed after {time.perf_counter() - started:.1f}s: {type(exc).__name__}: {exc}")
                log.warning(message)
                summary.append(message)
                continue
            message = f"{model}: warmed in {time.perf_counter() - started:.1f}s"
            log.info(message)
            summary.append(message)
    finally:
        if client is None:
            http.close()
    return summary
