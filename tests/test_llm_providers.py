"""LLM providers against a mocked HTTP transport. No network."""

from __future__ import annotations

import json

import httpx
import pytest

from papertrade.config import ConfigError, ModelPrice, ProviderConfig, Secrets, Settings
from papertrade.llm.providers import (
    LLMError,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_provider,
    warm_up_local_models,
)

SCHEMA = {"title": "trader_output", "type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}
KEY = "sk-test-very-secret-key-123456"


def mock(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def capture(response: httpx.Response):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return seen, mock(handler)


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


OLLAMA_OK = httpx.Response(200, json={
    "model": "llama3.1", "message": {"role": "assistant", "content": '{"x": 1}'}, "done": True,
    "total_duration": 4_000_000_000, "prompt_eval_count": 1500, "eval_count": 42,
})  # fmt: skip
OPENAI_OK = httpx.Response(200, json={
    "choices": [{"message": {"role": "assistant", "content": '{"x": 1}'}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
})  # fmt: skip


def ollama(client, **config) -> OllamaProvider:
    return OllamaProvider("local", ProviderConfig(type="ollama", **config), "llama3.1", 0.2, 800, client)


def openai(client, temperature=0.2, **config) -> OpenAICompatibleProvider:
    cfg = ProviderConfig(type="openai_compatible", base_url="https://llm.example/v1", **config)
    return OpenAICompatibleProvider("cloud", cfg, "big-model", temperature, 800, client, api_key=KEY)


# ------------------------------------------------------------------ Ollama


def test_ollama_request_uses_the_structured_output_format_option():
    seen, client = capture(OLLAMA_OK)
    response = ollama(client).complete("SYSTEM TEXT", "USER TEXT", SCHEMA)

    [request] = seen
    assert (request.method, str(request.url)) == ("POST", "http://localhost:11434/api/chat")
    sent = body(request)
    assert sent["model"] == "llama3.1" and sent["stream"] is False
    assert sent["format"] == SCHEMA  # Ollama's structured outputs: the JSON schema goes in `format`
    assert sent["messages"] == [{"role": "system", "content": "SYSTEM TEXT"}, {"role": "user", "content": "USER TEXT"}]
    assert sent["options"] == {"temperature": 0.2, "num_ctx": 16384, "num_predict": 800}

    assert response.text == '{"x": 1}'
    assert (response.tokens_in, response.tokens_out) == (1500, 42)
    assert response.latency_ms >= 0 and response.cost_usd == 0.0  # local model: no cost
    assert response.thinking is None


def test_reasoning_is_captured_when_the_server_returns_it_separately():
    reply = {"message": {"content": "", "thinking": "step 1"}}
    assert ollama(capture(httpx.Response(200, json=reply))[1]).complete("s", "u", SCHEMA).thinking == "step 1"
    reply = {"choices": [{"message": {"content": "{}", "reasoning_content": "step 2"}}]}
    assert openai(capture(httpx.Response(200, json=reply))[1]).complete("s", "u", SCHEMA).thinking == "step 2"
    reply = {"choices": [{"message": {"content": "{}", "reasoning": ""}}]}
    assert openai(capture(httpx.Response(200, json=reply))[1]).complete("s", "u", SCHEMA).thinking is None


def test_ollama_options_can_be_overridden():
    seen, client = capture(OLLAMA_OK)
    provider = ollama(client, base_url="http://gpu-box:11434/", num_ctx=32768, extra_body={"think": False, "options": {"seed": 7}})
    provider.complete("s", "u", SCHEMA)
    sent = body(seen[0])
    assert str(seen[0].url) == "http://gpu-box:11434/api/chat"
    assert sent["think"] is False and sent["options"]["seed"] == 7 and sent["options"]["num_ctx"] == 32768


def test_temperature_can_be_left_out():
    seen, client = capture(OLLAMA_OK)
    OllamaProvider("local", ProviderConfig(type="ollama"), "m", None, 100, client).complete("s", "u", SCHEMA)
    assert "temperature" not in body(seen[0])["options"]
    seen, client = capture(OPENAI_OK)
    openai(client, temperature=None).complete("s", "u", SCHEMA)
    assert "temperature" not in body(seen[0])


# ------------------------------------------------------------------ OpenAI-compatible


def test_openai_compatible_request_and_cost_estimate():
    seen, client = capture(OPENAI_OK)
    pricing = {"big-model": ModelPrice(input_per_mtok=3.0, output_per_mtok=15.0)}
    response = openai(client, pricing=pricing).complete("SYSTEM TEXT", "USER TEXT", SCHEMA)

    [request] = seen
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    sent = body(request)
    assert sent["model"] == "big-model" and sent["temperature"] == 0.2 and sent["max_tokens"] == 800
    assert sent["messages"][0] == {"role": "system", "content": "SYSTEM TEXT"}
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "trader_output", "schema": SCHEMA, "strict": False},
    }
    assert response.text == '{"x": 1}' and (response.tokens_in, response.tokens_out) == (1000, 200)
    # 1000 x $3/M + 200 x $15/M = 0.003 + 0.003
    assert response.cost_usd == pytest.approx(0.006)


def test_cost_is_unknown_rather_than_zero_when_a_cloud_model_has_no_price():
    _, client = capture(OPENAI_OK)
    assert openai(client).complete("s", "u", SCHEMA).cost_usd is None


def test_openai_compatible_variants():
    seen, client = capture(OPENAI_OK)
    openai(client, structured_output="json_object").complete("s", "u", SCHEMA)
    assert body(seen[0])["response_format"] == {"type": "json_object"}

    seen, client = capture(OPENAI_OK)
    openai(client, structured_output="none", max_tokens_field="max_completion_tokens", extra_body={"reasoning_effort": "low"}).complete("s", "u", SCHEMA)
    sent = body(seen[0])
    assert "response_format" not in sent and "max_tokens" not in sent
    assert sent["max_completion_tokens"] == 800 and sent["reasoning_effort"] == "low"

    seen, client = capture(OPENAI_OK)
    openai(client, strict_schema=True).complete("s", "u", SCHEMA)
    assert body(seen[0])["response_format"]["json_schema"]["strict"] is True


def test_a_keyless_openai_compatible_server_gets_no_auth_header():
    seen, client = capture(OPENAI_OK)
    cfg = ProviderConfig(type="openai_compatible", base_url="http://localhost:1234/v1")
    build_provider("lmstudio", cfg, Secrets({}), "m", 0.2, 100, client).complete("s", "u", SCHEMA)
    assert "authorization" not in seen[0].headers


# ------------------------------------------------------------------ failures


@pytest.mark.parametrize(
    "response,expected",
    [
        (httpx.Response(500, text="upstream exploded"), "HTTP 500"),
        (httpx.Response(401, json={"error": {"message": "bad key"}}), "HTTP 401"),
        (httpx.Response(429, text="slow down"), "HTTP 429"),
        (httpx.Response(200, text="<html>gateway</html>"), "not JSON"),
        (httpx.Response(200, json=[1, 2]), "unexpected response shape"),
        (httpx.Response(200, json={"choices": []}), "no choices"),
        (httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "no"}}]}), "no text"),
    ],
)
def test_openai_compatible_failures_raise_llm_error(response, expected):
    _, client = capture(response)
    with pytest.raises(LLMError, match=expected) as excinfo:
        openai(client).complete("s", "u", SCHEMA)
    assert KEY not in str(excinfo.value)


def test_ollama_failures_raise_llm_error():
    _, client = capture(httpx.Response(404, json={"error": "model 'nope' not found"}))
    with pytest.raises(LLMError, match="HTTP 404"):
        ollama(client).complete("s", "u", SCHEMA)
    _, client = capture(httpx.Response(200, json={"done": True}))
    with pytest.raises(LLMError, match="no message content"):
        ollama(client).complete("s", "u", SCHEMA)


@pytest.mark.parametrize("error", [httpx.ReadTimeout("timed out"), httpx.ConnectError("connection refused")])
def test_network_errors_raise_llm_error(error):
    def handler(request):
        raise error

    with pytest.raises(LLMError, match=type(error).__name__):
        ollama(mock(handler)).complete("s", "u", SCHEMA)


def test_a_secret_echoed_by_the_server_is_masked_in_the_error():
    secrets = Secrets({"CLOUD_KEY": KEY})
    _, client = capture(httpx.Response(400, text=f"invalid api key: {KEY}"))
    cfg = ProviderConfig(type="openai_compatible", base_url="https://llm.example/v1", api_key_env="CLOUD_KEY")
    provider = build_provider("cloud", cfg, secrets, "m", 0.2, 100, client)
    with pytest.raises(LLMError) as excinfo:
        provider.complete("s", "u", SCHEMA)
    assert KEY not in str(excinfo.value) and "REDACTED" in str(excinfo.value)


# ------------------------------------------------------------------ construction


def test_build_provider_takes_the_api_key_from_dotenv_by_name():
    cfg = ProviderConfig(type="openai_compatible", base_url="https://llm.example/v1", api_key_env="CLOUD_KEY")
    seen, client = capture(OPENAI_OK)
    provider = build_provider("cloud", cfg, Secrets({"CLOUD_KEY": KEY}), "m", 0.2, 100, client)
    provider.complete("s", "u", SCHEMA)
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in json.dumps(provider.describe())  # what gets logged with each decision

    with pytest.raises(ConfigError, match="CLOUD_KEY is not set in .env"):
        build_provider("cloud", cfg, Secrets({}), "m", 0.2, 100, client)
    assert isinstance(build_provider("local", ProviderConfig(type="ollama"), Secrets({}), "m", 0.2, 100, client), OllamaProvider)


def test_provider_config_validation():
    with pytest.raises(ValueError, match="NAME of a variable"):
        ProviderConfig(type="openai_compatible", api_key_env="sk-not-a-name")
    with pytest.raises(ValueError, match="invalid provider base_url"):
        ProviderConfig(type="ollama", base_url="localhost:11434")
    with pytest.raises(ValueError):
        ProviderConfig(type="anthropic")


# ------------------------------------------------------------------ warm-up


def llm(name: str, model: str, provider: str = "local", **extra) -> dict:
    return {"name": name, "type": "llm_trader", "provider": provider, "model": model, "prompt": "trader_v1", **extra}


WARM_SETTINGS = Settings.model_validate({
    "strategies": [
        {"name": "buy_hold", "type": "buy_hold"},
        llm("a", "small:4b"),
        llm("b", "small:4b"),  # same model again: warmed once
        llm("off", "ignored:1b", enabled=False),
        llm("c", "big:9b"),
        llm("cloud", "gpt-x", provider="openai"),
    ],
    "providers": {
        "local": {"type": "ollama", "num_ctx": 24576, "timeout_seconds": 77},
        "openai": {"type": "openai_compatible", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"},
    },
})  # fmt: skip


def test_warm_up_loads_each_enabled_ollama_model_in_reverse_decide_order():
    seen, client = capture(OLLAMA_OK)
    summary = warm_up_local_models(WARM_SETTINGS, client)
    assert [body(r)["model"] for r in seen] == ["big:9b", "small:4b"]  # decide needs small:4b first, so it loads last
    assert [r.url for r in seen] == [httpx.URL("http://localhost:11434/api/chat")] * 2
    for request in seen:
        sent = body(request)
        assert sent["stream"] is False and sent["think"] is False and sent["keep_alive"] == "30m"
        assert sent["options"] == {"num_ctx": 24576, "num_predict": 1}
        assert request.extensions["timeout"]["read"] == 77
    assert [line.split(":")[0] for line in summary] == ["big", "small"] and "warmed in" in summary[0]


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.Response(500, text="boom")],
    ids=["connect_error", "http_500"],
)
def test_warm_up_failure_is_logged_and_does_not_stop_the_rest(failure, caplog):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(body(request)["model"])
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return OLLAMA_OK

    summary = warm_up_local_models(WARM_SETTINGS, mock(handler))
    assert calls == ["big:9b", "small:4b"]
    assert "failed" in summary[0] and "warmed in" in summary[1]
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_warm_up_with_no_local_models_does_nothing():
    seen, client = capture(OLLAMA_OK)
    assert warm_up_local_models(Settings.model_validate({}), client) == [] and seen == []
