"""Every provider path against a fake server: what is sent, what comes back, what an error does."""

import json

import anthropic
import httpx2
import openai
import pytest

from defence_research import config, llm
from defence_research.planner import SCHEMA


@pytest.fixture
def server(monkeypatch):
    """Starts a client whose requests end at `answer` instead of the network."""
    seen = []

    def start(provider: str, model: str, *answers: tuple[int, dict]):
        queue = list(answers)

        def handle(request):
            seen.append((str(request.url), json.loads(request.content)))
            status, body = queue.pop(0)
            return httpx2.Response(status, json=body)

        http = httpx2.Client(transport=httpx2.MockTransport(handle))
        monkeypatch.setattr(config, "LLM_PROVIDER", provider)
        monkeypatch.setattr(config, "LLM_MODEL", model)
        if provider == "anthropic":
            client = anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
            monkeypatch.setattr(llm, "_anthropic_client", lambda: client)
        else:
            url = "https://models.example/v1"
            client = openai.OpenAI(api_key="test", base_url=url, http_client=http, max_retries=0)
            monkeypatch.setattr(llm, "_openai_client", lambda: client)
        return seen

    return start


def chat(text: str) -> dict:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57},
    }


def claude(text: str, stop: str = "end_turn") -> dict:
    return {
        "id": "1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    }


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_openai_compatible(provider, server):
    seen = server(provider, "some-model", (200, chat("hello")))
    c = llm.complete("system", "message", SCHEMA, seed=3)
    assert (c.text, c.input_tokens, c.output_tokens, c.cost_usd) == ("hello", 50, 7, 0)
    url, body = seen[0]
    assert url == "https://models.example/v1/chat/completions"
    assert (body["model"], body["seed"]) == ("some-model", 3)
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA


def test_openai_compatible_endpoint_that_rejects_the_settings(server):
    error = {"error": {"message": "temperature is not supported"}}
    seen = server("openai", "some-model", (400, error), (200, chat("hello")))
    assert llm.complete("system", "message").text == "hello"
    assert "temperature" not in seen[1][1]


def test_anthropic(server):
    seen = server("anthropic", "claude-opus-5-6", (200, claude("hello")))
    c = llm.complete("system", "message", SCHEMA)
    assert c.text == "hello"
    assert c.cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1e6)
    url, body = seen[0]
    assert url.endswith("/v1/messages")
    assert body["output_config"]["format"]["schema"] == SCHEMA
    assert "temperature" not in body


@pytest.mark.parametrize(
    ("provider", "answer"),
    [
        ("anthropic", (200, claude("", stop="refusal"))),
        ("anthropic", (200, claude("half", stop="max_tokens"))),
        ("anthropic", (529, {"type": "error", "error": {"type": "overloaded", "message": "x"}})),
        ("openai", (500, {"error": {"message": "x"}})),
    ],
)
def test_errors_reach_the_agent_as_one_type(provider, answer, server):
    server(provider, "m", answer)
    with pytest.raises(llm.LLMError):
        llm.complete("system", "message")
