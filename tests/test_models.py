"""Inference backends, and the one thing they must never get wrong.

The whole project ranks configurations by token cost. A backend that reports
zero when it does not know the cost would put the broken configuration at the
top of the frontier and label it the answer, so "we could not measure this" has
to be an error rather than a number.
"""

from __future__ import annotations

import httpx
import pytest

from tokenfloor.models import (
    Message,
    ModelError,
    OllamaClient,
    ScriptedClient,
    normalise_host,
    open_model,
)

CHAT_BODY = {
    "model": "qwen2.5-coder:1.5b",
    "message": {"role": "assistant", "content": "here is the fix"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 412,
    "eval_count": 96,
    "total_duration": 1_500_000_000,
}


def client_for(handler) -> OllamaClient:
    return OllamaClient(
        "qwen2.5-coder:1.5b",
        host="http://ollama.invalid:11434",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_the_reported_counts_are_what_gets_recorded():
    client = client_for(lambda request: httpx.Response(200, json=CHAT_BODY))
    reply = client.chat([Message("user", "fix it")])

    assert reply.content == "here is the fix"
    assert reply.usage.prompt_tokens == 412
    assert reply.usage.completion_tokens == 96
    assert reply.usage.total_tokens == 508
    assert reply.usage.calls == 1
    assert reply.done_reason == "stop"


def test_a_cached_prompt_reports_no_prompt_tokens_and_that_is_a_real_zero():
    """Ollama omits prompt_eval_count when it served the prefix from cache."""
    body = {key: value for key, value in CHAT_BODY.items() if key != "prompt_eval_count"}
    client = client_for(lambda request: httpx.Response(200, json=body))

    reply = client.chat([Message("user", "again")])
    assert reply.usage.prompt_tokens == 0
    assert reply.usage.completion_tokens == 96


def test_a_response_with_no_counts_at_all_is_refused():
    """Not a free call -- an unmeasured one, and those must not reach a report."""
    body = {"message": {"role": "assistant", "content": "hi"}, "done": True}
    client = client_for(lambda request: httpx.Response(200, json=body))

    with pytest.raises(ModelError, match="refusing to record a run as free"):
        client.chat([Message("user", "hi")])


def test_the_request_carries_the_configured_context_window():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen.update(json.loads(request.content))
        return httpx.Response(200, json=CHAT_BODY)

    client_for(handler).chat([Message("user", "x")], num_ctx=2000, max_tokens=256, temperature=0.2)

    assert seen["stream"] is False
    assert seen["options"] == {"temperature": 0.2, "num_ctx": 2000, "num_predict": 256}
    assert seen["messages"] == [{"role": "user", "content": "x"}]


def test_a_stop_sequence_is_passed_through():
    """Generation halts at the closing tag, so nothing is paid for after it."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen.update(json.loads(request.content))
        return httpx.Response(200, json=CHAT_BODY)

    client_for(handler).chat([Message("user", "x")], stop=["</action>"])
    assert seen["options"]["stop"] == ["</action>"]


def test_an_http_error_says_which_server_and_what_it_said():
    client = client_for(lambda request: httpx.Response(500, text="model runner crashed"))
    with pytest.raises(ModelError, match="500"):
        client.chat([Message("user", "x")])


def test_an_unreachable_server_is_an_error_not_a_hang():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ModelError, match="did not answer"):
        client_for(refuse).chat([Message("user", "x")])


def test_availability_is_a_question_not_an_exception():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    assert client_for(refuse).available() is False
    assert client_for(lambda request: httpx.Response(200, json={"models": []})).available()


# -- the host ------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("localhost:11434/", "http://localhost:11434"),
        ("http://ollama:11434", "http://ollama:11434"),
        ("https://ollama.example/", "https://ollama.example"),
    ],
)
def test_ollamas_own_spelling_of_a_host_is_accepted(given, expected):
    """OLLAMA_HOST is documented as `host:port`, with no scheme.

    Setting it the way the Ollama docs say to used to fail every request with
    "missing protocol" -- which lands in the report as a model that answered
    nothing rather than a client that never asked.
    """
    assert normalise_host(given) == expected
    assert OllamaClient("m", host=given).host == expected


# -- the factory ---------------------------------------------------------


def test_ollama_can_be_selected_by_name():
    model = open_model("ollama", "deepseek-coder:1.3b")
    assert model.kind == "ollama"
    assert model.describe() == {"kind": "ollama", "model": "deepseek-coder:1.3b"}


def test_the_scripted_backend_cannot_be_selected_by_a_sweep():
    """It has no answers of its own; a sweep picking it would measure nothing."""
    with pytest.raises(ModelError, match="fixed script"):
        open_model("scripted", "scripted")


def test_an_unknown_backend_is_refused():
    with pytest.raises(ModelError, match="unknown model backend"):
        open_model("vllm", "whatever")


def test_the_scripted_client_reports_usage_too():
    """Otherwise the aggregation path would only ever be exercised for real."""
    client = ScriptedClient(["a reply"])
    usage = client.chat([Message("user", "x" * 40)]).usage
    assert usage.prompt_tokens == 10
    assert usage.calls == 1


# -- against a real server -----------------------------------------------


@pytest.mark.requires_ollama
def test_a_live_server_reports_non_zero_tokens():
    """The claim the whole report rests on, checked against the real thing."""
    client = OllamaClient("qwen2.5-coder:1.5b")
    if not client.available():
        pytest.skip("no ollama server on this machine")
    reply = client.chat([Message("user", "Reply with the single word: ok")], max_tokens=16)
    assert reply.usage.prompt_tokens > 0
    assert reply.usage.completion_tokens > 0
