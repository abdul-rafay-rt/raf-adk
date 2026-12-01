import json

import httpx
import pytest

from raf_adk.errors import ConfigError, ModelError, ModelParseError, ModelServerError
from raf_adk.model import Model, message_to_api, parse_completion, parse_embedding
from raf_adk.types import Message, Role, ToolCall


def _ok(content: str = "ok") -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }


def _model(handler, name: str = "demo") -> Model:
    return Model(
        base_url="http://model.test/v1",
        api_key="secret",
        name=name,
        transport=httpx.MockTransport(handler),
    )


def test_message_to_api_serializes_tool_calls():
    message = Message(
        role=Role.assistant,
        content=None,
        tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "1+1"})],
    )
    body = message_to_api(message)
    assert body["tool_calls"][0]["function"]["arguments"] == '{"expression": "1+1"}'
    assert "extra_content" not in body["tool_calls"][0]
    tool = message_to_api(Message(role=Role.tool, content="2", tool_call_id="c1"))
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "2"}


def test_parse_completion_accepts_string_or_object_arguments():
    parsed = parse_completion(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "calculate", "arguments": '{"expression": "1+1"}'},
                            },
                            {
                                "id": "c2",
                                "function": {"name": "remember", "arguments": {"text": "tea", "kind": "preference"}},
                            },
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
    )
    assert parsed.tool_calls[0].arguments == {"expression": "1+1"}
    assert parsed.tool_calls[1].name == "remember"
    assert parsed.tool_calls[0].extra_content is None
    assert parsed.prompt_tokens == 4


def test_gemini_thought_signature_is_sent_back_with_the_tool_call():
    signature = {"google": {"thought_signature": "sig-a"}}
    parsed = parse_completion(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "fc_recall",
                                "type": "function",
                                "extra_content": signature,
                                "function": {"name": "recall", "arguments": '{"query": "peanut"}'},
                            }
                        ],
                    }
                }
            ]
        }
    )
    sent = message_to_api(
        Message(role=Role.assistant, content=None, tool_calls=parsed.tool_calls)
    )
    assert sent["tool_calls"][0]["extra_content"] == signature


def test_parse_completion_rejects_unusable_payloads():
    with pytest.raises(ModelParseError):
        parse_completion({"choices": []})
    with pytest.raises(ModelParseError):
        parse_completion(
            {
                "choices": [
                    {"message": {"tool_calls": [{"function": {"name": "calculate", "arguments": "["}}]}}
                ]
            }
        )


def test_parse_embedding():
    assert parse_embedding({"data": [{"embedding": [1, 0.5]}]}) == [1.0, 0.5]
    with pytest.raises(ModelParseError):
        parse_embedding({"data": []})


def test_from_env_requires_the_three_model_variables(monkeypatch):
    for key in ("MODEL_BASE_URL", "MODEL_API_KEY", "MODEL_NAME"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ConfigError, match="MODEL_BASE_URL"):
        Model.from_env()


@pytest.mark.asyncio
async def test_complete_retries_once_on_500_and_sends_tools():
    calls = {"n": 0}
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "nope"})
        return httpx.Response(200, json=_ok("done"))

    model = _model(handler)
    response = await model.complete(
        [Message(role=Role.user, content="hi")],
        [{"type": "function", "function": {"name": "calculate"}}],
    )
    await model.aclose()
    assert response.content == "done"
    assert response.prompt_tokens == 3
    assert calls["n"] == 2
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "demo"
    assert seen["body"]["tools"][0]["function"]["name"] == "calculate"
    assert seen["body"]["messages"][0]["content"] == "hi"


@pytest.mark.asyncio
async def test_complete_retries_once_on_timeout_then_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow")

    model = _model(handler)
    with pytest.raises(ModelServerError):
        await model.complete([Message(role=Role.user, content="hi")])
    await model.aclose()


@pytest.mark.asyncio
async def test_complete_does_not_retry_client_errors_or_bad_payloads():
    calls = {"n": 0}

    def bad_request(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="unknown model")

    model = _model(bad_request)
    with pytest.raises(ModelError, match="400"):
        await model.complete([Message(role=Role.user, content="hi")])
    assert calls["n"] == 1
    await model.aclose()

    def bad_payload(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"choices": []})

    model = _model(bad_payload)
    with pytest.raises(ModelParseError):
        await model.complete([Message(role=Role.user, content="hi")])
    assert calls["n"] == 2
    await model.aclose()


@pytest.mark.asyncio
async def test_embed_uses_the_same_base_url():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/embeddings"
        assert body == {"model": "embedder", "input": "tea"}
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    model = _model(handler, name="chat")
    assert await model.embed("tea", model="embedder") == [0.1, 0.2]
    await model.aclose()
