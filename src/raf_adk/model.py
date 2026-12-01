"""One HTTP adapter for the OpenAI Chat Completions tool-calling API.

`Model.complete` is the only function that builds the request body and parses
tool calls back. Embeddings, when memory asks for them, use the same base URL
and key.
"""

import json
import os
from typing import Any
from uuid import uuid4

import httpx

from raf_adk.errors import ConfigError, ModelError, ModelParseError, ModelServerError
from raf_adk.limits import MODEL_TIMEOUT_SECONDS
from raf_adk.types import Message, ModelResponse, Role, ToolCall


def message_to_api(message: Message) -> dict[str, Any]:
    if message.role is Role.tool:
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content or "",
        }
    if message.role is Role.assistant and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [_tool_call_to_api(call) for call in message.tool_calls],
        }
    return {"role": message.role.value, "content": message.content or ""}


def parse_completion(payload: Any) -> ModelResponse:
    if not isinstance(payload, dict):
        raise ModelParseError("model payload is not an object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelParseError("model payload has no choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ModelParseError("model payload choice has no message")

    content = message.get("content")
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
            else:
                raise ModelParseError("model content parts are not text")
        content = "".join(texts)
    elif content is not None and not isinstance(content, str):
        raise ModelParseError("model content is not text")

    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ModelParseError("tool_calls is not a list")
    tool_calls: list[ToolCall] = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            raise ModelParseError("tool call is not an object")
        function = raw.get("function")
        if not isinstance(function, dict):
            raise ModelParseError("tool call has no function")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ModelParseError("tool call has no name")
        arguments = _parse_arguments(function.get("arguments"))
        call_id = raw.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{uuid4().hex}"
        tool_calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
                extra_content=_extra_content(raw),
            )
        )

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return ModelResponse(
        content=content,
        tool_calls=tool_calls,
        prompt_tokens=_optional_int(usage.get("prompt_tokens")),
        completion_tokens=_optional_int(usage.get("completion_tokens")),
    )


def parse_embedding(payload: Any) -> list[float]:
    if not isinstance(payload, dict):
        raise ModelParseError("embedding payload is not an object")
    data = payload.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise ModelParseError("embedding payload has no data")
    vector = data[0].get("embedding")
    if (
        not isinstance(vector, list)
        or not vector
        or not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in vector)
    ):
        raise ModelParseError("embedding is not a numeric vector")
    return [float(item) for item in vector]


class Model:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        name: str,
        timeout: float = MODEL_TIMEOUT_SECONDS,
        client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = name
        self.timeout = timeout
        self._client = client
        self._transport = transport
        self._owns_client = client is None

    @classmethod
    def from_env(cls) -> "Model":
        values = {
            "MODEL_BASE_URL": os.environ.get("MODEL_BASE_URL"),
            "MODEL_API_KEY": os.environ.get("MODEL_API_KEY"),
            "MODEL_NAME": os.environ.get("MODEL_NAME"),
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ConfigError("missing " + ", ".join(missing))
        return cls(
            base_url=values["MODEL_BASE_URL"] or "",
            api_key=values["MODEL_API_KEY"] or "",
            name=values["MODEL_NAME"] or "",
        )

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        """Call the chat completions endpoint. Retry once on timeout or HTTP 5xx."""
        body: dict[str, Any] = {
            "model": self.name,
            "messages": [message_to_api(message) for message in messages],
        }
        if tools:
            body["tools"] = tools
        try:
            return await self._post_completion(body)
        except ModelServerError:
            return await self._post_completion(body)

    async def embed(self, text: str, *, model: str) -> list[float]:
        """Embed text through the same base URL. Retry once on timeout or HTTP 5xx."""
        body = {"model": model, "input": text}
        try:
            return await self._post_embedding(body)
        except ModelServerError:
            return await self._post_embedding(body)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            kwargs = {}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(
                base_url=self.base_url + "/",
                timeout=self.timeout,
                headers={"Authorization": f"Bearer {self.api_key}"},
                **kwargs,
            )
        return self._client

    async def _post_completion(self, body: dict[str, Any]) -> ModelResponse:
        response = await self._post("chat/completions", body)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ModelParseError("model response is not JSON") from exc
        return parse_completion(payload)

    async def _post_embedding(self, body: dict[str, Any]) -> list[float]:
        response = await self._post("embeddings", body)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ModelParseError("embedding response is not JSON") from exc
        return parse_embedding(payload)

    async def _post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        try:
            response = await self._http().post(path, json=body)
        except httpx.TimeoutException as exc:
            raise ModelServerError(f"model request timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise ModelServerError(f"model request failed: {exc}") from exc
        if response.status_code >= 500:
            raise ModelServerError(
                f"model server returned {response.status_code}",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise ModelError(
                f"model request rejected ({response.status_code}): {response.text[:500]}"
            )
        return response


def _tool_call_to_api(call: ToolCall) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": json.dumps(call.arguments),
        },
    }
    if call.extra_content:
        body["extra_content"] = call.extra_content
    return body


def _extra_content(raw: dict[str, Any]) -> dict[str, Any] | None:
    extra = raw.get("extra_content")
    if isinstance(extra, dict) and extra:
        return extra
    signature = raw.get("thought_signature")
    if isinstance(signature, str) and signature:
        return {"google": {"thought_signature": signature}}
    return None


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ModelParseError(f"tool arguments are not JSON: {exc}") from exc
    elif isinstance(arguments, dict):
        parsed = arguments
    else:
        raise ModelParseError("tool arguments are not an object")
    if not isinstance(parsed, dict):
        raise ModelParseError("tool arguments are not an object")
    return parsed


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
