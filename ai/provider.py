from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from google import genai
    from google.genai import types
else:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        genai = None
        types = None

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _require_genai() -> None:
    if genai is None or types is None:
        raise ImportError(
            "The 'google-genai' package is required to use GeminiProvider. "
            "Install it with `pip install google-genai`."
        )


@dataclass(frozen=True)
class ToolSpec:
    """Provider-agnostic schema describing a callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    """One turn in a conversation passed to the provider."""

    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None
    tool_result: dict[str, Any] | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ProviderResponse:
    """Model output: either plain text, tool calls, or both."""

    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class AIProvider(Protocol):
    """Contract that both FakeProvider and real LLM providers implement."""

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        system_prompt: str | None = None,
    ) -> ProviderResponse: ...


def _to_gemini_contents(messages: Sequence[ChatMessage]) -> list[types.Content]:
    """Translate provider-agnostic ChatMessage DTOs into Gemini Content objects."""
    _require_genai()
    contents: list[types.Content] = []

    for msg in messages:
        if msg.role == "user":
            if msg.content is not None:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=msg.content)],
                    )
                )
        elif msg.role == "assistant":
            parts: list[types.Part] = []
            if msg.content:
                parts.append(types.Part(text=msg.content))
            for tc in msg.tool_calls:
                fc_kwargs: dict[str, Any] = {
                    "name": tc.name,
                    "args": dict(tc.arguments),
                }
                if tc.call_id is not None:
                    fc_kwargs["id"] = tc.call_id
                parts.append(types.Part(function_call=types.FunctionCall(**fc_kwargs)))
            if not parts and msg.content is not None:
                parts.append(types.Part(text=msg.content))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif msg.role == "tool":
            if not msg.tool_name:
                raise ValueError("Tool message must specify 'tool_name'.")
            if msg.tool_result is not None:
                response_payload = dict(msg.tool_result)
            elif msg.content is not None:
                response_payload = {"result": msg.content}
            else:
                response_payload = {}

            fr_part = types.Part(
                function_response=types.FunctionResponse(
                    id=msg.tool_call_id,
                    name=msg.tool_name,
                    response=response_payload,
                )
            )
            if (
                contents
                and contents[-1].role == "user"
                and contents[-1].parts
                and all(
                    getattr(p, "function_response", None) is not None for p in contents[-1].parts
                )
            ):
                contents[-1] = types.Content(
                    role="user",
                    parts=[*contents[-1].parts, fr_part],
                )
            else:
                contents.append(types.Content(role="user", parts=[fr_part]))
        else:
            raise ValueError(f"Unsupported chat message role: {msg.role!r}")

    return contents


def _to_gemini_tools(tools: Sequence[ToolSpec]) -> list[types.Tool]:
    """Translate provider-agnostic ToolSpec DTOs into Gemini Tool definitions."""
    _require_genai()
    if not tools:
        return []
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=spec.name,
                    description=spec.description,
                    parameters_json_schema=spec.parameters,
                )
                for spec in tools
            ]
        )
    ]


_NORMAL_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_UNSPECIFIED"})
_SAFETY_FINISH_REASONS = frozenset(
    {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}
)


def _normalize_finish_reason(raw_reason: Any) -> str | None:
    if raw_reason is None:
        return None
    if hasattr(raw_reason, "name"):
        return str(raw_reason.name)
    return str(raw_reason)


def _non_stop_fallback_text(finish_reason: str) -> str:
    if finish_reason in _SAFETY_FINISH_REASONS:
        return (
            "I couldn't complete that request due to safety restrictions. " "Please try rephrasing."
        )
    if finish_reason == "MAX_TOKENS":
        return (
            "My response was cut off because it reached the length limit. "
            "Please try again with a shorter request."
        )
    return f"I couldn't generate a complete response (reason: {finish_reason}). Please try again."


_NORMAL_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_UNSPECIFIED"})
_SAFETY_FINISH_REASONS = frozenset(
    {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}
)


def _normalize_finish_reason(raw_reason: Any) -> str | None:
    if raw_reason is None:
        return None
    if hasattr(raw_reason, "name"):
        return str(raw_reason.name)
    return str(raw_reason)


def _non_stop_fallback_text(finish_reason: str) -> str:
    if finish_reason in _SAFETY_FINISH_REASONS:
        return "I couldn't complete that request due to safety restrictions. Please try rephrasing."
    if finish_reason == "MAX_TOKENS":
        return (
            "My response was cut off because it reached the length limit. "
            "Please try again with a shorter request."
        )
    return f"I couldn't generate a complete response (reason: {finish_reason}). Please try again."


def _parse_gemini_response(response: Any) -> ProviderResponse:
    """Extract text, function_call parts, and finish_reason safely without calling response.text."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = _normalize_finish_reason(getattr(prompt_feedback, "block_reason", None))
        if block_reason is not None:
            return ProviderResponse(
                text=_non_stop_fallback_text(block_reason),
                finish_reason=block_reason,
            )
        return ProviderResponse()

    candidate = candidates[0]
    finish_reason = _normalize_finish_reason(getattr(candidate, "finish_reason", None))
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []

    for part in parts:
        if getattr(part, "thought", False):
            continue

        part_text = getattr(part, "text", None)
        if part_text:
            text_chunks.append(part_text)

        function_call = getattr(part, "function_call", None)
        if function_call is not None and getattr(function_call, "name", None):
            raw_args = getattr(function_call, "args", None)
            arguments = dict(raw_args) if raw_args is not None else {}
            tool_calls.append(
                ToolCall(
                    name=function_call.name,
                    arguments=arguments,
                    call_id=getattr(function_call, "id", None),
                )
            )

    text = "".join(text_chunks) if text_chunks else None
    if (
        text is None
        and not tool_calls
        and finish_reason is not None
        and finish_reason not in _NORMAL_FINISH_REASONS
    ):
        text = _non_stop_fallback_text(finish_reason)

    return ProviderResponse(text=text, tool_calls=tool_calls, finish_reason=finish_reason)


class GeminiProvider:
    """Stateless Google Gemini provider implementing AIProvider."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        if api_key is None:
            from config import settings

            api_key = settings.GEMINI_API_KEY

        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is required to initialize GeminiProvider.")

        _require_genai()
        self._model = model
        self._client = genai.Client(api_key=api_key.strip())

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        system_prompt: str | None = None,
    ) -> ProviderResponse:
        contents = _to_gemini_contents(messages)
        gemini_tools = _to_gemini_tools(tools)

        config_kwargs: dict[str, Any] = {}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if gemini_tools:
            config_kwargs["tools"] = gemini_tools

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=contents,
            config=config,
        )
        return _parse_gemini_response(response)


class FakeProvider:
    """In-memory scripted provider for offline development and tests."""

    def __init__(self, responses: Sequence[ProviderResponse]) -> None:
        self._responses: list[ProviderResponse] = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        system_prompt: str | None = None,
    ) -> ProviderResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools),
                "system_prompt": system_prompt,
            }
        )
        if not self._responses:
            raise RuntimeError("FakeProvider has no scripted responses left.")
        return self._responses.pop(0)


_default_provider: GeminiProvider | None = None


def _get_default_provider() -> GeminiProvider:
    """Lazily initialize and cache the default GeminiProvider singleton."""
    global _default_provider
    if _default_provider is None:
        _default_provider = GeminiProvider()
    return _default_provider


async def generate_reply(
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec] = (),
    *,
    system_prompt: str | None = None,
    provider: AIProvider | None = None,
) -> ProviderResponse:
    """Single async entry point for requesting a model turn."""
    active_provider: AIProvider = provider if provider is not None else _get_default_provider()
    return await active_provider.generate(
        messages=messages,
        tools=tools,
        system_prompt=system_prompt,
    )
