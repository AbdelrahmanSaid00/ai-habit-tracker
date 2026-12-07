from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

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

@dataclass(frozen=True)
class ProviderResponse:
    """Model output: either plain text, tool calls, or both."""
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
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


async def generate_reply(
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolSpec] = (),
    *,
    system_prompt: str | None = None,
    provider: AIProvider | None = None,
) -> ProviderResponse:
    """Single async entry point for requesting a model turn."""
    if provider is None:
        raise NotImplementedError(
            "Default Gemini provider is not wired yet. Pass a FakeProvider for now."
        )
    return await provider.generate(
        messages=messages,
        tools=tools,
        system_prompt=system_prompt,
    )