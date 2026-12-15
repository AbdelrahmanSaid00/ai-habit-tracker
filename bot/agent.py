import asyncio
import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from ai.prompts import SYSTEM_PROMPT
from ai.provider import AIProvider, ChatMessage, ProviderResponse, generate_reply
from ai.tools import ToolExecutor, get_tool_specs
from db.repository import HabitLogRepository, HabitRepository, MessageRepository

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5
PROVIDER_TIMEOUT_SECONDS = 25.0
HISTORY_LIMIT = 15

FALLBACK_ITERATION_CAP = "ما وصلتش لنتيجة، جرّب تقولها تاني"
FALLBACK_TIMEOUT = "الرد أخد وقت أطول من اللازم، جرّب تقولها تاني."
FALLBACK_RATE_LIMIT = "الخدمة عليها ضغط دلوقتي، جرّب تاني بعد ثواني."
FALLBACK_PROVIDER_ERROR = "حصل مشكلة مؤقتة وأنا برد عليك، جرّب تاني بعد شوية."
FALLBACK_SAFETY = "مقدرش أرد على الرسالة دي، جرّب تصيغها بشكل تاني."
FALLBACK_MAX_TOKENS = "الرد كان طويل أوي واتقطع، جرّب تسأل بشكل مختصر أكتر."
FALLBACK_EMPTY_RESPONSE = "ما قدرتش أجهّز رد واضح، جرّب تقولها تاني."

_NORMAL_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_UNSPECIFIED"})
_SAFETY_FINISH_REASONS = frozenset(
    {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}
)


def _is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status == 429:
        return True
    message = str(exc).lower()
    return (
        "429" in message
        or "rate limit" in message
        or "resource_exhausted" in message
        or "quota" in message
    )


def _resolve_final_text(response: ProviderResponse, user_id: str) -> str:
    reason = response.finish_reason
    raw_text = (response.text or "").strip()

    if reason is not None and reason not in _NORMAL_FINISH_REASONS:
        logger.warning("Non-normal finish_reason=%s for user_id=%s", reason, user_id)
        if reason in _SAFETY_FINISH_REASONS:
            return FALLBACK_SAFETY
        if reason == "MAX_TOKENS":
            return FALLBACK_MAX_TOKENS
        return FALLBACK_EMPTY_RESPONSE

    if not raw_text:
        logger.warning("Empty model response (finish_reason=%s) for user_id=%s", reason, user_id)
        return FALLBACK_EMPTY_RESPONSE

    return raw_text


async def run_agent_turn(
    session: AsyncSession,
    user_id: str | UUID,
    user_text: str,
    *,
    provider: AIProvider | None = None,
    timeout_seconds: float = PROVIDER_TIMEOUT_SECONDS,
    max_iterations: int = MAX_TOOL_ITERATIONS,
) -> str:
    """Run one bounded user->model->tools->model turn and persist only user + final reply."""
    uid = str(user_id)
    msg_repo = MessageRepository(session)
    recent_messages = await msg_repo.get_recent_messages(uid, limit=HISTORY_LIMIT)

    messages: list[ChatMessage] = []
    for stored in recent_messages:
        if stored.role == "user":
            messages.append(ChatMessage(role="user", content=stored.message_content))
        elif stored.role in {"assistant", "model"}:
            messages.append(ChatMessage(role="assistant", content=stored.message_content))
    messages.append(ChatMessage(role="user", content=user_text))

    executor = ToolExecutor(HabitRepository(session), HabitLogRepository(session))
    tools = get_tool_specs()

    last_partial_text: str | None = None
    final_reply: str | None = None

    for _ in range(max_iterations):
        try:
            response = await asyncio.wait_for(
                generate_reply(
                    messages=messages,
                    tools=tools,
                    system_prompt=SYSTEM_PROMPT,
                    provider=provider,
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            await session.rollback()
            logger.exception(
                "AI provider timed out after %.2fs for user_id=%s",
                timeout_seconds,
                uid,
            )
            return FALLBACK_TIMEOUT
        except Exception as exc:
            await session.rollback()
            if _is_rate_limit_error(exc):
                logger.warning(
                    "AI provider rate-limited for user_id=%s: %s",
                    uid,
                    exc,
                    exc_info=True,
                )
                return FALLBACK_RATE_LIMIT
            logger.exception("AI provider failed for user_id=%s", uid)
            return FALLBACK_PROVIDER_ERROR

        if not response.tool_calls:
            if (
                response.finish_reason is not None
                and response.finish_reason not in _NORMAL_FINISH_REASONS
            ):
                await session.rollback()
                return _resolve_final_text(response, uid)
            final_reply = _resolve_final_text(response, uid)
            break

        if response.text and response.text.strip():
            last_partial_text = response.text.strip()

        messages.append(
            ChatMessage(
                role="assistant",
                content=response.text,
                tool_calls=response.tool_calls,
            )
        )
        for tc in response.tool_calls:
            tool_result = await executor.execute(tc, user_id=uid)
            messages.append(
                ChatMessage(
                    role="tool",
                    tool_name=tc.name,
                    tool_result=tool_result,
                    tool_call_id=tc.call_id,
                )
            )

    if final_reply is None:
        logger.warning(
            "Tool loop hit max_iterations=%d without final response for user_id=%s",
            max_iterations,
            uid,
        )
        final_reply = last_partial_text or FALLBACK_ITERATION_CAP

    await msg_repo.add_message(user_id=uid, message_content=user_text, role="user")
    await msg_repo.add_message(user_id=uid, message_content=final_reply, role="assistant")
    await session.commit()
    return final_reply
