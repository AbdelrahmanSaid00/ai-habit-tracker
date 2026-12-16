import asyncio
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from ai.provider import FakeProvider, ProviderResponse, ToolCall
from bot.agent import (
    FALLBACK_EMPTY_RESPONSE,
    FALLBACK_ITERATION_CAP,
    FALLBACK_MAX_TOKENS,
    FALLBACK_PROVIDER_ERROR,
    FALLBACK_RATE_LIMIT,
    FALLBACK_SAFETY,
    FALLBACK_TIMEOUT,
    MAX_TOOL_ITERATIONS,
    run_agent_turn,
)
from bot.handlers import WELCOME_MESSAGE, handle_start
from bot.middleware import (
    ACCESS_DENIED_MESSAGE,
    AllowlistMiddleware,
    DbSessionMiddleware,
    PerChatLockMiddleware,
)
from config import settings
from db.connection import Base
from db.models import HabitLog, Message, User
from db.repository import (
    HabitLogRepository,
    HabitRepository,
    MessageRepository,
    UserRepository,
    local_today,
)


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    yield factory
    await engine.dispose()


@pytest_asyncio.fixture
async def session(session_factory):
    async with session_factory() as db_session:
        yield db_session


class _FakeTelegramMessage:
    """Lightweight stand-in for aiogram.types.Message in offline unit tests."""

    def __init__(self, chat_id: int, text: str | None = None) -> None:
        self.chat = SimpleNamespace(id=chat_id)
        self.text = text
        self.bot = None
        self.replies: list[str] = []

    async def answer(self, text: str) -> None:
        self.replies.append(text)


@pytest.mark.asyncio
async def test_log_habit_end_to_end_turn_preserves_call_id_and_persists_clean_history(
    session: AsyncSession,
):
    user = await UserRepository(session).create("10001", timezone="Africa/Cairo")
    habit = await HabitRepository(session).create(
        user_id=user.id,
        name="صلاة الفجر",
        target_value=1,
        unit="مرة",
        frequency={"type": "daily"},
        habit_type={"kind": "build"},
    )
    await session.commit()

    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="log_habit",
                        arguments={"habit_name": "صلاة الفجر", "achieved_value": 1},
                        call_id="call-1",
                    )
                ]
            ),
            ProviderResponse(text="تقبل الله! سجلتلك صلاة الفجر النهاردة.", finish_reason="STOP"),
        ]
    )

    reply = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="صليت الفجر النهاردة",
        provider=provider,
    )

    assert reply == "تقبل الله! سجلتلك صلاة الفجر النهاردة."
    assert len(provider.calls) == 2

    tool_messages = [m for m in provider.calls[1]["messages"] if m.role == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_name == "log_habit"
    assert tool_messages[0].tool_call_id == "call-1"
    assert tool_messages[0].tool_result is not None
    assert tool_messages[0].tool_result["status"] == "logged"

    logs = (
        (await session.execute(select(HabitLog).where(HabitLog.habit_id == habit.id)))
        .scalars()
        .all()
    )
    assert len(logs) == 1
    assert logs[0].log_date == local_today(user.timezone)
    assert logs[0].achieved_value == 1

    stored_messages = await MessageRepository(session).get_recent_messages(user.id, limit=20)
    assert len(stored_messages) == 2
    assert [(m.role, m.message_content) for m in stored_messages] == [
        ("user", "صليت الفجر النهاردة"),
        ("assistant", "تقبل الله! سجلتلك صلاة الفجر النهاردة."),
    ]


@pytest.mark.asyncio
async def test_iteration_cap_stops_at_max_tool_iterations(
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
):
    user = await UserRepository(session).create("10002", timezone="Africa/Cairo")
    await session.commit()

    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(name="list_habits", arguments={}, call_id=f"call-{i}"),
                ]
            )
            for i in range(MAX_TOOL_ITERATIONS + 3)
        ]
    )

    with caplog.at_level(logging.WARNING, logger="bot.agent"):
        reply = await run_agent_turn(
            session=session,
            user_id=user.id,
            user_text="إيه عاداتي؟",
            provider=provider,
        )

    assert len(provider.calls) == MAX_TOOL_ITERATIONS == 5
    assert reply == FALLBACK_ITERATION_CAP
    assert any("max_iterations=5" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_provider_timeout_rolls_back_and_returns_arabic_fallback(
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
):
    user = await UserRepository(session).create("10003", timezone="Africa/Cairo")
    await session.commit()
    user_id = user.id

    class _CreateThenTimeoutProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, messages, tools=(), system_prompt=None) -> ProviderResponse:
            self.calls += 1
            if self.calls == 1:
                return ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="create_habit",
                            arguments={
                                "name": "قراءة",
                                "target_value": 20,
                                "unit": "صفحة",
                                "frequency": {"type": "daily"},
                                "habit_type": {"kind": "build"},
                            },
                            call_id="call-timeout-1",
                        )
                    ]
                )
            await asyncio.sleep(1.0)
            return ProviderResponse(text="too late")

    with caplog.at_level(logging.ERROR, logger="bot.agent"):
        reply = await run_agent_turn(
            session=session,
            user_id=user_id,
            user_text="اعمل عادة قراءة",
            provider=_CreateThenTimeoutProvider(),
            timeout_seconds=0.05,
        )

    assert reply == FALLBACK_TIMEOUT
    assert any("timed out" in record.getMessage().lower() for record in caplog.records)
    assert await HabitRepository(session).get_user_habits(user_id, active_only=False) == []
    assert await MessageRepository(session).get_recent_messages(user_id, limit=20) == []


@pytest.mark.asyncio
async def test_provider_rate_limit_429_rolls_back_and_returns_arabic_fallback(
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
):
    user = await UserRepository(session).create("10004", timezone="Africa/Cairo")
    await session.commit()
    user_id = user.id

    class _RateLimitError(Exception):
        code = 429

    class _CreateThen429Provider:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, messages, tools=(), system_prompt=None) -> ProviderResponse:
            self.calls += 1
            if self.calls == 1:
                return ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="create_habit",
                            arguments={
                                "name": "جري",
                                "target_value": 5,
                                "unit": "كم",
                                "frequency": {"type": "daily"},
                                "habit_type": {"kind": "build"},
                            },
                            call_id="call-429-1",
                        )
                    ]
                )
            raise _RateLimitError("429 RESOURCE_EXHAUSTED: quota exceeded")

    with caplog.at_level(logging.WARNING, logger="bot.agent"):
        reply = await run_agent_turn(
            session=session,
            user_id=user_id,
            user_text="اعمل عادة جري",
            provider=_CreateThen429Provider(),
        )

    assert reply == FALLBACK_RATE_LIMIT
    assert any(
        "rate-limited" in record.getMessage().lower() or "429" in record.getMessage()
        for record in caplog.records
    )
    assert await HabitRepository(session).get_user_habits(user_id, active_only=False) == []
    assert await MessageRepository(session).get_recent_messages(user_id, limit=20) == []


@pytest.mark.asyncio
async def test_history_trimming_sends_only_last_15_messages_in_order(session: AsyncSession):
    user = await UserRepository(session).create("10005", timezone="Africa/Cairo")
    base_time = datetime.now(UTC) - timedelta(minutes=30)
    for i in range(20):
        role = "user" if i % 2 == 0 else "assistant"
        session.add(
            Message(
                user_id=user.id,
                message_content=f"msg-{i}",
                role=role,
                send_at=base_time + timedelta(seconds=i * 10),
            )
        )
    await session.commit()

    provider_turn_1 = FakeProvider([ProviderResponse(text="reply-turn-1", finish_reason="STOP")])
    reply_1 = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="new-user-msg-1",
        provider=provider_turn_1,
    )
    assert reply_1 == "reply-turn-1"

    sent_turn_1 = provider_turn_1.calls[0]["messages"]
    assert len(sent_turn_1) == 16
    assert [m.content for m in sent_turn_1] == [f"msg-{i}" for i in range(5, 20)] + [
        "new-user-msg-1"
    ]

    # Ensure the persisted user/assistant pair has strictly increasing timestamps before turn 2.
    stored_all = (
        (
            await session.execute(
                select(Message).where(Message.user_id == user.id).order_by(Message.send_at.asc())
            )
        )
        .scalars()
        .all()
    )
    assert len(stored_all) == 22

    provider_turn_2 = FakeProvider([ProviderResponse(text="reply-turn-2", finish_reason="STOP")])
    reply_2 = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="new-user-msg-2",
        provider=provider_turn_2,
    )
    assert reply_2 == "reply-turn-2"

    sent_turn_2 = provider_turn_2.calls[0]["messages"]
    assert len(sent_turn_2) == 16
    assert [m.content for m in sent_turn_2[:13]] == [f"msg-{i}" for i in range(7, 20)]
    assert {m.content for m in sent_turn_2[13:15]} == {"new-user-msg-1", "reply-turn-1"}
    assert sent_turn_2[-1].content == "new-user-msg-2"


@pytest.mark.asyncio
async def test_ambiguous_habit_name_returns_clarification_without_logging(session: AsyncSession):
    user = await UserRepository(session).create("10006", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    fajr = await habit_repo.create(
        user.id, "صلاة الفجر", 1, "مرة", {"type": "daily"}, {"kind": "build"}
    )
    dhuhr = await habit_repo.create(
        user.id, "صلاة الظهر", 1, "مرة", {"type": "daily"}, {"kind": "build"}
    )
    await session.commit()

    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="log_habit",
                        arguments={"habit_name": "صلاة", "achieved_value": 1},
                        call_id="call-ambig",
                    )
                ]
            ),
            ProviderResponse(
                text="قصدك صلاة الفجر ولا صلاة الظهر؟",
                finish_reason="STOP",
            ),
        ]
    )

    reply = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="صلاة",
        provider=provider,
    )

    assert reply == "قصدك صلاة الفجر ولا صلاة الظهر؟"
    tool_msgs = [m for m in provider.calls[1]["messages"] if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_result is not None
    error_text = tool_msgs[0].tool_result["error"]
    assert "No exact habit named 'صلاة'" in error_text
    assert "Closest:" in error_text
    assert "صلاة الفجر" in error_text
    assert "صلاة الظهر" in error_text

    assert await log_repo.get_logs_for_period(fajr.id, user.id, days=7) == []
    assert await log_repo.get_logs_for_period(dhuhr.id, user.id, days=7) == []


@pytest.mark.asyncio
async def test_per_chat_lock_serializes_same_chat_and_parallelizes_different_chats():
    middleware = PerChatLockMiddleware()
    events: list[str] = []

    async def slow_handler_1(event, data):
        events.append("start-1")
        await asyncio.sleep(0.05)
        events.append("end-1")

    async def slow_handler_2(event, data):
        events.append("start-2")
        await asyncio.sleep(0.01)
        events.append("end-2")

    msg_same_1 = _FakeTelegramMessage(chat_id=100)
    msg_same_2 = _FakeTelegramMessage(chat_id=100)

    task_1 = asyncio.create_task(middleware(slow_handler_1, msg_same_1, {}))
    await asyncio.sleep(0.005)
    task_2 = asyncio.create_task(middleware(slow_handler_2, msg_same_2, {}))
    await asyncio.gather(task_1, task_2)

    assert events == ["start-1", "end-1", "start-2", "end-2"]

    # Two different chats must run concurrently (entering both handlers before either exits).
    entered_a = asyncio.Event()
    entered_b = asyncio.Event()

    async def concurrent_a(event, data):
        entered_a.set()
        await asyncio.wait_for(entered_b.wait(), timeout=1.0)

    async def concurrent_b(event, data):
        entered_b.set()
        await asyncio.wait_for(entered_a.wait(), timeout=1.0)

    await asyncio.gather(
        middleware(concurrent_a, _FakeTelegramMessage(chat_id=200), {}),
        middleware(concurrent_b, _FakeTelegramMessage(chat_id=300), {}),
    )
    assert entered_a.is_set() and entered_b.is_set()


@pytest.mark.asyncio
async def test_start_command_is_idempotent(session_factory):
    db_mw = DbSessionMiddleware(session_factory=session_factory)
    msg_1 = _FakeTelegramMessage(chat_id=55555, text="/start")
    msg_2 = _FakeTelegramMessage(chat_id=55555, text="/start")

    await db_mw(lambda ev, data: handle_start(ev, data["session"]), msg_1, {})
    await db_mw(lambda ev, data: handle_start(ev, data["session"]), msg_2, {})

    assert msg_1.replies == [WELCOME_MESSAGE]
    assert msg_2.replies == [WELCOME_MESSAGE]
    assert "أهلاً" in msg_1.replies[0]

    async with session_factory() as verify_session:
        users = (
            (await verify_session.execute(select(User).where(User.telegram_chat_id == "55555")))
            .scalars()
            .all()
        )
        assert len(users) == 1


@pytest.mark.asyncio
async def test_allowlist_blocks_unauthorized_chat_without_db_session(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "ALLOWED_CHAT_IDS", "77777")
    allow_mw = AllowlistMiddleware()

    sessions_opened = 0

    def tracking_factory():
        nonlocal sessions_opened
        sessions_opened += 1
        return session_factory()

    db_mw = DbSessionMiddleware(session_factory=tracking_factory)
    handler_called = False

    async def protected_start(event, data):
        nonlocal handler_called
        handler_called = True
        return await handle_start(event, data["session"])

    blocked_msg = _FakeTelegramMessage(chat_id=88888, text="/start")
    await allow_mw(
        lambda ev, data: db_mw(protected_start, ev, data),
        blocked_msg,
        {},
    )

    assert blocked_msg.replies == [ACCESS_DENIED_MESSAGE]
    assert sessions_opened == 0
    assert not handler_called

    async with session_factory() as verify_session:
        users = (await verify_session.execute(select(User))).scalars().all()
        assert users == []

    # Allowed chat passes through and registers cleanly.
    allowed_msg = _FakeTelegramMessage(chat_id=77777, text="/start")
    await allow_mw(
        lambda ev, data: db_mw(protected_start, ev, data),
        allowed_msg,
        {},
    )
    assert allowed_msg.replies == [WELCOME_MESSAGE]
    assert sessions_opened == 1
    assert handler_called


def test_bot_main_exits_cleanly_without_secrets(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"DATABASE_URL", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEY", "ALLOWED_CHAT_IDS"}
    }
    clean_env["PYTHONPATH"] = str(repo_root)

    proc = subprocess.run(
        [sys.executable, "-m", "bot.main"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 1
    assert proc.stdout.strip() == ""
    stderr_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(stderr_lines) == 1
    assert "Traceback" not in proc.stderr
    assert "TELEGRAM_BOT_TOKEN" in stderr_lines[0]


@pytest.mark.asyncio
async def test_safety_finish_reason_rolls_back_and_returns_fallback(session: AsyncSession):
    user = await UserRepository(session).create("20001", timezone="Africa/Cairo")
    await session.commit()
    user_id = user.id

    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="create_habit",
                        arguments={
                            "name": "قراءة",
                            "target_value": 15,
                            "unit": "صفحة",
                            "frequency": {"type": "daily"},
                            "habit_type": {"kind": "build"},
                        },
                        call_id="call-safety-1",
                    )
                ]
            ),
            ProviderResponse(text=None, finish_reason="SAFETY"),
        ]
    )

    reply = await run_agent_turn(
        session=session,
        user_id=user_id,
        user_text="اعمل عادة قراءة",
        provider=provider,
    )

    assert reply == FALLBACK_SAFETY
    assert await HabitRepository(session).get_user_habits(user_id, active_only=False) == []
    assert await MessageRepository(session).get_recent_messages(user_id, limit=20) == []


@pytest.mark.asyncio
async def test_max_tokens_rolls_back_and_returns_fallback(session: AsyncSession):
    user = await UserRepository(session).create("20002", timezone="Africa/Cairo")
    await session.commit()
    user_id = user.id

    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="create_habit",
                        arguments={
                            "name": "مشي",
                            "target_value": 30,
                            "unit": "دقيقة",
                            "frequency": {"type": "daily"},
                            "habit_type": {"kind": "build"},
                        },
                        call_id="call-max-1",
                    )
                ]
            ),
            ProviderResponse(text="partial cut off", finish_reason="MAX_TOKENS"),
        ]
    )

    reply = await run_agent_turn(
        session=session,
        user_id=user_id,
        user_text="اعمل عادة مشي",
        provider=provider,
    )

    assert reply == FALLBACK_MAX_TOKENS
    assert await HabitRepository(session).get_user_habits(user_id, active_only=False) == []
    assert await MessageRepository(session).get_recent_messages(user_id, limit=20) == []


@pytest.mark.asyncio
async def test_empty_response_returns_fallback(session: AsyncSession):
    user = await UserRepository(session).create("20003", timezone="Africa/Cairo")
    await session.commit()

    provider = FakeProvider([ProviderResponse(text="   ", finish_reason="STOP")])
    reply = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="ازيك؟",
        provider=provider,
    )

    assert reply == FALLBACK_EMPTY_RESPONSE


@pytest.mark.asyncio
async def test_generic_provider_error_rolls_back_and_returns_fallback(session: AsyncSession):
    user = await UserRepository(session).create("20004", timezone="Africa/Cairo")
    await session.commit()
    user_id = user.id

    class _CreateThenBoomProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, messages, tools=(), system_prompt=None) -> ProviderResponse:
            self.calls += 1
            if self.calls == 1:
                return ProviderResponse(
                    tool_calls=[
                        ToolCall(
                            name="create_habit",
                            arguments={
                                "name": "سباحة",
                                "target_value": 1,
                                "unit": "ساعة",
                                "frequency": {"type": "daily"},
                                "habit_type": {"kind": "build"},
                            },
                            call_id="call-boom-1",
                        )
                    ]
                )
            raise RuntimeError("unexpected upstream failure")

    reply = await run_agent_turn(
        session=session,
        user_id=user_id,
        user_text="اعمل عادة سباحة",
        provider=_CreateThenBoomProvider(),
    )

    assert reply == FALLBACK_PROVIDER_ERROR
    assert await HabitRepository(session).get_user_habits(user_id, active_only=False) == []
    assert await MessageRepository(session).get_recent_messages(user_id, limit=20) == []


@pytest.mark.asyncio
async def test_iteration_cap_keeps_last_partial_text(session: AsyncSession):
    user = await UserRepository(session).create("20005", timezone="Africa/Cairo")
    await session.commit()

    responses = [
        ProviderResponse(
            text="براجع عاداتك دلوقتي..." if i == 2 else None,
            tool_calls=[ToolCall(name="list_habits", arguments={}, call_id=f"cap-{i}")],
        )
        for i in range(MAX_TOOL_ITERATIONS + 2)
    ]
    provider = FakeProvider(responses)

    reply = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text="وريني عاداتي",
        provider=provider,
    )

    assert len(provider.calls) == MAX_TOOL_ITERATIONS
    assert reply == "براجع عاداتك دلوقتي..."
    assert reply != FALLBACK_ITERATION_CAP


@pytest.mark.asyncio
async def test_db_session_middleware_rolls_back_and_closes_on_error():
    class _FakeSession:
        def __init__(self) -> None:
            self.rolled_back = False
            self.closed = False

        async def rollback(self) -> None:
            self.rolled_back = True

        async def close(self) -> None:
            self.closed = True

    fake_session = _FakeSession()
    middleware = DbSessionMiddleware(session_factory=lambda: fake_session)  # type: ignore[arg-type]

    async def failing_handler(event, data):
        assert data["session"] is fake_session
        raise RuntimeError("handler exploded")

    with pytest.raises(RuntimeError, match="handler exploded"):
        await middleware(failing_handler, _FakeTelegramMessage(chat_id=999), {})

    assert fake_session.rolled_back is True
    assert fake_session.closed is True
