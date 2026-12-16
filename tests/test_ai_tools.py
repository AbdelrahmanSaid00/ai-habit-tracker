import ast
import asyncio
from pathlib import Path

import pytest
import pytest_asyncio
from google.genai import types
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from ai.provider import (
    ChatMessage,
    FakeProvider,
    GeminiProvider,
    ProviderResponse,
    ToolCall,
    _parse_gemini_response,
    _to_gemini_contents,
    _to_gemini_tools,
    generate_reply,
)
from ai.tools import ToolExecutor, get_tool_specs
from db.connection import Base
from db.repository import HabitLogRepository, HabitRepository, UserRepository


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    async with session_factory() as db_session:
        yield db_session

    await engine.dispose()


async def _run_turn(
    provider: FakeProvider,
    executor: ToolExecutor,
    user_id: str,
    user_text: str,
):
    """Simulates the 2-step tool loop: user -> tool call -> repo -> reply."""
    messages = [ChatMessage(role="user", content=user_text)]
    tools = get_tool_specs()

    first = await generate_reply(messages, tools, provider=provider)
    tool_results = []

    if first.has_tool_calls:
        messages.append(
            ChatMessage(role="assistant", content=first.text, tool_calls=first.tool_calls)
        )
        for tc in first.tool_calls:
            result = await executor.execute(tc, user_id=user_id)
            tool_results.append(result)
            messages.append(
                ChatMessage(
                    role="tool",
                    tool_name=tc.name,
                    tool_result=result,
                    tool_call_id=tc.call_id,
                )
            )
        final = await generate_reply(messages, tools, provider=provider)
        return final, tool_results

    return first, tool_results


@pytest.mark.asyncio
async def test_create_habit_tool(session: AsyncSession):
    user = await UserRepository(session).create("1001", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    executor = ToolExecutor(habit_repo, HabitLogRepository(session))

    provider = FakeProvider(
        [
            ProviderResponse(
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
                    )
                ]
            ),
            ProviderResponse(text="تم إضافة عادة القراءة (20 صفحة يومياً)."),
        ]
    )

    reply, results = await _run_turn(provider, executor, user.id, "عايز أعمل عادة قراءة 20 صفحة")

    assert results[0]["status"] == "created"
    assert results[0]["habit"]["name"] == "قراءة"
    assert reply.text == "تم إضافة عادة القراءة (20 صفحة يومياً)."

    habits = await habit_repo.get_user_habits(user.id)
    assert len(habits) == 1
    assert habits[0].name == "قراءة"


@pytest.mark.asyncio
async def test_log_habit_tool_and_same_day_merge(session: AsyncSession):
    user = await UserRepository(session).create("1002", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    habit = await habit_repo.create(
        user_id=user.id,
        name="صلاة الفجر",
        target_value=1,
        unit="مرة",
        frequency={"type": "daily"},
        habit_type={"kind": "build"},
    )
    executor = ToolExecutor(habit_repo, log_repo)

    # Partial name suggests the closest habit without logging silently.
    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="log_habit",
                        arguments={"habit_name": "الفجر", "achieved_value": 1},
                    )
                ]
            ),
            ProviderResponse(text="قصدك عادة صلاة الفجر؟"),
        ]
    )
    reply, results = await _run_turn(provider, executor, user.id, "صليت الفجر النهاردة")
    assert "error" in results[0]
    assert "Closest: صلاة الفجر" in results[0]["error"]
    assert reply.text == "قصدك عادة صلاة الفجر؟"
    assert await log_repo.get_logs_for_period(habit.id, user.id, days=7) == []

    # Exact name logs and merges on the same day.
    exact_provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="log_habit",
                        arguments={"habit_name": "صلاة الفجر", "achieved_value": 1},
                    )
                ]
            ),
            ProviderResponse(text="تقبل الله! سجلتلك صلاة الفجر النهاردة."),
        ]
    )
    reply, results = await _run_turn(exact_provider, executor, user.id, "أيوه صلاة الفجر")
    assert results[0]["status"] == "logged"
    assert results[0]["habit"] == "صلاة الفجر"
    assert results[0]["achieved_value"] == 1
    assert reply.text == "تقبل الله! سجلتلك صلاة الفجر النهاردة."

    second_log = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "صلاة الفجر", "achieved_value": 1}),
        user_id=user.id,
    )
    assert second_log["status"] == "logged"
    assert second_log["achieved_value"] == 2


@pytest.mark.asyncio
async def test_list_habits_tool(session: AsyncSession):
    user = await UserRepository(session).create("1003")
    habit_repo = HabitRepository(session)
    h1 = await habit_repo.create(user.id, "جري", 5, "كم", {"type": "daily"}, {"kind": "build"})
    h2 = await habit_repo.create(user.id, "تأمل", 10, "دقيقة", {"type": "daily"}, {"kind": "build"})
    await habit_repo.soft_delete(h2.id, user.id)

    executor = ToolExecutor(habit_repo, HabitLogRepository(session))
    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[ToolCall(name="list_habits", arguments={"active_only": True})]
            ),
            ProviderResponse(text="عندك عادة واحدة نشطة: جري."),
        ]
    )

    _, results = await _run_turn(provider, executor, user.id, "إيه عاداتي؟")

    returned_names = [h["name"] for h in results[0]["habits"]]
    assert returned_names == [h1.name]


@pytest.mark.asyncio
async def test_get_progress_tool(session: AsyncSession):
    user = await UserRepository(session).create("1004", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    habit = await habit_repo.create(user.id, "ماء", 3, "لتر", {"type": "daily"}, {"kind": "build"})
    await log_repo.create_or_update_log(habit.id, user.id, achieved_value=1.5)
    await log_repo.create_or_update_log(habit.id, user.id, achieved_value=1.0)

    executor = ToolExecutor(habit_repo, log_repo)
    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(name="get_progress", arguments={"habit_name": "ماء", "days": 7})
                ]
            ),
            ProviderResponse(text="شربت 2.5 لتر النهاردة."),
        ]
    )

    _, results = await _run_turn(provider, executor, user.id, "عملت إيه في الماية آخر أسبوع؟")

    assert results[0]["days_logged"] == 1
    assert results[0]["total_achieved"] == 2.5


@pytest.mark.asyncio
async def test_log_habit_refuses_other_users_habit(session: AsyncSession):
    user_repo = UserRepository(session)
    owner = await user_repo.create("2001")
    attacker = await user_repo.create("2002")

    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    owners_habit = await habit_repo.create(
        owner.id, "صلاة الفجر", 1, "مرة", {"type": "daily"}, {"kind": "build"}
    )

    executor = ToolExecutor(habit_repo, log_repo)
    provider = FakeProvider(
        [
            ProviderResponse(
                tool_calls=[
                    ToolCall(
                        name="log_habit",
                        arguments={"habit_name": "صلاة الفجر", "achieved_value": 1},
                    )
                ]
            ),
            ProviderResponse(text="معندكش عادة بالاسم ده، تحب أضيفها؟"),
        ]
    )

    reply, results = await _run_turn(provider, executor, attacker.id, "صليت الفجر")

    assert "error" in results[0]
    assert "No habit named" in results[0]["error"]
    assert reply.text == "معندكش عادة بالاسم ده، تحب أضيفها؟"

    owner_logs = await log_repo.get_logs_for_period(owners_habit.id, owner.id, days=7)
    assert owner_logs == []


@pytest.mark.asyncio
async def test_bad_arguments_return_error_instead_of_raising(session: AsyncSession):
    user = await UserRepository(session).create("3001")
    executor = ToolExecutor(HabitRepository(session), HabitLogRepository(session))

    result = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "قراءة", "achieved_value": -5}),
        user_id=user.id,
    )

    assert "error" in result
    assert "Invalid arguments" in result["error"]


@pytest.mark.asyncio
async def test_user_id_can_never_be_passed_in_tool_call(session: AsyncSession):
    user_repo = UserRepository(session)
    victim = await user_repo.create("4001")
    caller = await user_repo.create("4002")

    habit_repo = HabitRepository(session)
    executor = ToolExecutor(habit_repo, HabitLogRepository(session))

    attempts = [
        ToolCall(
            name="create_habit",
            arguments={
                "user_id": victim.id,
                "name": "hack",
                "target_value": 1,
                "unit": "x",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "build"},
            },
        ),
        ToolCall(
            name="log_habit",
            arguments={"user_id": victim.id, "habit_name": "anything", "achieved_value": 1},
        ),
        ToolCall(name="list_habits", arguments={"user_id": victim.id, "active_only": True}),
        ToolCall(
            name="get_progress",
            arguments={"user_id": victim.id, "habit_name": "anything", "days": 7},
        ),
    ]

    for call in attempts:
        result = await executor.execute(call, user_id=caller.id)
        assert "error" in result
        assert "user_id" in result["error"]

    assert await habit_repo.get_user_habits(victim.id) == []


def test_provider_is_stateless_and_validates_api_key():
    provider_path = Path(__file__).resolve().parent.parent / "ai" / "provider.py"
    tree = ast.parse(provider_path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "db" and not alias.name.startswith("db.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "db" and not node.module.startswith("db.")

    with pytest.raises(ValueError):
        GeminiProvider(api_key="")


@pytest.mark.asyncio
async def test_create_duplicate_habit_returns_error_without_second_row(session: AsyncSession):
    user = await UserRepository(session).create("5001")
    habit_repo = HabitRepository(session)
    executor = ToolExecutor(habit_repo, HabitLogRepository(session))

    first = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "Reading",
                "target_value": 20,
                "unit": "pages",
                "frequency": {"type": "weekly", "days": ["mon", "wed", "fri"]},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert first["status"] == "created"

    duplicate = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "  reading  ",
                "target_value": 10,
                "unit": "pages",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert "error" in duplicate
    assert "already have a habit named" in duplicate["error"]

    habits = await habit_repo.get_user_habits(user.id, active_only=False)
    assert len(habits) == 1


@pytest.mark.asyncio
async def test_create_habit_rejects_junk_frequency_and_habit_type(session: AsyncSession):
    user = await UserRepository(session).create("5002")
    habit_repo = HabitRepository(session)
    executor = ToolExecutor(habit_repo, HabitLogRepository(session))

    bad_frequency = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "Hydrate",
                "target_value": 2,
                "unit": "liters",
                "frequency": {"type": "hourly", "nonsense": [1, 2, 3]},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert "error" in bad_frequency
    assert "Invalid arguments" in bad_frequency["error"]

    bad_habit_type = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "Hydrate",
                "target_value": 2,
                "unit": "liters",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "banana"},
            },
        ),
        user_id=user.id,
    )
    assert "error" in bad_habit_type
    assert "Invalid arguments" in bad_habit_type["error"]

    assert await habit_repo.get_user_habits(user.id, active_only=False) == []


@pytest.mark.asyncio
async def test_resolve_habit_blocks_reverse_containment_and_short_partial(session: AsyncSession):
    user = await UserRepository(session).create("5003", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    water = await habit_repo.create(user.id, "ماء", 3, "لتر", {"type": "daily"}, {"kind": "build"})
    reading = await habit_repo.create(
        user.id, "قراءة", 20, "صفحة", {"type": "daily"}, {"kind": "build"}
    )
    executor = ToolExecutor(habit_repo, log_repo)

    reverse_result = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "ماء ورد", "achieved_value": 1}),
        user_id=user.id,
    )
    assert "error" in reverse_result
    assert "No habit named" in reverse_result["error"]
    assert await log_repo.get_logs_for_period(water.id, user.id, days=7) == []

    short_partial = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "قر", "achieved_value": 5}),
        user_id=user.id,
    )
    assert "error" in short_partial
    assert "No habit named" in short_partial["error"]
    assert await log_repo.get_logs_for_period(reading.id, user.id, days=7) == []


def test_gemini_translation_preserves_call_id_and_builds_strict_tools():
    messages = [
        ChatMessage(role="user", content="Create a reading habit"),
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    name="create_habit",
                    arguments={
                        "name": "Reading",
                        "target_value": 20,
                        "unit": "pages",
                        "frequency": {"type": "daily"},
                        "habit_type": {"kind": "build"},
                    },
                    call_id="call-abc-123",
                )
            ],
        ),
        ChatMessage(
            role="tool",
            tool_name="create_habit",
            tool_result={"status": "created"},
            tool_call_id="call-abc-123",
        ),
    ]

    contents = _to_gemini_contents(messages)
    assert len(contents) == 3
    assert isinstance(contents[1], types.Content)
    assert contents[1].role == "model"
    assert contents[1].parts is not None
    fn_call = contents[1].parts[0].function_call
    assert fn_call is not None
    assert fn_call.id == "call-abc-123"

    assert isinstance(contents[2], types.Content)
    assert contents[2].role == "user"
    assert contents[2].parts is not None
    fn_resp = contents[2].parts[0].function_response
    assert fn_resp is not None
    assert fn_resp.id == fn_call.id == "call-abc-123"
    assert fn_resp.name == "create_habit"
    assert fn_resp.response == {"status": "created"}

    gemini_tools = _to_gemini_tools(get_tool_specs())
    assert len(gemini_tools) == 1
    assert isinstance(gemini_tools[0], types.Tool)
    decls = gemini_tools[0].function_declarations
    assert decls is not None
    by_name = {d.name: d for d in decls}
    assert "create_habit" in by_name
    create_schema = by_name["create_habit"].parameters_json_schema
    assert isinstance(create_schema, dict)
    assert "frequency" in create_schema["properties"]
    assert "habit_type" in create_schema["properties"]


def test_parse_gemini_response_handles_non_stop_finish_reasons():
    safety_resp = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason=types.FinishReason.SAFETY)]
    )
    parsed_safety = _parse_gemini_response(safety_resp)
    assert parsed_safety.finish_reason == "SAFETY"
    assert parsed_safety.text is not None
    assert "safety" in parsed_safety.text.lower()
    assert parsed_safety.tool_calls == []

    truncated_resp = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.MAX_TOKENS,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Partial answer...")],
                ),
            )
        ]
    )
    parsed_truncated = _parse_gemini_response(truncated_resp)
    assert parsed_truncated.finish_reason == "MAX_TOKENS"
    assert parsed_truncated.text == "Partial answer..."

    empty_max_tokens_resp = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason=types.FinishReason.MAX_TOKENS)]
    )
    parsed_empty_max = _parse_gemini_response(empty_max_tokens_resp)
    assert parsed_empty_max.finish_reason == "MAX_TOKENS"
    assert parsed_empty_max.text is not None
    assert "length limit" in parsed_empty_max.text.lower()

    normal_resp = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Done!")],
                ),
            )
        ]
    )
    parsed_normal = _parse_gemini_response(normal_resp)
    assert parsed_normal.finish_reason == "STOP"
    assert parsed_normal.text == "Done!"


@pytest.mark.asyncio
async def test_partial_match_never_silently_logs(session: AsyncSession):
    user = await UserRepository(session).create("6001", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    rose_water = await habit_repo.create(
        user.id, "ماء ورد", 1, "كوب", {"type": "daily"}, {"kind": "build"}
    )
    morning_sport = await habit_repo.create(
        user.id, "رياضة الصباح", 30, "دقيقة", {"type": "daily"}, {"kind": "build"}
    )
    evening_sport = await habit_repo.create(
        user.id, "رياضة المساء", 30, "دقيقة", {"type": "daily"}, {"kind": "build"}
    )
    executor = ToolExecutor(habit_repo, log_repo)

    single = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "ماء", "achieved_value": 1}),
        user_id=user.id,
    )
    assert "error" in single
    assert "No exact habit named 'ماء'" in single["error"]
    assert "Closest: ماء ورد" in single["error"]
    assert await log_repo.get_logs_for_period(rose_water.id, user.id, days=7) == []

    multi = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "رياضة", "achieved_value": 20}),
        user_id=user.id,
    )
    assert "error" in multi
    assert "No exact habit named 'رياضة'" in multi["error"]
    assert "رياضة الصباح" in multi["error"]
    assert "رياضة المساء" in multi["error"]
    assert await log_repo.get_logs_for_period(morning_sport.id, user.id, days=7) == []
    assert await log_repo.get_logs_for_period(evening_sport.id, user.id, days=7) == []


@pytest.mark.asyncio
async def test_arabic_orthographic_folding(session: AsyncSession):
    user = await UserRepository(session).create("6002", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    executor = ToolExecutor(habit_repo, log_repo)

    created_reading = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "قراءة",
                "target_value": 20,
                "unit": "صفحة",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert created_reading["status"] == "created"

    created_fajr = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "صلاة الفجر",
                "target_value": 1,
                "unit": "مرة",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert created_fajr["status"] == "created"

    log_reading_1 = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "قراءه", "achieved_value": 10}),
        user_id=user.id,
    )
    assert log_reading_1["status"] == "logged"
    assert log_reading_1["habit"] == "قراءة"

    log_reading_2 = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "قِراءة", "achieved_value": 5}),
        user_id=user.id,
    )
    assert log_reading_2["status"] == "logged"
    assert log_reading_2["achieved_value"] == 15

    log_fajr_1 = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "صلاه الفجر", "achieved_value": 1}),
        user_id=user.id,
    )
    assert log_fajr_1["status"] == "logged"
    assert log_fajr_1["habit"] == "صلاة الفجر"

    log_fajr_2 = await executor.execute(
        ToolCall(name="log_habit", arguments={"habit_name": "صلاة  الفجر", "achieved_value": 1}),
        user_id=user.id,
    )
    assert log_fajr_2["status"] == "logged"
    assert log_fajr_2["achieved_value"] == 2

    duplicate = await executor.execute(
        ToolCall(
            name="create_habit",
            arguments={
                "name": "قراءه",
                "target_value": 15,
                "unit": "صفحة",
                "frequency": {"type": "daily"},
                "habit_type": {"kind": "build"},
            },
        ),
        user_id=user.id,
    )
    assert "error" in duplicate
    assert "already have a habit named" in duplicate["error"]
    assert len(await habit_repo.get_user_habits(user.id, active_only=False)) == 2


@pytest.mark.asyncio
async def test_create_habit_rejects_control_and_format_characters(session: AsyncSession):
    user = await UserRepository(session).create("6003")
    habit_repo = HabitRepository(session)
    executor = ToolExecutor(habit_repo, HabitLogRepository(session))

    for bad_name in ("قراءة\x00x", "\u202e evil"):
        result = await executor.execute(
            ToolCall(
                name="create_habit",
                arguments={
                    "name": bad_name,
                    "target_value": 10,
                    "unit": "pages",
                    "frequency": {"type": "daily"},
                    "habit_type": {"kind": "build"},
                },
            ),
            user_id=user.id,
        )
        assert "error" in result
        assert "Invalid arguments" in result["error"]

    assert await habit_repo.get_user_habits(user.id, active_only=False) == []


@pytest.mark.asyncio
async def test_concurrent_tool_execution_on_shared_session(session: AsyncSession):
    user = await UserRepository(session).create("6004", timezone="Africa/Cairo")
    habit_repo = HabitRepository(session)
    log_repo = HabitLogRepository(session)
    executor = ToolExecutor(habit_repo, log_repo)

    create_calls = [
        executor.execute(
            ToolCall(
                name="create_habit",
                arguments={
                    "name": f"Habit {i}",
                    "target_value": 10,
                    "unit": "mins",
                    "frequency": {"type": "daily"},
                    "habit_type": {"kind": "build"},
                },
            ),
            user_id=user.id,
        )
        for i in range(5)
    ]
    create_results = await asyncio.gather(*create_calls)
    assert all(r.get("status") == "created" for r in create_results)

    log_calls = [
        executor.execute(
            ToolCall(
                name="log_habit",
                arguments={"habit_name": "Habit 0", "achieved_value": 2},
            ),
            user_id=user.id,
        )
        for _ in range(5)
    ]
    log_results = await asyncio.gather(*log_calls)
    assert all(r.get("status") == "logged" for r in log_results)

    progress = await executor.execute(
        ToolCall(name="get_progress", arguments={"habit_name": "Habit 0", "days": 7}),
        user_id=user.id,
    )
    assert progress["total_achieved"] == 10


def test_gemini_thought_signature_round_trip():
    raw_response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(thought=True, text="internal reasoning"),
                        types.Part(
                            function_call=types.FunctionCall(
                                name="log_habit",
                                args={"habit_name": "قراءة", "achieved_value": 10},
                                id="call-sig-1",
                            ),
                            thought_signature=b"sig-123",
                        ),
                        types.Part(
                            function_call=types.FunctionCall(
                                name="list_habits",
                                args={},
                                id="call-nosig-2",
                            ),
                        ),
                    ],
                ),
            )
        ]
    )

    parsed = _parse_gemini_response(raw_response)
    assert parsed.text is None
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0].call_id == "call-sig-1"
    assert parsed.tool_calls[0].thought_signature == b"sig-123"
    assert parsed.tool_calls[1].call_id == "call-nosig-2"
    assert parsed.tool_calls[1].thought_signature is None

    contents = _to_gemini_contents([ChatMessage(role="assistant", tool_calls=parsed.tool_calls)])
    assert len(contents) == 1
    assert contents[0].role == "model"
    assert contents[0].parts is not None
    assert len(contents[0].parts) == 2
    assert contents[0].parts[0].function_call is not None
    assert contents[0].parts[0].function_call.name == "log_habit"
    assert contents[0].parts[0].thought_signature == b"sig-123"
    assert contents[0].parts[1].function_call is not None
    assert contents[0].parts[1].function_call.name == "list_habits"
    assert contents[0].parts[1].thought_signature is None


def test_default_provider_uses_configured_model(monkeypatch: pytest.MonkeyPatch):
    import ai.provider as provider_module
    from config import settings

    captured: dict[str, str | None] = {}

    class _CapturingProvider:
        def __init__(self, api_key=None, model=None) -> None:
            captured["model"] = model

    monkeypatch.setattr(provider_module, "GeminiProvider", _CapturingProvider)
    monkeypatch.setattr(provider_module, "_default_provider", None)
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-test-model")

    provider_module._get_default_provider()

    assert captured["model"] == "gemini-test-model"
