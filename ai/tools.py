import asyncio
import re
import unicodedata
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy.exc import IntegrityError

from ai.provider import ToolCall, ToolSpec
from db.models import Habit
from db.repository import HabitLogRepository, HabitRepository

Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_ARABIC_TRANSLATION = str.maketrans(
    {
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0622": "\u0627",  # آ -> ا
        "\u0671": "\u0627",  # ٱ -> ا
        "\u0649": "\u064a",  # ى -> ي
        "\u0629": "\u0647",  # ة -> ه
    }
)
_WHITESPACE_RE = re.compile(r"\s+")
_FORBIDDEN_UNICODE_CATEGORIES = frozenset({"Cc", "Cf"})


def _fold(s: str) -> str:
    """Fold Arabic and Latin orthographic variants into a canonical comparison key."""
    text = unicodedata.normalize("NFKC", s)
    text = "".join(
        ch for ch in text if unicodedata.category(ch) not in _FORBIDDEN_UNICODE_CATEGORIES
    )
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = text.translate(_ARABIC_TRANSLATION)
    return _WHITESPACE_RE.sub(" ", text).strip().casefold()


def _reject_control_chars(value: Any) -> Any:
    if isinstance(value, str) and any(
        unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATEGORIES for ch in value
    ):
        raise ValueError("String must not contain control or format characters.")
    return value


class _StrictToolArgs(BaseModel):
    """Base schema rejecting unknown keys (such as user_id or log_date)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class DailyFrequency(_StrictToolArgs):
    type: Literal["daily"]


class WeeklyFrequency(_StrictToolArgs):
    type: Literal["weekly"]
    days: list[Weekday] = Field(
        ...,
        min_length=1,
        description="Days of the week for the habit (e.g. ['mon', 'wed']).",
    )


Frequency = Annotated[DailyFrequency | WeeklyFrequency, Field(discriminator="type")]


class HabitType(_StrictToolArgs):
    kind: Literal["build", "quit"]


class CreateHabitArgs(_StrictToolArgs):
    name: str = Field(..., min_length=1, max_length=255, description="Short name of the habit.")
    target_value: float = Field(..., gt=0, description="Target value per cycle (must be positive).")
    unit: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unit of measurement (e.g., pages, liters, times, minutes).",
    )
    frequency: Frequency = Field(
        ...,
        description=(
            'Schedule object, e.g. {"type": "daily"} '
            'or {"type": "weekly", "days": ["mon", "wed"]}.'
        ),
    )
    habit_type: HabitType = Field(
        ...,
        description='Habit type object, e.g. {"kind": "build"} or {"kind": "quit"}.',
    )
    description: str | None = Field(
        default=None,
        description="Optional extra details about the habit.",
    )

    @field_validator("name", "unit", "description", mode="before")
    @classmethod
    def _validate_strings(cls, value: Any) -> Any:
        return _reject_control_chars(value)

    @field_validator("name")
    @classmethod
    def _require_non_empty_folded_name(cls, value: str) -> str:
        if not _fold(value):
            raise ValueError("Habit name must contain readable characters.")
        return value


class LogHabitArgs(_StrictToolArgs):
    habit_name: str = Field(..., min_length=1, description="Name of the user's habit to log.")
    achieved_value: float = Field(..., gt=0, description="Amount achieved (must be positive).")
    notes: str | None = Field(default=None, description="Optional note for this log entry.")

    @field_validator("habit_name", "notes", mode="before")
    @classmethod
    def _validate_strings(cls, value: Any) -> Any:
        return _reject_control_chars(value)


class ListHabitsArgs(_StrictToolArgs):
    active_only: bool = Field(
        default=True,
        description="If true, return only active habits; otherwise include archived ones.",
    )


class GetProgressArgs(_StrictToolArgs):
    habit_name: str = Field(..., min_length=1, description="Name of the habit to inspect.")
    days: int = Field(
        default=7,
        ge=1,
        le=365,
        description="Number of recent days (including today) to include.",
    )

    @field_validator("habit_name", mode="before")
    @classmethod
    def _validate_strings(cls, value: Any) -> Any:
        return _reject_control_chars(value)


TOOL_REGISTRY: dict[str, tuple[str, type[BaseModel]]] = {
    "create_habit": (
        "Create a new habit for the user.",
        CreateHabitArgs,
    ),
    "log_habit": (
        "Record progress for one of the user's active habits for today.",
        LogHabitArgs,
    ),
    "list_habits": (
        "List the user's habits.",
        ListHabitsArgs,
    ),
    "get_progress": (
        "Get a user's logged progress for a habit over the last N days.",
        GetProgressArgs,
    ),
}


def get_tool_specs() -> list[ToolSpec]:
    """Build provider-agnostic ToolSpec definitions for all registered tools."""
    return [
        ToolSpec(
            name=name,
            description=description,
            parameters=schema_cls.model_json_schema(),
        )
        for name, (description, schema_cls) in TOOL_REGISTRY.items()
    ]


def _format_validation_error(exc: ValidationError) -> str:
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"])
        msg = err["msg"]
        details.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(details)


class _ToolHandler(Protocol):
    async def __call__(self, args: Any, *, user_id: str) -> dict[str, Any]: ...


class ToolExecutor:
    """Validates model tool calls and dispatches them to repositories."""

    def __init__(
        self,
        habit_repo: HabitRepository,
        habit_log_repo: HabitLogRepository,
    ) -> None:
        self._habit_repo = habit_repo
        self._habit_log_repo = habit_log_repo
        self._lock = asyncio.Lock()
        self._handlers: dict[str, _ToolHandler] = {
            "create_habit": self._create_habit,
            "log_habit": self._log_habit,
            "list_habits": self._list_habits,
            "get_progress": self._get_progress,
        }

    async def execute(self, tool_call: ToolCall, *, user_id: str) -> dict[str, Any]:
        entry = TOOL_REGISTRY.get(tool_call.name)
        if entry is None:
            return {"error": f"Unknown tool: '{tool_call.name}'."}

        handler = self._handlers.get(tool_call.name)
        if handler is None:
            return {"error": f"Unhandled tool: '{tool_call.name}'."}

        _, schema_cls = entry
        try:
            args = schema_cls.model_validate(tool_call.arguments)
        except ValidationError as exc:
            return {
                "error": (
                    f"Invalid arguments for '{tool_call.name}': {_format_validation_error(exc)}"
                )
            }

        async with self._lock:
            try:
                return await handler(args, user_id=user_id)
            except ValueError as exc:
                return {"error": str(exc)}
            except IntegrityError:
                session = getattr(self._habit_repo, "session", None)
                if session is not None:
                    await session.rollback()
                return {
                    "error": (
                        f"Could not complete '{tool_call.name}' due to a data conflict "
                        "(for example, a duplicate habit name)."
                    )
                }

    async def _resolve_habit(
        self,
        user_id: str,
        habit_name: str,
        *,
        active_only: bool = True,
    ) -> tuple[Habit | None, str | None]:
        habits = await self._habit_repo.get_user_habits(user_id=user_id, active_only=active_only)
        folded_query = _fold(habit_name)

        exact = [h for h in habits if _fold(h.name) == folded_query]
        if len(exact) == 1:
            return exact[0], None
        if len(exact) > 1:
            names = ", ".join(h.name for h in exact)
            return None, f"Multiple habits match '{habit_name}': {names}. Please clarify which one."

        if len(folded_query) >= 3:
            candidates = [h for h in habits if folded_query in _fold(h.name)]
            if candidates:
                names = ", ".join(h.name for h in candidates)
                return (
                    None,
                    f"No exact habit named '{habit_name}'. Closest: {names}. Ask the user which one.",
                )

        return None, f"No habit named '{habit_name}' found for this user."

    async def _create_habit(self, args: CreateHabitArgs, *, user_id: str) -> dict[str, Any]:
        existing_habits = await self._habit_repo.get_user_habits(
            user_id=user_id,
            active_only=False,
        )
        normalized_name = _fold(args.name)
        if any(_fold(h.name) == normalized_name for h in existing_habits):
            return {"error": f"You already have a habit named '{args.name}'."}

        habit = await self._habit_repo.create(
            user_id=user_id,
            name=args.name,
            target_value=args.target_value,
            unit=args.unit,
            frequency=args.frequency.model_dump(),
            habit_type=args.habit_type.model_dump(),
            description=args.description,
        )
        return {
            "status": "created",
            "habit": {
                "name": habit.name,
                "target_value": habit.target_value,
                "unit": habit.unit,
                "frequency": habit.frequency,
                "habit_type": habit.habit_type,
                "description": habit.description,
            },
        }

    async def _log_habit(self, args: LogHabitArgs, *, user_id: str) -> dict[str, Any]:
        habit, error = await self._resolve_habit(user_id=user_id, habit_name=args.habit_name)
        if error or habit is None:
            return {"error": error or f"No habit named '{args.habit_name}' found."}

        log = await self._habit_log_repo.create_or_update_log(
            habit_id=habit.id,
            user_id=user_id,
            achieved_value=args.achieved_value,
            notes=args.notes,
        )
        return {
            "status": "logged",
            "habit": habit.name,
            "log_date": log.log_date.isoformat(),
            "achieved_value": log.achieved_value,
            "target_value": habit.target_value,
            "unit": habit.unit,
            "notes": log.notes,
        }

    async def _list_habits(self, args: ListHabitsArgs, *, user_id: str) -> dict[str, Any]:
        habits = await self._habit_repo.get_user_habits(
            user_id=user_id,
            active_only=args.active_only,
        )
        return {
            "habits": [
                {
                    "name": h.name,
                    "target_value": h.target_value,
                    "unit": h.unit,
                    "frequency": h.frequency,
                    "habit_type": h.habit_type,
                    "is_active": h.is_active,
                    "description": h.description,
                }
                for h in habits
            ]
        }

    async def _get_progress(self, args: GetProgressArgs, *, user_id: str) -> dict[str, Any]:
        habit, error = await self._resolve_habit(user_id=user_id, habit_name=args.habit_name)
        if error or habit is None:
            return {"error": error or f"No habit named '{args.habit_name}' found."}

        logs = await self._habit_log_repo.get_logs_for_period(
            habit_id=habit.id,
            user_id=user_id,
            days=args.days,
        )
        return {
            "habit": habit.name,
            "target_value": habit.target_value,
            "unit": habit.unit,
            "days_requested": args.days,
            "days_logged": len(logs),
            "total_achieved": sum(log.achieved_value for log in logs),
            "logs": [
                {
                    "date": log.log_date.isoformat(),
                    "achieved_value": log.achieved_value,
                    "notes": log.notes,
                }
                for log in logs
            ],
        }
