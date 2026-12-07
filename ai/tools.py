from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai.provider import ToolCall, ToolSpec
from db.models import Habit
from db.repository import HabitLogRepository, HabitRepository


class _StrictToolArgs(BaseModel):
    """Base schema rejecting unknown keys (such as user_id or log_date)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class CreateHabitArgs(_StrictToolArgs):
    name: str = Field(..., min_length=1, max_length=255, description="Short name of the habit.")
    target_value: float = Field(..., gt=0, description="Target value per cycle (must be positive).")
    unit: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unit of measurement (e.g., pages, liters, times, minutes).",
    )
    frequency: dict[str, Any] = Field(
        ...,
        description=(
            'Schedule object, e.g. {"type": "daily"} '
            'or {"type": "weekly", "days": ["mon", "wed"]}.'
        ),
    )
    habit_type: dict[str, Any] = Field(
        ...,
        description='Habit type object, e.g. {"kind": "build"} or {"kind": "quit"}.',
    )
    description: str | None = Field(
        default=None,
        description="Optional extra details about the habit.",
    )


class LogHabitArgs(_StrictToolArgs):
    habit_name: str = Field(..., min_length=1, description="Name of the user's habit to log.")
    achieved_value: float = Field(..., gt=0, description="Amount achieved (must be positive).")
    notes: str | None = Field(default=None, description="Optional note for this log entry.")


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


class ToolExecutor:
    """Validates model tool calls and dispatches them to repositories."""

    def __init__(
        self,
        habit_repo: HabitRepository,
        habit_log_repo: HabitLogRepository,
    ) -> None:
        self._habit_repo = habit_repo
        self._habit_log_repo = habit_log_repo

    async def execute(self, tool_call: ToolCall, *, user_id: str) -> dict[str, Any]:
        entry = TOOL_REGISTRY.get(tool_call.name)
        if entry is None:
            return {"error": f"Unknown tool: '{tool_call.name}'."}

        _, schema_cls = entry
        try:
            args = schema_cls.model_validate(tool_call.arguments)
        except ValidationError as exc:
            return {
                "error": (
                    f"Invalid arguments for '{tool_call.name}': " f"{_format_validation_error(exc)}"
                )
            }

        try:
            if tool_call.name == "create_habit":
                assert isinstance(args, CreateHabitArgs)
                return await self._create_habit(args, user_id=user_id)
            if tool_call.name == "log_habit":
                assert isinstance(args, LogHabitArgs)
                return await self._log_habit(args, user_id=user_id)
            if tool_call.name == "list_habits":
                assert isinstance(args, ListHabitsArgs)
                return await self._list_habits(args, user_id=user_id)
            if tool_call.name == "get_progress":
                assert isinstance(args, GetProgressArgs)
                return await self._get_progress(args, user_id=user_id)
        except ValueError as exc:
            return {"error": str(exc)}

        return {"error": f"Unhandled tool: '{tool_call.name}'."}

    async def _resolve_habit(
        self,
        user_id: str,
        habit_name: str,
        *,
        active_only: bool = True,
    ) -> tuple[Habit | None, str | None]:
        habits = await self._habit_repo.get_user_habits(user_id=user_id, active_only=active_only)
        query = habit_name.strip().casefold()

        exact = [h for h in habits if h.name.strip().casefold() == query]
        if len(exact) == 1:
            return exact[0], None

        partial = [
            h
            for h in habits
            if query in h.name.strip().casefold() or h.name.strip().casefold() in query
        ]
        if len(partial) == 1:
            return partial[0], None
        if len(partial) > 1:
            names = ", ".join(h.name for h in partial)
            return None, f"Multiple habits match '{habit_name}': {names}. Please clarify which one."

        return None, f"No habit named '{habit_name}' found for this user."

    async def _create_habit(self, args: CreateHabitArgs, *, user_id: str) -> dict[str, Any]:
        habit = await self._habit_repo.create(
            user_id=user_id,
            name=args.name,
            target_value=args.target_value,
            unit=args.unit,
            frequency=args.frequency,
            habit_type=args.habit_type,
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
