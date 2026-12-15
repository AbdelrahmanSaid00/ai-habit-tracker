import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from config import settings
from db.connection import get_session_factory

ACCESS_DENIED_MESSAGE = "البوت ده خاص حالياً يا حبيبي ومش متاح للاستخدام العام."


def _extract_chat_id(event: TelegramObject) -> int | None:
    chat = getattr(event, "chat", None)
    chat_id = getattr(chat, "id", None)
    return chat_id if isinstance(chat_id, int) else None


class AllowlistMiddleware(BaseMiddleware):
    """Reject chats outside ALLOWED_CHAT_IDS before any lock or DB session is opened."""

    def __init__(self, allowed_chat_ids: set[int] | None = None) -> None:
        self._allowed_chat_ids = allowed_chat_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        allowed = (
            self._allowed_chat_ids
            if self._allowed_chat_ids is not None
            else settings.allowed_chat_ids
        )
        if allowed:
            chat_id = _extract_chat_id(event)
            if chat_id is None or chat_id not in allowed:
                answer = getattr(event, "answer", None)
                if callable(answer):
                    await answer(ACCESS_DENIED_MESSAGE)
                return None
        return await handler(event, data)


class PerChatLockMiddleware(BaseMiddleware):
    """Serialize updates per chat_id while allowing different chats to run concurrently."""

    def __init__(self) -> None:
        self._locks: dict[int, asyncio.Lock] = {}

    def get_lock(self, chat_id: int) -> asyncio.Lock:
        """Return (or create) the asyncio.Lock dedicated to a specific chat_id."""
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[chat_id] = lock
        return lock

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        chat_id = _extract_chat_id(event)
        if chat_id is None:
            return await handler(event, data)
        async with self.get_lock(chat_id):
            return await handler(event, data)


class DbSessionMiddleware(BaseMiddleware):
    """Open one fresh AsyncSession per update, rollback on error, and always close."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._session_factory = session_factory

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        factory = self._session_factory or get_session_factory()
        session = factory()
        data["session"] = session
        try:
            return await handler(event, data)
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

