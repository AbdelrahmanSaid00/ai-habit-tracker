import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai.provider import AIProvider
from bot.handlers import router as handlers_router
from bot.middleware import AllowlistMiddleware, DbSessionMiddleware, PerChatLockMiddleware
from config import settings
from db import connection as db_connection

logger = logging.getLogger(__name__)


def build_dispatcher(
    *,
    allowed_chat_ids: set[int] | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    provider: AIProvider | None = None,
) -> Dispatcher:
    """Create the Dispatcher with middlewares registered in strict outer order."""
    dp = Dispatcher()
    if provider is not None:
        dp["provider"] = provider
    dp.message.outer_middleware(AllowlistMiddleware(allowed_chat_ids=allowed_chat_ids))
    dp.message.outer_middleware(PerChatLockMiddleware())
    dp.message.outer_middleware(DbSessionMiddleware(session_factory=session_factory))
    dp.include_router(handlers_router)
    return dp


async def run_bot() -> None:
    """Start long polling and guarantee clean shutdown of bot session and DB engine."""
    token = settings.TELEGRAM_BOT_TOKEN
    if not token:
        raise ValueError("Missing required bot secrets: TELEGRAM_BOT_TOKEN")

    bot = Bot(token=token.strip())
    dp = build_dispatcher()
    logger.info("Starting %s in %s mode.", settings.PROJECT_NAME, settings.ENVIRONMENT)
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()
        if db_connection._engine is not None:
            await db_connection._engine.dispose()
        logger.info("Bot shutdown complete.")


def main() -> None:
    """Validate startup secrets, configure logging, and run the Telegram bot."""
    try:
        settings.require_bot_secrets()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")


if __name__ == "__main__":
    main()
