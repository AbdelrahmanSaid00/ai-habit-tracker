import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher

from bot.handlers import router as handlers_router
from bot.middleware import AllowlistMiddleware, DbSessionMiddleware, PerChatLockMiddleware
from config import settings
from db import connection as db_connection

logger = logging.getLogger(__name__)


def build_dispatcher() -> Dispatcher:
    """Create the Dispatcher with middlewares registered in strict outer order."""
    dp = Dispatcher()
    dp.message.outer_middleware(AllowlistMiddleware())
    dp.message.outer_middleware(PerChatLockMiddleware())
    dp.message.outer_middleware(DbSessionMiddleware())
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

