import logging

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from ai.provider import AIProvider
from bot.agent import run_agent_turn
from db.models import User
from db.repository import UserRepository

logger = logging.getLogger(__name__)

router = Router(name="bot_handlers")

WELCOME_MESSAGE = (
    "أهلاً بيك! أنا مساعدك الذكي لمتابعة عاداتك اليومية.\n"
    "تقدر تكلمني بشكل طبيعي خالص من غير أوامر معقدة — قولي عايز تضيف عادة إيه أو عملت إيه النهاردة، "
    "وإذا احتجت أمثلة ابعت /help."
)

HELP_MESSAGE = (
    "تقدر تتكلم معايا بشكل طبيعي جداً من غير أوامر لعاداتك، زي مثلاً:\n"
    "• «عايز أعمل عادة قراءة 20 صفحة كل يوم»\n"
    "• «صليت الفجر النهاردة» أو «شربت 2 لتر مية»\n"
    "• «إيه عاداتي؟» أو «عملت إيه في القراءة آخر أسبوع؟»"
)

UNSUPPORTED_MEDIA_MESSAGE = "حالياً بفهم الرسائل النصية بس، ابعتلي كلام مكتوب وأنا معاك."


async def _get_or_create_user(session: AsyncSession, chat_id: str) -> User:
    user_repo = UserRepository(session)
    user = await user_repo.get_by_telegram_id(chat_id)
    if user is None:
        user = await user_repo.create(telegram_chat_id=chat_id)
        await session.commit()
    return user


@router.message(CommandStart())
async def handle_start(message: Message, session: AsyncSession) -> None:
    """Idempotently register the user by Telegram chat ID and send a welcome message."""
    await _get_or_create_user(session, str(message.chat.id))
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    """Send a brief guide with natural-language habit examples."""
    await message.answer(HELP_MESSAGE)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text(
    message: Message,
    session: AsyncSession,
    provider: AIProvider | None = None,
) -> None:
    """Route free-text messages through the AI habit agent."""
    text = (message.text or "").strip()
    if not text:
        return

    user = await _get_or_create_user(session, str(message.chat.id))

    if message.bot is not None:
        try:
            await message.bot.send_chat_action(
                chat_id=message.chat.id,
                action=ChatAction.TYPING,
            )
        except Exception:
            logger.debug(
                "Failed to send typing action for chat_id=%s",
                message.chat.id,
                exc_info=True,
            )

    reply = await run_agent_turn(
        session=session,
        user_id=user.id,
        user_text=text,
        provider=provider,
    )
    await message.answer(reply)


@router.message(~F.text)
async def handle_non_text(message: Message) -> None:
    """Politely inform users that only text messages are currently supported."""
    await message.answer(UNSUPPORTED_MEDIA_MESSAGE)
