from aiogram import Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from db.repository import UserRepository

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


@router.message(CommandStart())
async def handle_start(message: Message, session: AsyncSession) -> None:
    """Idempotently register the user by Telegram chat ID and send a welcome message."""
    chat_id = str(message.chat.id)
    user_repo = UserRepository(session)
    user = await user_repo.get_by_telegram_id(chat_id)
    if user is None:
        await user_repo.create(telegram_chat_id=chat_id)
        await session.commit()
    await message.answer(WELCOME_MESSAGE)


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    """Send a brief guide with natural-language habit examples."""
    await message.answer(HELP_MESSAGE)


# Free-text habit conversation handler will be wired here after bot/agent.py is implemented.

