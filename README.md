# AI Habit Tracker Bot

An asynchronous Telegram habit-tracking bot powered by **aiogram**, **Google Gemini (`gemini-3.5-flash-lite`, configurable via `GEMINI_MODEL`)**, and **async SQLAlchemy + Alembic**. Users can create habits, log daily progress, and review their history through natural multilingual conversation (including Egyptian Arabic) without rigid slash commands.

## Features

- **Natural conversation**: Talk naturally to create habits, log progress, list active habits, or inspect recent progress — `/start` and `/help` are the only commands needed.
- **Strict tool execution**: Typed Pydantic tool schemas, Arabic/Latin orthographic folding, exact-or-suggest habit matching, and per-user data isolation.
- **Async persistence**: SQLite (`aiosqlite`) for local development and PostgreSQL (`asyncpg`) ready, managed via async Alembic migrations.
- **Safe bot pipeline**: Ordered middlewares for optional chat allowlisting (`ALLOWED_CHAT_IDS`), per-chat serialization locks, and per-update `AsyncSession` lifecycle with rollback on failures.

## Architecture

- `ai/` — Stateless Gemini provider (`ai/provider.py`), system prompt (`ai/prompts.py`), and strict tool schemas + executor (`ai/tools.py`).
- `db/` — Lazy async engine/session factory (`db/connection.py`), ORM models (`db/models.py`), and user-scoped repositories (`db/repository.py`).
- `bot/` — `aiogram`-independent agent loop (`bot/agent.py`), middlewares (`bot/middleware.py`), Telegram handlers (`bot/handlers.py`), and polling entrypoint (`bot/main.py`).
- `alembic/` — Async database migrations.
- `tests/` — Fully offline unit and integration tests using in-memory SQLite and `FakeProvider`.

## Running Locally

1. **Create and activate a virtual environment, then install dependencies:**

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables:**

   Copy `.env.example` to `.env` and fill in your values:

   ```bash
   cp .env.example .env
   ```

   | Variable | Required | Description |
   | --- | --- | --- |
   | `DATABASE_URL` | Yes | Async SQLAlchemy URL (e.g. `sqlite+aiosqlite:///./habit_tracker.db`) |
   | `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `GEMINI_MODEL` | No | Gemini model name (default `gemini-3.5-flash-lite`) |
   | `TELEGRAM_BOT_TOKEN` | Yes | Telegram bot token from `@BotFather` |
   | `ALLOWED_CHAT_IDS` | No | Comma-separated Telegram chat IDs; leave empty to allow everyone |

3. **Run database migrations:**

   ```bash
   alembic upgrade head
   ```

4. **Start the bot:**

   ```bash
   python -m bot.main
   ```

## Running Tests

The test suite runs completely offline without exporting any environment variables (no `.env`, `DATABASE_URL`, or API keys required):

```bash
pytest -v
