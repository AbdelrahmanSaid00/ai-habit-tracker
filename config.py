from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Habit Tracker Bot"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = ""
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    TELEGRAM_BOT_TOKEN: str | None = None
    ALLOWED_CHAT_IDS: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_chat_ids(self) -> set[int]:
        """Parse comma-separated integer chat IDs (empty set means allow everyone)."""
        ids: set[int] = set()
        for raw_part in self.ALLOWED_CHAT_IDS.split(","):
            part = raw_part.strip()
            if not part:
                continue
            try:
                ids.add(int(part))
            except ValueError:
                continue
        return ids

    def require_bot_secrets(self) -> None:
        missing: list[str] = []
        if not self.DATABASE_URL.strip():
            missing.append("DATABASE_URL")
        if not (self.TELEGRAM_BOT_TOKEN and self.TELEGRAM_BOT_TOKEN.strip()):
            missing.append("TELEGRAM_BOT_TOKEN")
        if not (self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip()):
            missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(f"Missing required bot secrets: {', '.join(missing)}")


settings = Settings()
