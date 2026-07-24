from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    vision_provider: str = os.getenv("VISION_PROVIDER", "none")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    tesseract_cmd: str | None = os.getenv("TESSERACT_CMD")

settings = Settings()
