import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "LLMSettings":
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        model = os.getenv("LLM_MODEL", "").strip()

        values = {
            "LLM_API_KEY": api_key,
            "LLM_BASE_URL": base_url,
            "LLM_MODEL": model,
        }
        missing = [name for name, value in values.items() if not value]

        if missing:
            raise ValueError(
                f"Missing required settings: {', '.join(missing)}"
            )

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )