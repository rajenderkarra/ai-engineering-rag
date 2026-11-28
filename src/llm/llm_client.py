from __future__ import annotations

import os

from langchain_openai import ChatOpenAI


def create_chat_model(settings: dict) -> ChatOpenAI:
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "A chat API key is required. Set OPENAI_API_KEY or LLM_API_KEY in the project .env file."
        )

    model = os.getenv("LLM_MODEL") or settings["model"]
    base_url = os.getenv("LLM_BASE_URL")
    options = {
        "api_key": api_key,
        "model": model,
        "temperature": float(settings.get("temperature", 0.0)),
    }
    if base_url:
        options["base_url"] = base_url
    return ChatOpenAI(**options)
