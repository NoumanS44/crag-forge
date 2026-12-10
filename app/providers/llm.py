import os
from app.core.config import settings


def get_llm(tier: str = "main"):
    """tier: 'fast' (grader/rewrite) ya 'main' (final answer)"""
    cfg = settings.llm
    model = cfg.fast_model if tier == "fast" else cfg.main_model

    if cfg.provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model,
            temperature=cfg.temperature,
            api_key=os.getenv("GROQ_API_KEY"),
            max_retries=3,
        )
    raise ValueError(f"Unknown LLM provider: {cfg.provider}")