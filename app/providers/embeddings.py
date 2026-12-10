from functools import lru_cache
from app.core.config import settings


@lru_cache(maxsize=1)
def get_embeddings():
    cfg = settings.embeddings
    if cfg.provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=cfg.model)
    raise ValueError(f"Unknown embeddings provider: {cfg.provider}")