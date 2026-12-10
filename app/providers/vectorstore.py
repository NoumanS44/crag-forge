import os
from app.core.config import settings
from app.providers.embeddings import get_embeddings

EMBED_DIM = 384   # all-MiniLM-L6-v2 ka vector size


def _ensure_pinecone_index():
    from pinecone import Pinecone, ServerlessSpec
    cfg = settings.vectordb
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    existing = [i["name"] for i in pc.list_indexes()]
    if cfg.index_name not in existing:
        pc.create_index(
            name=cfg.index_name,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=cfg.cloud, region=cfg.region),
        )
        print(f"[Pinecone] index '{cfg.index_name}' created")


def get_vectorstore(kb_id: str):
    """Har kb_id = Pinecone mein alag namespace."""
    cfg = settings.vectordb
    if cfg.provider == "pinecone":
        from langchain_pinecone import PineconeVectorStore
        _ensure_pinecone_index()
        return PineconeVectorStore(
            index_name=cfg.index_name,
            embedding=get_embeddings(),
            namespace=kb_id,
        )
    raise ValueError(f"Unknown vector DB: {cfg.provider}")