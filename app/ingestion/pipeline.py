from app.ingestion.loaders import load_file
from app.ingestion.chunking import chunk_documents
from app.providers.vectorstore import get_vectorstore


def _clean_metadata(meta: dict, chunk_index: int) -> dict:
    # Pinecone sirf simple metadata leta hai (str/number/bool)
    clean = {"source": str(meta.get("source", "unknown")), "chunk_index": chunk_index}
    if isinstance(meta.get("page"), int):
        clean["page"] = meta["page"] + 1   # 1-based page number
    return clean


def ingest_file(kb_id: str, path: str) -> int:
    docs = load_file(path)
    chunks = chunk_documents(docs)

    ids = []
    for i, c in enumerate(chunks):
        c.metadata = _clean_metadata(c.metadata, i)
        ids.append(f"{c.metadata['source']}::{i}")

    get_vectorstore(kb_id).add_documents(chunks, ids=ids)
    return len(chunks)