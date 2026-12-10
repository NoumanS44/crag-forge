from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
    )
    return splitter.split_documents(docs)