from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, Docx2txtLoader,
)

LOADERS = {
    ".pdf": lambda p: PyPDFLoader(p),
    ".docx": lambda p: Docx2txtLoader(p),
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".md": lambda p: TextLoader(p, encoding="utf-8"),
}


def load_file(path: str):
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext}")
    docs = LOADERS[ext](str(p)).load()
    for d in docs:
        d.metadata["source"] = p.name   # sirf file name, poora path nahi
    return docs