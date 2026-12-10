from pathlib import Path
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]


class LLMConfig(BaseModel):
    provider: str
    fast_model: str
    main_model: str
    temperature: float = 0.0


class EmbeddingsConfig(BaseModel):
    provider: str
    model: str


class VectorDBConfig(BaseModel):
    provider: str
    index_name: str = "crag-forge"
    cloud: str = "aws"
    region: str = "us-east-1"


class ChunkingConfig(BaseModel):
    chunk_size: int = 800
    chunk_overlap: int = 100


class RetrievalConfig(BaseModel):
    top_k: int = 4


class WebSearchConfig(BaseModel):
    provider: str = "tavily"
    max_results: int = 3


class Settings(BaseModel):
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    vectordb: VectorDBConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    web_search: WebSearchConfig


def load_settings() -> Settings:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return Settings(**yaml.safe_load(f))


settings = load_settings()