"""Central settings. Values come from environment / .env (repo root or backend/)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API keys ---
    GEMINI_API_KEY: str = ""
    PINECONE_API_KEY: str = ""
    TAVILY_API_KEY: str = ""
    MONGO_URI: str = ""  # empty -> in-memory memory (dev only)

    # --- Models ---
    LLM_MODEL: str = "gemini-2.5-flash"
    FAST_LLM_MODEL: str = "gemini-3.5-flash-lite"  # router / grader / enrichment
    VISION_MODEL: str = "gemini-2.5-flash"
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 768
    RERANK_MODEL: str = "bge-reranker-v2-m3"  # Pinecone hosted reranker

    # --- Pinecone ---
    PINECONE_INDEX: str = "dermaflow-v2"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"

    # --- Chunking ---
    CHUNK_SIZE: int = 1200  # max characters per chunk
    CHUNK_OVERLAP: int = 150  # characters shared with the previous chunk, so no idea is cut in half
    ENRICH_BATCH_SIZE: int = 6

    # --- Retrieval ---
    RETRIEVE_CANDIDATES: int = 24
    TOP_K: int = 5
    TOP_K_LIST: int = 12  # "list all ..." questions need more than TOP_K
    RERANK_MIN_SCORE: float = 0.15  # below this a reranked chunk is dropped...
    RERANK_MIN_KEEP: int = 3  # ...except the best few: the grader decides if they are good enough
    RERANK_PASSAGE_SIZE: int = 400  # chunks are scored in small passages, but returned whole

    # --- Web search ---
    WEB_MAX_RESULTS: int = 5
    TRUSTED_DOMAINS: list[str] = [
        "aad.org",
        "nhs.uk",
        "dermnetnz.org",
        "bad.org.uk",
        "skinhealthinfo.org.uk",
        "mayoclinic.org",
        "ncbi.nlm.nih.gov",
        "medlineplus.gov",
        "niams.nih.gov",
        "pcds.org.uk",
    ]

    # --- Memory ---
    MONGO_DB: str = "dermaflow"
    HISTORY_TURNS_FOR_LLM: int = 6

    # --- Paths ---
    DATA_DIR: Path = BACKEND_DIR / "data"

    # --- API ---
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    MAX_UPLOAD_MB: int = 8

    @property
    def raw_pdf_dir(self) -> Path:
        return self.DATA_DIR / "raw" / "pdfs"

    @property
    def ingredients_file(self) -> Path:
        return self.DATA_DIR / "raw" / "ingredients.json"

    @property
    def processed_dir(self) -> Path:
        return self.DATA_DIR / "processed"

    @property
    def uploads_dir(self) -> Path:
        return self.DATA_DIR / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
