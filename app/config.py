from pydantic_settings import BaseSettings
from pydantic import Field, validator


class Settings(BaseSettings):
    # Models
    EMBEDDING_MODEL: str = Field(default="all-MiniLM-L6-v2")
    RERANKER_MODEL: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Retrieval
    TOP_K_RETRIEVE: int = Field(default=20, ge=1, le=1000)
    TOP_K_RERANK: int = Field(default=5, ge=1, le=100)

    # Storage
    FAISS_INDEX_PATH: str = Field(default="faiss.index")

    @validator("TOP_K_RERANK")
    def validate_rerank(cls, v, values):
        if "TOP_K_RETRIEVE" in values and v > values["TOP_K_RETRIEVE"]:
            raise ValueError("TOP_K_RERANK cannot exceed TOP_K_RETRIEVE")
        return v

    class Config:
        env_file = ".env"


settings = Settings()