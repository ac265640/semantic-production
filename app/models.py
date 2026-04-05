from pydantic import BaseModel, Field
from typing import List


class EmbedRequest(BaseModel):
    texts: List[str]


class EmbedResponse(BaseModel):
    embedded_count: int
    total_in_index: int


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=100)


class SearchResult(BaseModel):
    text: str
    score: float
    rank: int


class SearchResponse(BaseModel):
    results: List[SearchResult]


class RerankRequest(BaseModel):
    query: str
    candidates: List[str]
    top_k: int = Field(default=5, ge=1, le=100)


class RerankResponse(BaseModel):
    results: List[SearchResult]


class HealthResponse(BaseModel):
    status: str
    index_size: int
    models_loaded: bool