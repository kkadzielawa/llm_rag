from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    qdrant_host: str = Field(default="vector-db")
    qdrant_port: int = Field(default=6333)
    ollama_base_url: str = Field(default="http://llm-server:11434")
    chat_model: str = Field(default="qwen2.5:7b")
    rag_model: str = Field(default="llm-rag-qwen")
    embedding_model: str = Field(default="nomic-embed-text:latest")
    collection_name: str = Field(default="knowledge_base")
    docs_dir: str = Field(default="/app/docs")
    rag_vector_size: int = Field(default=768)
    rag_vector_top_k: int = Field(default=15)
    rag_return_top_k: int = Field(default=3)
    rag_vector_score_threshold: float = Field(default=0.50)
    rag_rerank_score_threshold: float = Field(default=0.60)
    agent_max_loops: int = Field(default=5)
    web_search_enabled: bool = Field(default=True)
    web_search_timeout_seconds: int = Field(default=10)
    chunk_size_words: int = Field(default=100)
    chunk_stride_words: int = Field(default=80)
    summarize_tool_output_threshold: int = Field(default=1000)
    tool_output_max_chars: int = Field(default=8000)
    trace_full_content: bool = Field(default=False)
    langfuse_enabled: bool = Field(default=False)
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_base_url: str = Field(default="")
    web_search_provider: str = Field(default="duckduckgo_lite")

    @property
    def langfuse_is_configured(self) -> bool:
        return bool(
            self.langfuse_enabled
            and self.langfuse_public_key
            and self.langfuse_secret_key
            and self.langfuse_base_url
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
