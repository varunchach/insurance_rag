"""Environment-only runtime settings. Credentials are excluded from representations."""
from dataclasses import dataclass, field
import os

@dataclass(frozen=True)
class Settings:
    s3_endpoint: str
    bucket: str
    index_prefix: str
    maas_base_url: str
    chat_model: str
    tokenizer_path: str
    embedding_key: str = field(repr=False)
    chat_key: str = field(repr=False)
    console_token: str = field(repr=False)
    base_path: str = "/"
    evidence_budget: int = 12000
    max_rounds: int = 2

    @classmethod
    def from_env(cls):
        settings = cls(
            s3_endpoint=os.environ["S3_ENDPOINT"],
            bucket=os.environ["S3_BUCKET"],
            index_prefix=os.environ["RAG_INDEX_PREFIX"],
            maas_base_url=os.environ["MAAS_BASE_URL"],
            chat_model=os.environ["RAG_CHAT_MODEL"],
            tokenizer_path=os.environ["RAG_TOKENIZER_PATH"],
            embedding_key=os.environ["MAAS_API_KEY"],
            chat_key=os.environ["MAAS_CHAT_API_KEY"],
            console_token=os.environ["RAG_CONSOLE_TOKEN"],
            base_path=os.environ.get("RAG_BASE_PATH", "/"),
        )
        if len(settings.console_token) < 24:
            raise ValueError("Console token must contain at least 24 characters")
        return settings
