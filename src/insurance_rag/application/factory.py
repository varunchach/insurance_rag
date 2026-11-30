"""Dependency composition at startup; no network or model calls on module import."""
from insurance_rag.config import Settings
from insurance_rag.embeddings.client import MaaS
from insurance_rag.storage.index_store import load_index
from insurance_rag.application.service import RAGService

def create_application(settings: Settings):
    import boto3
    from transformers import AutoTokenizer
    storage = boto3.client("s3", endpoint_url=settings.s3_endpoint, region_name="us-east-1")
    index, manifest = load_index(storage, settings.bucket, settings.index_prefix)
    client = MaaS(settings.maas_base_url, settings.embedding_key,
                  manifest["embedding_model"], settings.chat_model,
                  chat_key=settings.chat_key, max_output_tokens=2048)
    if client.base != manifest["endpoint"]:
        raise ValueError("Embedding endpoint does not match index manifest")
    tokenizer = AutoTokenizer.from_pretrained(settings.tokenizer_path, local_files_only=True)
    return RAGService(index, manifest, client, tokenizer,
                      max_rounds=settings.max_rounds, evidence_budget=settings.evidence_budget)
