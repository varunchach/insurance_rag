"""Application boundary used by the HTTP API and command-line smoke checks."""
import time
from insurance_rag.domain.models import QueryRequest, GraphExecutionError
from insurance_rag.generation.chain import AnswerChain
from insurance_rag.graphs.rag import build_rag_graph

class RAGService:
    def __init__(self, index, manifest, client, tokenizer, *, chain=None, max_rounds=2, evidence_budget=12000):
        self.index, self.manifest, self.client = index, manifest, client
        self.graph = build_rag_graph(
            index, manifest, client, tokenizer, chain or AnswerChain(client),
            max_rounds=max_rounds, evidence_budget=evidence_budget,
        )

    def info(self):
        return {
            "document_id": self.manifest["document_id"],
            "document_version": self.manifest["document_version"],
            "chunks": len(self.index.records), "dimensions": self.manifest["dimensions"],
            "embedding_model": self.manifest["embedding_model"], "chat_model": self.client.chat_model,
            "scope_status": "unverified", "release_state": "evaluation_only",
            "orchestrator": "LangGraph", "retriever": "LangChain BaseRetriever",
        }

    def query(self, data):
        request = QueryRequest.model_validate(data)
        if request.agent and request.mode != "hybrid":
            raise ValueError("Agent refinement supports hybrid retrieval")
        started = time.monotonic()
        result = self.graph.invoke(
            {"request": request, "query": request.question, "round": 0,
             "trace": [], "evidence": [], "ranking": []},
            config={"recursion_limit": 24},
        )
        if result.get("error"):
            raise GraphExecutionError(result["error"], result["trace"])
        return {
            "answer": result["answer"], "evidence": result["evidence"],
            "ranking": result["ranking"], "trace": result["trace"],
            "mode": "agent" if request.agent else request.mode,
            "rounds": result["round"], "seconds": time.monotonic() - started,
            "notice": "LangGraph execution trace records operations, not hidden model reasoning. "
                      "Product scope and expanded page metadata remain unverified.",
        }
