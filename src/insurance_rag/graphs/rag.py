"""Real LangGraph workflow with bounded, scope-preserving refinement."""
import json
from langgraph.graph import StateGraph, START, END
from insurance_rag.domain.models import RAGState
from insurance_rag.retrieval.langchain_retriever import ScopedHybridRetriever
from insurance_rag.retrieval.context import assemble_evidence
from insurance_rag.generation.validation import validate_answer
from insurance_rag.observability.trace import traced

def build_rag_graph(index, manifest, client, tokenizer, chain, *, max_rounds=2, evidence_budget=12000):
    if not 1 <= max_rounds <= 3:
        raise ValueError("Graph search rounds must be 1–3")
    filters = {key: manifest[key] for key in ("document_id", "document_version")}

    def retrieve(state):
        request = state["request"]
        retriever = ScopedHybridRetriever(
            index=index, client=client, trusted_filters=dict(filters),
            mode=request.mode, k=request.k,
        )
        documents = retriever.invoke(state["query"])
        return {"documents": documents, "round": state.get("round", 0) + 1}

    def assemble(state):
        hits = [dict(document.metadata) for document in state["documents"]]
        fresh = assemble_evidence(hits, index.records, tokenizer, max_tokens=evidence_budget)
        # Agent rounds retain previously gathered evidence, deduplicated by chunk ID.
        combined = {item["chunk_id"]: item for item in state.get("evidence", [])}
        combined.update({item["chunk_id"]: item for item in fresh})
        evidence = list(combined.values())
        if len(tokenizer.encode(json.dumps(evidence), add_special_tokens=True)) > evidence_budget:
            raise ValueError("Accumulated evidence exceeds budget")
        ranked = {item["chunk_id"]: item for item in state.get("ranking", [])}
        for hit in hits:
            ranked[hit["chunk_id"]] = {
                key: hit[key] for key in ("chunk_id", "score", "vector_score", "bm25_score")
            } | {"pages": hit["record"].get("body_pages", [])}
        return {"evidence": evidence, "ranking": list(ranked.values())}

    def generate(state):
        return {"candidate": chain.invoke(state["request"].question, state["evidence"])}

    def validate(state):
        return {"answer": validate_answer(state["candidate"], state["evidence"])}

    def abstain(state):
        return {"answer": validate_answer({
            "status": "insufficient_evidence", "answer": "No eligible evidence was retrieved.",
            "citations": [], "uncertainties": ["No evidence within the selected document scope."],
        }, [])}

    def refine(state):
        query = chain.reformulate(
            state["request"].question, state["answer"]["uncertainties"], state["query"]
        )
        return {"query": query}

    def after_assembly(state):
        if state.get("error"): return END
        return "generate" if state["evidence"] else "abstain"

    def after_answer(state):
        if state.get("error"): return END
        if state["request"].agent and state["answer"]["status"] != "answered" and state["round"] < max_rounds:
            return "refine"
        return END

    graph = StateGraph(RAGState)
    for name, operation in {
        "retrieve": retrieve, "assemble": assemble, "generate": generate,
        "validate": validate, "abstain": abstain, "refine": refine,
    }.items():
        graph.add_node(name, traced(name, operation))
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", lambda s: END if s.get("error") else "assemble", [END, "assemble"])
    graph.add_conditional_edges("assemble", after_assembly, [END, "generate", "abstain"])
    graph.add_conditional_edges("generate", lambda s: END if s.get("error") else "validate", [END, "validate"])
    graph.add_conditional_edges("validate", after_answer, [END, "refine"])
    graph.add_conditional_edges("abstain", after_answer, [END, "refine"])
    graph.add_conditional_edges("refine", lambda s: END if s.get("error") else "retrieve", [END, "retrieve"])
    return graph.compile()
