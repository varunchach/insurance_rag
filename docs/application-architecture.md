# Modular LangChain / LangGraph application

The active application is `src/insurance_rag/`. Root-level Python scripts retain the frozen pipeline/evaluation baseline and compatibility tests. New application behavior is implemented in the package, not delegated to the old console.

## Module ownership

| Package | Responsibility |
|---|---|
| `domain/` | Strict Pydantic request model, typed graph state and execution errors |
| `application/` | Dependency composition and RAG service boundary |
| `api/` | Authenticated HTTP transport and UI serving |
| `ingestion/` | Source contracts, artifact binding, preflight and ingestion orchestration |
| `parsing/` | Docling parsing, canonical materialization, native/ruled-table preservation |
| `chunking/` | Text and table chunk generation, coverage and mandatory context checks |
| `embeddings/` | Authorized MaaS transport, input limits and normalization |
| `storage/` | Checked vector/record manifest loading |
| `retrieval/` | Trusted filters, cosine/BM25/RRF, evidence assembly and LangChain retriever |
| `generation/` | LangChain prompt/runnable composition, query rewriting and answer validation |
| `graphs/` | Compiled LangGraph and conditional edges |
| `observability/` | Operational node traces without credentials or hidden model reasoning |
| `frontend/` | Browser UI; shows evidence, citations and graph events |
| `configs/` | Nonsecret environment templates |

The parser/preservation/retrieval algorithms were extracted from the baseline into the corresponding packages. The new runtime has no imports from the old console or root retrieval module. Legacy copies remain intentionally frozen for comparison; parity tests cover representative retrieval and literal-table behavior.

## Real framework integration

- `ScopedHybridRetriever` subclasses LangChain `BaseRetriever`, returns LangChain `Document` objects, and executes the existing filtered ranking algorithms through `invoke()`.
- `AnswerChain` composes `ChatPromptTemplate | RunnableLambda`. The runnable uses the authorized MaaS transport; it does not introduce a second credentials mechanism.
- `build_rag_graph()` constructs and compiles LangGraph `StateGraph[RAGState]` with explicit nodes and conditional edges.
- `RAGService` validates requests, invokes the compiled graph, and returns answers, evidence, rankings and operational node events.
- HTTP handlers only authenticate, validate the request envelope and call the application service. They do not contain retrieval or graph logic.

## Flow and stopping rules

Single-search requests retrieve, assemble evidence, generate and validate. Empty eligible evidence produces explicit abstention without a generation call. Invalid citations, provider errors, and context overflows terminate with a failed-stage trace, not a replacement answer.

Adaptive mode may reformulate a query only when the validated answer is ambiguous or insufficient. It has at most two search rounds by default, retains evidence by chunk ID, and keeps the server's document/version scope unchanged. Accumulated evidence must fit the same total budget. No reference answers or benchmark labels enter the graph.

This adaptive graph is a new behavior relative to the frozen tool-calling baseline. Its accuracy has not been established by the old benchmark. It needs a fresh evaluation before production use.

## Runtime and entry points

Use the already approved environment containing LangChain Core 1.8.4, LangGraph 1.2.24 and Pydantic 2.14.4, together with the existing RAG dependencies. `pyproject.toml` declares application dependencies; `runtime/requirements.application.txt` records the framework pins. No packages were installed as part of this refactor.

From the checkout inside OCP:

```sh
PYTHONPATH=src python -m insurance_rag --host 0.0.0.0 --port 8888
```

The environment must provide the variables in [application.env.example](../configs/application.env.example), including credentials supplied through Secrets. See [the console guide](test-console.md) for token and gateway requirements.

The modular ingestion entry point is:

```sh
PYTHONPATH=src python -m insurance_rag.ingestion.runner \
  --config /path/private-ingestion-config.json \
  --source-key uploads/document.pdf \
  --source-sha256 YOUR_SOURCE_SHA256 \
  --document-id YOUR_DOCUMENT_ID \
  --output-dir /path/run-artifacts
```

This path performs preflight, GPU parsing, preservation, chunking and structural checks. It writes to the supplied pipeline artifact directory; it is not an online upload service. It requires the same GPU/parser environment as the baseline. Full GPU re-ingestion was not rerun solely for this architectural refactor.

The console container definition checks that its supplied base runtime already contains the framework libraries. It does not silently install them. The old CPU image alone is insufficient for the new graph application; use an approved framework-ready runtime or the existing isolated OCP environment. New image/deployment changes still require the agreed approval.

## Validation evidence

The refactor is checked with:
- Real compiled-graph tests for conditional paths, bounded refinement and state isolation.
- LangChain retriever tests that retain trusted document scope.
- Citation, context-budget and provider-error failure checks.
- Parity checks against the frozen retrieval and table serialization behavior.
- HTTP authentication, reverse-proxy prefix and error-redaction tests against the new API.
- Import checks for every package module.
- A live single-search graph call using the existing index and authorized models.

The live call validates integration, not answer accuracy. Browser visual testing and public UI deployment remain separate gates.

## Graph exported from the compiled application

The following diagram is generated by LangGraph itself. Its source is [langgraph-flow.mmd](langgraph-flow.mmd).


```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	retrieve(retrieve)
	assemble(assemble)
	generate(generate)
	validate(validate)
	abstain(abstain)
	refine(refine)
	__end__([<p>__end__</p>]):::last
	__start__ --> retrieve;
	abstain -.-> __end__;
	abstain -.-> refine;
	assemble -.-> __end__;
	assemble -.-> abstain;
	assemble -.-> generate;
	generate -.-> __end__;
	generate -.-> validate;
	refine -.-> __end__;
	refine -.-> retrieve;
	retrieve -.-> __end__;
	retrieve -.-> assemble;
	validate -.-> __end__;
	validate -.-> refine;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
