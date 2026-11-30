# Insurance RAG — LangChain + LangGraph

A modular LangChain/LangGraph application for complex insurance PDFs, with OpenShift AI ingestion pipelines and a console for inspecting answers, source evidence, and graph execution.

The system preserves native text and table structure, creates traceable chunks, embeds qualified content, and compares vector, lexical, and hybrid retrieval. Every answer can be inspected alongside its retrieved evidence and citations.

**Status: evaluation only.** Structural preservation checks do not establish correct product ownership or business answers. The current parser requires a GPU; retrieval and the test console can run on CPU using an existing index. The repository includes UI code, but a Git push does not deploy or expose the UI.

## Application structure

The active application is `src/insurance_rag/`: typed domain models, dependency composition, API transport, ingestion, parsing, chunking, embeddings, storage, LangChain retrieval/generation, LangGraph orchestration, and operational tracing. Root-level scripts preserve the historical evaluation baseline.

See [the application architecture](docs/application-architecture.md) for class responsibilities, actual framework integration, and the graph exported from the compiled code.

## Start here

- [Architecture and methods report](docs/architecture-methods-report.md)
- [Interactive test console: configuration and launch](docs/test-console.md)
- [Preservation contracts](docs/preservation-contracts.md)
- [Retrieval and answer contracts](docs/retrieval-evaluation.md)
- [Held-out evaluation protocol](docs/heldout-evaluation-protocol.md)
- [Managed MLflow tracking](docs/mlflow-tracking.md)

Client PDFs, extracted text, reference answers, private configuration, model weights, and generated reports stay in approved OCP storage. They are not included in this repository.

## Architecture

```mermaid
flowchart TD
    Upload["PDF in approved object storage<br/>Document ID + source SHA-256"]
    Gate["Source validation and page profiling"]
    Review["Review required<br/>OCR or visual path not yet qualified"]
    Parse["GPU parsing<br/>Docling + accurate TableFormer"]
    Preserve["Preservation<br/>Native text + ruled tables + provenance"]
    Chunk["Chunking<br/>Text peers + table row groups + context links"]
    Check["Structural qualification<br/>Coverage, spans, provenance, token budgets"]
    Embed["Embedding API<br/>Nomic document vectors"]
    Store[("MinIO<br/>Vectors + metadata + manifests")]
    UI["Evidence test console"]
    Retrieve["LangChain retriever<br/>Trusted scope + cosine / BM25 / RRF"]
    Context["Evidence assembly<br/>Required table context + candidate expansion"]
    LLM["Qwen API<br/>Evidence-only JSON answer"]
    Validate["Answer contract validation<br/>Status + citations + uncertainties"]
    Track["Managed MLflow<br/>Runs, metrics, reports and audits"]

    Upload --> Gate
    Gate -->|Native parse allowed| Parse
    Gate -->|Unsupported or visual content| Review
    Parse --> Preserve --> Chunk --> Check
    Check -->|Contracts pass| Embed --> Store
    Check -->|Contracts fail| Review
    UI --> Retrieve
    Store --> Retrieve
    Retrieve --> Context --> LLM --> Validate --> UI
    Check -.-> Track
    Validate -.-> Track
```

**Execution:** ingestion and evaluation run in RHOAI-managed Kubeflow Pipelines. Source artifacts and indexes reside in MinIO. Embedding and chat inference use separately configured HTTPS APIs. Managed MLflow records comparisons and artifacts.

**Index implementation:** exact in-memory retrieval over checked NumPy vectors and JSON records loaded from object storage. This is not a deployed production vector database. The sample MariaDB used by pipeline infrastructure is not the RAG vector index.

## Techniques by stage

| Stage | Implemented technique | Purpose and limits |
|---|---|---|
| Source admission | Explicit object key, document ID and SHA-256; PDF, size, encryption and page checks | Reject mismatched sources and unsupported inputs |
| Page profiling | Native-character, image-area and drawing inventory | Route scans and substantial visual content to review |
| Parsing | Docling native text; accurate TableFormer; cell matching | Recover text/layout and candidate table structure |
| Preservation | pdfplumber ruling geometry; local native-line recovery | Recover missing values and repair measured structural defects without business-specific rules |
| Hierarchy | Numbering, parser tree and heading candidates | Retain possible ancestry without declaring verified product ownership |
| Relationships | Candidate graph for headings, nearby notes and cross-page tables | Expand relevant context; no physical cross-page table merges |
| Text chunking | Docling hierarchical/hybrid chunkers; peer merging; coverage fallback | Preserve text within a configured proxy-token budget |
| Table chunking | Row groups, literal cell order/spans, repeated or linked header candidates | Keep source coordinates and mandatory context; fragment oversized rows with source spans |
| Metadata | Document/version hashes, element references, pages, cell spans and uncertainty flags | Traceability, artifact binding and trusted filtering |
| Embeddings | Task-prefixed Nomic vectors; float32; L2 normalization; input-aware caching | Searchable representations with validated shape and row alignment |
| Retrieval | Exact cosine, BM25, reciprocal-rank fusion | Compare semantic and lexical evidence selection |
| Generation | Evidence-only prompt; typed JSON; supplied chunk citations | Require explicit abstention/ambiguity and reject invalid citations |
| Agent | Bounded search tool with server-enforced document scope | Permit query reformulation without granting scope control to the LLM |
| Evaluation | Sealed predictions, deterministic diagnostics, rubric judge and actual RAGAS | Measure different failure modes with explicit missing-score denominators |
| Tracking | MLflow REST integration and artifact readback | Preserve comparable results and detect logging/storage errors |

## Ingestion flow

```mermaid
flowchart LR
    Params["Per-run input<br/>source_key<br/>source_sha256<br/>document_id"]
    Profile["Verify bytes<br/>Profile every page"]
    Parse["Parse canonical document"]
    Repair["Preserve original parse<br/>Reconcile native evidence"]
    Graph["Elements + tables<br/>Candidate context graph"]
    Chunks["Chunk and record source spans"]
    Audit["Check coverage and assembly"]
    Artifacts["Versioned artifacts<br/>Release/review state"]

    Params --> Profile --> Parse --> Repair --> Graph --> Chunks --> Audit --> Artifacts
```

### Text, tables, and hierarchy

- **Paragraphs and lists:** preserve text, list markers, parent references and page provenance. Missing text receives verified source-slice fallback chunks.
- **Tables:** retain literal cell text, blank/NA/Nil distinctions, row/column offsets, merged-cell spans, geometry, and candidate header roles.
- **Large tables:** pack rows to the budget, repeat leading context when it fits, and otherwise link separate mandatory context chunks.
- **Oversized rows:** split into fragments with exact source offsets rather than silently dropping content.
- **Cross-page content:** link adjacent compatible table segments as candidates. Intervening headings and fresh captions can reject a continuation.
- **Broken hierarchy:** preserve candidate headings and mark scope unverified. Candidate product names are not trusted retrieval filters.
- **Images/scans:** hold for review when preflight detects unsupported visual content. OCR and image understanding are not qualified in this path.

Each stage validates source identity and artifact hashes. Chunk manifests identify the exact canonical parse that produced them. Recovery starts from the saved original parse, so repeated reconciliation does not accumulate repairs.

### Two separate entry points

| Entry point | Intended use |
|---|---|
| `pipelines/compile_ingestion.py` | New document ingestion with mandatory per-run source parameters |
| `pipelines/compile_pipeline.py` | Reproducible qualification against private benchmark fixtures |
| `pipelines/compile_ablation.py` | Controlled parser comparison, including cell-matching experiments |
| `pipelines/compile_retrieval.py` | Evaluation-only embedding/index construction and retrieval probes |
| `pipelines/compile_answer_evaluation.py` | Answer and bounded-agent contract evaluation |

New ingestion does not load benchmark annotations or inherit a sample document identity. An upload API/event trigger is not implemented: an authorized caller must upload the source, calculate its hash, and submit the required pipeline parameters.

## Question-to-answer flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Test console
    participant API as Console backend
    participant Index as Qualified index
    participant Embed as Embedding API
    participant Chat as Chat API
    User->>UI: Question, retrieval mode and top-k
    UI->>API: Authenticated JSON request
    API->>API: Validate input and enforce document/version scope
    API->>Embed: search_query prefix + question
    Embed-->>API: Normalized query vector
    API->>Index: Filter, score and rank eligible chunks
    Index-->>API: Top-k records and scores
    API->>API: Assemble required context and enforce budget
    API->>Chat: Evidence-only prompt with chunk IDs
    Chat-->>API: JSON answer, status, citations and uncertainties
    API->>API: Validate response and citation membership
    API-->>UI: Answer + literal evidence + ranking metadata
    UI-->>User: Inspect answer, cited chunks, uncertainty or failure
```

The browser cannot override document scope, model credentials, storage keys, or inference endpoints. No reference answers are loaded by the console.

If context assembly exceeds its budget or the model/API fails, the request is displayed as a failure. The console does not substitute a fabricated answer. Schema-valid answers remain **semantically unverified**.

The LangGraph adaptive path can reformulate an unanswered query, search again within the same document scope, and retain evidence for at most two rounds. The console displays operational node traces. This is a new graph behavior; the frozen 57-case results do not qualify its accuracy.

## Configuration and evaluated defaults

These describe the evaluated configuration and current console defaults; they are not universal best settings.

| Parameter | Value / behavior |
|---|---|
| Parsing | OCR off; table recognition on; ACCURATE mode; cell matching on |
| Parser execution | CUDA; 4 CPU threads; layout/table batches of 4 |
| Chunk strategies | Hierarchical baseline; hybrid budgets 256 and 512 |
| Evaluated index strategy | `hybrid_512` |
| Chunk-budget tokenizer | Pinned MiniLM qualification tokenizer, not the served LLM tokenizer |
| Structural expansion | 2 hops; 4,096 proxy tokens per chunk |
| Evaluated embedding | `nomic-embed-text-v1-5`; observed dimension 768 |
| Embedding task prefixes | `search_document: ` and `search_query: ` |
| Embedding batch default | 8 |
| Embedding input guard | 8,000 UTF-8 bytes; reject rather than truncate |
| Lexical scoring | BM25, k1=1.2 and b=0.75 |
| Fusion | RRF constant 60; candidate limit 30 per branch |
| Held-out answer retrieval | Top-10; diagnostics also at 3 and 5 |
| Console retrieval | Default top-5; selectable 1–10 |
| Assembled evidence budget | 12,000 proxy tokens |
| Evaluated chat model | `qwen38-27b`; temperature 0; maximum 2,048 output tokens |
| Trusted evaluation filters | Document ID and version |
| Agent defaults | Hybrid; 2 rounds; the console supplies its selected top-k |

The model aliases do not attest immutable server-side weight revisions. Embedding byte limits and proxy token budgets are not verified production-model token limits.

There is no fixed, benchmark-tuned character-overlap percentage. Repeated table context and bounded structural expansion provide structural overlap.

## Run on OCP

All builds, installs, processing, Git commits and pushes for this project originate on OCP. Obtain approval before new installations or deployments. A workload is not RHOAI-managed merely because it is placed in the project namespace.

### Prerequisites

- An approved RHOAI pipeline environment and service account.
- Approved object storage and narrowly scoped credential Secrets.
- Existing compatible CPU/GPU runtime images and local parser/tokenizer artifacts.
- Authorized embedding and chat endpoints, with separate credentials where required.
- A managed MLflow instance for experiment tracking.

Do not put tokens in source files, command arguments, example configuration, or Git URLs. Configuration examples are templates; copy them into private OCP storage and fill in environment-specific values.

Some pipeline compiler scripts currently contain the evaluated cluster's image digest, namespace, version name, and Secret names. Review and adapt those deployment bindings before using another cluster. The report helpers use `MLFLOW_TRACKING_URI`. Changing deployment bindings is separate from adding product-specific processing rules.

### Compile ingestion

Inside the approved OCP runtime:

```sh
python pipelines/compile_ingestion.py \
  /path/deployment-config.json \
  pipelines/bootstrap.py \
  /path/output
```

Use a private configuration derived from [ingestion.example.json](ingestion.example.json). Register the compiled specification with the RHOAI pipeline server. Supply `source_key`, `source_sha256`, and `document_id` for each run.

For benchmark qualification, use [config.example.json](config.example.json) and the separate entry point:

```sh
python pipelines/compile_pipeline.py \
  /path/qualification-config.json \
  pipelines/bootstrap.py \
  /path/output
```

Use immutable versioned source ConfigMaps and the module hashes expected by the bootstrap. Never run arbitrary uploads through a sample-bound benchmark configuration.

### Build the retrieval specification

```sh
python pipelines/compile_retrieval.py --output-dir /path/retrieval-output
```

Review the generated specification and deployment bindings before registration. Supply qualified source artifact prefixes, storage settings, authorized model aliases and tracking URI. Omit benchmark fixtures for non-benchmark index construction.

### Start the test console

Bind the environment variables listed in the [console guide](docs/test-console.md), including `RAG_CONSOLE_TOKEN`, from approved configuration and Secrets. Then run inside OCP:

```sh
PYTHONPATH=src python -m insurance_rag --host 0.0.0.0 --port 8888
```

The console requires the approved LangChain Core/LangGraph runtime declared in pyproject.toml. These packages were already present in the isolated OCP environment used for testing; no new installation was performed. There is no npm build or CDN dependency. [Dockerfile.console](runtime/Dockerfile.console) can package the code onto an approved digest-pinned runtime image without installing packages.

Only expose it through an approved HTTPS/authentication path. It is a small evaluation server, not a production multi-tenant application. Set `RAG_BASE_PATH` when a reverse proxy retains a URL prefix.

## Evaluation flow and leakage controls

```mermaid
flowchart TD
    Freeze["Freeze source, prompt and configurations"]
    Questions["Question-only input<br/>ID + question"]
    Generate["Generate all configuration predictions"]
    Seal["Save predictions and hashes<br/>Verify complete prediction seal"]
    Gold["Private references and rubric"]
    Score["Deterministic metrics<br/>Rubric LLM judge<br/>Actual RAGAS metrics"]
    Compare["Compare all cases<br/>Failures + missing counts + paired intervals"]
    Verify["Backtest aggregation<br/>Read back MLflow values and artifact hashes"]

    Freeze --> Questions --> Generate --> Seal --> Score --> Compare --> Verify
    Gold --> Score
```

Gold answers, required pages, product tags, decisions and required/forbidden points are not passed to generation or embedded into the index. Scoring begins only after all predictions are sealed.

Metrics include page recall, complete required-page coverage, page MRR, citation-page recall, quoted-anchor coverage, token F1, numeric-token recall, runtime/error rates, rubric correctness, and actual RAGAS faithfulness/context recall/factual correctness. A homemade proxy is never reported under the RAGAS name.

Keep the distinctions explicit:

- Preserved words and correct table dimensions do not prove correct cell-to-header relationships.
- Retrieved pages do not prove that the answer-bearing row was retrieved or understood.
- Faithfulness does not establish completeness or business correctness.
- Numeric-token recall does not validate arithmetic.
- Using Qwen for both generation and judging introduces correlated bias.
- Missing judgments remain visible; the all-case strict-pass lower bound treats them as non-passes.
- Generation-stage latency excludes precomputed retrieval and embedding preparation.
- New fixes motivated by benchmark results require a fresh untouched validation set.

The architecture report records the completed rubric snapshot. RAGAS completion and evaluator failures must be checked in the current private MLflow artifacts; a README is not a live run-status dashboard.

## Verification

Run inside the approved OCP runtime:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

The test-console implementation was checked with the package and baseline regression suites and a live retrieval/generation integration check. These include source binding, preservation contracts, context assembly, filtering, response validation, score aggregation, authentication, request limits, and error redaction.

A passing integration request is not an accuracy result. Browser visual testing and a live UI deployment are separate checks and must not be inferred from backend tests.

## Repository map

```text
src/insurance_rag/
  api/             Authenticated HTTP routes and application startup
  application/     RAGService and dependency factory
  domain/          Pydantic requests, typed state and errors
  ingestion/       Source contracts, preflight and ingestion runner
  parsing/         Docling extraction and evidence preservation
  chunking/        Text/table chunks and coverage checks
  embeddings/      MaaS client and vector normalization
  storage/         Checked index loading
  retrieval/       Filters, ranking, context and LangChain retriever
  generation/      LangChain prompt/runnable and answer validation
  graphs/          LangGraph nodes, edges and bounded refinement
  observability/   Operational execution traces
  config.py        Environment settings; secrets excluded from repr
  __main__.py      python -m insurance_rag
frontend/          Browser UI and graph/evidence inspector
configs/           Nonsecret runtime configuration templates
pipelines/         Existing KFP baseline compilers and bootstrap
runtime/           Container definitions and framework requirements
tests/             Baseline, package, graph and HTTP integration tests
docs/              Architecture, graph export, methods and run guides
src/*.py           Frozen baseline/evaluation compatibility scripts
pyproject.toml     Application package and dependency declarations
```

## Current limits and next gates

- Product scope, header roles and cross-page relationships remain unverified candidates.
- The existing parser path requires CUDA; a GPU-free parsing replacement has not been qualified.
- Scanned documents and visual-only content need a qualified OCR/visual path.
- There is no online upload service, production vector database, multi-tenant authorization layer, or high-availability tracking database in this implementation.
- Operational graph traces are displayed; full adaptive-graph accuracy remains unqualified.
- Context-budget failures and hosted-model connection failures remain measured limitations.
- Generic thresholds and source contracts prevent sample-specific shortcuts; they do not establish generalization to unseen client PDFs.

Keep client-specific reports and full casebooks in private OCP artifacts. Use the detailed [methods report](docs/architecture-methods-report.md) to review the implementation and the frozen [evaluation protocol](docs/heldout-evaluation-protocol.md) to interpret its evidence.
