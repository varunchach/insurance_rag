> Historical evaluated baseline. For the active modular LangChain/LangGraph application, see [application architecture](application-architecture.md). Its new graph behavior has separate validation and does not inherit benchmark accuracy.

# Advanced insurance RAG: architecture, implementation methods, and validation

Prepared 30 November 2026. This report describes the implemented system and the evaluated configuration. It is a technical record, not a claim of production readiness. Quantitative evaluation is maintained separately in report.html and comparison-summary.json. RAGAS was still running when this methods report was prepared.

## 1. Scope and current state

The solution runs as RHOAI-managed pipeline tasks on OpenShift. MinIO stores source PDFs, parsed documents, chunks, vectors, evaluation inputs, predictions, and reports. Managed MLflow tracks experiments and artifacts. Embeddings and answer generation call the supplied MaaS endpoint; the evaluated models are nomic-embed-text-v1-5 and qwen38-27b.

The tested document has 59 pages and native PDF text. The active index contains 382 chunks and 768-dimensional vectors. The existing parser path explicitly requires CUDA; the current evaluation runs on CPU and reuses the saved GPU parsing artifacts. A CPU-only reimplementation of that parser path has not been demonstrated by this evaluation.

There is a parameterized per-document ingestion path. There is not yet a validated, continuously operating client-upload service or a production vector database. Retrieval currently loads checked artifacts from MinIO into an exact in-memory index. Sample storage is not evidence of production backup, availability, tenancy, or disaster-recovery readiness.

## 2. Architecture and data flow

```text
PDF object in MinIO + document ID + expected source SHA-256
    |
    v
Source binding and preflight
    |-- scan / substantial image / unsupported content --> review gate
    v
Docling native PDF parsing on GPU
    v
Native-text and ruled-table preservation repairs
    v
Canonical document + elements + tables + candidate context graph
    v
Hierarchical / bounded hybrid chunking + row-aware table chunking
    v
Text-span, table-span, provenance and budget qualification
    v
Embedding API --> normalized vectors + row-aligned metadata in MinIO
    v
Trusted document/version filter
    v
Vector cosine / lexical BM25 / reciprocal-rank fusion
    v
Top-k chunks + mandatory table context + bounded candidate expansion
    v
Evidence-only Qwen JSON answer + chunk citations
    v
Output validation, sealed evaluation, MLflow comparisons and reports
```

A separate bounded agent path can call search_documents and reformulate a query. The 57-question comparison tested the fixed single-search path, not the agent's multi-round policy. It must not be described as a full agent evaluation.

## 3. Source admission and identity

Each ingestion request supplies a document ID, a relative object key in the configured bucket, and an explicit lowercase SHA-256. Runtime binding copies only allowed infrastructure and parser settings from the base configuration; it does not silently reuse a previous document's identity or benchmark fixtures.

The source contract rejects unsafe object keys, path traversal, unsupported configuration fields, and mismatched checksums. It checks PDF signatures, encryption, byte size, and page count. Defaults are 100 MiB and 1,000 pages.

Preflight inventories native characters, image rectangles, drawing count, page dimensions, and blank pages. The image-area review threshold is 5%; 20 native non-whitespace characters is the low-text threshold used with that image check. Significant image content is sent to OCR or visual review; neither is silently treated as successfully parsed native text. Nonblank content without native text can also require review. These heuristics are admission checks, not a complete visual-understanding classifier.

Source, canonical parse, and derived artifacts have manifests. Every downstream stage verifies the document identity and relevant file hashes. Chunk artifacts must point to the exact canonical parse hash. This prevents an old parse or index from being silently attached to a new upload.

## 4. PDF parsing

Docling performs layout analysis and native-text extraction with table-structure recognition enabled. TableFormer uses ACCURATE mode and cell matching. OCR, picture classification, picture description, remote parser services, code enrichment, and formula enrichment are disabled in this path.

The recorded GPU parser uses four CPU threads, layout batch size four, and table batch size four. The implementation raises an error when CUDA is unavailable instead of silently changing execution mode. GPU samples were collected every 200 ms during the original parse; this does not imply continuous maximum GPU utilization.

The parser saves document.json, document.md, elements.json, tables.json, page-text.json, conversion errors, parser options, runtime versions, and fingerprints. The original canonical document is retained before repair so changes remain auditable.

Traversal includes content layers and children under picture-like groups. Text objects absent from the main traversal are recovered separately. A layout label such as “picture” is a model prediction; it does not establish that the PDF contained an embedded raster image.

## 5. Native text and list preservation

A second pass compares PDF-native text against parsed text in the corresponding source region. Missing local words cause the original native line to be retained with its page and bounding box. The system does not assign that line to a guessed table cell or rewrite its business meaning.

List markers are retained when the parser stores a marker separately from the text. Nested elements and text not reached by normal traversal remain independently traceable. Source spans are recorded for fallback text slices, allowing coverage checks to test actual characters rather than merely counting element references.

Native recovery may duplicate already represented content. Such records are explicitly identified as recovery candidates; generation is instructed not to treat duplicates as additional facts. Preservation favors retaining evidence with uncertainty over silently discarding it.

## 6. Tables, merged cells, and literal values

The canonical table representation stores shape, source regions, raw cell text, row and column start/end offsets, row/column spans, bounding boxes, parser header candidates, and heading candidates. A convenience matrix is also retained, but raw cells and spans are the richer structural record.

Blank, NA, Nil, and ordinary text remain distinct literal states. The system does not normalize all of them to a single null value. Numeric strings, units, exclusions, and punctuation are preserved as source evidence rather than converted into a product-specific business rule.

An independent pdfplumber pass detects ruled tables using actual ruling boundaries. It can add a missing ruled table or resolve spurious columns when strict checks hold: high geometric overlap, the same row count, fewer columns, sufficient text retention, and no missing numeric tokens. The original data and reason for repair are recorded. This is a geometry-and-content method, not a page-number-specific correction.

Header roles remain unverified. Parser flags and leading layout rows provide candidates; the software does not claim that every age band or product caption has been semantically mapped to the correct values.

## 7. Hierarchy, notes, and broken continuation

Heading candidates are derived from numbering, title/section labels, consecutive headings, and the document tree. For example, numbered sections and appendix-style headings affect candidate depth. None of those heuristics is treated as proof of product ownership.

The context graph links candidate headings, preceding section text, following notes, and adjacent-page tables. Note proximity uses geometry and generic markers such as “Note” or “provided.” Cross-page table candidates require adjacent pages, the same column count, compatible horizontal position, and placement near the previous page bottom and next page top. An intervening heading or fresh spanning caption prevents that continuation link.

The graph records candidate relationships and performs zero physical table merges. Expansion walks at most two hops with a 4,096 proxy-token budget per chunk, retaining deferred references. A continuation link means “potentially useful adjacent evidence,” not “these rows definitely share the same semantic header.”

All 382 indexed chunks currently have unverified scope. Product headings are therefore not trusted product filters.

## 8. Chunking methods

The preparation stage supports an unbounded hierarchical baseline and bounded hybrid strategies at 256 and 512 proxy tokens. The evaluated index uses hybrid_512. The tokenizer is the pinned all-MiniLM-L6-v2 qualification tokenizer; it is not the embedding model or Qwen's verified production tokenizer.

For ordinary text, Docling HybridChunker splits and merges peer content within the budget. Parser headings are retained as unverified metadata rather than inserted as authoritative scope. Chunks containing tables are handled by the separate table method; any text omitted by that separation is recovered through actual text-coverage checks.

For tables:

1. Cells are serialized in row/column order with explicit separators.
2. Leading context candidates repeat with each row group when they fit.
3. Complete rows are packed up to the budget.
4. An oversized row is split into fragments with exact source-span offsets.
5. If the leading context cannot fit beside the data, it becomes separate budgeted context chunks linked by required_context_chunk_ids.
6. Retrieval must assemble those required context chunks and validate their source identity.

There is no benchmark-tuned fixed character-overlap percentage. Repeated table context and bounded structural expansion provide structural overlap. Exact identical values in different source positions remain distinguishable because chunk identity incorporates source references and spans.

Chunk qualification checks token budgets, resolved provenance, actual text-span coverage, table-row coverage, context links, and context assembly. A reference to an element alone is not proof that its text survived.

## 9. Metadata and provenance

The ingestion record retains several different kinds of metadata:

| Category | Examples | How it is used |
|---|---|---|
| Source identity | document_id, document_version, source_sha256 | Binding and trusted retrieval scope |
| Derivation | parser configuration, canonical hash, strategy, stable chunk ID | Reproducibility and stale-artifact detection |
| Source location | element references, pages, bounding boxes, text/table spans | Traceability and structural checks |
| Table structure | table_ref, cell offsets/spans, context rows, required context chunk IDs | Reconstruction and mandatory context assembly |
| Candidate meaning | heading candidates, scope_status, expansion status | Explicit uncertainty; not authoritative product ownership |
| Integrity | text hash, vector/record checksums, coverage contract version | Loading and index qualification |

The retrieval filter allowlist supports document ID/version, source hash, pages, and table reference. The benchmark supplied only trusted document ID and version. Gold pages, tags, product labels, decisions, and answer text were never used as generation filters.

This is document provenance and filtering metadata, not a demonstrated enterprise authorization system. User/tenant access controls would need separate validation.

## 10. Embeddings and index construction

The supplied nomic-embed-text-v1-5 API embeds each chunk's contextualized text. Inputs receive search_document: for documents and search_query: for queries. Vectors are float32, validated for shape and finite nonzero values, and L2-normalized. The observed dimensionality is 768.

The builder defaults to batches of eight and allows one to 32. Held-out query embeddings used batches of eight. Each input has a conservative 8,000 UTF-8 byte limit and is rejected rather than truncated when over that limit. This is not a verified tokenizer-based limit for the served embedding model.

Embedding cache keys include the input text and index identity. The index records source/chunk hashes, model alias, endpoint, prefixes, normalization, dimensions, and file hashes. The server did not advertise an immutable embedding revision; a mutable alias limits reproducibility even with cached inputs.

MinIO stores vectors.npy, records.json, and manifest.json. Readback verifies payload hashes and row alignment. The very short elapsed time in a cached index manifest must not be interpreted as cold embedding throughput.

## 11. Retrieval and context assembly

Three modes were compared without reference-driven tuning:

| Setting | Value |
|---|---|
| Vector retrieval | Exact cosine similarity on normalized vectors |
| Lexical retrieval | BM25; k1=1.2, b=0.75 |
| Hybrid fusion | Reciprocal-rank fusion; constant 60 |
| Candidate limit | 30 per retrieval branch |
| Answer context selection | Top 10 |
| Diagnostic cutoffs | 3, 5, 10 |
| Trusted filter | Document ID and version |
| Evidence budget | 12,000 proxy tokens |

BM25 statistics are computed over eligible records. Stable chunk IDs break score ties. No cross-encoder reranker was evaluated. Vector-only and lexical-only modes use one ranking branch; hybrid combines both.

Context assembly retains mandatory table context and labels added structural context as unverified. It rejects missing or cross-document required context. The current fixed top-10 policy fails the case if the combined evidence exceeds budget; it does not silently truncate table headers or lower k after seeing a difficult benchmark question.

The evaluated wrapper derives expanded page provenance from saved source element references. Page coverage can therefore include a required page without containing or correctly using the exact answer-bearing cell. It is a coarse retrieval diagnostic.

## 12. Answer generation and agent boundary

The evaluated generator is qwen38-27b with temperature zero, maximum 2,048 output tokens, non-thinking mode, and JSON-object response format. Requests time out at 120 seconds; at most two predefined transient transport attempts are allowed. The evaluation uses two concurrent generation workers and a fixed shuffled order.

The prompt requires evidence-only answers, literal conditions and numbers, citations to supplied chunk IDs, and abstention or ambiguity when scope is unresolved. It treats document content as untrusted data and prohibits guessing product ownership. Output validation checks the JSON fields, permitted status values, citation membership, and the presence of citations for answered responses.

Schema-valid does not mean factually correct. The accepted answer explicitly retains semantic_grounding_verified=false and evaluation_only status.

The separate agent implementation offers only search_documents, enforces document/version scope outside the model, permits bounded query reformulation, and accumulates evidence within a token budget. Its default is top three per search and two rounds, with a configured round limit restricted to one through three. Synthetic agent checks do not replace evaluation of its policy on real client cases.

## 13. Private examples

Source-specific examples and generated answers remain in the private OCP report artifacts; they are not included in this source repository.

## 14. Preservation qualification versus business accuracy

Earlier structural qualification covered 743 text elements, including 53 nested text elements, with 11/11 annotated table-dimension checks and 48/48 row-string checks passing. These establish specified preservation properties for this document and fixture set. They do not prove correct product hierarchy, semantic header assignment, image understanding, or every possible table relationship.

The current reference evaluation has 57 cases and 171 frozen predictions. Strict rubric passes, counting failed generation and missing judgments as non-passes, are vector 9/57, lexical 14/57, and hybrid 12/57. No configuration passed any of the 16 hard cases. Those results prevent a production-readiness claim despite structural checks passing.

Required-page recall after expansion is 72.2% for vector, 83.5% for lexical, and 79.2% for hybrid. Lexical has eight context-budget failures, hybrid four, vector none. The paired strict-pass confidence intervals include zero for all pairwise comparisons, so the observed ranking does not establish a statistically clear winner on this small set.

## 15. Evaluation design and leakage controls

The reference file was fingerprinted. Generation accepted only ID/question records; extra fields were rejected by tests. Configurations and the answer prompt were fixed before reference scoring. The reference dataset was never added to the index. All 171 predictions were saved and hashed before scoring decoded the references.

The integrity audit verified every prediction hash, all 159 submitted request hashes, and consistency between all 156 accepted answers and their raw responses. Timestamp checks confirmed scoring started after the prediction seal. This is logical and artifact-level isolation inside a shared managed workspace, not an adversary-proof security enclave.

The rubric judge checks full reference answers, decisions, required points, forbidden points, forbidden sources, and cited evidence. Missing judgments retain explicit status. Two primary judge calls failed; their results were not silently removed from the all-case denominator.

A preselected repeat check compared 13 eligible case/configuration pairs out of 15 selected. Decision and strict-pass agreement were 100% on those 13. That is a small consistency check, not proof the judge is correct. Generator and judge both use Qwen, so correlated bias remains.

RAGAS 0.4.4 is installed in an isolated environment after approval. Its faithfulness, context recall, and factual correctness metrics passed supported-versus-contradicted synthetic checks. Full RAGAS scoring uses the same sealed predictions. Full references include explanatory and contrastive details, which can affect RAGAS recall and factual-correctness interpretation. Faithfulness does not replace the business rubric.

Other metrics include direct/expanded page recall, all-required-pages coverage, page MRR, citation-page recall, quoted-anchor coverage, token F1, numeric-token recall, abstention/error rates, token usage, and paired bootstrap intervals. Numeric overlap does not validate arithmetic. nDCG was not reported as a gold-chunk metric because the dataset lacks chunk-level relevance judgments.

Latency covers generation and retries; precomputed query embedding and retrieval preparation are excluded. Missing metric denominators are displayed explicitly.

## 16. Experiment tracking and backtesting

Managed MLflow stores configuration runs, parameters, scores, per-case artifacts, and reports. The held-out comparison uses experiment 3, Held-out Insurance Evaluation. MinIO retains the complete source and evaluation evidence.

There are 85 passing regression tests covering source isolation, provenance, structural contracts, retrieval/output behavior, score validation, and report aggregation. Synthetic live model checks validate transport and grading behavior, but do not establish business accuracy.

Report validation checks case/configuration coverage, finite metric values, scored-plus-missing denominators, rendered HTML structure, six artifact hashes, and MLflow metric readbacks. It caught and corrected a step-ordering issue where an older progress count masked a final metric rate. Score values were unchanged; the final metrics are logged at a later step.

RAGAS completion triggers report regeneration, the regression suite, artifact readback, and MLflow validation. Evaluation failures remain visible. The detailed comparison report should be consulted for its latest completion state.

## 17. Reusability and remaining engineering work

No benchmark answers, named product limits, case IDs, or gold page lists were inserted into production parsing, retrieval, or generation rules. The source PDF key, document fingerprint, and evaluation IDs identify a run; they are not rules for deciding insurance eligibility. Configuration constants such as geometric thresholds and token budgets are generic implementation parameters, not proof that they generalize to arbitrary documents.

Remaining work includes verified table-header and product-scope relationships; cleaner structured presentation of cross-page rows; context selection that preserves mandatory evidence within budget; reliable output contracts; an independently reviewed evaluation; new document-level holdouts; OCR/visual qualification; and a tested ingestion/service deployment with appropriate access controls.

Any changes motivated by this evaluation need a new untouched validation set. The existing results must remain as the baseline. No production configuration is finalized solely because it is numerically best on these 57 questions.

## 18. Source implementation map

| Stage | Source |
|---|---|
| Input contracts and native/visual gate | src/document_contract.py |
| Parsing, materialization, chunking, qualification | src/qualification.py |
| Geometry repair, hierarchy candidates, context graph, row chunks and coverage | src/preservation.py |
| Embedding client, filtering, BM25/cosine/RRF, evidence assembly, answer and agent validation | src/retrieval.py |
| Cache, index construction, artifact persistence and readback | src/retrieval_pipeline.py |
| MLflow integration | src/tracking.py |
| Frozen question-only generation | src/heldout_generate.py |
| Reference rubric and deterministic metrics | src/heldout_score.py |
| Actual RAGAS metrics | src/heldout_ragas.py |
| Prediction integrity and judge consistency | src/audit_predictions.py; src/heldout_judge_repeat.py |
| Aggregation and full casebook | src/heldout_report.py; src/heldout_casebook.py |

The generation source baseline is 881e9240d33eee65dff7db4a47b70653e122dfd9. Evaluation/reporting changes are preserved separately in OCP source bundles. The appendix below records the actual runtime and index parameters rather than relying on model names alone.

## 19. Runtime configuration

Capture exact runtime/index parameters per environment. Private endpoints, document identifiers, source hashes, and artifacts remain in OCP. See ingestion.example.json, config.example.json, and the test-console guide.
