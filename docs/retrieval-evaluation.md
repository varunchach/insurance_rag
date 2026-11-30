# Retrieval evaluation pipeline

This stage consumes qualified ingestion artifacts and builds an evaluation-only index.
It does not change ingestion release status or approve business relationships.

## Storage and execution

All code, tests and pipeline execution run on OCP. Existing numpy, boto3, transformers
and Python standard-library modules are reused. There is no new package or database
installation. MinIO stores normalized float32 vectors, full chunk metadata, checksums,
an index manifest and evaluation results. Exact cosine search and BM25 run inside
the RHOAI-managed pipeline task. This is a small-corpus evaluation backend, not an
online multi-user vector database or application endpoint.

Each index is bound to its document ID, source version, chunk-artifact checksum,
embedding model alias, endpoint and task prefix. Records retain page references,
element IDs, table spans, context links and explicit scope uncertainty. Loading
verifies vector and record hashes and row counts. The hosted model revision is not
advertised; cache identity therefore cannot prove server-weight immutability.

## Embeddings

Configure the MaaS URL and model aliases. The key is injected from an OCP Secret.
No credentials belong in source, compiled pipelines, reports or logs. Documents
use search_document: and queries use search_query: as documented by Nomic.
Responses must have exactly the expected indices, finite nonzero vectors, and
consistent dimensions. Requests are batched and transient retries are bounded.
Inputs exceeding a conservative 8000 UTF-8 byte budget fail rather than truncate.
The hosted embedding tokenizer and truncation configuration have not been verified.
The installed MiniLM tokenizer is used only as a context-budget proxy; it is not
the Qwen tokenizer or proof of the hosted model's token limits.

## Retrieval and agent boundaries

The server requires trusted document ID and version scope. Optional page, source
checksum and table-reference filters apply before both vector and lexical ranking.
Unknown filters (including unverified product ownership) fail explicitly.
These filters are not a substitute for user authentication or tenant ACLs.

Candidate rankings combine through reciprocal rank fusion with a fixed generic
constant of 60. Top-k and candidate limits are configurable. Mandatory table context
must resolve and remain within the context budget. Candidate structural expansion
remains visibly unverified. Over-budget evidence fails rather than silently losing
conditions or table headers.

search_documents is a read-only agent tool. The model can supply a search query,
but cannot supply or override trusted filters. The agent permits at most one tool
call per round and a bounded number of rounds. No shell, mutation or network tool
is exposed to the model.

## Answer contract

Qwen is instructed to answer from evidence, preserve numbers/conditions, cite chunk
IDs, treat retrieved text as untrusted data, and abstain on missing or ambiguous
scope. Responses must be structured JSON with status, answer, citations and
uncertainties. Citation IDs are checked against actual retrieved evidence.
A valid citation is not proof that the cited text supports the claim; semantic
grounding remains unverified until evaluated independently.

## Measured baseline

The supplied embedding credential succeeded: 382 chunks, 768 dimensions.
The initial embedding key returned HTTP 401 for chat. A separate chat Secret now works.
Live synthetic generation, abstention, prompt-injection resistance and tool calling pass 4/4.
The full document-description answer run had nine RemoteDisconnected errors and one
valid abstention; it is retained as a failed evaluation in MLflow.

Ten pre-existing evidence-description probes were used, without changing ingestion
or ranking rules to match them. These are not held-out end-user questions.

| Search | Complete evidence, top-3 expanded | top-5 expanded | top-10 expanded |
|---|---:|---:|---:|
| Vector | 2/10 | 4/10 | 5/10 |
| BM25 | 3/10 | 3/10 | 3/10 |
| Hybrid | 3/10 | 3/10 | 6/10 |

All measured contexts fit the configured 12000-token proxy budget. Retrieval does
not yet meet an agreed release threshold. No answer-accuracy claim is made.

Before release: resolve critical semantic review items, establish held-out
question/evidence/answer annotations, validate actual embedding and chat token
limits, improve measured recall, evaluate grounded answers and abstention, and
select an approved online storage/serving architecture if needed.

Validation: 69 tests pass. Managed pipeline run 72df6718-7a07-44fb-88ea-dd4a4fa5dbb4 succeeded. A separate chat credential can be injected through MAAS_CHAT_API_KEY; embedding credentials remain separate.

See [MLflow tracking](mlflow-tracking.md) for run comparisons, historical imports and current answer failures.
