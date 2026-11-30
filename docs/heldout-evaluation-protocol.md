# Held-out insurance RAG evaluation protocol

This evaluation was prepared before reference-answer scoring. The reference values
were not displayed to the implementation assistant. Only JSON schema and the
dataset's scoring instructions were inspected.

Dataset SHA-256:
84f0ddf5c363ebf34d42f525008b6b238e48b2070707fd6c9ce2fb1bfc99f188

The 57 cases are evaluated once per frozen configuration: vector-only, BM25-only,
and hybrid, each top-10. Retrieval-only diagnostics also use the first 3 and 5
results. The source index is unchanged: 382 512-token-budget chunks and normalized
768-dimensional Nomic embeddings. This is a comparison of retrieval modes, not a
chunk-size or embedding-model ablation.

## Leakage boundary

Generation accepts only objects with exactly id and question fields. Tests reject
gold_answer, answer_brief, decision, tags, required_points and must_use_pages.
The source document ID and version are fixed by the corpus, not inferred from
answer annotations. Gold product tags and page hints are never generation filters.
The reference dataset is never embedded or added to the source index.

Predictions, evidence, ranking, request hashes, attempt outcomes, usage and timing
are written to unique object keys with conditional create. A complete seal lists
all 171 prediction hashes. Scoring refuses to run without that complete seal.
Only then are reference answers decoded for scoring. The generator and scorer are
separate programs. This is audited logical isolation inside one managed workspace,
not a claim of separate credentials or an adversary-proof security enclave.

No ingestion, retrieval, prompt or model parameter is tuned after reference scores.
Any proposed post-evaluation improvement needs a new untouched validation set.
Selecting the highest score on this dataset does not turn it into an unbiased test
of the selected configuration.

## Fixed generation settings

Source commit: 881e9240d33eee65dff7db4a47b70653e122dfd9.
The held-out wrapper has separately recorded source hashes and tests.

- qwen38-27b, temperature 0, max_tokens 2048.
- Non-thinking chat template and JSON-object response format.
- Those API settings passed synthetic long-context tests before held-out generation.
- Up to two attempts for transient transport errors; no answer repair or semantic retries.
- Two concurrent requests; fixed shuffled configuration/case ordering.
- 12000-token evidence budget using the existing pinned MiniLM proxy tokenizer.
- Mandatory table context is never silently removed to fit a budget.
- Expanded page provenance is derived from actual ingestion element references.
- Runtime errors remain rows in the evaluation denominator.

The proxy tokenizer is not the Qwen tokenizer. Hosted model weight revision and
maximum context settings are not independently attested.

## Metrics and interpretation

Page recall, complete-required-page coverage, page-proxy reciprocal rank,
citation-page recall, quoted-anchor coverage, token F1 and numeric-token recall
are deterministic diagnostics. Numeric overlap does not validate numeric scope,
arithmetic or value-to-cell binding. Page matches do not prove relevance.

A fixed LLM judge evaluates the full reference answer, decision, required points,
forbidden points and must-not-use rules. It validates point counts and indices.
A strict pass requires all required points, correct decision and no violations.
Missing/failed judgments are separately reported. An explicit all-case lower bound
counts them as zero; conditional means include their scored-count denominators.

The available Qwen model is used as judge unless another authorized judge is supplied.
Its opinions are not independent ground truth and can share biases with generation.
RAGAS scores will be reported only if the actual pinned framework runs successfully.
Missing RAGAS scores will never be replaced with a homemade metric bearing its name.

Paired bootstrap intervals resample cases, not individual metric values. One
document and draft, non-SME-approved labels limit generalization. Product/segment
slices can overlap; their totals are not pooled as additional independent cases.

All measured outcomes, errors, source hashes and reports are persisted on OCP and
logged in MLflow. Production readiness is not inferred solely from passing code
tests or from the highest observed benchmark score.
