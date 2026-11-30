# Preservation contracts

The ingestion pipeline treats layout labels and heading ancestry as model predictions.
A region labelled "picture" does not establish that the PDF contains a raster image.
Text nested beneath any parent type is subject to the same coverage checks.

## Actual source-text coverage

An element is covered only when its full whitespace-normalized text is present in a
chunk that directly references it, or when verified source slices cover its complete
character range. Every slice records the source reference, offsets and SHA-256.
An ancestor reference, an expanded-context reference or a partial token match alone
does not pass. Adjacent recovery slices can share a chunk only within the same page
and heading-candidate group and within the tokenizer budget.

## Tables

Table chunks preserve literal source rows, row/column spans, source regions and
structured cells. Blank, NA and Nil remain distinct. Row-span values are repeated
where necessary to preserve the row association; original cell coordinates remain
unchanged.

Leading rows and parser header flags supply **unverified context candidates**.
Structural repetition can retain a multilevel leading band even when the parser
does not mark its rows as column headers. This is not semantic header validation.
Separate tables, dates and continuation candidates are not silently merged.

Context repeats in data chunks when it fits. Otherwise, budgeted context chunks
are linked through required_context_chunk_ids; consumers must call
assemble_table_context before using a dependent row chunk. Missing, unrelated,
corrupt or oversized context raises an error rather than being silently truncated.
Header roles and business ownership remain unverified in either case.

## Hierarchy

The headings and verified_scope_refs fields are empty until independent validation exists.
Candidate headings remain in heading_candidates, with scope_status set to "unverified".
They must not be used as verified product filters. Structural context expansion is
also labelled unverified.

## Acceptance and limits

Qualification and client ingestion check actual text coverage, row reconstruction,
source spans, required-context assembly, token budgets and provenance. Synthetic
tests deliberately remove text, headers and context links and require failure.
The source PDF and independently maintained benchmark fixtures remain outside Git.

These checks establish preservation of parsed source evidence. They do not establish
correct semantic headers, product scope, effective-date precedence, exception
ownership, cross-page joins, retrieval accuracy or answer correctness.
The release remains "review_required"; no embeddings or indexing run automatically.

## Native word deficits

A large parsed region can hide a missing repeated word from local overlap checks.
Page-level native token-count checks detect this case. The repair retains all
coordinate-backed native lines containing a deficit as witnesses, marks their
occurrence/cell assignment as ambiguous, and records that they may duplicate
existing evidence. The pipeline does not invent which occurrence or cell was
omitted, and consumers must not count duplicate witnesses as additional facts.

Qualification distinguishes word deficits corroborated by three independent PDF
extractors from pypdf-only segmentation differences. Token-count coverage is a
diagnostic, not proof of semantic equivalence or unique occurrence counts.
