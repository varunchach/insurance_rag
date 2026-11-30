# RAG test console

This is an evaluation UI for the existing qualified index. It does not ingest uploads, load gold answers, or establish production readiness.

## What you can test

Choose hybrid, vector, or lexical retrieval and top-k from 1 to 10. Ask a question and inspect the generated status, literal evidence, citation membership, ranking scores, uncertainties, and raw response. Failed requests remain errors. An optional bounded hybrid agent is available; operational graph traces and accumulated evidence are displayed.

The API always scopes retrieval to the document ID/version of the server-loaded index. Clients cannot send metadata filters, change the MaaS endpoint, or supply an arbitrary object-storage key. The UI does not infer verified product scope.

## Run inside OCP

Use the existing approved CPU RAG runtime; no frontend build tool, CDN or npm package is required. The active application additionally requires the declared LangChain Core/LangGraph packages, already present in the approved isolated OCP environment. Bind these environment variables from ConfigMaps and Secrets:

| Variable | Purpose |
|---|---|
| S3_ENDPOINT, S3_BUCKET | Existing approved object storage |
| AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY | Storage Secret |
| RAG_INDEX_PREFIX | Qualified index directory containing manifest.json |
| MAAS_BASE_URL | HTTPS embedding/chat API |
| MAAS_API_KEY | Embedding credential Secret |
| MAAS_CHAT_API_KEY | Separate chat credential Secret |
| RAG_CHAT_MODEL | Authorized chat model alias |
| RAG_TOKENIZER_PATH | Existing local tokenizer directory |
| RAG_CONSOLE_TOKEN | Dedicated random access token, at least 24 characters |
| RAG_BASE_PATH | Optional reverse-proxy path, leading/trailing slash; default / |

From the repository directory:

```sh
PYTHONPATH=src python -m insurance_rag --host 0.0.0.0 --port 8888
```

Open the approved authenticated HTTPS route, enter the dedicated console token, and connect. The console token is not a MaaS or Git credential. It remains in page memory, not browser persistent storage. The UI download button exports an answer only when the person using the UI explicitly requests it.

For a managed workbench reverse proxy, set RAG_BASE_PATH to the exact notebook URL prefix and preserve it when proxying. Relative assets/API URLs support that prefix. An unprefixed /healthz is available only with the default base path; configure readiness probes to the selected prefix.

## Packaging and deployment boundary

runtime/Dockerfile.console checks framework imports and copies the source/UI onto an approved framework-ready RAG runtime image; it installs nothing. Supply a digest-pinned RAG_RUNTIME_IMAGE build argument. Build only on OCP.

Do not expose the Python HTTP server directly to the internet. It is a small evaluation server, not a production application framework. Use an approved TLS/authenticated OCP gateway and the dedicated token. The backend admits at most two concurrent query operations. It has no per-user RBAC, multi-tenant authorization, persistent conversation store, upload UI, or application-level audit database.

Deployment requires the agreed RHOAI lifecycle and user approval. A raw Deployment in the project is not automatically RHOAI-managed. No deployment is implied merely by committing this UI.

## Validation

Run `PYTHONPATH=src python -m unittest discover -s tests` in OCP. Tests cover authentication, proxy prefix paths, rejection of unsupported request/filter fields, top-k bounds, error redaction, and no-evidence abstention. Live model/API checks assess integration only, not accuracy. A browser visual test must still be performed before claiming the UI is visually verified.

The console uses the existing MaaS transport retry behavior (up to three attempts for specified HTTP/network exceptions). It is an interactive testing path, not a replay of the separately frozen held-out generation wrapper.

The active implementation is described in [application architecture](application-architecture.md). The root console_server.py is retained as the frozen pre-refactor baseline; do not use it to launch the new graph UI.
