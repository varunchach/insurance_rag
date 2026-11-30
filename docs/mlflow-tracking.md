# MLflow experiment tracking on OCP AI

The approved RHOAI-managed MLflow component is enabled through the v2
DataScienceCluster API. The cluster-scoped MLflow instance uses one replica,
a 10 GiB gp3-csi PVC for SQLite experiment metadata, and the existing MinIO
bucket for proxied artifact storage. This is an evaluation configuration,
not a high-availability production database.

Open https://rh-ai.apps.ocp.kvmf8.sandbox503.opentlc.com/mlflow and select the
rag-ingestion workspace.

- Advanced RAG contains curated parsing/retrieval/answer comparisons and historical imports.
- AIP-default contains automatically tracked new pipeline runs.
- The DSPA uses AUTODETECT with task environment injection enabled.
- The pipeline service account has namespace-scoped experiment get/list/create/update permission.
- tracking.py uses the MLflow REST API with the service-account bearer token and workspace header.
- No MLflow SDK or additional runtime package was installed.
- The canonical rh-ai route avoids the old dashboard route's POST-to-GET redirect.

## Comparison records

Nineteen completed historical pipeline runs were imported with original statuses
and timestamps, explicitly tagged as historical. Two parsing-preservation baselines
and all nine vector/BM25/hybrid top-k configurations were imported with their reports.
New pipeline executions create their own comparison records, linked by pipeline run ID.
Historical source artifacts remain in MinIO; imports do not invent missing metrics.

The retrieval pipeline requires a tracking URI and records mode, k, embedding model,
dimensions, chunk count, evidence completeness and context-budget checks. The answer
pipeline logs synthetic probe outcomes, schema/citation outcomes and failures.
Failed answer evaluations are marked FAILED, even when report collection completed.
A synthetic-only run is labeled separately from document evaluation.

Metric and artifact readback passed. Automatic pipeline-run metadata was verified
in AIP-default. Custom comparison metrics and artifact uploads were verified in Advanced RAG.

## Current limitations

The measured hybrid top-10 evidence completeness is 6/10 on existing description
probes. These are not held-out user questions.

The new chat Secret successfully authenticates qwen38-27b. Four live synthetic
probes pass: answer/citation, missing-evidence abstention, instruction-in-evidence
resistance, and actual tool calling with server-enforced document scope.

The full document-description answer evaluation returned one valid abstention and
nine RemoteDisconnected errors. Those failures are retained in MLflow. Hosted-model
transport reliability, real question-answer grounding, semantic scope, and actual
token budgets remain open gates. No production answer-accuracy claim is made.

References:
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/working_with_mlflow/installing-mlflow_mlflow
- https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/working_with_ai_pipelines/tracking-pipeline-experiments-with-mlflow_ai-pipelines
- https://mlflow.org/docs/latest/api_reference/rest-api.html
