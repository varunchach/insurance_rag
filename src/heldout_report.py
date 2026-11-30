"""Aggregate sealed evaluation results with explicit denominators and paired intervals."""
import argparse,collections,csv,hashlib,io,json,math,os,pathlib
import boto3
import numpy as np
from tracking import Tracking

def finite(value):return isinstance(value,(int,float)) and math.isfinite(value)
def summarize(rows):
 keys=sorted({k for row in rows for k in row["metrics"]})
 result={}
 for key in keys:
  values=[r["metrics"].get(key) for r in rows if finite(r["metrics"].get(key))]
  result[key]={"mean":float(np.mean(values)) if values else None,"n":len(values),"missing":len(rows)-len(values)}
 if rows:
  latencies=[r["metrics"]["elapsed_seconds"] for r in rows]
  result["latency_p50"]={"mean":float(np.percentile(latencies,50)),"n":len(rows),"missing":0}
  result["latency_p95"]={"mean":float(np.percentile(latencies,95)),"n":len(rows),"missing":0}
 valid_latencies=[r["metrics"]["elapsed_seconds"] for r in rows if r.get("outcome")=="valid"]
 for quantile in (50,95):
  result["valid_latency_p"+str(quantile)]={"mean":float(np.percentile(valid_latencies,quantile)) if valid_latencies else None,"n":len(valid_latencies),"missing":len(rows)-len(valid_latencies)}
 return result
def paired_interval(rows,a,b,metric,seed=20261130):
 left={r["case_id"]:r["metrics"].get(metric) for r in rows if r["configuration"]==a}
 right={r["case_id"]:r["metrics"].get(metric) for r in rows if r["configuration"]==b}
 shared=sorted(k for k in set(left)&set(right) if finite(left[k]) and finite(right[k]))
 if not shared:return {"n":0,"difference":None,"ci95":None}
 differences=np.array([left[k]-right[k] for k in shared])
 rng=np.random.default_rng(seed)
 samples=differences[rng.integers(0,len(shared),size=(5000,len(shared)))].mean(axis=1)
 return {"n":len(shared),"difference":float(differences.mean()),"ci95":[float(x) for x in np.percentile(samples,[2.5,97.5])]}
def slices(rows):
 output={}
 for r in rows:
  labels={"grade":[r["grade"]]}
  for name in ("primary_product","products","segments","channels","topics","plan_family","geography"):
   value=r["tags"].get(name,[])
   labels[name]=value if isinstance(value,list) else [value]
  for name,values in labels.items():
   for value in set(str(v) for v in values if v is not None and v!=""):
    output.setdefault((r["configuration"],name,value),[]).append(r)
 return [{"configuration":config,"dimension":dim,"value":value,"n":len(group),"metrics":summarize(group)}
         for (config,dim,value),group in sorted(output.items())]

def main():
 p=argparse.ArgumentParser()
 for name in ("protocol","scores","system-parameters","mlflow-runs","output-dir"):p.add_argument("--"+name,required=True)
 p.add_argument("--ragas-results")
 args=p.parse_args()
 protocol=json.loads(pathlib.Path(args.protocol).read_text())
 rows=json.loads(pathlib.Path(args.scores).read_text())
 if len(rows)!=protocol["case_count"]*len(protocol["configurations"]):raise ValueError("Incomplete reference scoring")
 ragas_status="not_available"
 if args.ragas_results:
  ragas=json.loads(pathlib.Path(args.ragas_results).read_text())
  by_pair={(r["case_id"],r["configuration"]):r for r in ragas}
  if len(by_pair)!=len(rows):raise ValueError("Incomplete RAGAS result set")
  for row in rows:
   extra=by_pair[(row["case_id"],row["configuration"])]
   row["ragas"]=extra
   for name,metric in extra["metrics"].items():
    row["metrics"]["ragas_"+name]=metric.get("value")
  ragas_status="actual_framework_results_with_explicit_failures"
 parameters=json.loads(pathlib.Path(args.system_parameters).read_text())
 grouped={config["name"]:[r for r in rows if r["configuration"]==config["name"]] for config in protocol["configurations"]}
 summary={name:{"cases":len(group),"outcomes":dict(collections.Counter(r["outcome"] for r in group)),
                "judge_statuses":dict(collections.Counter(r["judge_status"] for r in group)),"metrics":summarize(group)} for name,group in grouped.items()}
 paired={}
 for a,b in (("hybrid_k10","vector_k10"),("hybrid_k10","lexical_k10"),("vector_k10","lexical_k10")):
  paired[a+" minus "+b]={m:paired_interval(rows,a,b,m) for m in
       ("strict_pass_all_cases_lower_bound","expanded_recall_at_10","citation_page_recall","token_f1")}
 result={"dataset_sha256":protocol["dataset_sha256"],"cases_per_configuration":protocol["case_count"],
         "configuration_summary":summary,"paired_case_bootstrap":paired,"slices":slices(rows),
         "ragas_status":ragas_status,"parameters":parameters,"protocol":protocol,
         "release_state":"not_production_qualified","judge_independent":False,
         "limitations":["Draft labels are not client-SME-approved.","One source document; no document-level holdout.",
          "Generator and judge use the same model family; judge results are opinions with correlated bias.",
          "Page/quote/token overlap is not semantic correctness.","Conditional metric means show scored and missing counts.",
          "Missing judgments count as zero only in the explicitly labeled all-case lower bound.",
          "nDCG is not reported as a gold-chunk relevance metric: annotations identify pages and textual anchors, not judged corpus chunks.",
          "No configuration was tuned using the reference answers; selecting a winner now requires fresh validation.",
          "Token budgets use a proxy tokenizer; model revision is served under an unversioned alias.",
          "No new source parsing or embedding-model ablation was performed in this comparison.",
          "Latency covers generation and retries only; query embedding and evidence preparation were precomputed and are excluded.",
          "Embedding inputs have an 8000 UTF-8 byte cap with no truncation; this is not a verified deployed-tokenizer limit.",
          "The original parse used a GPU image; this evaluation reused its artifacts in a CPU pipeline task."]}
 out=pathlib.Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
 (out/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
 (out/"per-case.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False))
 metric_keys=sorted({k for r in rows for k in r["metrics"]})
 with (out/"per-case.csv").open("w",newline="") as stream:
  writer=csv.DictWriter(stream,fieldnames=["case_id","configuration","grade","outcome","judge_status"]+metric_keys)
  writer.writeheader()
  for r in rows:writer.writerow({**{k:r[k] for k in ["case_id","configuration","grade","outcome","judge_status"]},**r["metrics"]})
 def pct(value):return "not scored" if value is None else f"{100*value:.1f}%"
 def cell(config,metric,percent=True):
  entry=summary[config]["metrics"].get(metric,{"mean":None,"n":0,"missing":summary[config]["cases"]})
  value=pct(entry["mean"]) if percent else ("not scored" if entry["mean"] is None else f"{entry['mean']:.2f}")
  return value+f" ({entry['n']}/{summary[config]['cases']})"
 names=list(grouped)
 lines=["# Held-out insurance RAG evaluation report","",
  "**Release decision: not production-qualified.** This report records measured results; it does not treat completed experiments as proof of business-answer correctness.","",
  f"Dataset: {protocol['case_count']} cases; SHA-256 \u0060{protocol['dataset_sha256']}\u0060.",
  "Three configurations were frozen before reference scoring. Every prediction was saved and hashed before references were decoded. No gold tags, pages, decisions or answer text were supplied to generation.","",
  "## Comparison","",
  "| Metric | "+" | ".join(names)+" |","|---|"+"---|"*len(names)]
 measures=[("Valid generation","generation_valid"),("All required pages retrieved, direct @10","direct_all_pages_at_10"),
  ("All required pages retrieved, expanded @10","expanded_all_pages_at_10"),("Required-page recall, expanded @10","expanded_recall_at_10"),
  ("Citation-page recall","citation_page_recall"),("Quoted-anchor coverage","anchor_coverage"),
  ("Judge decision correctness","judge_decision_correct"),("Judge mean per-case required-point recall","judge_required_point_recall"),
  ("Judge forbidden-point violation rate (lower is better)","judge_forbidden_violation"),
  ("Strict pass, all-case lower bound","strict_pass_all_cases_lower_bound"),("Token F1 diagnostic","token_f1"),
  ("Numeric-token recall diagnostic","numeric_token_recall"),("Abstention/ambiguity rate","abstention")]
 if args.ragas_results:measures += [("RAGAS "+m.replace("_"," "),"ragas_"+m) for m in ("faithfulness","context_recall","factual_correctness")]
 for label,metric in measures:lines.append("| "+label+" | "+" | ".join(cell(n,metric) for n in names)+" |")
 for label,metric in (("All-case generation-stage latency p50 seconds","latency_p50"),("All-case generation-stage latency p95 seconds","latency_p95"),("Valid generation-stage latency p50 seconds","valid_latency_p50"),("Valid generation-stage latency p95 seconds","valid_latency_p95")):
  lines.append("| "+label+" | "+" | ".join(cell(n,metric,False) for n in names)+" |")
 lines+=["","Counts in parentheses are scored cases / all cases. Failed generation remains in the denominator. Missing framework/judge scores are not silently converted into successful scores.","",
 "## Errors and uncertainty",""]
 for name,group in grouped.items():
  lines.append(f"- **{name}**: generation outcomes {summary[name]['outcomes']}; judge outcomes {summary[name]['judge_statuses']}.")
 lines+=["","Paired 95% percentile intervals resample the same case IDs 5,000 times. They describe this small, single-document evaluation—not performance on future client documents.",""]
 for comparison,values in paired.items():
  v=values["strict_pass_all_cases_lower_bound"]
  lines.append(f"- {comparison}: strict-pass difference {v['difference']}; 95% interval {v['ci95']}; paired n={v['n']}.")
 lines+=["","## Where performance differs","",
 "The following slices are descriptive. Multi-product cases appear in each applicable product slice; they are counted only once in the overall result.","",
 "| Configuration | Slice | Value | Cases | Strict pass lower bound | Required-page recall @10 |","|---|---|---|---:|---:|---:|"]
 for row in result["slices"]:
  if row["dimension"] not in ("grade","primary_product"):continue
  metric=row["metrics"]
  lines.append(f"| {row['configuration']} | {row['dimension']} | {row['value']} | {row['n']} | {pct(metric['strict_pass_all_cases_lower_bound']['mean'])} | {pct(metric['expanded_recall_at_10']['mean'])} |")
 lines+=["","Complete overlapping product, segment, channel, topic, family and geography slices are in summary.json.","",
 "## Ingestion, parsing and chunking","",
 "The ingestion snapshot accounts for 59 source pages. Prior structural tests covered all 743 text elements, including 53 nested text elements, and passed 11/11 annotated table-dimension and 48/48 row-string checks. Those are preservation checks, not answer accuracy.",
 "",
 "- Parser: Docling, native PDF text, OCR disabled for this native-text document, accurate TableFormer and cell matching enabled.",
 "- GPU parser: CUDA, four CPU threads, layout batch 4 and table batch 4.",
 "- Primary chunks: 382; budget 512 using the pinned MiniLM qualification tokenizer.",
 "- Table rows are packed up to the token budget; oversized rows are split into source-span-tracked fragments. Leading header candidates repeat inline when they fit; otherwise separate mandatory context chunks are linked.",
 "- Overlap is structural (repeated table context and parent/neighbor expansion), not a benchmark-tuned fixed overlap. Expansion allows two hops and 4096 proxy tokens per chunk.",
 "- Metadata includes source/document/version hashes, stable chunk and element IDs, body/context pages, provenance links, table cell spans and candidate headings. All 382 indexed chunks still have unverified product scope.",
 "- Storage is MinIO-backed index artifacts with exact in-memory retrieval; this comparison does not establish a deployed production vector database or online ingestion service.",
 "- Tables: preserve literal rows/cell spans; repeat or link required leading table context; fail rather than silently truncate mandatory context.",
 "- Hierarchy: headings/product scope remain candidate metadata, not authoritative product filters.",
 "- Index: existing 768-dimensional nomic-embed-text-v1-5 vectors, search_document/search_query prefixes and L2 normalization.",
 "- Retrieval: exact cosine, BM25 k1=1.2/b=0.75, or reciprocal-rank fusion constant 60; candidate limit 30; top-10; trusted document/version filters only.",
 "- Expansion: required table context plus explicitly unverified structural candidate context; 12000 proxy-token budget.",
 "- Generation: qwen38-27b, temperature 0, 2048 output tokens, non-thinking JSON; up to two transient transport attempts.",
 "- The answer prompt requires evidence-only JSON, supplied chunk citations, literal numbers and conditions, and abstention for unresolved scope. It treats document text as untrusted input and candidate joins as unverified.",
 "",
 "The immutable runtime image, library versions, parser thresholds, source and model revision hashes are recorded below.","",
 "\u0060\u0060\u0060json",json.dumps(parameters,indent=2,ensure_ascii=False),"\u0060\u0060\u0060","",
 "## Evaluation validity and release gates",""]
 lines += ["- "+x for x in result["limitations"]]
 lines += ["","Finalizing the evaluation does not finalize the RAG solution for production. Resolve transport/contract failures and critical scope errors, independently review judge decisions, and test any subsequent changes on a new untouched dataset.","",
 "The prediction seal, per-case predictions, scoring outputs and protocol remain in the run's OCP object-storage prefix. The reference dataset was never added to the retrieval index."]
 (out/"report.md").write_text("\n".join(lines).replace("\u0060","\u0060"),encoding="utf-8")
 # Scores are final artifacts; log exactly the computed values with denominators.
 runmap=json.loads(pathlib.Path(args.mlflow_runs).read_text())
 tracker=Tracking(os.environ["MLFLOW_TRACKING_URI"])
 for config,run_id in runmap["runs"].items():
  metrics={}
  for key,entry in summary[config]["metrics"].items():
   if entry["mean"] is not None:metrics[key]=entry["mean"]
   metrics[key+"_scored_n"]=entry["n"];metrics[key+"_missing_n"]=entry["missing"]
  timestamp=int(__import__("time").time()*1000)
  tracker.request("/api/2.0/mlflow/runs/log-batch",{"run_id":run_id,
     "metrics":[{"key":k,"value":float(v),"timestamp":timestamp,"step":protocol["case_count"]*len(protocol["configurations"])+1} for k,v in metrics.items()],
     "params":[],"tags":[{"key":"rag.release_state","value":"not_production_qualified"},
                          {"key":"rag.ragas_status","value":ragas_status},{"key":"rag.phase","value":"evaluation_report_complete" if args.ragas_results else "awaiting_ragas_approval"}]})
  tracker.artifact(run_id,"comparison-summary.json",result)
  tracker.artifact(run_id,"per-case-scores.json",[r for r in rows if r["configuration"]==config])
  
  if args.ragas_results:tracker.request("/api/2.0/mlflow/runs/update",{"run_id":run_id,"status":"FINISHED","end_time":timestamp})
 s=boto3.client("s3",endpoint_url=os.environ["S3_ENDPOINT"],region_name="us-east-1")
 for file in out.iterdir():
  if file.is_file():s.upload_file(str(file),"rag-artifacts",protocol["storage_prefix"]+"/report/"+file.name)
 print("REPORT_COMPLETE="+json.dumps({"configurations":summary,"ragas_status":ragas_status}),flush=True)
if __name__=="__main__":main()
