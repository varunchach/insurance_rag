"""Small MLflow REST adapter using the pod's service-account identity; no SDK install."""
import hashlib,json,math,os,pathlib,time,urllib.error,urllib.parse,urllib.request

class Tracking:
 def __init__(self,uri,workspace=None,token=None):
  if not uri.startswith("https://"):raise ValueError("HTTPS tracking URI required")
  self.uri=uri.rstrip("/")
  self.workspace=workspace or os.environ.get("MLFLOW_WORKSPACE") or pathlib.Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace").read_text().strip()
  self.token=token or os.environ.get("MLFLOW_TRACKING_TOKEN") or pathlib.Path("/var/run/secrets/kubernetes.io/serviceaccount/token").read_text().strip()
 def request(self,path,body=None,method=None):
  headers={"Authorization":"Bearer "+self.token,"X-MLFLOW-WORKSPACE":self.workspace,"Content-Type":"application/json"}
  data=json.dumps(body).encode() if body is not None else None
  req=urllib.request.Request(self.uri+path,data=data,headers=headers,method=method)
  with urllib.request.urlopen(req,timeout=45) as response:
   data=response.read();return json.loads(data) if data else {}
 def experiment(self,name="Advanced RAG"):
  try:
   return self.request("/api/2.0/mlflow/experiments/get-by-name?"+urllib.parse.urlencode({"experiment_name":name}))["experiment"]["experiment_id"]
  except urllib.error.HTTPError as exc:
   if exc.code!=404:raise RuntimeError("MLflow experiment lookup HTTP "+str(exc.code)) from None
  return self.request("/api/2.0/mlflow/experiments/create",{"name":name})["experiment_id"]
 def log(self,name,metrics,params=None,tags=None,status="FINISHED",run_id=None,start_time=None,end_time=None):
  timestamp=int(time.time()*1000)
  if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in metrics.values()):raise ValueError("Non-finite metric")
  experiment_id=self.experiment()
  if not run_id:
   created=self.request("/api/2.0/mlflow/runs/create",{"experiment_id":experiment_id,"start_time":start_time or timestamp,
             "tags":[{"key":"mlflow.runName","value":name}]+[{"key":k,"value":str(v)} for k,v in (tags or {}).items()]})
   run_id=created["run"]["info"]["run_id"]
  self.request("/api/2.0/mlflow/runs/log-batch",{"run_id":run_id,
       "metrics":[{"key":k,"value":float(v),"timestamp":timestamp,"step":0} for k,v in metrics.items()],
       "params":[{"key":k,"value":str(v)} for k,v in (params or {}).items()],
       "tags":[{"key":k,"value":str(v)} for k,v in (tags or {}).items()]})
  self.request("/api/2.0/mlflow/runs/update",{"run_id":run_id,"status":status,"end_time":end_time or timestamp})
  return {"experiment_id":experiment_id,"run_id":run_id}
 def artifact(self,run_id,name,value):
  if "/" in name or name in (".",".."):raise ValueError("Use a simple artifact filename")
  run=self.request("/api/2.0/mlflow/runs/get?"+urllib.parse.urlencode({"run_id":run_id}))["run"]
  uri=run["info"]["artifact_uri"]
  if not uri.startswith("mlflow-artifacts:/"):raise ValueError("Expected proxied MLflow artifact storage")
  path=uri[len("mlflow-artifacts:/"):].strip("/")+"/"+name
  headers={"Authorization":"Bearer "+self.token,"X-MLFLOW-WORKSPACE":self.workspace,"Content-Type":"application/json"}
  req=urllib.request.Request(self.uri+"/api/2.0/mlflow-artifacts/artifacts/"+path,
      data=json.dumps(value,indent=2).encode(),headers=headers,method="PUT")
  with urllib.request.urlopen(req,timeout=45) as response:response.read()

def log_retrieval(uri,result,pipeline_run_id="",code_revision=""):
 tracker=Tracking(uri);identity=result["index"]
 tags={"rag.stage":"retrieval","rag.release_state":"evaluation_only","rag.source_sha256":identity["source_sha256"],
       "rag.index_prefix":result["index_prefix"],"rag.pipeline_run_id":pipeline_run_id,
       "rag.code_revision":code_revision,"rag.evaluation_kind":"description_probes"}
 records=[]
 for row in result.get("evaluation",{}).get("aggregates",[]):
  params={"embedding_model":identity["embedding_model"],"dimensions":identity["dimensions"],
          "search_mode":row["mode"],"top_k":row["k"],"chunks":identity["chunks"]}
  metrics={"evidence_complete_direct":row["complete_direct"],"evidence_complete_expanded":row["complete_expanded"],
           "evidence_cases":row["cases"],"evidence_recall_expanded":row["complete_expanded"]/row["cases"],
           "context_budget_pass":row["context_budget_pass"]}
  logged=tracker.log("retrieval-"+row["mode"]+"-k"+str(row["k"]),metrics,params,tags)
  tracker.artifact(logged["run_id"],"evaluation.json",{"index":identity,"comparison":row,"limitations":result.get("evaluation",{}).get("kind")})
  records.append(logged)
 return records

def log_answers(uri,summary,pipeline_run_id="",code_revision=""):
 tracker=Tracking(uri)
 metrics={"synthetic_probes":summary["synthetic_probes"],"synthetic_passed":summary["synthetic_passed"],
          "document_probes":summary["document_probes"],"schema_citation_passed":summary["document_schema_and_citation_passed"]}
 metrics.update({"document_status_"+k:v for k,v in summary["document_status_counts"].items()})
 logged=tracker.log("answer-contract-validation",metrics,
    {"chat_model":summary["chat_model"],"embedding_model":summary["embedding_model"]},
    {"rag.stage":"answer","rag.release_state":"evaluation_only","rag.pipeline_run_id":pipeline_run_id,
     "rag.code_revision":code_revision,"rag.semantic_accuracy_measured":"false"},
    status="FINISHED" if summary["document_schema_and_citation_passed"]==summary["document_probes"] and summary["synthetic_passed"]==summary["synthetic_probes"] else "FAILED")
 tracker.artifact(logged["run_id"],"answer-summary.json",summary)
 return logged
