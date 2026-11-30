"""Prediction phase. It accepts only question-only input; references are never opened."""
import argparse,collections,concurrent.futures,hashlib,http.client,json,os,pathlib,random,socket,sys,time,urllib.error,urllib.request
import boto3
import numpy as np
from transformers import AutoTokenizer
from retrieval import MaaS,load_index,assemble_evidence,validate_answer,SYSTEM_PROMPT

def sha(data):return hashlib.sha256(data).hexdigest()
def validate_questions(rows):
 if not isinstance(rows,list) or not rows:raise ValueError("Nonempty questions list required")
 if any(not isinstance(row,dict) or set(row)!={"id","question"} for row in rows):
  raise ValueError("Generation accepts only id and question; additional fields forbidden")
 if any(not isinstance(row["id"],str) or not isinstance(row["question"],str) or not row["question"].strip() for row in rows):
  raise ValueError("Invalid question schema")
 if len({r["id"] for r in rows})!=len(rows):raise ValueError("Duplicate IDs")

def page_sets(record,elements):
 direct=set(record.get("body_pages",[]));expanded=set(direct)
 for ref in record.get("parent_expansion_refs",[])+record.get("context_refs",[]):
  if ref in elements:expanded.update(p["page_no"] for p in elements[ref].get("provenance",[]))
 return sorted(direct),sorted(expanded)

def request_answer(client,question,evidence,settings):
 body={"model":client.chat_model,"messages":[{"role":"system","content":SYSTEM_PROMPT},
       {"role":"user","content":json.dumps({"question":question,"evidence":evidence},ensure_ascii=False)}],
       "temperature":settings["temperature"],"max_tokens":settings["max_tokens"],
       "chat_template_kwargs":settings["chat_template_kwargs"],"response_format":settings["response_format"]}
 encoded=json.dumps(body).encode();attempts=[]
 for attempt in range(settings["maximum_attempts"]):
  started=time.monotonic()
  try:
   req=urllib.request.Request(client.base+"/chat/completions",data=encoded,headers={"Authorization":"Bearer "+client.chat_key,"Content-Type":"application/json"})
   with urllib.request.urlopen(req,timeout=settings["timeout_seconds"]) as response:raw=json.load(response)
   choice=raw["choices"][0];content=choice["message"].get("content") or ""
   entry={"attempt":attempt+1,"seconds":time.monotonic()-started,"http_status":200,
          "usage":raw.get("usage",{}),"finish_reason":choice.get("finish_reason")}
   attempts.append(entry)
   try:
    if choice.get("finish_reason")=="length":raise ValueError("Output token limit reached")
    answer=validate_answer(json.loads(content),evidence)
    return {"outcome":"valid","answer":answer,"raw_response":content,"attempts":attempts,"request_sha256":sha(encoded)}
   except (ValueError,KeyError,TypeError) as exc:
    return {"outcome":"response_contract_error","error_type":type(exc).__name__,"raw_response":content,
            "attempts":attempts,"request_sha256":sha(encoded)}
  except Exception as exc:
   code=getattr(exc,"code",None)
   retryable=isinstance(exc,(TimeoutError,socket.timeout,http.client.RemoteDisconnected,ConnectionResetError,urllib.error.URLError))
   if isinstance(exc,urllib.error.HTTPError):retryable=code in (429,502,503,504)
   attempts.append({"attempt":attempt+1,"seconds":time.monotonic()-started,"error_type":type(exc).__name__,"http_status":code})
   if not retryable or attempt+1==settings["maximum_attempts"]:
    return {"outcome":"request_error","error_type":type(exc).__name__,"attempts":attempts,"request_sha256":sha(encoded)}
   time.sleep(2**attempt)

def main():
 p=argparse.ArgumentParser()
 for name in ("questions","protocol","output-dir","source-prefix"):p.add_argument("--"+name,required=True)
 args=p.parse_args();root=pathlib.Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
 qbytes=pathlib.Path(args.questions).read_bytes();questions=json.loads(qbytes);validate_questions(questions)
 protocol=json.loads(pathlib.Path(args.protocol).read_text())
 if sha(qbytes)!=protocol["questions_sha256"]:raise ValueError("Question input changed")
 if sha(SYSTEM_PROMPT.encode())!=protocol["system_prompt_sha256"]:raise ValueError("Prompt changed")
 s=boto3.client("s3",endpoint_url=os.environ["S3_ENDPOINT"],region_name="us-east-1")
 bucket="rag-artifacts";prefix=protocol["storage_prefix"]
 index,manifest=load_index(s,bucket,protocol["index_prefix"])
 if manifest["source_sha256"]!=protocol["source_sha256"]:raise ValueError("Source mismatch")
 # Source provenance is ingestion output, never evaluation annotations.
 keys=[o["Key"] for page in s.get_paginator("list_objects_v2").paginate(Bucket=bucket,Prefix=args.source_prefix.rstrip("/")+"/") for o in page.get("Contents",[])]
 key=next(k for k in keys if k.endswith("/preserved/elements.json"))
 elements={e["ref"]:e for e in json.loads(s.get_object(Bucket=bucket,Key=key)["Body"].read())}
 tokenizer=AutoTokenizer.from_pretrained("/opt/rag/models/tokenizer",local_files_only=True)
 client=MaaS(os.environ["MAAS_BASE_URL"],os.environ["MAAS_API_KEY"],protocol["generation_models"]["embedding"],protocol["generation_models"]["chat"])
 filters={"document_id":manifest["document_id"],"document_version":manifest["document_version"]}
 qvectors=[]
 for start in range(0,len(questions),8):qvectors.extend(client.embed([q["question"] for q in questions[start:start+8]],"query"))
 vectors={q["id"]:v for q,v in zip(questions,qvectors)}
 prepared={}
 for config in protocol["configurations"]:
  for question in questions:
   hits=index.search(question["question"],vectors[question["id"]],filters,k=config["k"],candidate_k=config["candidate_k"],mode=config["mode"])
   ranking=[]
   for hit in hits:
    direct,expanded=page_sets(hit["record"],elements)
    ranking.append({"chunk_id":hit["chunk_id"],"score":hit["score"],"vector_score":hit["vector_score"],
                    "bm25_score":hit["bm25_score"],"direct_pages":direct,"expanded_pages":expanded})
   try:
    evidence=assemble_evidence(hits,index.records,tokenizer,max_tokens=protocol["context_budget_proxy_tokens"])
    for item in evidence:
     record=next(h["record"] for h in hits if h["chunk_id"]==item["chunk_id"])
     _,expanded=page_sets(record,elements)
     item["context_pages"]=sorted(set(expanded)-set(item["pages"]))
    error=None
   except Exception as exc:evidence=[];error=type(exc).__name__
   prepared[(config["name"],question["id"])]=(ranking,evidence,error)
 inputs=[(config,question) for config in protocol["configurations"] for question in questions]
 # Fixed interleaving reduces temporal ordering bias across search modes.
 random.Random(20261130).shuffle(inputs)
 completed=[];started=time.time()
 def run_case(pair):
  config,question=pair;ranking,evidence,error=prepared[(config["name"],question["id"])]
  case_started=time.time()
  output={"case_id":question["id"],"question":question["question"],"configuration":config,
          "ranking":ranking,"evidence":evidence,"dataset_sha256":protocol["dataset_sha256"]}
  if error:output.update(outcome="context_error",error_type=error,attempts=[])
  elif not evidence:output.update(outcome="no_evidence",attempts=[],answer={"status":"insufficient_evidence","answer":"","citations":[],"uncertainties":["No eligible evidence."]})
  else:output.update(request_answer(client,question["question"],evidence,protocol["generation_settings"]))
  output["elapsed_seconds"]=time.time()-case_started
  blob=json.dumps(output,ensure_ascii=False,sort_keys=True).encode()
  object_key=prefix+"/predictions/"+config["name"]+"/"+sha(question["id"].encode())[:24]+".json"
  s.put_object(Bucket=bucket,Key=object_key,Body=blob,ContentType="application/json",IfNoneMatch="*")
  (root/(config["name"]+"-"+sha(question["id"].encode())[:24]+".json")).write_bytes(blob)
  return {"case_id":question["id"],"configuration":config["name"],"key":object_key,"sha256":sha(blob),"outcome":output["outcome"]}
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for result in pool.map(run_case,inputs):
   completed.append(result)
   print(json.dumps({"completed":len(completed),"total":len(inputs),"outcomes":dict(collections.Counter(r["outcome"] for r in completed))}),flush=True)
 seal={"protocol_sha256":sha(pathlib.Path(args.protocol).read_bytes()),"questions_sha256":sha(qbytes),
       "dataset_sha256":protocol["dataset_sha256"],"predictions":completed,"count":len(completed),
       "expected_count":len(inputs),"completed_at":time.time(),"elapsed_seconds":time.time()-started,
       "reference_scoring_started":False}
 if len(completed)!=len(inputs):raise ValueError("Incomplete prediction set")
 s.put_object(Bucket=bucket,Key=prefix+"/prediction-seal.json",Body=json.dumps(seal,indent=2).encode(),ContentType="application/json",IfNoneMatch="*")
 (root/"prediction-seal.json").write_text(json.dumps(seal,indent=2))
 print("PREDICTIONS_SEALED="+json.dumps({"count":len(completed),"elapsed_seconds":seal["elapsed_seconds"]}),flush=True)

if __name__=="__main__":main()
