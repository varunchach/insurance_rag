"""Actual pinned RAGAS scoring after prediction sealing; never used for generation."""
import os
os.environ["RAGAS_DO_NOT_TRACK"]="true"
os.environ["LANGSMITH_TRACING"]="false"
os.environ["LANGCHAIN_TRACING_V2"]="false"
import argparse,asyncio,collections,contextvars,hashlib,importlib.metadata,json,math,pathlib,time,uuid
import boto3,httpx,instructor
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness,ContextRecall,FactualCorrectness
from heldout_score import verify_seal

CASE=contextvars.ContextVar("case",default="synthetic")
def sha(data):return hashlib.sha256(data).hexdigest()

async def main():
 p=argparse.ArgumentParser()
 p.add_argument("--root",required=True);p.add_argument("--synthetic-only",action="store_true")
 args=p.parse_args();root=pathlib.Path(args.root);out=root/"ragas";out.mkdir(exist_ok=True)
 traces=out/"traces";traces.mkdir(exist_ok=True)
 async def request_hook(request):
  key=uuid.uuid4().hex;request.extensions["rag_trace_id"]=key
  payload=await request.aread()
  (traces/(key+"-request.json")).write_text(json.dumps({"case":CASE.get(),"timestamp":time.time(),"body":json.loads(payload)},ensure_ascii=False))
 async def response_hook(response):
  payload=await response.aread();key=response.request.extensions.get("rag_trace_id",uuid.uuid4().hex)
  try:body=json.loads(payload)
  except Exception:body={"unparsed_response_sha256":sha(payload)}
  (traces/(key+"-response.json")).write_text(json.dumps({"case":CASE.get(),"timestamp":time.time(),"status":response.status_code,"body":body},ensure_ascii=False))
 client=AsyncOpenAI(base_url=os.environ["MAAS_BASE_URL"],api_key=os.environ["MAAS_CHAT_API_KEY"],
    max_retries=1,timeout=120,http_client=httpx.AsyncClient(timeout=120,event_hooks={"request":[request_hook],"response":[response_hook]}))
 llm=llm_factory("qwen38-27b",client=client,mode=instructor.Mode.JSON,temperature=0,max_tokens=4096,
                  extra_body={"chat_template_kwargs":{"enable_thinking":False}})
 metrics={"faithfulness":Faithfulness(llm=llm),"context_recall":ContextRecall(llm=llm),
          "factual_correctness":FactualCorrectness(llm=llm,mode="f1",atomicity="high",coverage="high")}
 async def metric_score(name,question,response,reference,contexts):
  started=time.time()
  kwargs={"user_input":question,"response":response,"retrieved_contexts":contexts} if name=="faithfulness" else (
         {"user_input":question,"reference":reference,"retrieved_contexts":contexts} if name=="context_recall" else {"response":response,"reference":reference})
  try:
   result=await asyncio.wait_for(metrics[name].ascore(**kwargs),timeout=360)
   value=float(result.value)
   if not math.isfinite(value) or not 0<=value<=1:raise ValueError("Non-finite or out-of-range score")
   return {"value":value,"status":"ok","seconds":time.time()-started}
  except Exception as exc:return {"value":None,"status":"error","error_type":type(exc).__name__,"seconds":time.time()-started}
 if args.synthetic_only:
  results=[]
  for label,answer,context in [("supported","The waiting period is 17 days.","The waiting period is 17 days."),
                               ("contradicted","The waiting period is 99 days.","The waiting period is 99 days.")]:
   row={"label":label,"metrics":{}}
   for name in metrics:
    # Wrong response for faithfulness/factual correctness; wrong context for context recall.
    actual_context=["The waiting period is 17 days."] if name!="context_recall" else [context]
    CASE.set("synthetic-"+label+"-"+name)
    row["metrics"][name]=await metric_score(name,"What is the waiting period?",answer,"The waiting period is 17 days.",actual_context)
   results.append(row);print("RAGAS_SYNTHETIC="+json.dumps(row),flush=True)
  (out/"synthetic.json").write_text(json.dumps(results,indent=2))
  await client.close();return
 protocol=json.loads((root/"protocol.json").read_text());prefix=protocol["storage_prefix"];bucket="rag-artifacts"
 s=boto3.client("s3",endpoint_url=os.environ["S3_ENDPOINT"],region_name="us-east-1")
 s.head_object(Bucket=bucket,Key=prefix+"/prediction-seal.json")
 reference_bytes=(root/"sealed/dataset.json").read_bytes()
 seal,predictions=verify_seal(s,bucket,prefix,protocol,reference_bytes)
 refs={r["id"]:r for r in json.loads(reference_bytes)["items"]}
 settings={"ragas_version":importlib.metadata.version("ragas"),"judge_model":"qwen38-27b",
  "generator_judge_independent":False,"factual_correctness":{"mode":"f1","atomicity":"high","coverage":"high"},
  "temperature":0,"max_tokens":4096,"thinking":False,"per_metric_timeout_seconds":360}
 (out/"settings.json").write_text(json.dumps(settings,indent=2))
 s.put_object(Bucket=bucket,Key=prefix+"/ragas/settings.json",Body=json.dumps(settings).encode(),ContentType="application/json",IfNoneMatch="*")
 semaphore=asyncio.Semaphore(2);results=[]
 async def one(prediction):
  async with semaphore:
   key=prediction["configuration"]["name"]+"-"+prediction["case_id"]
   reference=refs[prediction["case_id"]];response=prediction.get("answer",{}).get("answer","")
   row={"case_id":prediction["case_id"],"configuration":prediction["configuration"]["name"],"metrics":{}}
   for name in metrics:
    CASE.set(key+"-"+name)
    if name!="context_recall" and (prediction["outcome"]!="valid" or not response.strip()):
     row["metrics"][name]={"value":None,"status":"not_scored_no_valid_nonempty_answer"};continue
    row["metrics"][name]=await metric_score(name,prediction["question"],response,reference["gold_answer"],[e["text"] for e in prediction["evidence"]])
   blob=json.dumps(row,sort_keys=True).encode();name=prediction["configuration"]["name"]+"/"+sha(prediction["case_id"].encode())[:24]+".json"
   s.put_object(Bucket=bucket,Key=prefix+"/ragas/results/"+name,Body=blob,ContentType="application/json",IfNoneMatch="*")
   (out/(name.replace("/","-"))).write_bytes(blob)
   results.append(row)
   print(json.dumps({"ragas_completed":len(results),"total":len(predictions),
                     "metric_statuses":dict(collections.Counter(m["status"] for r in results for m in r["metrics"].values()))}),flush=True)
 await asyncio.gather(*(one(pred) for pred in predictions))
 (out/"results.json").write_text(json.dumps(results,indent=2))
 s.put_object(Bucket=bucket,Key=prefix+"/ragas/results.json",Body=(out/"results.json").read_bytes(),ContentType="application/json",IfNoneMatch="*")
 for file in traces.iterdir():s.upload_file(str(file),bucket,prefix+"/ragas/traces/"+file.name)
 await client.close()
 print("RAGAS_COMPLETE="+str(len(results)),flush=True)
if __name__=="__main__":asyncio.run(main())
