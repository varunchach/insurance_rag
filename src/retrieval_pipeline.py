"""Build and evaluate a MinIO-backed exact-search index inside a managed pipeline."""
import argparse,io,json,os,pathlib,sys,time
import boto3
import numpy as np
from transformers import AutoTokenizer
from retrieval import MaaS,HybridIndex,prepare_records,digest,assemble_evidence

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--storage-endpoint",required=True);p.add_argument("--maas-base-url",required=True)
    p.add_argument("--bucket",required=True);p.add_argument("--source-prefix",required=True)
    p.add_argument("--output-prefix",required=True);p.add_argument("--embedding-model",required=True)
    p.add_argument("--chat-model",required=True);p.add_argument("--gold-key")
    p.add_argument("--tracking-uri",default="");p.add_argument("--pipeline-run-id",default="")
    p.add_argument("--strategy",default="hybrid_512");p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--tokenizer-path",required=True)
    p.add_argument("--evaluation-only",action="store_true",required=True)
    args=p.parse_args()
    if not 1<=args.batch_size<=32:raise ValueError("Invalid batch size")
    s3=boto3.client("s3",endpoint_url=args.storage_endpoint,region_name="us-east-1")
    keys=[o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=args.bucket,Prefix=args.source_prefix.rstrip("/")+"/") for o in page.get("Contents",[])]
    def get(suffix):
        found=[key for key in keys if key.endswith("/"+suffix)]
        if len(found)!=1:raise ValueError("Missing or ambiguous input artifact: "+suffix)
        return s3.get_object(Bucket=args.bucket,Key=found[0])["Body"].read()
    raw=get("chunks/"+args.strategy+".json")
    manifest=json.loads(get("chunks/manifest.json"));report=json.loads(get("report/ingestion-report.json"))
    records=prepare_records(json.loads(raw),manifest,report,raw,args.strategy)
    client=MaaS(args.maas_base_url,os.environ["MAAS_API_KEY"],args.embedding_model,args.chat_model)
    identity={"chunks_sha256":digest(raw),"embedding_model":args.embedding_model,
              "endpoint":client.base,"document_prefix":"search_document: ","normalization":"l2",
              "document_id":manifest["document_id"],"document_version":report["document_version"],
              "source_sha256":manifest["source_sha256"],"release_state":"evaluation_only",
              "embedding_server_revision":"not_advertised","schema_version":1}
    run_hash=digest(json.dumps(identity,sort_keys=True))[:24]
    prefix=args.output_prefix.rstrip("/")+"/"+run_hash
    arrays=[];started=time.time()
    for start in range(0,len(records),args.batch_size):
        texts=[r["contextualized_text"] for r in records[start:start+args.batch_size]]
        cache_hash=digest(json.dumps({"identity":identity,"texts":texts},sort_keys=True))
        cache_key=args.output_prefix.rstrip("/")+"/embedding-cache/"+cache_hash+".json"
        try:
            cached=json.loads(s3.get_object(Bucket=args.bucket,Key=cache_key)["Body"].read())
            if cached["input_hash"]!=cache_hash:raise ValueError("Cache identity mismatch")
            vectors=np.asarray(cached["vectors"],dtype=np.float32)
        except s3.exceptions.NoSuchKey:
            vectors=client.embed(texts,"document")
            s3.put_object(Bucket=args.bucket,Key=cache_key,Body=json.dumps({"input_hash":cache_hash,"vectors":vectors.tolist()}).encode(),ContentType="application/json")
        if len(vectors)!=len(texts):raise ValueError("Cached embedding row count mismatch")
        arrays.append(vectors)
        print(json.dumps({"embedded_chunks":min(start+args.batch_size,len(records)),"total":len(records)}),flush=True)
    vectors=np.concatenate(arrays);index=HybridIndex(records,vectors)
    identity.update(dimensions=int(vectors.shape[1]),chunks=len(records),elapsed_seconds=round(time.time()-started,2),
                    token_limit_validation="Conservative 8000 UTF-8 byte cap, no truncation; deployed tokenizer not verified")
    buf=io.BytesIO();np.save(buf,index.vectors,allow_pickle=False)
    payloads={"vectors.npy":buf.getvalue(),"records.json":json.dumps(records,ensure_ascii=False).encode()}
    identity["files_sha256"]={name:digest(value) for name,value in payloads.items()}
    for name,value in payloads.items():s3.put_object(Bucket=args.bucket,Key=prefix+"/"+name,Body=value)
    # Readback checks verify stored vectors and row-aligned metadata.
    for name,expected in identity["files_sha256"].items():
        assert digest(s3.get_object(Bucket=args.bucket,Key=prefix+"/"+name)["Body"].read())==expected
    reloaded=np.load(io.BytesIO(s3.get_object(Bucket=args.bucket,Key=prefix+"/vectors.npy")["Body"].read()),allow_pickle=False)
    assert np.allclose(reloaded,index.vectors)
    result={"index":identity,"index_prefix":prefix,"storage_readback":True,"evaluation":None}
    if args.gold_key:
        gold=json.loads(s3.get_object(Bucket=args.bucket,Key=args.gold_key)["Body"].read())
        if gold["source_sha256"]!=manifest["source_sha256"]:raise ValueError("Fixture source mismatch")
        elements=json.loads(get("preserved/elements.json"));by_ref={e["ref"]:e for e in elements}
        tokenizer=AutoTokenizer.from_pretrained(args.tokenizer_path,local_files_only=True)
        filters={"document_id":manifest["document_id"],"document_version":report["document_version"]}
        queries=[c["description"] for c in gold["evidence_dependencies"]]
        qvectors=client.embed(queries,"query")
        def norm(s):return " ".join(s.casefold().split())
        scores=[]
        for case,q in zip(gold["evidence_dependencies"],qvectors):
            for mode in ("vector","lexical","hybrid"):
                for k in (3,5,10):
                    hits=index.search(case["description"],q,filters,k=k,mode=mode)
                    selected=[h["record"] for h in hits]
                    # Page-bound anchors are probes, not relevance judgments or answer labels.
                    def covered(anchor,expanded):
                        for record in selected:
                            refs=list(record["element_refs"])
                            if expanded:refs+=record.get("parent_expansion_refs",[])+record.get("context_refs",[])
                            page_ok=any(anchor["page"] in [p["page_no"] for p in by_ref[r]["provenance"]] for r in refs if r in by_ref)
                            text=record.get("expanded_text","") if expanded else record["contextualized_text"]
                            if page_ok and norm(anchor["text"]) in norm(text):return True
                        return False
                    direct=sum(covered(a,False) for a in case["anchors"])
                    expanded=sum(covered(a,True) or covered(a,False) for a in case["anchors"])
                    try:
                        assemble_evidence(hits,records,tokenizer,max_tokens=12000);context_ok=True
                    except ValueError:context_ok=False
                    scores.append({"case_id":case["id"],"mode":mode,"k":k,"anchors":len(case["anchors"]),
                                   "direct_anchors":direct,"expanded_anchors":expanded,"context_budget_pass":context_ok})
        aggregates=[]
        for mode in ("vector","lexical","hybrid"):
            for k in (3,5,10):
                subset=[x for x in scores if x["mode"]==mode and x["k"]==k]
                aggregates.append({"mode":mode,"k":k,"cases":len(subset),
                    "complete_direct":sum(x["direct_anchors"]==x["anchors"] for x in subset),
                    "complete_expanded":sum(x["expanded_anchors"]==x["anchors"] for x in subset),
                    "context_budget_pass":sum(x["context_budget_pass"] for x in subset)})
        result["evaluation"]={"kind":"existing evidence-description probes; not held-out natural-language QA",
                              "aggregates":aggregates,"cases":scores}
    s3.put_object(Bucket=args.bucket,Key=prefix+"/manifest.json",Body=json.dumps(identity,indent=2).encode(),ContentType="application/json")
    s3.put_object(Bucket=args.bucket,Key=args.output_prefix.rstrip("/")+"/latest-evaluation.json",Body=json.dumps(result,indent=2).encode(),ContentType="application/json")
    if args.tracking_uri:
        from tracking import log_retrieval
        logged=log_retrieval(args.tracking_uri,result,args.pipeline_run_id,os.environ.get("RAG_CODE_SHA256",""))
        print("MLFLOW_RUNS="+json.dumps(logged),flush=True)
    print("RETRIEVAL_RESULT="+json.dumps({k:v for k,v in result.items() if k!="evaluation"}),flush=True)
    if result["evaluation"]:print("RETRIEVAL_METRICS="+json.dumps(result["evaluation"]["aggregates"]),flush=True)

if __name__=="__main__":main()
