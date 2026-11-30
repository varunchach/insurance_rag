"""Compile the managed answer-contract evaluation pipeline; credentials are Secret refs."""
import argparse,hashlib,json,pathlib
from kfp import dsl,compiler
import yaml
parser=argparse.ArgumentParser()
parser.add_argument("--output-dir",required=True)
args=parser.parse_args()
out=pathlib.Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
root=pathlib.Path(__file__).resolve().parents[1]
payload=json.dumps({name:(root/"src"/name).read_text() for name in ("retrieval.py","preservation.py","answer_evaluation.py","tracking.py")})
sha=hashlib.sha256(payload.encode()).hexdigest()
bootstrap="""import pathlib,sys,json,hashlib,runpy,os
payload=PAYLOAD
assert hashlib.sha256(payload.encode()).hexdigest()==HASH
os.environ["RAG_CODE_SHA256"]=HASH
root=pathlib.Path('/tmp/answer-runtime');root.mkdir(exist_ok=True)
for name,code in json.loads(payload).items():(root/name).write_text(code)
sys.path.insert(0,str(root));sys.argv[0]=str(root/'answer_evaluation.py')
runpy.run_path(sys.argv[0],run_name='__main__')
""".replace("PAYLOAD",repr(payload)).replace("HASH",repr(sha))
image="image-registry.openshift-image-registry.svc:5000/rag-ingestion/rag-docling-runtime@sha256:ec0f1029b7289dc71a4361757d90cbe18aeb478e66b2fb2f6099c0a6715dab0c"
@dsl.container_component
def evaluate_answers(bucket:str,index_prefix:str,output_prefix:str,gold_key:str,storage_endpoint:str,
                     maas_base_url:str,embedding_model:str,chat_model:str,tracking_uri:str,top_k:int,document_probe_limit:int):
 return dsl.ContainerSpec(image=image,command=["python","-u","-c",bootstrap],
 args=["--bucket",bucket,"--index-prefix",index_prefix,"--output-prefix",output_prefix,
       "--gold-key",gold_key,"--storage-endpoint",storage_endpoint,"--maas-base-url",maas_base_url,
       "--embedding-model",embedding_model,"--chat-model",chat_model,
       "--tracking-uri",tracking_uri,"--pipeline-run-id",dsl.PIPELINE_JOB_ID_PLACEHOLDER,
       "--max-document-probes",document_probe_limit,"--tokenizer-path","/opt/rag/models/tokenizer","--top-k",top_k])
@dsl.pipeline(name="rag-answer-validation")
def pipeline(bucket:str,index_prefix:str,output_prefix:str,gold_key:str,storage_endpoint:str,
             maas_base_url:str,embedding_model:str,chat_model:str,tracking_uri:str,top_k:int=10,document_probe_limit:int=10):
 task=evaluate_answers(bucket=bucket,index_prefix=index_prefix,output_prefix=output_prefix,gold_key=gold_key,
                       storage_endpoint=storage_endpoint,maas_base_url=maas_base_url,
                       embedding_model=embedding_model,chat_model=chat_model,tracking_uri=tracking_uri,top_k=top_k,document_probe_limit=document_probe_limit)
 task.set_caching_options(False)
 task.set_cpu_request("500m").set_cpu_limit("2").set_memory_request("1Gi").set_memory_limit("4Gi")
compiler.Compiler().compile(pipeline_func=pipeline,package_path=str(out/"answer.yaml"))
spec=yaml.safe_load((out/"answer.yaml").read_text())
executor=next(iter(spec["deploymentSpec"]["executors"]))
platform={"platforms":{"kubernetes":{"deploymentSpec":{"executors":{executor:{"secretAsEnv":[
 {"secretName":"rag-sample-storage","keyToEnv":[{"secretKey":"accesskey","envVar":"AWS_ACCESS_KEY_ID"},{"secretKey":"secretkey","envVar":"AWS_SECRET_ACCESS_KEY"}]},
 {"secretName":"rag-maas-api","keyToEnv":[{"secretKey":"api-key","envVar":"MAAS_API_KEY"}]},
 {"secretName":"rag-maas-chat","keyToEnv":[{"secretKey":"api-key","envVar":"MAAS_CHAT_API_KEY"}]}]}}}}}}
version={"apiVersion":"pipelines.kubeflow.org/v2beta1","kind":"PipelineVersion",
         "metadata":{"name":"rag-answer-validation-v2","namespace":"rag-ingestion"},
         "spec":{"pipelineName":"rag-answer-validation","displayName":"Qwen answer and agent contract validation",
                 "pipelineSpec":spec,"platformSpec":platform}}
(out/"answer-version.json").write_text(json.dumps(version))
print("ANSWER_PIPELINE_CODE_SHA256="+sha)
