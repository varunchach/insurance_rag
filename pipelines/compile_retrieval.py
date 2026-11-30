import json,pathlib,hashlib
from kfp import dsl,compiler
import yaml
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--output-dir',required=True)
args=parser.parse_args()
out=pathlib.Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
root=pathlib.Path(__file__).resolve().parents[1]
modules={name:(root/'src'/name).read_text() for name in ('retrieval.py','retrieval_pipeline.py','preservation.py','tracking.py')}
encoded=json.dumps(modules)
sha=hashlib.sha256(encoded.encode()).hexdigest()
bootstrap="""import sys,pathlib,json,hashlib,runpy,os
payload=PAYLOAD
assert hashlib.sha256(payload.encode()).hexdigest()==HASH
os.environ["RAG_CODE_SHA256"]=HASH
root=pathlib.Path('/tmp/retrieval-runtime');root.mkdir(exist_ok=True)
for name,code in json.loads(payload).items():(root/name).write_text(code)
sys.path.insert(0,str(root))
sys.argv[0]=str(root/'retrieval_pipeline.py')
runpy.run_path(sys.argv[0],run_name='__main__')
""".replace("PAYLOAD",repr(encoded)).replace("HASH",repr(sha))
image='image-registry.openshift-image-registry.svc:5000/rag-ingestion/rag-docling-runtime@sha256:ec0f1029b7289dc71a4361757d90cbe18aeb478e66b2fb2f6099c0a6715dab0c'
@dsl.container_component
def build_index(bucket:str,source_prefix:str,output_prefix:str,embedding_model:str,chat_model:str,gold_key:str,storage_endpoint:str,maas_base_url:str,tracking_uri:str):
 return dsl.ContainerSpec(image=image,command=['python','-u','-c',bootstrap],
 args=['--storage-endpoint',storage_endpoint,'--maas-base-url',maas_base_url,'--bucket',bucket,'--source-prefix',source_prefix,'--output-prefix',output_prefix,
       '--embedding-model',embedding_model,'--chat-model',chat_model,
       '--tracking-uri',tracking_uri,'--pipeline-run-id',dsl.PIPELINE_JOB_ID_PLACEHOLDER,'--gold-key',gold_key,'--tokenizer-path','/opt/rag/models/tokenizer','--evaluation-only'])
@dsl.pipeline(name='rag-hybrid-retrieval')
def pipeline(bucket:str,source_prefix:str,output_prefix:str,embedding_model:str,chat_model:str,
             storage_endpoint:str,maas_base_url:str,tracking_uri:str,gold_key:str=''):
 task=build_index(bucket=bucket,source_prefix=source_prefix,output_prefix=output_prefix,
                  embedding_model=embedding_model,chat_model=chat_model,gold_key=gold_key,storage_endpoint=storage_endpoint,maas_base_url=maas_base_url,tracking_uri=tracking_uri)
 task.set_caching_options(False)
 task.set_cpu_request('500m').set_cpu_limit('2').set_memory_request('1Gi').set_memory_limit('4Gi')
target=out/'retrieval.yaml'
compiler.Compiler().compile(pipeline_func=pipeline,package_path=str(target))
documents=list(yaml.safe_load_all(target.read_text()))
print('COMPILED_DOCS='+str(len(documents)))
version={'apiVersion':'pipelines.kubeflow.org/v2beta1','kind':'PipelineVersion',
'metadata':{'name':'rag-hybrid-retrieval-v3','namespace':'rag-ingestion'},
'spec':{'pipelineName':'rag-hybrid-retrieval','displayName':'Evaluation-only embedding and hybrid retrieval',
        'pipelineSpec':documents[0]}}
executor=next(iter(documents[0]['deploymentSpec']['executors']))
version['spec']['platformSpec']={'platforms':{'kubernetes':{'deploymentSpec':{'executors':{
executor:{'secretAsEnv':[
{'secretName':'rag-sample-storage','keyToEnv':[{'secretKey':'accesskey','envVar':'AWS_ACCESS_KEY_ID'},{'secretKey':'secretkey','envVar':'AWS_SECRET_ACCESS_KEY'}]},
{'secretName':'rag-maas-api','keyToEnv':[{'secretKey':'api-key','envVar':'MAAS_API_KEY'}]}]}}}}}}
(out/'version.json').write_text(json.dumps(version))
print('CODE_SHA256='+sha)
