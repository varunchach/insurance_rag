"""OCP-hosted evaluation console. Uses existing dependencies; never loads gold labels."""
import argparse,json,mimetypes,os,pathlib,secrets,threading,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from retrieval import MaaS,load_index,assemble_evidence,generate,agent_answer

STATIC=pathlib.Path(__file__).resolve().parents[1]/"frontend"
class ConsoleClient(MaaS):
 def post(self,path,body):
  if path=="chat/completions":
   body=dict(body,chat_template_kwargs={"enable_thinking":False})
   if "tools" not in body:body["response_format"]={"type":"json_object"}
  return super().post(path,body)

class Engine:
 def __init__(self,index,manifest,client,tokenizer):
  self.index,self.manifest,self.client,self.tokenizer=index,manifest,client,tokenizer
 def info(self):
  return {"document_id":self.manifest["document_id"],"document_version":self.manifest["document_version"],
   "chunks":len(self.index.records),"dimensions":self.manifest["dimensions"],
   "embedding_model":self.manifest["embedding_model"],"chat_model":self.client.chat_model,
   "scope_status":"unverified","release_state":"evaluation_only"}
 def query(self,data):
  if not isinstance(data,dict) or set(data)-{"question","mode","k","agent"}:raise ValueError("Unsupported request fields")
  question=data.get("question")
  if not isinstance(question,str) or not question.strip() or len(question)>4000:raise ValueError("Question must contain 1–4000 characters")
  mode=data.get("mode","hybrid");k=data.get("k",5);agent=data.get("agent",False)
  if mode not in ("vector","lexical","hybrid"):raise ValueError("Unsupported retrieval mode")
  if type(k)!=int or not 1<=k<=10:raise ValueError("Top-k must be 1–10")
  if type(agent)!=bool:raise ValueError("Agent must be boolean")
  if agent and mode!="hybrid":raise ValueError("Agent mode supports hybrid retrieval")
  filters={key:self.manifest[key] for key in ("document_id","document_version")}
  started=time.monotonic()
  if agent:
   answer=agent_answer(self.client,question,self.index,filters,self.tokenizer,k=k,max_rounds=2)
   return {"answer":answer,"evidence":[],"ranking":[],"mode":"agent","seconds":time.monotonic()-started,
    "notice":"The bounded agent response is shown; this interface does not expose its intermediate tool trace."}
  vector=self.client.embed([question],"query")[0]
  hits=self.index.search(question,vector,filters,k=k,candidate_k=30,mode=mode)
  evidence=assemble_evidence(hits,self.index.records,self.tokenizer,max_tokens=12000)
  answer=generate(self.client,question,evidence)
  ranking=[{"chunk_id":h["chunk_id"],"score":h["score"],"vector_score":h["vector_score"],
            "bm25_score":h["bm25_score"],"pages":h["record"].get("body_pages",[])} for h in hits]
  return {"answer":answer,"evidence":evidence,"ranking":ranking,"mode":mode,"seconds":time.monotonic()-started,
   "notice":"Context page metadata comes from stored index records and can underrepresent candidate expansion. Verify the evidence text."}

def create_server(engine,host="127.0.0.1",port=8080,token=None,base_path="/"):
 if not token or len(token)<24:raise ValueError("A console access token of at least 24 characters is required")
 if not base_path.startswith("/") or not base_path.endswith("/") or any(x in base_path for x in ("..","?","#")):raise ValueError("Invalid base path")
 slots=threading.BoundedSemaphore(2)
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,format,*args):pass
  def send(self,status,body,content_type="application/json"):
   payload=json.dumps(body,ensure_ascii=False).encode() if content_type=="application/json" else body
   self.send_response(status)
   for key,value in {"Content-Type":content_type,"Content-Length":str(len(payload)),"Cache-Control":"no-store",
     "X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer",
     "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'"}.items():self.send_header(key,value)
   self.end_headers();self.wfile.write(payload)
  def authorized(self):
   header=self.headers.get("Authorization","")
   return header.startswith("Bearer ") and secrets.compare_digest(header[7:],token)
  def route(self):
   path=urlsplit(self.path).path
   return "/"+path[len(base_path):] if path.startswith(base_path) else None
  def do_GET(self):
   path=self.route()
   if path=="/healthz":return self.send(200,{"status":"ready"})
   if path=="/api/info":
    if not self.authorized():return self.send(401,{"error":"Enter the console access token."})
    return self.send(200,engine.info())
   names={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}
   if path not in names:return self.send(404,{"error":"Not found"})
   file=STATIC/names[path]
   self.send(200,file.read_bytes(),mimetypes.guess_type(file.name)[0] or "text/plain")
  def do_POST(self):
   if self.route()!="/api/query":return self.send(404,{"error":"Not found"})
   if not self.authorized():return self.send(401,{"error":"Enter the console access token."})
   if self.headers.get("Content-Type","").split(";")[0]!="application/json":return self.send(415,{"error":"JSON required"})
   try:length=int(self.headers.get("Content-Length","0"))
   except ValueError:return self.send(400,{"error":"Invalid content length"})
   if not 0<length<=20000:return self.send(413,{"error":"Request size must be 1–20000 bytes"})
   if not slots.acquire(blocking=False):return self.send(429,{"error":"Two requests are active. Try again shortly."})
   try:
    data=json.loads(self.rfile.read(length));result=engine.query(data)
    self.send(200,result)
   except (ValueError,json.JSONDecodeError) as exc:self.send(400,{"error":str(exc)})
   except Exception:
    request_id=uuid.uuid4().hex
    print(json.dumps({"event":"query_failed","request_id":request_id}),flush=True)
    self.send(502,{"error":"The RAG request failed. No answer was substituted.","request_id":request_id})
   finally:slots.release()
 return ThreadingHTTPServer((host,port),Handler)

def main():
 import boto3
 from transformers import AutoTokenizer
 p=argparse.ArgumentParser();p.add_argument("--host",default="127.0.0.1");p.add_argument("--port",type=int,default=8080);args=p.parse_args()
 token=os.environ.get("RAG_CONSOLE_TOKEN")
 if not token or len(token)<24:raise ValueError("Set RAG_CONSOLE_TOKEN using an OCP Secret")
 s=boto3.client("s3",endpoint_url=os.environ["S3_ENDPOINT"],region_name="us-east-1")
 index,manifest=load_index(s,os.environ["S3_BUCKET"],os.environ["RAG_INDEX_PREFIX"])
 client=ConsoleClient(os.environ["MAAS_BASE_URL"],os.environ["MAAS_API_KEY"],manifest["embedding_model"],
  os.environ["RAG_CHAT_MODEL"],max_output_tokens=2048)
 if client.base!=manifest["endpoint"]:raise ValueError("Embedding endpoint does not match the index")
 tokenizer=AutoTokenizer.from_pretrained(os.environ["RAG_TOKENIZER_PATH"],local_files_only=True)
 server=create_server(Engine(index,manifest,client,tokenizer),args.host,args.port,token,os.environ.get("RAG_BASE_PATH","/"))
 print(json.dumps({"event":"console_ready","port":args.port}),flush=True)
 server.serve_forever()
if __name__=="__main__":main()
