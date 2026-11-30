"""HTTP transport for the LangGraph application service."""
import argparse,json,mimetypes,os,pathlib,secrets,threading,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from insurance_rag.domain.models import GraphExecutionError
from insurance_rag.application.factory import create_application
from insurance_rag.config import Settings
STATIC=pathlib.Path(__file__).resolve().parents[3]/"frontend"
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
   except GraphExecutionError as exc:self.send(502,{"error":str(exc),"stage":exc.error["stage"],"trace":exc.trace})
   except (ValueError,json.JSONDecodeError) as exc:self.send(400,{"error":str(exc)})
   except Exception:
    request_id=uuid.uuid4().hex
    print(json.dumps({"event":"query_failed","request_id":request_id}),flush=True)
    self.send(502,{"error":"The RAG request failed. No answer was substituted.","request_id":request_id})
   finally:slots.release()
 return ThreadingHTTPServer((host,port),Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8888)
    args = parser.parse_args()
    settings = Settings.from_env()
    application = create_application(settings)
    server = create_server(application, args.host, args.port, settings.console_token, settings.base_path)
    print(json.dumps({"event": "langgraph_console_ready", "port": args.port}), flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()
