import json,pathlib,sys,threading,unittest,urllib.request,urllib.error
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from console_server import Engine,create_server,ConsoleClient
class FakeEngine:
 def info(self):return {"document_id":"synthetic-doc"}
 def query(self,data):
  if data.get("question")=="fail":raise RuntimeError("sensitive upstream detail")
  return {"answer":{"answer":"synthetic answer"}}
class HTTPTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.server=create_server(FakeEngine(),port=0,token="x"*32,base_path="/test/")
  cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
  cls.base="http://127.0.0.1:"+str(cls.server.server_port)
 @classmethod
 def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
 def request(self,path,body=None,auth=True):
  headers={"Authorization":"Bearer "+"x"*32} if auth else {}
  if body is not None:headers["Content-Type"]="application/json"
  req=urllib.request.Request(self.base+path,data=body,headers=headers)
  try:
   with urllib.request.urlopen(req) as response:return response.status,response.read(),response.headers
  except urllib.error.HTTPError as e:return e.code,e.read(),e.headers
 def test_auth_blocks_document_metadata(self):
  status,body,_=self.request("/test/api/info",auth=False);self.assertEqual(status,401);self.assertNotIn(b"synthetic-doc",body)
 def test_authenticated_info(self):
  status,body,_=self.request("/test/api/info");self.assertEqual(status,200);self.assertEqual(json.loads(body)["document_id"],"synthetic-doc")
 def test_prefix_static_and_csp(self):
  status,body,headers=self.request("/test/");self.assertEqual(status,200);self.assertIn(b"./app.js",body);self.assertIn("script-src 'self'",headers["Content-Security-Policy"])
 def test_no_path_escape(self):
  for path in ["/test/../src/retrieval.py","/api/info","/test/%2e%2e/secrets"]:
   self.assertEqual(self.request(path)[0],404)
 def test_malformed_json(self):self.assertEqual(self.request("/test/api/query",b"{")[0],400)
 def test_upstream_error_redacted(self):
  status,body,_=self.request("/test/api/query",b'{"question":"fail"}');self.assertEqual(status,502);self.assertNotIn(b"sensitive",body);self.assertIn(b"request_id",body)
 def test_query_auth(self):self.assertEqual(self.request("/test/api/query",b'{}',auth=False)[0],401)
class FakeClient:
 chat_model="synthetic-model"
 def embed(self,texts,kind):return [[1.,0.]]
class FakeIndex:
 records=[]
 def search(self,*args,**kwargs):self.received=kwargs;return []
class EngineTests(unittest.TestCase):
 def setUp(self):
  self.index=FakeIndex();self.engine=Engine(self.index,{"document_id":"doc","document_version":"version","dimensions":2,"embedding_model":"test"},FakeClient(),None)
 def test_client_cannot_override_scope(self):
  with self.assertRaises(ValueError):self.engine.query({"question":"test","filters":{"document_id":"other"}})
 def test_invalid_topk_types(self):
  for value in [True,0,11,"5"]:
   with self.assertRaises(ValueError):self.engine.query({"question":"test","k":value})
 def test_no_evidence_abstains_without_chat(self):
  result=self.engine.query({"question":"test","mode":"lexical","k":3})
  self.assertEqual(result["answer"]["status"],"insufficient_evidence")
  self.assertEqual(self.index.received["k"],3)
 def test_agent_has_explicit_trace_limit(self):
  with patch("console_server.agent_answer",return_value={"answer":"test"}) as call:
   result=self.engine.query({"question":"test","agent":True})
   self.assertEqual(result["evidence"],[]);self.assertIn("does not expose",result["notice"])
   self.assertEqual(call.call_args.kwargs["max_rounds"],2)
 def test_agent_rejects_unsupported_mode(self):
  with self.assertRaises(ValueError):self.engine.query({"question":"test","agent":True,"mode":"vector"})
 def test_token_required(self):
  with self.assertRaises(ValueError):create_server(FakeEngine(),token="short")
if __name__=="__main__":unittest.main()
