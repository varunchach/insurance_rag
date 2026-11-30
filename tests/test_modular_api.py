import pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import test_console as baseline
FakeEngine=baseline.FakeEngine
from insurance_rag.api.server import create_server
import threading
class ModularHTTPTests(baseline.HTTPTests):
 @classmethod
 def setUpClass(cls):
  cls.server=create_server(FakeEngine(),port=0,token="x"*32,base_path="/test/")
  cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
  cls.base="http://127.0.0.1:"+str(cls.server.server_port)
