import json,unittest
from unittest.mock import patch
from tracking import Tracking,log_answers

class TrackingTests(unittest.TestCase):
 def test_https_required(self):
  with self.assertRaises(ValueError):Tracking("http://invalid","test","synthetic")
 def test_nonfinite_metric_rejected(self):
  tracker=Tracking("https://example.test","test","synthetic")
  with self.assertRaises(ValueError):tracker.log("bad",{"metric":float("nan")})
 def test_logging_preserves_failure(self):
  tracker=Tracking("https://example.test","test","synthetic");calls=[]
  def request(path,body=None,method=None):
   calls.append((path,body))
   if "get-by-name" in path:return {"experiment":{"experiment_id":"1"}}
   if path.endswith("/create"):return {"run":{"info":{"run_id":"r1"}}}
   return {}
  tracker.request=request
  result=tracker.log("failed",{"passed":0},{"model":"test"},{"rag.stage":"test"},status="FAILED")
  self.assertEqual(result["run_id"],"r1")
  self.assertEqual(calls[-1][1]["status"],"FAILED")
  metrics=next(body["metrics"] for path,body in calls if path.endswith("log-batch"))
  self.assertEqual(metrics[0]["value"],0.)
 def test_workspace_header(self):
  tracker=Tracking("https://example.test","project","synthetic-token")
  class Response:
   def __enter__(self):return self
   def __exit__(self,*args):pass
   def read(self):return b"{}"
  with patch("urllib.request.urlopen",return_value=Response()) as send:
   tracker.request("/api/test",{"x":1})
   request=send.call_args.args[0]
   headers={k.lower():v for k,v in request.header_items()}
   self.assertEqual(headers["x-mlflow-workspace"],"project")
   self.assertEqual(headers["authorization"],"Bearer synthetic-token")
   self.assertEqual(json.loads(request.data),{"x":1})
 def test_unexpected_artifact_storage_rejected(self):
  tracker=Tracking("https://example.test","test","synthetic")
  tracker.request=lambda *args:{"run":{"info":{"artifact_uri":"file:///tmp/artifacts"}}}
  with self.assertRaises(ValueError):tracker.artifact("r1","report.json",{})
 def test_answer_failure_not_hidden(self):
  summary={"synthetic_probes":4,"synthetic_passed":4,"document_probes":10,
           "document_schema_and_citation_passed":1,"document_status_counts":{"error":9,"insufficient_evidence":1},
           "chat_model":"chat","embedding_model":"embed"}
  with patch("tracking.Tracking") as cls:
   cls.return_value.log.return_value={"run_id":"r1"}
   log_answers("https://example.test",summary)
   self.assertEqual(cls.return_value.log.call_args.kwargs["status"],"FAILED")
