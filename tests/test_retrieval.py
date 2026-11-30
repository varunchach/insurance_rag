import unittest,json
import numpy as np
from retrieval import HybridIndex,MaaS,normalize,validate_filters,validate_answer,prepare_records,digest,search_documents

def records():
 return [{"id":"a","contextualized_text":"alpha premium amount","document_id":"one","document_version":"v1","source_sha256":"hash1","body_pages":[1]},
         {"id":"b","contextualized_text":"beta exclusions waiting period","document_id":"two","document_version":"v1","source_sha256":"hash2","body_pages":[2]},
         {"id":"c","contextualized_text":"alpha premium renewal","document_id":"one","document_version":"v2","source_sha256":"hash3","body_pages":[3]}]

class RetrievalTests(unittest.TestCase):
 def setUp(self):self.index=HybridIndex(records(),[[1,0],[0,1],[1,1]])
 def test_filters_both_paths(self):
  for mode in ("vector","lexical","hybrid"):
   hits=self.index.search("alpha",[1,0],{"document_id":"one","document_version":"v1"},mode=mode)
   self.assertEqual([h["chunk_id"] for h in hits],["a"])
 def test_missing_filter_no_fallback(self):
  self.assertEqual(self.index.search("alpha",[1,0],{"document_id":"missing"}),[])
 def test_pages_filter(self):
  hits=self.index.search("premium",[1,0],{"pages":[3]});self.assertEqual(hits[0]["chunk_id"],"c")
 def test_unverified_filter_rejected(self):
  with self.assertRaises(ValueError):validate_filters({"product":"alpha"})
 def test_invalid_pages(self):
  for value in ([],[0],["1"],[True]):
   with self.assertRaises(ValueError):validate_filters({"pages":value})
 def test_dimension_mismatch(self):
  with self.assertRaises(ValueError):self.index.search("alpha",[1,0,0],{})
 def test_invalid_vectors(self):
  for matrix in ([[0,0]],[[float("nan"),1]],[[float("inf"),0]]):
   with self.assertRaises(ValueError):normalize(matrix)
 def test_duplicate_ids(self):
  with self.assertRaises(ValueError):HybridIndex([records()[0]]*2,[[1,0],[1,0]])
 def test_unknown_citation(self):
  with self.assertRaises(ValueError):validate_answer({"status":"answered","answer":"x","uncertainties":[],"citations":["fake"]},[{"chunk_id":"a"}])
 def test_uncited_answer(self):
  with self.assertRaises(ValueError):validate_answer({"status":"answered","answer":"x","uncertainties":[],"citations":[]},[{"chunk_id":"a"}])
 def test_valid_citation_not_semantic_proof(self):
  x=validate_answer({"status":"answered","answer":"x","uncertainties":[],"citations":["a"]},[{"chunk_id":"a"}])
  self.assertFalse(x["semantic_grounding_verified"])
 def test_task_prefix_and_response_order(self):
  client=MaaS("https://example.test","secret","embed","chat")
  bodies=[]
  def post(path,body):
   bodies.append(body);return {"data":[{"index":1,"embedding":[0,2]},{"index":0,"embedding":[2,0]}]}
  client.post=post
  np.testing.assert_allclose(client.embed(["a","b"],"document"),[[1,0],[0,1]])
  self.assertEqual(bodies[0]["input"],["search_document: a","search_document: b"])
 def test_no_input_truncation(self):
  client=MaaS("https://example.test","secret","embed","chat",max_input_bytes=20)
  with self.assertRaises(ValueError):client.embed(["x"*50],"query")
 def test_bad_response_indices(self):
  client=MaaS("https://example.test","secret","embed","chat")
  client.post=lambda *args:{"data":[{"index":2,"embedding":[1,0]}]}
  with self.assertRaises(ValueError):client.embed(["a"],"query")
 def test_hash_and_quality_gate(self):
  chunk=dict(records()[0],fits_budget=True,provenance_resolved=True)
  raw=json.dumps([chunk]).encode()
  manifest={"files_sha256":{"x.json":digest(raw)},"document_id":"one","source_sha256":"hash1"}
  report={"coverage_contract_version":2,"structural_contracts":{"passed":True},"document_id":"one","source_sha256":"hash1","document_version":"v1"}
  self.assertEqual(prepare_records([chunk],manifest,report,raw,"x")[0]["index_release_state"],"evaluation_only")
  with self.assertRaises(ValueError):prepare_records([chunk],manifest,report,b"tampered","x")
  report["structural_contracts"]["passed"]=False
  with self.assertRaises(ValueError):prepare_records([chunk],manifest,report,raw,"x")
 def test_server_scope_required(self):
  with self.assertRaises(ValueError):search_documents("alpha",self.index,None,{},None)
 def test_empty_scope_avoids_api(self):
  self.assertEqual(search_documents("alpha",self.index,None,{"document_id":"missing","document_version":"v1"},None),[])

if __name__=="__main__":unittest.main()

class AgentTests(unittest.TestCase):
 def test_model_cannot_change_filters(self):
  from retrieval import agent_answer
  class Client:
   chat_model="test";max_output_tokens=4096
   def post(self,*args):
    return {"choices":[{"message":{"tool_calls":[{"id":"call1","function":{"name":"search_documents","arguments":json.dumps({"query":"alpha","filters":{"document_id":"two"}})}}]}}]}
  with self.assertRaises(ValueError):
   agent_answer(Client(),"question",None,{"document_id":"one","document_version":"v1"},None)
 def test_agent_uses_server_scope(self):
  from retrieval import agent_answer
  from unittest.mock import patch
  class Tokenizer:
   def encode(self,text,**kwargs):return text.split()
  class Client:
   chat_model="test";max_output_tokens=4096;step=0
   def post(self,*args):
    self.step+=1
    if self.step==1:return {"choices":[{"message":{"tool_calls":[{"id":"call1","function":{"name":"search_documents","arguments":'{"query":"alpha"}'}}]}}]}
    return {"choices":[{"message":{"content":json.dumps({"status":"answered","answer":"alpha","citations":["a"],"uncertainties":[]})}}]}
  filters={"document_id":"one","document_version":"v1"}
  with patch("retrieval.search_documents",return_value=[{"chunk_id":"a","text":"alpha"}]) as search:
   result=agent_answer(Client(),"question",None,filters,Tokenizer())
   self.assertEqual(search.call_args.args[3],filters);self.assertEqual(result["citations"],["a"])
 def test_unknown_tool(self):
  from retrieval import agent_answer
  class Client:
   chat_model="test";max_output_tokens=4096
   def post(self,*args):return {"choices":[{"message":{"tool_calls":[{"function":{"name":"execute_code","arguments":"{}"}}]}}]}
  with self.assertRaises(ValueError):agent_answer(Client(),"q",None,{"document_id":"one","document_version":"v1"},None)
 def test_missing_mandatory_context(self):
  from retrieval import assemble_evidence
  record=dict(records()[0],required_context_chunk_ids=["missing"])
  with self.assertRaises(ValueError):assemble_evidence([{"record":record}],[record],None)
 def test_cross_document_context(self):
  from retrieval import assemble_evidence
  record=dict(records()[0],required_context_chunk_ids=["b"])
  with self.assertRaises(ValueError):assemble_evidence([{"record":record}],[record,records()[1]],None)

class IndexBindingTests(unittest.TestCase):
 def test_query_model_mismatch(self):
  from retrieval import search_documents
  index=HybridIndex(records(),[[1,0],[0,1],[1,1]])
  index.embedding_identity={"embedding_model":"model-a","endpoint":"https://example.test"}
  client=MaaS("https://example.test","secret","model-b","chat")
  with self.assertRaises(ValueError):
   search_documents("alpha",index,client,{"document_id":"one","document_version":"v1"},None)
 def test_compiled_inputs_are_required(self):
  import pathlib,subprocess,tempfile
  root=pathlib.Path(__file__).resolve().parents[1]
  with tempfile.TemporaryDirectory() as output:
   subprocess.run(["python",str(root/"pipelines/compile_retrieval.py"),"--output-dir",output],check=True,capture_output=True)
   version=json.loads((pathlib.Path(output)/"version.json").read_text())
   inputs=version["spec"]["pipelineSpec"]["root"]["inputDefinitions"]["parameters"]
   for name in ("source_prefix","output_prefix","embedding_model","chat_model","maas_base_url"):
    self.assertNotIn("defaultValue",inputs[name])
   self.assertIn("rag-maas-api",json.dumps(version["spec"]["platformSpec"]))

class AnswerSchemaTests(unittest.TestCase):
 def test_empty_answer_rejected(self):
  with self.assertRaises(ValueError):
   validate_answer({"status":"answered","answer":"","citations":["a"],"uncertainties":[]},[{"chunk_id":"a"}])
 def test_invalid_uncertainties_rejected(self):
  with self.assertRaises(ValueError):
   validate_answer({"status":"ambiguous","answer":"","citations":[],"uncertainties":[None]},[])
