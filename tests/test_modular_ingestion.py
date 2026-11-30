import pathlib,sys,tempfile,unittest
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
from insurance_rag.ingestion.runner import run_ingestion
from insurance_rag.ingestion.contracts import bind_runtime_source
from insurance_rag.parsing.preservation import table_row_texts
class ModularIngestionTests(unittest.TestCase):
 def test_visual_gate_prevents_gpu_parse(self):
  with tempfile.TemporaryDirectory() as d:
   def blocked(config,out,gate):gate.write_text("false")
   with patch("insurance_rag.ingestion.runner.preflight",side_effect=blocked),patch("insurance_rag.ingestion.runner.parse") as parse:
    result=run_ingestion({},pathlib.Path(d))
    self.assertEqual(result["status"],"review_required");parse.assert_not_called()
 def test_run_source_overrides_sample_without_fixtures(self):
  bound=bind_runtime_source({"source_key":"old","kit_prefix":"gold","runtime_image":"approved"},"uploads/new.pdf","a"*64,"new")
  self.assertEqual(bound["source_key"],"uploads/new.pdf");self.assertNotIn("kit_prefix",bound)
 def test_table_literal_cells_match_baseline(self):
  from preservation import table_row_texts as baseline
  table={"shape":[1,3],"raw_cells":[{"text":text,"start_col_offset_idx":i,"end_col_offset_idx":i+1,"start_row_offset_idx":0,"end_row_offset_idx":1} for i,text in enumerate(["","NA","Nil"])]}
  self.assertEqual(table_row_texts(table),baseline(table));self.assertEqual(table_row_texts(table),[" | NA | Nil"])
