import unittest
from heldout_report import summarize,paired_interval,slices
class ReportTests(unittest.TestCase):
 def test_missing_denominator_visible(self):
  value=summarize([{"metrics":{"x":1.,"elapsed_seconds":1.}},{"metrics":{"x":None,"elapsed_seconds":2.}}])["x"]
  self.assertEqual(value,{"mean":1.,"n":1,"missing":1})
 def test_paired_zero_interval(self):
  rows=[{"case_id":str(i),"configuration":name,"metrics":{"x":i%2}} for name in ("a","b") for i in range(8)]
  result=paired_interval(rows,"a","b","x")
  self.assertEqual(result["difference"],0.);self.assertEqual(result["ci95"],[0.,0.])
 def test_paired_missing_not_replaced(self):
  rows=[{"case_id":"one","configuration":"a","metrics":{"x":1}},{"case_id":"one","configuration":"b","metrics":{"x":None}}]
  self.assertEqual(paired_interval(rows,"a","b","x")["n"],0)
 def test_multilabel_slices_do_not_duplicate_primary(self):
  row={"configuration":"a","grade":"synthetic","tags":{"primary_product":"A","products":["A","B","A"]},"metrics":{"elapsed_seconds":1}}
  result=slices([row])
  self.assertEqual(len([r for r in result if r["dimension"]=="primary_product"]),1)
  self.assertEqual(len([r for r in result if r["dimension"]=="products"]),2)
