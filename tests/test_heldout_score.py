import unittest
from heldout_score import f1,numeric_recall,page_metrics,validate_judge
class ScoreTests(unittest.TestCase):
 def test_f1_exact(self):self.assertEqual(f1("a a b","a a b"),1.)
 def test_f1_not_set_overlap(self):self.assertLess(f1("a","a a b"),1.)
 def test_missing_answer_f1(self):self.assertEqual(f1("","required"),0.)
 def test_number_counts(self):self.assertEqual(numeric_recall("1,000","1000 2000"),.5)
 def test_page_recall_no_inflation(self):
  m=page_metrics([{"direct_pages":[1,1,5]},{"direct_pages":[1]}],[1,2],2,"direct_pages")
  self.assertEqual(m["recall"],.5);self.assertEqual(m["all_pages"],0)
 def test_mrr(self):self.assertEqual(page_metrics([{"p":[9]},{"p":[2]}],[2],2,"p")["mrr"],.5)
 def test_missing_judge_points_rejected(self):
  with self.assertRaises(ValueError):validate_judge({"decision_correct":True,"required_points":[],"forbidden_points":[],"must_not_use":[],"citation_entailment":1},{"required_points":["required"],"forbidden_points":[],"must_not_use":[]})
 def test_string_true_rejected(self):
  with self.assertRaises(ValueError):validate_judge({"decision_correct":"true"},{"required_points":[]})
