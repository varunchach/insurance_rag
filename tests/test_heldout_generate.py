import unittest
from heldout_generate import validate_questions,page_sets
class LeakageTests(unittest.TestCase):
 def test_question_only(self):validate_questions([{"id":"x","question":"Synthetic question"}])
 def test_reference_canary_rejected(self):
  for forbidden in ("gold_answer","answer_brief","must_use_pages","tags","decision","required_points"):
   with self.assertRaises(ValueError):validate_questions([{"id":"x","question":"Synthetic question",forbidden:"CANARY_REFERENCE"}])
 def test_duplicate_id_rejected(self):
  with self.assertRaises(ValueError):validate_questions([{"id":"x","question":"a"},{"id":"x","question":"b"}])
 def test_expanded_page_provenance(self):
  r={"body_pages":[1],"parent_expansion_refs":["next"],"context_refs":[]}
  self.assertEqual(page_sets(r,{"next":{"provenance":[{"page_no":2}]}}),([1],[1,2]))
