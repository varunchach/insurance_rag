"""Synthetic preservation checks: no customer values, pages or annotations."""
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preservation import (text_coverage, complete_text_coverage, table_chunks,
                          table_coverage, leading_context_rows, assign_headings)
from docling_core.types.doc import DoclingDocument, DocItemLabel

class Characters:
    def encode(self, text, add_special_tokens=True):
        return list(text) + ([0, 1] if add_special_tokens else [])

def element(ref, text, label="text", parent=None):
    return {"ref":ref,"id":"id-"+ref,"text":text,"label":label,"content_layer":"body",
            "parent_ref":parent,"heading_candidates":[{"ref":"heading","text":"Unverified parent"}],
            "provenance":[{"page_no":17,"bbox":{"l":3,"t":4,"r":90,"b":12,"coord_origin":"TOPLEFT"}}]}

def cell(text, row, column, end_column=None, end_row=None, header=False):
    return {"text":text,"start_row_offset_idx":row,"end_row_offset_idx":end_row or row+1,
            "start_col_offset_idx":column,"end_col_offset_idx":end_column or column+1,
            "column_header":header,"row_header":False,"literal_state":"blank" if text=="" else "text"}

def grid(ref="grid"):
    cells=[cell("Synthetic equipment grid",0,0,3),
           cell("Band",1,0),cell("0 - 10",1,1),cell("11 - 20",1,2),
           cell("Load units",2,0)]
    for r in range(3,12):
        cells += [cell(str(r*13),r,0),cell("OK",r,1),cell("Review",r,2)]
    return {"ref":ref,"shape":[12,3],"regions":[{"page":17,"bbox":[3,4,90,120]}],"raw_cells":cells}

def link(records):
    for i,c in enumerate(records):c["id"]="chunk-"+str(i)
    for c in records:
        if not c.get("table_context_inline",True) and c["table_chunk_role"]!="context":
            c["required_context_chunk_ids"]=[x["id"] for x in records if x["table_chunk_role"]=="context"]
    return records

class ActualTextCoverage(unittest.TestCase):
    def test_parent_reference_and_partial_text_do_not_pass(self):
        e=element("child","Coverage must NOT exceed 17.50 units.",parent="container")
        records=[{"text":"Other text","element_refs":["container"],"context_refs":["container","child"]},
                 {"text":"Coverage must exceed 17.50 units.","element_refs":["child"]}]
        self.assertEqual(text_coverage([e],records)["uncovered_refs"],["child"])
        complete_text_coverage(records,[e],Characters(),80,"test")
        self.assertFalse(text_coverage([e],records)["uncovered_refs"])

    def test_long_text_is_preserved_as_exact_slices_and_corruption_fails(self):
        e=element("long","ab"*90+" NEGATIVE -17.50; not nil.")
        records=[]
        complete_text_coverage(records,[e],Characters(),35,"test")
        self.assertEqual("".join(c["text"] for c in records),e["text"])
        self.assertTrue(all(len(Characters().encode(c["text"]))<=35 for c in records))
        self.assertFalse(text_coverage([e],records)["uncovered_refs"])
        self.assertTrue(text_coverage([e],records[1:])["uncovered_refs"])
        records[0]["text"]="tampered"
        self.assertGreater(text_coverage([e],records)["invalid_source_spans"],0)

    def test_layout_label_does_not_control_text_coverage(self):
        for label in ("picture","group","list"):
            e=element("child","Independent source evidence",parent=label)
            records=[]
            complete_text_coverage(records,[e],Characters(),60,"test")
            self.assertFalse(text_coverage([e],records)["uncovered_refs"])
            self.assertEqual(records[0]["element_refs"],["child"])


    def test_coalescing_preserves_source_spans_and_page_boundaries(self):
        from preservation import coalesce_verified_text
        first=element("one","Alpha condition.")
        second=element("two","Beta exception.")
        third=element("three","Gamma note.")
        third["provenance"][0]["page_no"]=18
        records=[]
        complete_text_coverage(records,[first,second,third],Characters(),90,"test")
        packed=coalesce_verified_text(records,Characters(),90)
        self.assertEqual(len(packed),2)
        self.assertEqual(packed[0]["element_refs"],["one","two"])
        self.assertEqual(packed[1]["element_refs"],["three"])
        self.assertFalse(text_coverage([first,second,third],packed)["uncovered_refs"])
        self.assertTrue(all(len(Characters().encode(c["text"]))<=90 for c in packed))


    def test_page_deficit_cannot_borrow_a_repeated_word_from_a_large_region(self):
        import fitz,tempfile
        from preservation import repair_document
        from docling_core.types.doc import Size,ProvenanceItem,BoundingBox,CoordOrigin
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"repeated-native.pdf"
            pdf=fitz.open();page=pdf.new_page(width=400,height=300)
            line="Repeated obligation must remain."
            page.insert_text((30,50),line);page.insert_text((30,90),line)
            pdf.save(path);pdf.close()
            doc=DoclingDocument(name="repeated")
            doc.add_page(page_no=1,size=Size(width=400,height=300))
            doc.add_text(label=DocItemLabel.TEXT,text=line,prov=ProvenanceItem(page_no=1,
                bbox=BoundingBox(l=20,t=20,r=350,b=120,coord_origin=CoordOrigin.TOPLEFT),
                charspan=(0,len(line))))
            audit=repair_document(doc,path)
            page_audit=audit["native_page_coverage"][0]
            self.assertGreater(page_audit["missing_alphanumeric_occurrences_before"],0)
            self.assertEqual(page_audit["missing_alphanumeric_occurrences_after"],0)
            witnesses=[x for x in audit["native_supplements"] if x.get("reason")=="page_lexical_deficit_witness"]
            self.assertEqual(len(witnesses),2)
            self.assertEqual(len({tuple(x["bbox"]) for x in witnesses}),2)
            self.assertTrue(all(x["text"]==line and x["may_duplicate_existing_evidence"] for x in witnesses))
            self.assertTrue(all(x["cell_assignment"]=="unverified" for x in witnesses))
            before=len(doc.texts)
            repeated=repair_document(doc,path)
            self.assertEqual(len(doc.texts),before)
            self.assertEqual(repeated["native_page_coverage"][0]["native_witness_lines_added"],0)


class TablePreservation(unittest.TestCase):
    def test_unmarked_multilevel_headers_repeat_and_rows_remain_complete(self):
        t=grid()
        self.assertEqual(leading_context_rows(t)[0],[0,1,2])
        records=link(table_chunks(t,element("grid",""),Characters(),210,"test"))
        self.assertGreater(len(records),1)
        for c in records:
            self.assertIn("Synthetic equipment grid",c["text"])
            self.assertIn("0 - 10",c["text"])
            self.assertIn("11 - 20",c["text"])
            self.assertIn("Load units",c["text"])
            self.assertLessEqual(len(Characters().encode(c["text"])),210)
            self.assertEqual(c["scope_status"],"unverified")
            self.assertEqual(c["headings"],[])
        self.assertEqual(table_coverage([t],records)["tables_failed"],0)
        broken=copy.deepcopy(records)
        broken[0]["text"]=broken[0]["text"].replace("11 - 20","")
        self.assertGreater(table_coverage([t],broken)["tables_failed"],0)

    def test_large_context_is_linked_and_missing_link_fails(self):
        t=grid()
        t["raw_cells"][0]["text"]="Long independent scope statement. "*20
        records=link(table_chunks(t,element("grid",""),Characters(),160,"test"))
        self.assertTrue(any(c["table_chunk_role"]=="context" for c in records))
        self.assertTrue(all(len(Characters().encode(c["text"]))<=160 for c in records))
        self.assertEqual(table_coverage([t],records)["tables_failed"],0)
        body=next(c for c in records if c["table_chunk_role"]!="context")
        body["required_context_chunk_ids"]=[]
        self.assertGreater(table_coverage([t],records)["tables_failed"],0)


    def test_required_context_assembly_is_exact_and_fails_closed(self):
        from preservation import assemble_table_context
        t=grid()
        t["raw_cells"][0]["text"]="Distinct mandatory context. "*18
        records=link(table_chunks(t,element("grid",""),Characters(),160,"test"))
        body=next(c for c in records if c["table_chunk_role"]!="context")
        text=assemble_table_context(body,records,Characters(),2000)
        self.assertIn(t["raw_cells"][0]["text"],text)
        self.assertIn("Load units",text)
        with self.assertRaises(ValueError):assemble_table_context(body,records,Characters(),100)
        with self.assertRaises(ValueError):assemble_table_context(body,records[1:],Characters(),2000)

    def test_cell_spans_blanks_and_literal_values_survive(self):
        t={"ref":"g","shape":[3,3],"regions":[],"raw_cells":[
            cell("Group",0,0,3,header=True),cell("Shared",1,0,end_row=3),
            cell("NA",1,1),cell("Nil",1,2),cell("",2,1),cell("-3.75",2,2)]}
        records=link(table_chunks(t,element("g",""),Characters(),160,"test"))
        metadata=[c for r in records for c in r["table_cells"]]
        for expected in t["raw_cells"]:self.assertIn(expected,metadata)
        self.assertEqual(table_coverage([t],records)["tables_failed"],0)
        self.assertTrue(any(c["text"]=="Shared" and c["end_row_offset_idx"]==3 for c in metadata))

    def test_independent_tables_are_never_combined(self):
        a,b=grid("a"),grid("b")
        a["raw_cells"][0]["text"]="Effective 2037-04-03"
        b["raw_cells"][0]["text"]="Effective 2038-05-04"
        records=link(table_chunks(a,element("a",""),Characters(),220,"test"))
        records+=link(table_chunks(b,element("b",""),Characters(),220,"test"))
        self.assertTrue(all(len(c["element_refs"])==1 for c in records))
        self.assertEqual(table_coverage([a,b],records)["tables_failed"],0)

    def test_heading_candidates_cannot_be_treated_as_verified_scope(self):
        doc=DoclingDocument(name="synthetic")
        doc.add_heading(text="C. Parent candidate")
        e=doc.add_text(label=DocItemLabel.TEXT,text="Source condition")
        candidates=assign_headings(doc)[e.self_ref]
        self.assertTrue(candidates)
        self.assertTrue(all(c["status"]=="unverified" and c["must_not_use_as_product_filter"] for c in candidates))

if __name__=="__main__":unittest.main()
