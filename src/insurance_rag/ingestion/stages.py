import argparse, base64, collections, hashlib, importlib.metadata as md
import json, logging, os, re, shutil, ssl, subprocess, sys, time, urllib.request
from pathlib import Path
from insurance_rag.ingestion.contracts import (validate_source, bind_runtime_source, verify_artifact, verify_chunk_binding, seal_manifest, inspect_pdf, policy)
from insurance_rag.ingestion.source import dump,digest,norm,tokens,api_resource,storage,fetch,get_source,get_kit_file,runtime_manifest
from insurance_rag.parsing.docling import materialize

def reconcile(config, parsed, out):
    from docling_core.types.doc import DoclingDocument
    from insurance_rag.parsing.preservation import repair_document, build_context_graph, VERSION
    verify_artifact(config,parsed,canonical=True)
    shutil.copytree(parsed,out,dirs_exist_ok=True)
    canonical=out/"document.json"
    original=out/"original-document.json"
    if (parsed/"original-document.json").exists():
        shutil.copyfile(original,canonical)
    else:
        shutil.copyfile(canonical,original)
    original_hash=digest(canonical.read_bytes())
    doc=DoclingDocument.load_from_json(canonical)
    audit=repair_document(doc,out/"source.pdf",config.get("preservation",{}))
    doc.save_as_json(canonical)
    doc.save_as_markdown(out/"document.md")
    config_id=digest((original_hash+digest(canonical.read_bytes())+json.dumps(audit["options"],sort_keys=True)).encode())
    elements,tables,pages=materialize(config,doc,out,config_id)
    by_ref={e["ref"]:e for e in elements}
    for record in audit["native_supplements"]:
        by_ref[record["ref"]]["native_recovery"]=record
    dump(out/"elements.json",elements)
    graph=build_context_graph(elements,tables,{p:page.size.height for p,page in doc.pages.items()},config.get("preservation",{}))
    for record in audit["native_supplements"]:
        for table_ref in record["table_candidates"]:
            graph["edges"].append({"source":table_ref,"target":record["ref"],
                "kind":"native_recovery","status":"cell_assignment_unverified"})
    dump(out/"context-graph.json",graph)
    dump(out/"preservation-audit.json",audit)
    manifest=json.loads((out/"manifest.json").read_text())
    manifest.update({"elements":len(elements),"tables":len(tables),"preservation_version":VERSION,
        "original_canonical_sha256":original_hash,"canonical_sha256":digest(canonical.read_bytes()),
        "derivation_sha256":config_id,"reused_gpu_parse":True,"derivation_configuration":config})
    seal_manifest(out,manifest)
    print(json.dumps({"stage":"reconcile","canonical_parse_reused":True,"elements":len(elements),
        "table_repairs":len(audit["table_repairs"]),"native_supplements":len(audit["native_supplements"]),
        "list_markers":len(audit["list_markers"]),"context_edges":len(graph["edges"])}),flush=True)

def preflight(config,out,gate_path):
    source=get_source(config,out)
    profile=inspect_pdf(source,config)
    dump(out/"profile.json",profile)
    manifest=runtime_manifest(config,"source_profile")
    manifest.update({"page_count":profile["page_count"],"parse_allowed":profile["parse_allowed"],
        "review_reasons":profile["review_reasons"],"gold_annotations_consumed":False})
    seal_manifest(out,manifest)
    gate_path.parent.mkdir(parents=True,exist_ok=True)
    gate_path.write_text("true" if profile["parse_allowed"] else "false")
    print(json.dumps({"stage":"source_profile","document_id":config["document_id"],
        "pages":profile["page_count"],"parse_allowed":profile["parse_allowed"],"review_reasons":profile["review_reasons"]}),flush=True)

def ingestion_report(config,source_profile,parsed,chunks,out):
    from insurance_rag.parsing.preservation import text_coverage, table_coverage
    verify_artifact(config,source_profile)
    verify_chunk_binding(config,parsed,chunks)
    profile=json.loads((source_profile/"profile.json").read_text())
    summary=json.loads((chunks/"summary.json").read_text())
    elements=json.loads((parsed/"elements.json").read_text())
    tables=json.loads((parsed/"tables.json").read_text())
    records=json.loads((chunks/("hybrid_"+str(config["primary_chunk_budget"])+".json")).read_text())
    text_audit=text_coverage(elements,records)
    table_audit=table_coverage(tables,records)
    missing=text_audit["uncovered_refs"]
    ledger=json.loads((parsed/"page-text.json").read_text())
    missing_pages=[p["page"] for p in profile["pages"] if not p["blank"] and not ledger.get(str(p["page"]),"").strip()]
    native_coverage=json.loads((parsed/"preservation-audit.json").read_text()).get("native_page_coverage",[])
    contracts={"actual_body_text_covered":not missing and not text_audit["invalid_source_spans"],
        "native_page_word_coverage":len(native_coverage)==profile["page_count"] and all(p["missing_alphanumeric_occurrences_after"]==0 for p in native_coverage),
        "table_rows_and_context_preserved":table_audit["tables_failed"]==0,
        "no_unaccounted_content_pages":not missing_pages,
        "chunks_fit_budgets":all(v["oversized"]==0 for v in summary.values()),
        "chunk_provenance_resolves":all(v["unresolved_provenance"]==0 for v in summary.values()),
        "all_strategies_preserve_text":all(v["uncovered_text_elements"]==0 and v["invalid_source_spans"]==0 for v in summary.values()),
        "all_strategies_preserve_tables":all(v["table_coverage_failures"]==0 for v in summary.values()),
        "mandatory_context_assembly_succeeds":all(v["context_assembly_failures"]==0 for v in summary.values()),
        "uncertain_hierarchy_explicit":all(c.get("scope_status")=="unverified" and not c.get("headings") and not c.get("verified_scope_refs") for c in records),
        "nonempty_chunks":bool(records)}
    report={"document_id":config["document_id"],"source_sha256":config["source_sha256"],
        "document_version":config["source_sha256"],"gold_annotations_consumed":False,
        "release_state":"review_required","indexing_performed":False,"structural_contracts":contracts,
        "coverage_contract_version":2,"unrepresented_refs":missing,"unaccounted_pages":missing_pages,
        "text_coverage":text_audit,"table_coverage":table_audit,"chunks":summary,
        "reason":"Text preservation is checked directly. Header semantics, product scope and cross-page relationships remain unverified; linked table context must be assembled before retrieval use."}
    dump(out/"ingestion-report.json",report)
    seal_manifest(out,runtime_manifest(config,"ingestion_report"))
    if not all(contracts.values()):raise RuntimeError("Ingestion preservation contract failed; review the report")
    print(json.dumps({k:v for k,v in report.items() if k not in ("text_coverage","table_coverage")}),flush=True)