import argparse, base64, collections, hashlib, importlib.metadata as md
import json, logging, os, re, shutil, ssl, subprocess, sys, time, urllib.request
from pathlib import Path
from insurance_rag.ingestion.contracts import (validate_source, bind_runtime_source, verify_artifact, verify_chunk_binding, seal_manifest, inspect_pdf, policy)
from insurance_rag.ingestion.source import dump,digest,norm,tokens,api_resource,storage,fetch,get_source,get_kit_file,runtime_manifest

def parse(config, out, source_profile=None):
    import fitz
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
    from docling.document_converter import DocumentConverter, PdfFormatOption
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Requested GPU is unavailable; refusing a silent CPU fallback")
    print(json.dumps({"gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda}),flush=True)
    if source_profile:
        verify_artifact(config,source_profile)
        profile=json.loads((source_profile/"profile.json").read_text())
        if not profile["parse_allowed"]:raise ValueError("Source requires OCR or visual review before parsing")
        source=out/"source.pdf"
        shutil.copyfile(source_profile/"source.pdf",source)
    else:
        if config.get("execution_mode")=="per_document_ingestion":raise ValueError("Dynamic ingestion requires a verified source profile")
        source = get_source(config,out)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out/"conversion.log"),logging.StreamHandler()])
    options = PdfPipelineOptions(artifacts_path=Path(config.get("model_path","/opt/rag/models")))
    options.do_ocr = False
    options.do_table_structure = True
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = config["cell_matching"]
    options.accelerator_options = AcceleratorOptions(num_threads=config["cpu_threads"],device=AcceleratorDevice.CUDA)
    options.layout_batch_size = config.get("layout_batch_size",4)
    options.table_batch_size = config.get("table_batch_size",4)
    options.enable_remote_services = False
    options.do_picture_classification = False
    options.do_picture_description = False
    options.do_code_enrichment = False
    options.do_formula_enrichment = False
    start = time.monotonic()
    gpu_log=(out/"gpu-utilization.csv").open("w")
    gpu_monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw",
        "--format=csv,noheader,nounits","-lms","200"],stdout=gpu_log,stderr=subprocess.DEVNULL)
    try:
        result = DocumentConverter(format_options={InputFormat.PDF:PdfFormatOption(pipeline_options=options)}).convert(source,raises_on_error=False)
    finally:
        gpu_monitor.terminate()
        gpu_monitor.wait(timeout=10)
        gpu_log.close()
    doc = result.document
    doc.save_as_json(out/"document.json")
    doc.save_as_markdown(out/"document.md")
    parser_config=options.model_dump(mode="json")
    config_id=digest(json.dumps(parser_config,sort_keys=True).encode())
    elements,tables,pages=materialize(config,doc,out,config_id)
    manifest=runtime_manifest(config,"parse")
    manifest.update({"conversion_status":result.status.value,"elapsed_seconds":round(time.monotonic()-start,2),
        "pages_in_source":len(pages),"pages_in_docling":sorted(doc.pages),"elements":len(elements),"tables":len(tables),
        "errors":[e.model_dump(mode="json") for e in result.errors],
        "parser_options":parser_config,"parser_configuration_sha256":config_id,
        "canonical_sha256":digest((out/"document.json").read_bytes()),
        "gold_annotations_consumed":False})
    import csv
    readings=[]
    for row in csv.reader((out/"gpu-utilization.csv").read_text().splitlines()):
        try: readings.append(float(row[1]))
        except (ValueError,IndexError): pass
    manifest["gpu_utilization"]={"sample_interval_ms":200,"samples":len(readings),
        "mean_pct":round(sum(readings)/len(readings),1) if readings else None,"peak_pct":max(readings) if readings else None}
    seal_manifest(out,manifest)
    print(json.dumps({k:manifest[k] for k in ["conversion_status","elapsed_seconds","pages_in_source","elements","tables"]}),flush=True)
    if result.status.value not in ("success","partial_success"):
        raise RuntimeError("Docling conversion did not produce a usable candidate")

def materialize(config, doc, out, config_id):
    artifact_id=digest((out/"document.json").read_bytes())
    def stable(ref):
        return digest((str(config.get("document_id") or "")+"|"+config["source_sha256"]+"|"+config_id+"|"+artifact_id+"|"+ref).encode())
    def provenance(item):
        return [p.model_dump(mode="json") for p in item.prov]
    from docling_core.types.doc import ContentLayer
    import fitz
    source=out/"source.pdf"
    elements=[]
    tables=[]
    from insurance_rag.parsing.preservation import assign_headings
    hierarchy=assign_headings(doc)
    headings=[]
    pages={i:[] for i in range(1,len(fitz.open(source))+1)}
    for item, depth in doc.iterate_items(with_groups=False, traverse_pictures=True, included_content_layers=set(ContentLayer)):
        label=str(item.label.value)
        headings=hierarchy.get(item.self_ref,[])
        text=getattr(item,"text","")
        marker=getattr(item,"marker","")
        if marker and not text.lstrip().startswith(marker):text=marker+" "+text
        prov=provenance(item)
        element={"id":stable(item.self_ref),"ref":item.self_ref,"label":label,
            "parent_ref":item.parent.cref if item.parent else None,
            "depth":depth,"text":text,"provenance":prov,"content_layer":item.content_layer.value,
            "heading_candidates":list(headings),"scope_status":"unverified","layout_classification_status":"model_prediction_unverified"}
        if label=="table":
            cells=[c.model_dump(mode="json") for c in item.data.table_cells]
            rows=[[None]*item.data.num_cols for _ in range(item.data.num_rows)]
            for c in cells:
                r,cx=c["start_row_offset_idx"],c["start_col_offset_idx"]
                if r<len(rows) and cx<len(rows[r]):
                    rows[r][cx]=c["text"]
            bboxes=[]
            for p in item.prov:
                box=p.bbox.to_top_left_origin(doc.pages[p.page_no].size.height)
                bboxes.append({"page":p.page_no,"bbox":[box.l,box.t,box.r,box.b]})
            headers=[c for c in cells if c.get("column_header")]
            for c in cells:
                c["header_candidates"]=[{
                    "text":h["text"],"row_start":h["start_row_offset_idx"],"column_start":h["start_col_offset_idx"],
                    "column_end":h["end_col_offset_idx"]
                } for h in headers if h["start_row_offset_idx"]<=c["start_row_offset_idx"]
                   and max(h["start_col_offset_idx"],c["start_col_offset_idx"])<min(h["end_col_offset_idx"],c["end_col_offset_idx"])]
                c["literal_state"]="blank" if c["text"]=="" else "NA" if c["text"].strip().upper()=="NA" else "Nil" if c["text"].strip().lower()=="nil" else "text"
                c["header_status"]="parser_candidate_unverified"
            table={"id":element["id"],"ref":item.self_ref,"shape":[item.data.num_rows,item.data.num_cols],
                "regions":bboxes,"cells":rows,"raw_cells":cells,"heading_candidates":list(headings),
                "scope_status":"unverified","header_status":"parser_candidate_unverified"}
            tables.append(table)
            text="\n".join(" ".join(x or "" for x in r) for r in rows)
            element["text"]=text
        elements.append(element)
        for p in prov:
            pages.setdefault(p["page_no"],[]).append(text)
    known={e["ref"] for e in elements}
    for item in doc.texts:
        if item.self_ref in known:
            continue
        prov=provenance(item)
        elements.append({"id":stable(item.self_ref),"ref":item.self_ref,"label":item.label.value,
            "parent_ref":item.parent.cref if item.parent else None,"depth":None,"text":item.text,
            "provenance":prov,"content_layer":item.content_layer.value,"heading_candidates":[],
            "scope_status":"unverified","tree_status":"not_in_traversal"})
        for p in prov:
            pages.setdefault(p["page_no"],[]).append(item.text)
    dump(out/"elements.json",elements)
    dump(out/"tables.json",tables)
    dump(out/"page-text.json",{str(k):"\n".join(v) for k,v in pages.items()})
    return elements,tables,pages