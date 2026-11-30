import argparse, base64, collections, hashlib, importlib.metadata as md
import json, logging, os, re, shutil, ssl, subprocess, sys, time, urllib.request
from pathlib import Path
from insurance_rag.ingestion.contracts import (validate_source, bind_runtime_source, verify_artifact, verify_chunk_binding, seal_manifest, inspect_pdf, policy)
from insurance_rag.ingestion.source import dump,digest,norm,tokens,api_resource,storage,fetch,get_source,get_kit_file,runtime_manifest

def chunk(config, parsed, out):
    from docling_core.types.doc import DoclingDocument
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker, ChunkingDocSerializer, ChunkingSerializerProvider
    from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer
    from insurance_rag.parsing.preservation import (expand_refs, complete_text_coverage, text_coverage,
                              table_chunks, table_coverage, coalesce_verified_text, assemble_table_context)
    parse_manifest=verify_artifact(config,parsed,canonical=True)
    doc=DoclingDocument.load_from_json(parsed/"document.json")
    elements=json.loads((parsed/"elements.json").read_text())
    element_map={x["ref"]:x for x in elements}
    tables=json.loads((parsed/"tables.json").read_text())
    table_refs={t["ref"] for t in tables}
    class MDTableSerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self,doc):
            return ChunkingDocSerializer(doc=doc,table_serializer=MarkdownTableSerializer(),params=MarkdownParams(compact_tables=True))
    tokenizer=AutoTokenizer.from_pretrained(config.get("tokenizer_path","/opt/rag/models/tokenizer"),local_files_only=True,trust_remote_code=False)
    tokenizer.model_max_length=10**9
    strategies={"hierarchical":HierarchicalChunker(serializer_provider=MDTableSerializerProvider())}
    for budget in config["chunk_budgets"]:
        bounded=HuggingFaceTokenizer(tokenizer=tokenizer,max_tokens=budget-tokenizer.num_special_tokens_to_add(False))
        strategies["hybrid_"+str(budget)]=HybridChunker(tokenizer=bounded,repeat_table_header=True,
            serializer_provider=MDTableSerializerProvider(),merge_peers=True)
    graph=json.loads((parsed/"context-graph.json").read_text()) if (parsed/"context-graph.json").exists() else {"edges":[],"options":{}}
    expansion_budget=config.get("preservation",{}).get("expansion_tokens",4096)
    derivation=parse_manifest["canonical_sha256"]
    summary={}
    for name,chunker in strategies.items():
        budget=int(name.split("_")[1]) if name.startswith("hybrid_") else None
        output=[]
        for c in chunker.chunk(dl_doc=doc):
            refs=[x.self_ref for x in c.meta.doc_items]
            # Tables get row-aware chunks below. Any mixed text is recovered by actual text checks.
            if table_refs.intersection(refs):
                continue
            resolved=[element_map[r] for r in refs if r in element_map]
            candidates=list({h["ref"]:dict(h,status="unverified") for e in resolved for h in e["heading_candidates"]}.values())
            context_refs=list(dict.fromkeys(refs+[h["ref"] for h in candidates if h["ref"] in element_map]))
            context=c.text
            count=len(tokenizer.encode(context,add_special_tokens=True))
            metadata=c.meta.model_dump(mode="json")
            metadata["parser_headings_unverified"]=metadata.pop("headings",[])
            output.append({"strategy":name,"text":c.text,"contextualized_text":context,
                "element_refs":refs,"element_ids":[e["id"] for e in resolved],"context_refs":context_refs,
                "body_pages":sorted({p["page_no"] for e in resolved for p in e["provenance"]}),
                "context_pages":sorted({p["page_no"] for r in context_refs for p in element_map[r]["provenance"]}),
                "headings":[],"heading_candidates":candidates,"verified_scope_refs":[],
                "scope_status":"unverified","scope_validation_required":True,
                "tokens_with_special_tokens":count,"budget":budget,"fits_budget":budget is None or count<=budget,
                "provenance_resolved":len(resolved)==len(refs) and bool(refs),
                "metadata":metadata,"native_recovery_candidates":[e["native_recovery"] for e in resolved if e.get("native_recovery")],"release_state":"review_required"})
        for table in tables:
            output.extend(table_chunks(table,element_map[table["ref"]],tokenizer,budget,name))
        complete_text_coverage(output,elements,tokenizer,budget,name)
        output=coalesce_verified_text(output,tokenizer,budget)
        for record in output:
            refs,expanded,deferred=expand_refs(record["context_refs"],graph,element_map,tokenizer,
                expansion_budget,config.get("preservation",{}).get("expansion_hops",2))
            record.update({"parent_expansion_refs":refs,"expanded_text":expanded,
                "expanded_tokens":len(tokenizer.encode(expanded,add_special_tokens=True)),
                "expansion_budget":expansion_budget,"deferred_expansion_refs":deferred,
                "expansion_status":"structural_candidate_unverified",
                "scope_status":"unverified","scope_validation_required":True,"verified_scope_refs":[]})
            # Source coordinates distinguish identical values in different table rows.
            identity={"document_id":config.get("document_id"),"derivation":derivation,"strategy":name,
                      "text":record["contextualized_text"],"refs":record["element_refs"],
                      "text_spans":record.get("source_text_spans",[]),
                      "table_spans":record.get("table_source_spans",[]),"role":record.get("table_chunk_role")}
            record["id"]=digest(json.dumps(identity,sort_keys=True,ensure_ascii=False).encode())
        for record in output:
            if record.get("table_ref") and not record.get("table_context_inline",True) and record.get("table_chunk_role")!="context":
                record["required_context_chunk_ids"]=[c["id"] for c in output
                    if c.get("table_ref")==record["table_ref"] and c.get("table_chunk_role")=="context"]
                record["retrieval_requires_context_assembly"]=True
            else:
                record["required_context_chunk_ids"]=[]
                record["retrieval_requires_context_assembly"]=False
        text_audit=text_coverage(elements,output)
        table_audit=table_coverage(tables,output)
        assembly_errors=[]
        assembled_sizes=[]
        for record in output:
            if record.get("required_context_chunk_ids"):
                try:
                    assembled=assemble_table_context(record,output,tokenizer,expansion_budget)
                    assembled_sizes.append(len(tokenizer.encode(assembled,add_special_tokens=True)))
                except ValueError as error:
                    assembly_errors.append({"chunk_id":record["id"],"reason":str(error)})
        table_audit["context_assembly_errors"]=assembly_errors
        table_audit["max_assembled_context_tokens"]=max(assembled_sizes,default=0)
        dump(out/(name+"-coverage.json"),{"text":text_audit,"tables":table_audit,
            "hierarchy_status":"candidate_only_unverified","layout_labels":"model_predictions_not_source_image_inventory"})
        dump(out/(name+".json"),output)
        summary[name]={"chunks":len(output),"max_tokens":max((c["tokens_with_special_tokens"] for c in output),default=0),
            "oversized":sum(not c["fits_budget"] for c in output),
            "unresolved_provenance":sum(not c["provenance_resolved"] for c in output),
            "uncovered_text_elements":len(text_audit["uncovered_refs"]),
            "invalid_source_spans":text_audit["invalid_source_spans"],
            "table_coverage_failures":table_audit["tables_failed"],
            "tables_requiring_linked_context":table_audit["tables_requiring_linked_context"],
            "context_assembly_failures":len(assembly_errors),
            "max_assembled_context_tokens":max(assembled_sizes,default=0),
            "scope_status":"unverified",
            "chunks_sha256":digest(json.dumps(output,sort_keys=True,ensure_ascii=False).encode())}
    dump(out/"summary.json",summary)
    chunk_manifest=runtime_manifest(config,"chunk")
    chunk_manifest["parsed_canonical_sha256"]=parse_manifest["canonical_sha256"]
    chunk_manifest["coverage_contract_version"]=2
    seal_manifest(out,chunk_manifest)
    print(json.dumps(summary),flush=True)