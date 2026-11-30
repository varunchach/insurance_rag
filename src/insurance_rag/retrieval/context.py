import json

def assemble_evidence(hits, all_records, tokenizer, max_tokens=12000):
    from insurance_rag.parsing.preservation import assemble_table_context
    by_id={r["id"]:r for r in all_records};evidence=[];used=0;seen=set()
    for hit in hits:
        record=hit["record"]
        if record["id"] in seen:continue
        for ref in record.get("required_context_chunk_ids",[]):
            other=by_id.get(ref)
            if other is None or any(other.get(f)!=record.get(f) for f in ("document_id","document_version","source_sha256")):
                raise ValueError("Missing or cross-document mandatory context")
        required=assemble_table_context(record,all_records,tokenizer,max_tokens)
        expanded=record.get("expanded_text","")
        text=required
        if expanded and expanded!=required:text+="\n\nStructural candidate context (relationships unverified):\n"+expanded
        item={"chunk_id":record["id"],"document_id":record["document_id"],
              "document_version":record["document_version"],"pages":record.get("body_pages",[]),
              "context_pages":record.get("context_pages",[]),"scope_status":record["scope_status"],
              "required_context_chunk_ids":record.get("required_context_chunk_ids",[]),
              "native_recovery_candidates":bool(record.get("native_recovery_candidates")),
              "text":text}
        cost=len(tokenizer.encode(json.dumps(item,ensure_ascii=False),add_special_tokens=True))
        if used+cost>max_tokens:
            raise ValueError("Evidence exceeds context budget; reduce top-k explicitly")
        evidence.append(item);used+=cost;seen.add(record["id"])
    return evidence
