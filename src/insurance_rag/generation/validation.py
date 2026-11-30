
def validate_answer(result,evidence):
    if not isinstance(result,dict):raise ValueError("Invalid answer JSON")
    if result.get("status") not in ("answered","insufficient_evidence","ambiguous"):raise ValueError("Invalid answer status")
    if not isinstance(result.get("answer"),str) or not isinstance(result.get("uncertainties"),list):
        raise ValueError("Invalid answer fields")
    if any(not isinstance(x,str) for x in result["uncertainties"]):raise ValueError("Invalid uncertainties")
    if result["status"]=="answered" and not result["answer"].strip():raise ValueError("Empty answer")
    citations=result.get("citations")
    if not isinstance(citations,list) or any(not isinstance(c,str) for c in citations):
        raise ValueError("Invalid citations")
    if not set(citations)<=set(e["chunk_id"] for e in evidence):raise ValueError("Unknown citation")
    if result["status"]=="answered" and (not evidence or not citations):raise ValueError("Uncited answer")
    return dict(result,semantic_grounding_verified=False,release_state="evaluation_only")
