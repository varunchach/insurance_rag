"""Operational node traces; excludes credentials and hidden model reasoning."""
import time

def traced(name, operation):
    def run(state):
        started = time.monotonic()
        trace = list(state.get("trace", []))
        try:
            result = operation(state)
            event = {"node": name, "status": "ok", "round": result.get("round", state.get("round", 0))}
            if "documents" in result:
                event["documents"] = len(result["documents"])
            if "evidence" in result:
                event["evidence_chunks"] = len(result["evidence"])
        except Exception as exc:
            # Internal exception details can include document/provider content.
            # Only the exception class and stage are returned to the client.
            result = {"error": {"stage": name, "type": type(exc).__name__,
                               "message": "RAG stage failed: " + name}}
            event = {"node": name, "status": "error", "error_type": type(exc).__name__}
        event["seconds"] = time.monotonic() - started
        trace.append(event)
        return {**result, "trace": trace}
    return run
