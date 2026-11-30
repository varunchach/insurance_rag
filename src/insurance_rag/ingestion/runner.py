"""Per-document ingestion entry point for an approved GPU pipeline task."""
import argparse
import json
from pathlib import Path
from insurance_rag.ingestion.contracts import bind_runtime_source
from insurance_rag.ingestion.stages import preflight, reconcile, ingestion_report
from insurance_rag.parsing.docling import parse
from insurance_rag.chunking.service import chunk

def run_ingestion(config, output: Path):
    directories = {name: output / name for name in ("source", "parsed", "preserved", "chunks", "report")}
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    gate = output / "parse-allowed.txt"
    preflight(config, directories["source"], gate)
    if gate.read_text().strip() != "true":
        return {"status": "review_required", "profile": str(directories["source"] / "profile.json")}
    parse(config, directories["parsed"], source_profile=directories["source"])
    reconcile(config, directories["parsed"], directories["preserved"])
    chunk(config, directories["preserved"], directories["chunks"])
    ingestion_report(config, directories["source"], directories["preserved"], directories["chunks"], directories["report"])
    return {"status": "structural_checks_passed", "report": str(directories["report"] / "ingestion-report.json")}

def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "source-key", "source-sha256", "document-id", "output-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    base = json.loads(Path(args.config).read_text())
    config = bind_runtime_source(base, args.source_key, args.source_sha256, args.document_id)
    result = run_ingestion(config, Path(args.output_dir))
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
