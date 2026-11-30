import argparse, base64, collections, hashlib, importlib.metadata as md
import json, logging, os, re, shutil, ssl, subprocess, sys, time, urllib.request
from pathlib import Path
from insurance_rag.ingestion.contracts import (validate_source, bind_runtime_source, verify_artifact, verify_chunk_binding, seal_manifest, inspect_pdf, policy)

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def digest(value):
    return hashlib.sha256(value).hexdigest()

def norm(value):
    return re.sub(r"\s+", " ", value or "").strip().casefold()

def tokens(value):
    return re.findall(r"\w+|[^\w\s]", value.casefold())

def api_resource(kind, name):
    sa = Path("/var/run/secrets/kubernetes.io/serviceaccount")
    api = "https://" + os.environ["KUBERNETES_SERVICE_HOST"] + ":" + os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
    namespace = sa.joinpath("namespace").read_text().strip()
    req = urllib.request.Request(api + "/api/v1/namespaces/" + namespace + "/" + kind + "/" + name,
        headers={"Authorization": "Bearer " + sa.joinpath("token").read_text().strip()})
    with urllib.request.urlopen(req, context=ssl.create_default_context(cafile=str(sa/"ca.crt")), timeout=30) as response:
        return json.load(response)

def storage(config):
    import boto3
    from botocore.config import Config
    cred = api_resource("secrets", config["storage_secret"])["data"]
    return boto3.client("s3", endpoint_url=config["storage_endpoint"], region_name="us-east-1",
        aws_access_key_id=base64.b64decode(cred["accesskey"]).decode(),
        aws_secret_access_key=base64.b64decode(cred["secretkey"]).decode(),
        config=Config(signature_version="s3v4", s3={"addressing_style":"path"}))

def fetch(client, config, key, target, expected=None):
    client.download_file(config["bucket"], key, str(target))
    actual = digest(Path(target).read_bytes())
    if expected and actual != expected:
        raise ValueError("Artifact hash mismatch: " + key)
    return actual

def get_source(config, output):
    validate_source(config)
    source = output/"source.pdf"
    client=storage(config)
    size=client.head_object(Bucket=config["bucket"],Key=config["source_key"])["ContentLength"]
    if size>policy(config)["max_source_bytes"]:raise ValueError("Source exceeds configured byte limit")
    fetch(client, config, config["source_key"], source, config["source_sha256"])
    return source

def get_kit_file(client, config, name, target):
    return fetch(client, config, config["kit_prefix"] + name, target, config["kit_hashes"][name])

def runtime_manifest(config, stage):
    return {"stage":stage, "source_sha256":config["source_sha256"], "document_id":config.get("document_id"),
        "runtime_image": config["runtime_image"],
        "versions":{n:md.version(n) for n in ["docling","docling-core","docling-ibm-models","pypdf","pdfplumber","PyMuPDF","torch","torchvision","transformers","kfp"]},
        "model_manifest":json.loads(Path("/opt/rag/model-manifest.json").read_text()),
        "configuration": config, "release_state":"review_required", "execution":"RHOAI-managed pipeline on OCP"}