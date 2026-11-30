import hashlib,json,numpy as np
from insurance_rag.retrieval.index import HybridIndex
def digest(value):
    return hashlib.sha256(value if isinstance(value,bytes) else value.encode()).hexdigest()

def load_index(s3,bucket,prefix):
    import io
    manifest=json.loads(s3.get_object(Bucket=bucket,Key=prefix.rstrip("/")+"/manifest.json")["Body"].read())
    blobs={}
    for name in ("records.json","vectors.npy"):
        blobs[name]=s3.get_object(Bucket=bucket,Key=prefix.rstrip("/")+"/"+name)["Body"].read()
        if digest(blobs[name])!=manifest["files_sha256"][name]:raise ValueError("Index artifact hash mismatch")
    records=json.loads(blobs["records.json"])
    vectors=np.load(io.BytesIO(blobs["vectors.npy"]),allow_pickle=False)
    index=HybridIndex(records,vectors)
    if len(records)!=manifest["chunks"] or vectors.shape[1]!=manifest["dimensions"]:
        raise ValueError("Index manifest shape mismatch")
    index.embedding_identity=manifest
    return index,manifest
