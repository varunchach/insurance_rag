import os,json,time,urllib.request,urllib.error
import numpy as np

class MaaS:
    def __init__(self, base, key, embedding_model, chat_model, max_input_bytes=8000, chat_key=None, max_output_tokens=4096):
        if not base.startswith("https://"): raise ValueError("HTTPS required")
        self.base, self.key = base.rstrip("/"), key
        self.chat_key = chat_key or os.environ.get("MAAS_CHAT_API_KEY") or key
        self.embedding_model, self.chat_model = embedding_model, chat_model
        self.max_input_bytes = max_input_bytes
        self.max_output_tokens = max_output_tokens

    def post(self, path, body):
        for attempt in range(3):
            request=urllib.request.Request(self.base+"/"+path,
                data=json.dumps(body).encode(), headers={
                "Authorization":"Bearer "+(self.chat_key if path=="chat/completions" else self.key),"Content-Type":"application/json"})
            try:
                with urllib.request.urlopen(request,timeout=120) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code in (429,502,503,504) and attempt<2:
                    time.sleep(2**attempt);continue
                raise RuntimeError("MaaS HTTP "+str(exc.code)) from None
            except (TimeoutError,urllib.error.URLError):
                if attempt<2:time.sleep(2**attempt);continue
                raise RuntimeError("MaaS network failure") from None

    def embed(self, texts, kind):
        if kind not in ("document","query"):raise ValueError("Invalid embedding task")
        inputs=["search_"+kind+": "+s for s in texts]
        if any(not s.strip() for s in texts):raise ValueError("Empty embedding input")
        if any(len(s.encode())>self.max_input_bytes for s in inputs):
            raise ValueError("Embedding input exceeds conservative byte budget; no truncation")
        result=self.post("embeddings",{"model":self.embedding_model,
                        "input":inputs,"encoding_format":"float"})
        data=result["data"]
        if sorted(x["index"] for x in data)!=list(range(len(inputs))):
            raise ValueError("Embedding response index mismatch")
        matrix=np.asarray([x["embedding"] for x in sorted(data,key=lambda x:x["index"])],dtype=np.float32)
        return normalize(matrix)

def normalize(matrix):
    matrix=np.asarray(matrix,dtype=np.float32)
    if matrix.ndim!=2 or matrix.shape[1]==0 or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    norms=np.linalg.norm(matrix,axis=1,keepdims=True)
    if (norms<=0).any():raise ValueError("Zero embedding vector")
    return matrix/norms
