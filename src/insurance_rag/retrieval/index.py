import collections,math,re
import numpy as np
from insurance_rag.embeddings.client import normalize
from insurance_rag.retrieval.filters import matches,validate_filters

def tokens(text):
    return re.findall(r"\w+(?:[.,]\d+)*", text.casefold(), flags=re.UNICODE)

class HybridIndex:
    def __init__(self,records,vectors):
        if len(records)!=len(vectors):raise ValueError("Vector/metadata row mismatch")
        if len({r["id"] for r in records})!=len(records):raise ValueError("Duplicate chunk IDs")
        self.records=records;self.vectors=normalize(vectors)
        self.terms=[collections.Counter(tokens(r["contextualized_text"])) for r in records]

    def search(self,query,query_vector,filters,k=5,candidate_k=30,mode="hybrid"):
        validate_filters(filters)
        if mode not in ("hybrid","vector","lexical"):raise ValueError("Invalid mode")
        if not 1<=k<=50 or not k<=candidate_k<=200:raise ValueError("Invalid retrieval limits")
        eligible=[i for i,r in enumerate(self.records) if matches(r,filters)]
        if not eligible or not tokens(query):return []
        q=normalize(np.asarray(query_vector).reshape(1,-1))[0]
        if q.shape[0]!=self.vectors.shape[1]:raise ValueError("Embedding dimension mismatch")
        vector={i:float(self.vectors[i]@q) for i in eligible}
        n=len(eligible);avg=sum(sum(self.terms[i].values()) for i in eligible)/n or 1
        terms=set(tokens(query));df={t:sum(t in self.terms[i] for i in eligible) for t in terms}
        lexical={}
        for i in eligible:
            length=sum(self.terms[i].values());score=0.
            for term in terms:
                count=self.terms[i][term]
                if count:
                    idf=math.log(1+(n-df[term]+.5)/(df[term]+.5))
                    score+=idf*count*2.2/(count+1.2*(.25+.75*length/avg))
            lexical[i]=score
        ranks={}
        for name,scores in (("vector",vector),("lexical",lexical)):
            ranks[name]=sorted((i for i in eligible if name!="lexical" or scores[i]>0),
                              key=lambda i:(-scores[i],self.records[i]["id"]))[:candidate_k]
        fused=collections.defaultdict(float)
        for name in (("vector","lexical") if mode=="hybrid" else (mode,)):
            for rank,i in enumerate(ranks[name],1):fused[i]+=1/(60+rank)
        selected=sorted(fused,key=lambda i:(-fused[i],self.records[i]["id"]))[:k]
        return [{"chunk_id":self.records[i]["id"],"score":fused[i],
                 "vector_score":vector[i],"bm25_score":lexical[i],"record":self.records[i]} for i in selected]
