from pathlib import Path
import json, pickle
import numpy as np

ROOT=Path(__file__).resolve().parent
KB=json.loads((ROOT/'data/policy_kb.json').read_text())
THRESHOLD=0.30

class Retriever:
    def __init__(self):
        self.kb=KB; self.backend='tfidf'
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer('all-MiniLM-L6-v2')
            chunks=[]; parents=[]
            for doc in KB:
                for i,s in enumerate([x.strip() for x in doc['text'].split('.') if x.strip()]):
                    chunks.append(s+'.'); parents.append(doc['id'])
            emb=self.model.encode(chunks,normalize_embeddings=True,show_progress_bar=False).astype('float32')
            self.index=faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb)
            self.chunks=chunks; self.parents=parents; self.emb=emb; self.backend='sentence-transformers+faiss'
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.chunks=[]; self.parents=[]
            for doc in KB:
                for s in [x.strip() for x in doc['text'].split('.') if x.strip()]: self.chunks.append(s+'.'); self.parents.append(doc['id'])
            self.vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2)); self.mat=self.vectorizer.fit_transform(self.chunks)

    def search(self, query, k=3):
        if self.backend.startswith('sentence'):
            q=self.model.encode([query],normalize_embeddings=True).astype('float32'); scores,ids=self.index.search(q,k)
            return [{"chunk":self.chunks[int(i)],"doc_id":self.parents[int(i)],"score":float(scores[0][j])} for j,i in enumerate(ids[0]) if i>=0]
        q=self.vectorizer.transform([query]); scores=(self.mat@q.T).toarray().ravel(); ids=np.argsort(-scores)[:k]
        return [{"chunk":self.chunks[int(i)],"doc_id":self.parents[int(i)],"score":float(scores[int(i)])} for i in ids]

_retriever=None
def get_retriever():
    global _retriever
    if _retriever is None: _retriever=Retriever()
    return _retriever

def evaluate_retrieval():
    pairs=json.loads((ROOT/'data/retrieval_eval.json').read_text()); rows=[]
    for item in pairs:
        hits=get_retriever().search(item['query'],3); docs=[]
        for h in hits:
            if h['doc_id'] not in docs: docs.append(h['doc_id'])
        rel=set(item['relevant']); hit=sum(d in rel for d in docs); rows.append({'query':item['query'],'retrieved_docs':docs,'relevant':item['relevant'],'precision_at_3':hit/3,'recall_at_3':hit/len(rel)})
    return rows
