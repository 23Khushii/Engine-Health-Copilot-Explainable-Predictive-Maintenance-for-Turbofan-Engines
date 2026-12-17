"""Local semantic retrieval with a content-addressed Chroma index."""
import hashlib
import json
import os
import math
import urllib.request
from pathlib import Path

MODEL = 'nomic-embed-text:latest'
ROOT = Path('reports/FD001/copilot')

def load_chunks(path=ROOT/'knowledge_chunks.jsonl'):
    chunks = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not chunks or len({c['id'] for c in chunks}) != len(chunks):
        raise ValueError('Empty or duplicate chunks')
    for c in chunks:
        if not c['text'].strip() or not c['source'] or not 1 <= c['start_line'] <= c['end_line']:
            raise ValueError('Invalid chunk provenance')
    return chunks

def embed(texts, query=False):
    prefix = 'search_query: ' if query else 'search_document: '
    payload = {'model':MODEL,'input':[prefix+t for t in texts], 'truncate':False}
    req = urllib.request.Request(os.environ.get('AERON_OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/') + '/api/embed',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:
        vectors = json.load(response)['embeddings']
    if len(vectors)!=len(texts) or any(len(v)!=768 or not all(math.isfinite(x) for x in v) or not any(v) for v in vectors):
        raise ValueError('Invalid embedding response')
    return vectors

def fingerprint(chunks):
    return hashlib.sha256(json.dumps([MODEL,chunks],sort_keys=True,ensure_ascii=False).encode()).hexdigest()

class Retriever:
    def __init__(self, chunks, directory='.copilot_index', embedding=embed, client=None):
        self.embedding=embedding
        if client is None:
            import chromadb
            client=chromadb.PersistentClient(path=str(directory))
        self.collection=client.get_or_create_collection(name='engine_'+fingerprint(chunks)[:40],metadata={'hnsw:space':'cosine'})
        if self.collection.count()!=len(chunks):
            for start in range(0,len(chunks),16):
                batch=chunks[start:start+16]
                self.collection.upsert(ids=[c['id'] for c in batch],documents=[c['text'] for c in batch],embeddings=embedding([c['text'] for c in batch]),metadatas=[{k:c[k] for k in ('source','start_line','end_line')} for c in batch])
        if self.collection.count()!=len(chunks):
            raise RuntimeError('Index count mismatch')
    def search(self, question, k=4):
        if not isinstance(question,str) or not question.strip() or not isinstance(k,int) or isinstance(k,bool) or k<1:
            raise ValueError('Invalid query or k')
        result=self.collection.query(query_embeddings=self.embedding([question],query=True),n_results=min(k,self.collection.count()),include=['documents','metadatas','distances'])
        return [dict(id=i,text=t,**m,distance=float(d)) for i,t,m,d in zip(result['ids'][0],result['documents'][0],result['metadatas'][0],result['distances'][0])]
