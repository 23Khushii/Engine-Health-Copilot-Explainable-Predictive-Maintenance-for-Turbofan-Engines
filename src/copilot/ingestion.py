"""Deterministic Markdown ingestion with source line provenance."""
import hashlib
import json
import re
from pathlib import Path

def ingest(root=Path('docs'), max_chars=1400, overlap=200):
    if not 0<=overlap<max_chars: raise ValueError('Invalid chunk settings')
    chunks=[]
    for path in sorted(Path(root).glob('*.md')):
        if not (path.name.endswith('_model_card.md') or path.name in {'unified_intelligence_architecture.md','phase2_final_report.md','copilot_knowledge.md'}): continue
        text=path.read_text(encoding='utf-8'); start=0
        while start<len(text):
            end=min(start+max_chars,len(text))
            if end<len(text) and not text[end].isspace() and not text[end-1].isspace():
                # Prefer a newline or sentence/word boundary, without wasting most of a chunk.
                segment=text[start:end]
                candidates=[m.end() for m in re.finditer(r'\n|[.!?]\s|\s',segment) if m.end()>=max_chars*.6]
                if candidates: end=start+candidates[-1]
            content=text[start:end]
            if content.strip():
                source='docs/'+path.name; key=hashlib.sha256(f'{source}:{start}:{content}'.encode()).hexdigest()
                chunks.append({'id':key,'source':source,'start_line':text.count('\n',0,start)+1,'end_line':text.count('\n',0,end-1)+1,'text':content})
            if end==len(text): break
            next_start=max(start+1,end-overlap)
            # Keep overlap but avoid beginning in the middle of a normal word.
            while next_start<end and not text[next_start-1].isspace() and not text[next_start].isspace():
                next_start+=1
            start=next_start
    if not chunks: raise ValueError('No approved documents found')
    return chunks

def main():
    chunks=ingest(); path=Path('reports/FD001/copilot/knowledge_chunks.jsonl'); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in chunks),encoding='utf-8'); print(f'{len(chunks)} chunks from {len(set(c["source"] for c in chunks))} documents: {path}')
if __name__=='__main__': main()
