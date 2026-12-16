"""Deterministic Markdown ingestion with source line provenance."""
import hashlib
import json
from pathlib import Path

def ingest(root=Path('docs'), max_chars=1400, overlap=200):
    if not 0<=overlap<max_chars: raise ValueError('Invalid chunk settings')
    chunks=[]
    for path in sorted(Path(root).glob('*.md')):
        if not (path.name.endswith('_model_card.md') or path.name in {'unified_intelligence_architecture.md','phase2_final_report.md','copilot_knowledge.md'}): continue
        text=path.read_text(encoding='utf-8'); start=0
        while start<len(text):
            end=min(start+max_chars,len(text)); content=text[start:end]
            if content.strip():
                source='docs/'+path.name; key=hashlib.sha256(f'{source}:{start}:{content}'.encode()).hexdigest()
                chunks.append({'id':key,'source':source,'start_line':text.count('\n',0,start)+1,'end_line':text.count('\n',0,end-1)+1,'text':content})
            if end==len(text): break
            start=end-overlap
    if not chunks: raise ValueError('No approved documents found')
    return chunks

def main():
    chunks=ingest(); path=Path('reports/FD001/copilot/knowledge_chunks.jsonl'); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in chunks),encoding='utf-8'); print(f'{len(chunks)} chunks from {len(set(c["source"] for c in chunks))} documents: {path}')
if __name__=='__main__': main()
