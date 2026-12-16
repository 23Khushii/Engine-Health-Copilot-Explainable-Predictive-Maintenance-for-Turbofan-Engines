"""Single-turn CLI; use observed test histories, never actual RUL labels."""
import argparse
import json
from .assistant import Copilot
from .session import Session
from .retrieval import Retriever, load_chunks
from src.intelligence.engine import HealthIntelligenceEngine
from src.preprocessing.data_loader import load_dataset

def main():
    p=argparse.ArgumentParser(); p.add_argument('question',nargs='?'); args=p.parse_args()
    c=Copilot(load_dataset(split='test'),HealthIntelligenceEngine(),Retriever(load_chunks()))
    session=Session(c,strict_knowledge=True)
    if args.question is not None:
        print(json.dumps(session.answer(args.question),indent=2,allow_nan=False,ensure_ascii=False)); return
    while True:
        try: q=input('Copilot> ')
        except (EOFError,KeyboardInterrupt): break
        if q.strip().lower() in (':quit','quit','exit',':exit','q'): break
        if not q.strip(): continue
        if q.strip()==':reset': session.reset(); continue
        print(json.dumps(session.answer(q),indent=2,allow_nan=False,ensure_ascii=False))
if __name__=='__main__': main()
