"""Single-turn CLI; use observed test histories, never actual RUL labels."""
import argparse
import json
from .assistant import Copilot
from .retrieval import Retriever, load_chunks
from src.intelligence.engine import HealthIntelligenceEngine
from src.preprocessing.data_loader import load_dataset

def main():
    p=argparse.ArgumentParser(); p.add_argument('question'); args=p.parse_args()
    c=Copilot(load_dataset(split='test'),HealthIntelligenceEngine(),Retriever(load_chunks()))
    print(json.dumps(c.answer(args.question),indent=2,allow_nan=False))
if __name__=='__main__': main()
