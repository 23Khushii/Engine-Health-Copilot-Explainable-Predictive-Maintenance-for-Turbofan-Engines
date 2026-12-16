from src.copilot.grounding import grounded
from src.copilot.session import Session
from tests.test_copilot_batch3 import make

def test_supported():
    s=dict(source='docs/failure_risk_model_card.md',text='Scores are heuristic urgency indices, not probabilities.')
    status,answer=grounded('Are risk scores probabilities?', [s])
    assert status=='evidence_only' and 'not calibrated' in answer and '[1]' in answer

def test_wrong_source():
    assert grounded('Are risk scores probabilities?', [dict(source='wrong',text='Scores are heuristic urgency indices, not probabilities.')])[0]=='unknown'

def test_unknown():
    assert grounded('What is the weather?', [])[0]=='unknown'

def test_strict_bypasses_generation():
    def fail(*a): raise AssertionError('unexpected LLM call')
    assert Session(make(fail),strict_knowledge=True).answer('What is the weather?')['status']=='unknown'
