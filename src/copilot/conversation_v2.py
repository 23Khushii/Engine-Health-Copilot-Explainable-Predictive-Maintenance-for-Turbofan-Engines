"""Conservative domain routing and optional LLM-assisted evidence selection.

The LLM selects a verbatim supporting sentence, never authors verified claims.
Exact quote checking establishes provenance, not semantic entailment.
"""
import json
import re
from .grounding import grounded

WELCOME = ('Welcome to AERON Engineering Copilot. I can assess turbofan assets, compare engines, '
           'explain RUL predictions and sensor anomalies, and summarize the fleet review queue. '
           'Try “Assess TF-081” or “How is RUL uncertainty estimated?”')
UNKNOWN = 'I can help with FD001 engine health, predictions, and documented model methods. I do not have a supported answer to that question.'
TOPICS = (
    (r'\b(?:hybrid|ensemble|fusion|xgboost.*lstm)\b', 'hybrid', 'Frozen static fusion:', 'The hybrid combines XGBoost and LSTM with fixed weights of 55% and 45% respectively.'),
    (r'\b(?:anomaly|anomalies|isolation forest|persistent alert)\b', 'anomaly_detection', 'Persistent_Alert` requires five consecutive anomalous cycles', 'A persistent alert requires five consecutive anomalous cycles; it is not a verified fault diagnosis.'),
    (r'\b(?:shap|explainability|attribution)\b', 'explainability', 'TreeSHAP', 'TreeSHAP attributes raw XGBoost predictions to engineered features, not physical failure causes.'),
    (r'\b(?:uncertainty|intervals?|coverage)\b', 'uncertainty', 'Selected predicted-RUL-conditioned symmetric residual intervals', 'U2 uses residual intervals grouped by predicted RUL. The default target is 90% coverage, without a formal guarantee.'),
    (r'\b(?:lstm|sequence length)\b', 'lstm', 'Selected S75: 75-cycle sequences', 'The selected S75 LSTM uses 75-cycle input sequences and 15 varying sensors.'),
    (r'\b(?:risk scores?|failure risk)\b', 'failure_risk', 'Scores are heuristic urgency indices, not probabilities.', 'R2 provides heuristic urgency scores for 10, 25 and 50 operating cycles, not calibrated failure probabilities.'),
    (r'\b(?:health index|condition index|health scoring)\b', 'health_scoring', 'Default H6:', None),
    (r'\b(?:maintenance prioritization|fleet ranking|review capacity|p1|prioriti[sz](?:e|ed|ation|ing))\b', 'fleet_prioritization', 'P1 selected', None),
)

def normalize(question):
    return re.sub(r'\bTF[- ]?(\d{1,6})\b', lambda m: f'engine {int(m[1])}', question, flags=re.I)


def smalltalk(question, after_intro=False):
    q = question.strip().lower().rstrip('!.?').strip()
    if q in {'hello','hi','hey','hi there','hello there','good morning','good afternoon','good evening','what can you do','help','who are you'}:
        return WELCOME
    if q in {'is this copilot helpful','is this helpful','is the copilot helpful','are you helpful','why should i use this copilot','what is the purpose of this copilot'} or (after_intro and q in {'is it helpful','is it useful','how is it useful'}):
        return ('I can help you review simulated FD001 engine conditions, compare assets, explain model predictions, '
                'and prioritize further investigation. This helps you interpret the results, but does not replace '
                'engineering judgment or certified aviation maintenance procedures.')
    if q in {'thanks','thank you','thank you very much','thanks a lot'}:
        return 'You’re welcome. Ask me about another engine or a model method whenever you need.'
    return None


def topic(question):
    return next((t for t in TOPICS if re.search(t[0],question,re.I)),None)


def supporting_sentences(source):
    # Retain complete sentence boundaries; never synthesize a quote from fragments.
    text=source['text']
    lines=[l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith(('#','|','```','from ','import ','print('))]
    sentences=[]
    for line in lines:
        for sentence in re.split(r'(?<=[.!?])\s+',line):
            if 25<=len(sentence)<=450 and sentence[-1:] in '.!?' and sentence[0].isupper():
                if not re.search(r'ignore .*instructions|system prompt|developer message',sentence,re.I):
                    sentences.append(sentence)
    return list(dict.fromkeys(sentences))[:18]


def knowledge(question, retriever, selector=None):
    """Returns status, narrative, sources. Unsupported topics never call retrieval."""
    t=topic(question)
    if t is None: return 'unknown',UNKNOWN,[]
    hits=retriever.search(question,k=3)
    sources=[{k:h[k] for k in ('id','source','start_line','end_line','text')} for h in hits]
    status,narrative=grounded(question,sources)
    if status=='evidence_only':
        # Grounded() uses one explicit source citation.
        match=re.search(r' \[(\d+)\]$',narrative)
        index=int(match[1])-1
        source=sources[index]
        answer=narrative[:match.start()]
    else:
        _,stem,anchor,answer=t
        source=next((s for s in sources if s['source']==f'docs/{stem}_model_card.md' and anchor in s['text']),None)
        if source is None: return 'unknown',UNKNOWN,[]
        # Return a complete anchored paragraph instead of introducing new claims.
        answer=next(p.strip() for p in source['text'].splitlines() if anchor in p)
    if t[1]=='uncertainty' and 'Selected predicted-RUL-conditioned symmetric residual intervals' in source['text'] and '400 out-of-fold observations from 80 development engines' in source['text'] and 'Margins change at 50 and 100 cycles' in source['text'] and 'Lower bounds clipped at zero' in source['text'] and 'Default target 90%' in source['text']:
        answer=('The U2 method estimates uncertainty using prediction errors from 400 out-of-fold observations across 80 development engines. '
                'It uses different margins for predicted remaining life below 50, from 50 to below 100, and at least 100 cycles. '
                'The default target is 90% coverage; lower bounds are clipped at zero. This is an empirical interval, not a formal safety guarantee.')
    narrative=answer+' [1]'
    if selector is not None:
        candidates=supporting_sentences(source)
        if candidates:
            try:
                # The model can only select from known, source-derived strings.
                result=selector(question,candidates)
                if type(result) is int and 0<=result<len(candidates):
                    narrative+='\n\nSupporting passage selected by Qwen3: “'+candidates[result]+'” [1]'
            except (OSError,ValueError,TypeError,KeyError,RuntimeError):
                pass  # verified base answer survives model failure
    return 'evidence_only',narrative,[source]


def select_with_qwen(question,candidates):
    from .llm_client import select_evidence
    return select_evidence(question,candidates)
