"""Conservative curated answers; exact evidence checks, not semantic entailment."""
import re
RULES = [
(r'risk.*probabilit', 'failure_risk', 'Scores are heuristic urgency indices, not probabilities.', 'No. The R2 scores express heuristic urgency, not calibrated failure probabilities.'),
(r'health.*(formula|calculat|index)', 'health_scoring', 'Default H6:', None),
(r'(uncertainty|interval).*(calculat|estimat|calibrat)|how.*uncertainty', 'uncertainty', 'Selected predicted-RUL-conditioned symmetric residual intervals', None),
(r'(shap|attribution).*(limit|caus)', 'explainability', 'no physical causal claims', None),
(r'(prioriti[sz]|rank).*maintenance|how.*prioriti[sz]', 'fleet_prioritization', 'P1 selected', None),
]
def grounded(question, sources):
    for pattern, stem, anchor, answer in RULES:
        if not re.search(pattern, question, re.I): continue
        for i,s in enumerate(sources,1):
            if s['source'] != f'docs/{stem}_model_card.md' or anchor not in s['text']: continue
            if answer is None:
                # Quote the actual paragraph, never synthesize unsupported claims.
                answer=next(p.strip() for p in s['text'].split('\n') if anchor in p)
            return 'evidence_only', f'{answer} [{i}]'
    return 'unknown', 'No supported answer found in the approved knowledge rules. Retrieved passages are not verified answers.'
