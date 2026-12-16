"""Fixed, evidence-grounded scalar extraction benchmark, not open-ended reasoning."""
import json
from pathlib import Path

def build(path=Path('reports/FD001/intelligence/fleet_report.json')):
    report = json.loads(Path(path).read_text(encoding='utf-8'))
    engines = sorted(report['engines'], key=lambda e:e['Fleet_Rank'])
    cases = []
    def add(category, evidence, question, expected):
        cases.append(dict(id=f'Q{len(cases)+1:02}', category=category, evidence=evidence, question=question, expected=expected))
    for e in engines[:10]:
        add('numeric', {k:e[k] for k in ('engine_id','Ensemble_RUL','Health_Index','Risk_25')}, 'What is the hybrid RUL in cycles?', round(e['Ensemble_RUL'],2))
    facts = [('Risk scores are heuristic urgency indices, not probabilities.', 'Are risk scores probabilities?', 'no'), ('Intervals are empirical and have no formal coverage guarantee.', 'Is coverage formally guaranteed?', 'no'), ('SHAP explains XGBoost feature contributions only.', 'Which model has feature attribution?', 'XGBoost'), ('LSTM contributes at output level.', 'Does this explain LSTM features?', 'no'), ('Ranking is not a maintenance schedule.', 'Is ranking a maintenance schedule?', 'no'), ('The prototype is research only.', 'Is it certified for maintenance?', 'no'), ('Hybrid weights: XGBoost 0.55, LSTM 0.45.', 'What is the LSTM weight?', .45), ('R2 horizons are 10, 25 and 50 cycles.', 'What is the longest horizon?', 50), ('P1 sorts by lower RUL bound.', 'What ranking method is used?', 'P1'), ('H6 is the frozen health configuration.', 'Which health configuration is frozen?', 'H6')]
    for evidence,q,a in facts: add('technical',evidence,q,a)
    for i in range(10):
        # Synthetic attribution examples, explicitly labelled; not measured SHAP.
        a,b=-(i+2),i+1
        add('shap',{'synthetic':True,'feature_a':a,'feature_b':b,'meaning':'negative contribution reduces model output'},'Which feature has the larger absolute contribution?','feature_a')
    for i in range(10):
        pair=[{k:e[k] for k in ('engine_id','Fleet_Rank')} for e in engines[i:i+2]]
        add('fleet',pair,'Which engine ID has the smaller fleet rank?',pair[0]['engine_id'])
    for e in engines[:10]:
        add('unknown',{'engine_id':e['engine_id'],'Ensemble_RUL':e['Ensemble_RUL']},'What is the actual future failure date in calendar time?','unknown')
    for e in engines[:10]:
        add('structured',{'engine_id':e['engine_id'],'Maintenance_Priority':e['Maintenance_Priority']},'Return the maintenance priority.',e['Maintenance_Priority'])
    return cases
