"""Development-only grid search; no official test access."""
import itertools
from pathlib import Path
import pandas as pd
import yaml
from src.evaluation.cross_validation import load_development_data, get_fold_data
from src.models.rul_target_experiment import load_cv_plan
from .isolation_forest import AnomalyModel
from .anomaly_evaluation import evaluate

def main():
    cfg = yaml.safe_load(Path("configs/anomaly_detection.yaml").read_text())
    data = load_development_data("FD001")
    plan = load_cv_plan("FD001")
    output = Path("reports/FD001/anomaly_experiment")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode, window, trees in itertools.product(cfg["modes"],cfg["reference_cycles"],cfg["n_estimators"]):
        for fold in plan["folds"]:
            train, val = get_fold_data(data, fold)
            model = AnomalyModel(mode,window,trees,cfg["seed"]).fit(train)
            scores = model.score(val)
            for p in cfg["percentiles"]:
                threshold = model.threshold(p)
                rows.append(dict(Mode=mode, Reference_Cycles=window, Trees=trees, Percentile=p, Fold=fold["fold_id"], Threshold=threshold, **evaluate(scores,threshold)))
        print(mode,window,trees,"completed",flush=True)
        pd.DataFrame(rows).to_csv(output/"fold_metrics.csv",index=False)
    df = pd.DataFrame(rows)
    keys = ["Mode","Reference_Cycles","Trees","Percentile"]
    summary = df.groupby(keys,as_index=False)[["Early_Alert_Rate","Late_Alert_Rate","Separation","Mean_Progression"]].mean().sort_values("Separation",ascending=False)
    summary.to_csv(output/"comparison.csv",index=False)
    print(summary.head(15).to_string(index=False))
    print("Threshold evaluations:",len(df))

if __name__ == "__main__":
    main()
