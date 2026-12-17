"""Check required local files without deserializing model artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ('reports/FD001/official_test/predictions.csv', 'reports/FD001/official_test/model_comparison.csv')
INFERENCE = (
    'data/raw/test_FD001.txt',
    'models/FD001/final_xgboost/xgboost_model.json',
    'models/FD001/final_xgboost/model_metadata.json',
    'models/FD001/final_xgboost/preprocessing/scaler.joblib',
    'models/FD001/final_xgboost/preprocessing/preprocessing_config.json',
    'models/FD001/final_lstm/lstm_model.pt',
    'models/FD001/final_lstm/model_metadata.json',
    'models/FD001/final_lstm/preprocessing.joblib',
    'models/FD001/final_anomaly/anomaly_model.joblib',
    'models/FD001/final_anomaly/model_metadata.json',
    'configs/hybrid_final.yaml',
    'reports/FD001/uncertainty/final_calibration.json',
    'reports/FD001/copilot/knowledge_chunks.jsonl',
)
OPTIONAL = ('models/FD001/final_lstm/preprocessing.json', 'data/raw/train_FD001.txt', 'data/raw/RUL_FD001.txt')


def inspect(root=ROOT, benchmark_only=False):
    root = Path(root)
    required = BENCHMARK if benchmark_only else BENCHMARK + INFERENCE
    files, missing = {}, []
    for relative in required + (() if benchmark_only else OPTIONAL):
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            if relative in required:
                missing.append(relative)
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        files[relative] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
    return {'scope': 'benchmark' if benchmark_only else 'inference', 'missing': missing, 'files': files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-only', action='store_true')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    result = inspect(benchmark_only=args.benchmark_only)
    if not result['missing']:
        sys.path.insert(0, str(ROOT))
        from src.dashboard.performance import load_benchmark
        predictions, metrics = load_benchmark(ROOT / 'reports/FD001/official_test')
        result['benchmark'] = {'engines': len(predictions), 'metric_rows': len(metrics)}
    print(json.dumps(result, indent=2))
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if result['missing']:
        print('Required files missing. Restore trusted artifacts before inference.', file=sys.stderr)
        return 1
    print('File checks passed; run live parity and smoke tests separately. No readiness guarantee.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
