"""Read-only official benchmark, revalidated from the saved predictions."""
from .errors import RequestError


def benchmark_data():
    from src.dashboard.performance import load_benchmark
    from src.dashboard.client import DashboardError
    from src.intelligence.serialization import records
    try:
        predictions, metrics = load_benchmark()
    except DashboardError as exc:
        raise RequestError(503, 'Official benchmark missing or inconsistent. Restore reports/FD001/official_test.') from exc
    return {'dataset': 'FD001', 'research_only': True,
            'evaluation': 'Saved official test endpoints; retrospective evaluation, not new inference.',
            'metrics': records(metrics), 'predictions': records(predictions)}
