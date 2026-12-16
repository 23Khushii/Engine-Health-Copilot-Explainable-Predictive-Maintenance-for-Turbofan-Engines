"""Validate and present the API snapshot without recomputing prediction/ranking."""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .client import DashboardError

PRIORITIES = ('Immediate', 'Urgent', 'Scheduled', 'Monitor', 'Routine')
HEALTH_STATES = ('Critical', 'Poor', 'Fair', 'Good', 'Healthy')
PRIORITY_COLORS = dict(zip(PRIORITIES, ('#F87171', '#FB923C', '#FACC15', '#60A5FA', '#34D399')))
TABLE_COLUMNS = ('Fleet_Rank', 'engine_id', 'cycle', 'Ensemble_RUL', 'RUL_Lower', 'RUL_Upper',
                 'Health_Index', 'Health_Status', 'Maintenance_Priority', 'Persistent_Alert',
                 'Risk_10', 'Risk_25', 'Risk_50', 'Selected_For_Review', 'Reason_Codes')
NUMERIC = ('Ensemble_RUL', 'RUL_Lower', 'RUL_Upper', 'Health_Index', 'Risk_10', 'Risk_25', 'Risk_50')


@dataclass(frozen=True)
class FleetSnapshot:
    summary: dict
    configuration: dict
    frame: pd.DataFrame
    limitations: tuple


def _require(condition, message):
    if not condition:
        raise DashboardError('Invalid fleet snapshot: ' + message)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def parse_fleet(report, capacity):
    """Reject inconsistent/malformed data; preserve server rank and selection."""
    _require(type(capacity) is int and 0 <= capacity <= 100, 'invalid requested capacity')
    _require(isinstance(report, dict) and report.get('schema_version') == '1.0', 'unsupported schema version')
    summary, config, rows, limitations = (report.get(k) for k in ('summary','configuration','engines','limitations'))
    _require(isinstance(summary, dict) and isinstance(config, dict), 'missing summary or configuration')
    _require(config.get('dataset') == 'FD001' and config.get('research_only') is True and config.get('ranking') == 'P1', 'unexpected dataset or ranking configuration')
    _require(isinstance(rows, list) and len(rows) > 0, 'missing engine rows')
    _require(isinstance(limitations, list) and all(isinstance(x, str) for x in limitations), 'invalid limitations')
    n = len(rows)
    _require(capacity <= n <= 100, 'invalid fleet size or capacity')
    for row in rows:
        _require(isinstance(row, dict) and all(k in row for k in TABLE_COLUMNS), 'missing engine fields')
        _require(all(type(row[k]) is int and row[k] > 0 for k in ('engine_id','cycle','Fleet_Rank')), 'invalid engine identifiers')
        _require(all(_number(row[k]) for k in NUMERIC), 'non-finite or non-numeric prediction')
        _require(0 <= row['RUL_Lower'] <= row['Ensemble_RUL'] <= row['RUL_Upper'], 'invalid RUL interval')
        _require(0 <= row['Health_Index'] <= 100 and 0 <= row['Risk_10'] <= row['Risk_25'] <= row['Risk_50'] <= 100, 'score outside range or nonmonotone risk')
        _require(row['Maintenance_Priority'] in PRIORITIES and row['Health_Status'] in HEALTH_STATES, 'invalid category')
        _require(type(row['Selected_For_Review']) is bool and type(row['Persistent_Alert']) is bool, 'invalid boolean flags')
        _require(isinstance(row['Reason_Codes'], str), 'invalid reason codes')
    frame = pd.DataFrame(rows).sort_values('Fleet_Rank').reset_index(drop=True)
    _require(frame.engine_id.is_unique and frame.Fleet_Rank.tolist() == list(range(1,n+1)), 'duplicate engine or invalid ranks')
    _require(frame.RUL_Lower.is_monotonic_increasing, 'P1 rank not ordered by lower RUL bound')
    selected = frame.Selected_For_Review
    _require((selected == (frame.Fleet_Rank <= capacity)).all(), 'review flags do not match requested capacity')
    urgent = frame.Maintenance_Priority.isin(PRIORITIES[:2])
    counts = frame.Maintenance_Priority.value_counts().to_dict()
    expected = dict(engines=n, review_capacity=capacity, persistent_alerts=int(frame.Persistent_Alert.sum()),
                    immediate_or_urgent=int(urgent.sum()), urgent_not_selected=int((urgent & ~selected).sum()))
    _require(all(type(summary.get(k)) is int and summary[k] == v for k,v in expected.items()), 'summary counts disagree with rows')
    _require(summary.get('priority_counts') == counts, 'priority counts disagree with rows')
    for key, col in [('mean_rul','Ensemble_RUL'), ('mean_health','Health_Index')]:
        _require(_number(summary.get(key)) and np.isclose(summary[key], frame[col].mean(), rtol=1e-8, atol=1e-8), 'summary mean disagrees with rows')
    return FleetSnapshot(dict(summary), dict(config), frame, tuple(limitations))


def priority_counts(snapshot):
    return pd.DataFrame({'Priority': list(PRIORITIES), 'Engines': [snapshot.summary['priority_counts'].get(p,0) for p in PRIORITIES]})


def review_queue(snapshot):
    return snapshot.frame.loc[snapshot.frame.Selected_For_Review].copy()


def unselected_urgent(snapshot):
    f = snapshot.frame
    return f.loc[f.Maintenance_Priority.isin(PRIORITIES[:2]) & ~f.Selected_For_Review].copy()


def filter_fleet(snapshot, priorities=PRIORITIES, engine_id=None, alerts_only=False, selected_only=False):
    f = snapshot.frame
    mask = f.Maintenance_Priority.isin(priorities)
    if engine_id is not None:
        mask &= f.engine_id.eq(engine_id)
    if alerts_only:
        mask &= f.Persistent_Alert
    if selected_only:
        mask &= f.Selected_For_Review
    return f.loc[mask].copy()


def display_table(frame):
    return frame.loc[:,list(TABLE_COLUMNS)].copy()


def csv_bytes(frame):
    # Export original numerical precision; exclude free-text reason codes from formula execution.
    out = display_table(frame)
    out['Reason_Codes'] = out['Reason_Codes'].map(lambda x: "'"+x if x.lstrip().startswith(('=', '+', '-', '@')) else x)
    return out.to_csv(index=False).encode('utf-8-sig')
