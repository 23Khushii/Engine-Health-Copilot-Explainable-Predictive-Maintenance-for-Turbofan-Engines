import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.api.service import EngineService
from src.api.sensors import CHANNELS, sensor_history


def fixture():
    return pd.DataFrame([{'engine_id': e, 'cycle': c, **{k: float(c+i) for i,k in enumerate(CHANNELS)}, 'RUL': 99} for e in (1,38) for c in (1,2,3)])


def test_endpoint_raw_only():
    client = TestClient(create_app(EngineService(history=fixture())))
    r = client.get('/api/v1/engines/38/sensors')
    assert r.status_code == 200
    d = r.json()
    assert d['engine_id'] == 38 and d['observations'] == 3 and d['research_only'] is True
    assert d['channels'] == CHANNELS
    assert list(d['history'][0]) == ['cycle', *CHANNELS]
    assert d['history'][2]['sensor_21'] == 23
    assert all('RUL' not in row for row in d['history'])


def test_unknown_engine():
    assert TestClient(create_app(EngineService(history=fixture()))).get('/api/v1/engines/999/sensors').status_code == 404


@pytest.mark.parametrize('bad',['missing','gap','duplicate','nan','inf'])
def test_invalid_history(bad):
    f = fixture()
    if bad == 'missing': f = f.drop(columns='sensor_21')
    if bad == 'gap': f.loc[5,'cycle'] = 4
    if bad == 'duplicate': f.loc[5,'cycle'] = 2
    if bad == 'nan': f.loc[5,'sensor_4'] = np.nan
    if bad == 'inf': f.loc[5,'sensor_4'] = np.inf
    with pytest.raises(ValueError): sensor_history(f,38)


def test_sorting_without_mutation():
    f = fixture().iloc[::-1].copy()
    before = f.copy()
    assert [r['cycle'] for r in sensor_history(f,38)['history']] == [1,2,3]
    pd.testing.assert_frame_equal(f,before)
