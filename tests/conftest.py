import matplotlib
import pandas as pd
import pytest

from src.preprocessing.data_loader import SENSOR_COLUMNS

matplotlib.use("Agg", force=True)
@pytest.fixture
def sample_data():
    """Create synthetic C-MAPSS engine data."""

    records = []

    for engine_id in range(1, 6):

        for cycle in range(1, 11):

            row = {
                "engine_id": engine_id,
                "cycle": cycle,
                "setting_1": 0.0,
                "setting_2": 0.0,
                "setting_3": 100.0
            }

            for i, sensor in enumerate(
                SENSOR_COLUMNS, start=1
            ):

                if i == 1:
                    row[sensor] = 518.67

                else:
                    row[sensor] = (
                        i * 10
                        + cycle * 0.5
                        + engine_id * 0.1
                    )

            records.append(row)

    return pd.DataFrame(records)
