import numpy as np
import pandas as pd
import pytest

from reference_eta.data.lade import _density, build_closed_set_snapshots
from reference_eta.data.synthetic import _route_density
from reference_eta.data.v2_snapshots import _build_v2_snapshots


def test_colocated_tasks_count_as_neighbors():
    coords = np.zeros((2, 2))
    assert _density(coords) == pytest.approx(10)
    assert _route_density(coords) == pytest.approx(5)


@pytest.mark.parametrize("version", [1, 2])
def test_future_order_does_not_break_distance_ties(version):
    deliveries = pd.DataFrame(
        {
            "courier_id": "c",
            "city": "sample",
            "work_date": "2026-01-01",
            "accept_time": "2026-01-01 08:00",
            "delivery_time": pd.date_range("2026-01-01 08:01", periods=4, freq="min"),
            "latitude": 0.0,
            "longitude": [0.0, 0.01, -0.01, 0.03],
        }
    )

    def snapshot():
        if version == 1:
            return build_closed_set_snapshots(deliveries).snapshots.iloc[0]
        return _build_v2_snapshots(
            deliveries,
            snapshot_stride=3,
            default_service_minutes=5,
            assumed_speed_kmh=15,
        ).iloc[0]

    before = snapshot()
    deliveries.loc[[1, 2], "delivery_time"] = deliveries.loc[[2, 1], "delivery_time"].values
    after = snapshot()
    for name in ["remaining_workload", "observed_progress", "task_density"]:
        assert before[name] == pytest.approx(after[name])
