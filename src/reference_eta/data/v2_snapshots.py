"""Route snapshots used by both development and final confirmation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .lade import (
    _density,
    _haversine_km,
    _local_xy_km,
    _nearest_neighbor_path_distance_km,
    _path_distance_km,
    _service_minutes,
)


def _entropy(values: pd.Series) -> float:
    counts = values.astype(str).value_counts(dropna=False).to_numpy(dtype=float)
    if len(counts) == 0:
        return 0.0
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum())


def _percentile(values: np.ndarray, q: float, fallback: float = 0.0) -> float:
    if len(values) == 0:
        return fallback
    return float(np.percentile(values.astype(float), q))


def _build_v2_snapshots(
    deliveries: pd.DataFrame,
    *,
    snapshot_stride: int,
    default_service_minutes: float,
    assumed_speed_kmh: float,
) -> pd.DataFrame:
    frame = deliveries.copy()
    frame["accept_time"] = pd.to_datetime(frame["accept_time"], errors="raise")
    frame["delivery_time"] = pd.to_datetime(frame["delivery_time"], errors="raise")
    rows: list[dict[str, object]] = []
    counter = 0

    for (courier_id, work_date), group in frame.groupby(["courier_id", "work_date"], sort=True):
        group = group.sort_values("delivery_time", kind="stable").reset_index(drop=True)
        if len(group) < 4:
            continue
        day_start = min(group["accept_time"].min(), group["delivery_time"].min())

        delivery = group["delivery_time"]
        tied = not delivery.is_unique or delivery.isna().any()
        times = delivery.to_numpy(dtype="datetime64[ns]")
        gaps = np.diff(times).astype("timedelta64[s]").astype(float) / 60.0
        if not tied:
            coords = group[["latitude", "longitude"]].to_numpy(dtype=float)
            distance = np.cumsum(
                [0.0]
                + [
                    _haversine_km(left, right)
                    for left, right in zip(coords[:-1], coords[1:], strict=True)
                ]
            )
            service = np.cumsum(_service_minutes(group, default_service_minutes))
            if "aoi_id" in group:
                aoi = group["aoi_id"].astype(str).to_numpy()
                transitions_by_row = np.r_[0, np.cumsum(aoi[1:] != aoi[:-1])]

        for completed_index in range(0, len(group) - 1, snapshot_stride):
            query_time = group.iloc[completed_index]["delivery_time"]
            if pd.isna(query_time):
                continue
            if tied:
                completed = group.loc[delivery <= query_time].sort_values("delivery_time")
            else:
                completed = group.iloc[: completed_index + 1]
            visible = group.loc[
                (group["accept_time"] <= query_time) & (group["delivery_time"] > query_time)
            ].copy()
            if visible.empty or completed.empty:
                continue

            current = completed.iloc[-1][["latitude", "longitude"]].to_numpy(dtype=float)
            visible_coords = visible[["latitude", "longitude"]].to_numpy(dtype=float)
            visible_services = _service_minutes(visible, default_service_minutes)

            if tied:
                completed_coords = completed[["latitude", "longitude"]].to_numpy(dtype=float)
                distance_km = _path_distance_km(completed_coords)
                service_total = _service_minutes(completed, default_service_minutes).sum()
            else:
                distance_km = distance[completed_index]
                service_total = service[completed_index]
            completed_travel_minutes = distance_km / assumed_speed_kmh * 60.0
            remaining_travel_minutes = (
                _nearest_neighbor_path_distance_km(current, visible_coords)
                / assumed_speed_kmh
                * 60.0
            )
            completed_workload = float(completed_travel_minutes + service_total)
            remaining_workload = float(remaining_travel_minutes + visible_services.sum())
            initial_workload = completed_workload + remaining_workload
            completed_count = int(len(completed))
            total_count = int(completed_count + len(visible))
            observed_progress = completed_workload / max(initial_workload, 1e-6)
            elapsed_minutes = float((query_time - day_start).total_seconds() / 60.0)

            recent = completed.tail(min(3, len(completed)))
            if len(recent) >= 2:
                recent_coords = recent[["latitude", "longitude"]].to_numpy(dtype=float)
                recent_services = _service_minutes(recent.iloc[1:], default_service_minutes)
                recent_workload = (
                    _path_distance_km(recent_coords) / assumed_speed_kmh * 60.0
                    + recent_services.sum()
                )
                recent_elapsed = (
                    recent["delivery_time"].iloc[-1] - recent["delivery_time"].iloc[0]
                ).total_seconds() / 60.0
                recent_pace = float(recent_workload / max(recent_elapsed, 1e-3))
            else:
                recent_pace = float(completed_workload / max(elapsed_minutes, 1.0))

            local_visible = np.vstack([_local_xy_km(coord, current) for coord in visible_coords])
            remaining_spread = float(
                np.mean(np.linalg.norm(local_visible - local_visible.mean(axis=0), axis=1))
            )
            task_density = _density(visible_coords)
            city = str(group.iloc[0]["city"])
            query_hour = query_time.hour + query_time.minute / 60.0

            if "aoi_id" in completed.columns and len(completed) >= 2:
                if tied:
                    completed_aoi = completed["aoi_id"].astype(str).to_numpy()
                    transitions = int(np.sum(completed_aoi[1:] != completed_aoi[:-1]))
                else:
                    transitions = int(transitions_by_row[completed_index])
                aoi_transition_burden = float(transitions / (len(completed) - 1))
                current_aoi = str(completed.iloc[-1]["aoi_id"])
            else:
                aoi_transition_burden = 0.0
                current_aoi = ""

            completed_gaps = gaps[: len(completed) - 1]

            visible_ages = (
                (query_time - visible["accept_time"])
                .dt.total_seconds()
                .div(60.0)
                .clip(lower=0.0)
                .to_numpy(dtype=float)
            )
            visible_accept_span = float(
                (visible["accept_time"].max() - visible["accept_time"].min()).total_seconds() / 60.0
            )
            route_accept_30 = int(
                (
                    (group["accept_time"] <= query_time)
                    & (group["accept_time"] > query_time - pd.Timedelta(minutes=30))
                ).sum()
            )
            route_accept_60 = int(
                (
                    (group["accept_time"] <= query_time)
                    & (group["accept_time"] > query_time - pd.Timedelta(minutes=60))
                ).sum()
            )
            route_done_30 = int(
                (
                    (group["delivery_time"] <= query_time)
                    & (group["delivery_time"] > query_time - pd.Timedelta(minutes=30))
                ).sum()
            )
            route_done_60 = int(
                (
                    (group["delivery_time"] <= query_time)
                    & (group["delivery_time"] > query_time - pd.Timedelta(minutes=60))
                ).sum()
            )
            visible_accept_30 = int(
                (visible["accept_time"] > query_time - pd.Timedelta(minutes=30)).sum()
            )
            visible_accept_60 = int(
                (visible["accept_time"] > query_time - pd.Timedelta(minutes=60)).sum()
            )

            pending_distances = np.asarray(
                [_haversine_km(current, coord) for coord in visible_coords], dtype=float
            )
            centroid = visible_coords.mean(axis=0)
            centroid_distance = _haversine_km(current, centroid)
            pending_aoi = visible.get(
                "aoi_id", pd.Series(["" for _ in range(len(visible))])
            ).astype(str)
            pending_aoi_type = visible.get(
                "aoi_type", pd.Series(["" for _ in range(len(visible))])
            ).astype(str)
            pending_same_aoi = float((pending_aoi == current_aoi).mean()) if current_aoi else 0.0

            snapshot_id = f"LADE-V2-{counter:08d}"
            counter += 1
            next_finish = visible["delivery_time"].min()
            route_finish = visible["delivery_time"].max()

            rows.append(
                {
                    "snapshot_id": snapshot_id,
                    "courier_id": str(courier_id),
                    "work_date": str(work_date),
                    "query_time": query_time.isoformat(),
                    "city": city,
                    "query_hour": query_hour,
                    "elapsed_minutes": elapsed_minutes,
                    "completed_task_count": completed_count,
                    "remaining_task_count": len(visible),
                    "initial_task_count": total_count,
                    "completed_workload": completed_workload,
                    "remaining_workload": remaining_workload,
                    "initial_workload": initial_workload,
                    "observed_progress": observed_progress,
                    "route_phase": completed_count / max(total_count, 1),
                    "recent_pace": recent_pace,
                    "task_density": task_density,
                    "remaining_spread": remaining_spread,
                    "aoi_transition_burden": aoi_transition_burden,
                    "completed_delivery_gap_last_minutes": float(completed_gaps[-1])
                    if len(completed_gaps)
                    else 0.0,
                    "completed_delivery_gap_median_minutes": _percentile(completed_gaps, 50.0),
                    "completed_delivery_gap_p90_minutes": _percentile(completed_gaps, 90.0),
                    "visible_task_age_mean_minutes": float(visible_ages.mean()),
                    "visible_task_age_p90_minutes": _percentile(visible_ages, 90.0),
                    "visible_task_age_max_minutes": float(visible_ages.max()),
                    "visible_accept_span_minutes": visible_accept_span,
                    "visible_accept_count_30m": visible_accept_30,
                    "visible_accept_count_60m": visible_accept_60,
                    "route_accept_count_30m": route_accept_30,
                    "route_accept_count_60m": route_accept_60,
                    "route_completion_count_30m": route_done_30,
                    "route_completion_count_60m": route_done_60,
                    "current_to_pending_min_km": float(pending_distances.min()),
                    "current_to_pending_mean_km": float(pending_distances.mean()),
                    "current_to_pending_p90_km": _percentile(pending_distances, 90.0),
                    "current_to_pending_max_km": float(pending_distances.max()),
                    "current_to_pending_centroid_km": float(centroid_distance),
                    "pending_unique_aoi_count": int(pending_aoi.nunique(dropna=False)),
                    "pending_aoi_entropy": _entropy(pending_aoi),
                    "pending_same_aoi_fraction": pending_same_aoi,
                    "pending_unique_aoi_type_count": int(pending_aoi_type.nunique(dropna=False)),
                    "target_next_minutes": float((next_finish - query_time).total_seconds() / 60.0),
                    "target_route_remaining_minutes": float(
                        (route_finish - query_time).total_seconds() / 60.0
                    ),
                }
            )

    if not rows:
        raise RuntimeError("No V2 snapshots could be constructed")
    return (
        pd.DataFrame(rows)
        .sort_values(["work_date", "query_time"], kind="stable")
        .reset_index(drop=True)
    )
