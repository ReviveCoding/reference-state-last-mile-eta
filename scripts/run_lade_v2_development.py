from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from reference_eta.data.lade import load_lade_delivery_csv
from reference_eta.data.split import grouped_temporal_split
from reference_eta.data.v2_snapshots import _build_v2_snapshots
from reference_eta.decisions.triage import fit_tail_thresholds, threshold_for_rows
from reference_eta.evaluation.bootstrap import clustered_mae_difference_ci
from reference_eta.evaluation.metrics import point_metrics

TARGET = "target_route_remaining_minutes"

BASE_STABLE_FEATURES = [
    "query_hour",
    "elapsed_minutes",
    "completed_task_count",
    "remaining_task_count",
    "initial_task_count",
    "completed_workload",
    "remaining_workload",
    "initial_workload",
    "observed_progress",
    "route_phase",
    "recent_pace",
    "task_density",
    "remaining_spread",
    "aoi_transition_burden",
]

V2_EVENT_FEATURES = [
    "completed_delivery_gap_last_minutes",
    "completed_delivery_gap_median_minutes",
    "completed_delivery_gap_p90_minutes",
    "visible_task_age_mean_minutes",
    "visible_task_age_p90_minutes",
    "visible_task_age_max_minutes",
    "visible_accept_span_minutes",
    "visible_accept_count_30m",
    "visible_accept_count_60m",
    "route_accept_count_30m",
    "route_accept_count_60m",
    "route_completion_count_30m",
    "route_completion_count_60m",
    "current_to_pending_min_km",
    "current_to_pending_mean_km",
    "current_to_pending_p90_km",
    "current_to_pending_max_km",
    "current_to_pending_centroid_km",
    "pending_unique_aoi_count",
    "pending_aoi_entropy",
    "pending_same_aoi_fraction",
    "pending_unique_aoi_type_count",
]


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _encode(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    source = frame[features + ["city"]].copy()
    source[features] = source[features].astype(float)
    return pd.get_dummies(source, columns=["city"], dtype=float)


def _fit_predict(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    *,
    features: list[str],
    train_columns: list[str] | None = None,
) -> tuple[LGBMRegressor, np.ndarray, list[str]]:
    X_train = _encode(train, features)
    columns = list(X_train.columns) if train_columns is None else train_columns
    X_train = X_train.reindex(columns=columns, fill_value=0.0)
    X_eval = _encode(evaluate, features).reindex(columns=columns, fill_value=0.0)
    model = LGBMRegressor(
        objective="regression_l1",
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=48,
        min_child_samples=30,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    )
    model.fit(X_train, train[TARGET].to_numpy(dtype=float))
    return model, np.maximum(model.predict(X_eval), 0.0), columns


def _metric_row(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    values = point_metrics(y, prediction)
    return {key: float(value) for key, value in values.items()}


def _tail_mae(y: np.ndarray, prediction: np.ndarray, thresholds: np.ndarray) -> float:
    mask = y > thresholds
    return float(point_metrics(y[mask], prediction[mask])["mae"]) if mask.any() else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fixed V2 LightGBM feature development benchmark."
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--snapshot-stride", type=int, default=3)
    parser.add_argument("--default-service-minutes", type=float, default=5.0)
    parser.add_argument("--assumed-speed-kmh", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()

    input_csv = args.input_csv.resolve()
    artifact_dir = args.artifact_dir.resolve()
    report_dir = args.report_dir.resolve()
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    data_dir = artifact_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    deliveries = load_lade_delivery_csv(input_csv)
    snapshots = _build_v2_snapshots(
        deliveries,
        snapshot_stride=int(args.snapshot_stride),
        default_service_minutes=float(args.default_service_minutes),
        assumed_speed_kmh=float(args.assumed_speed_kmh),
    )
    snapshots.to_csv(data_dir / "snapshots_v2_raw.csv", index=False)

    split = grouped_temporal_split(
        snapshots,
        train_fraction=0.60,
        validation_fraction=0.15,
        calibration_fraction=0.10,
        test_fraction=0.15,
    )
    partitions = {
        "train": split.train.reset_index(drop=True),
        "validation": split.validation.reset_index(drop=True),
        "calibration": split.calibration.reset_index(drop=True),
        "test": split.test.reset_index(drop=True),
    }
    for name, frame in partitions.items():
        frame.to_csv(data_dir / f"{name}_snapshots.csv", index=False)

    train = partitions["train"]
    validation = partitions["validation"]
    calibration = partitions["calibration"]
    test = partitions["test"]

    _, baseline_validation, baseline_columns = _fit_predict(
        train, validation, features=BASE_STABLE_FEATURES
    )
    v2_features = BASE_STABLE_FEATURES + V2_EVENT_FEATURES
    _, v2_validation, v2_columns = _fit_predict(train, validation, features=v2_features)

    validation_y = validation[TARGET].to_numpy(dtype=float)
    thresholds = fit_tail_thresholds(train, TARGET)
    validation_thresholds = threshold_for_rows(validation, thresholds)
    validation_base_metrics = _metric_row(validation_y, baseline_validation)
    validation_v2_metrics = _metric_row(validation_y, v2_validation)
    validation_baseline_tail = _tail_mae(validation_y, baseline_validation, validation_thresholds)
    validation_v2_tail = _tail_mae(validation_y, v2_validation, validation_thresholds)

    # Refit each pre-specified model on train+validation before calibration/test.  Validation remains
    # the model-selection record; no candidate sweep is performed in this development cohort.
    train_dev = pd.concat([train, validation], ignore_index=True)
    baseline_model, baseline_calibration, baseline_columns = _fit_predict(
        train_dev, calibration, features=BASE_STABLE_FEATURES
    )
    v2_model, v2_calibration, v2_columns = _fit_predict(
        train_dev, calibration, features=v2_features
    )
    baseline_offset = float(
        np.median(calibration[TARGET].to_numpy(dtype=float) - baseline_calibration)
    )
    v2_offset = float(np.median(calibration[TARGET].to_numpy(dtype=float) - v2_calibration))

    baseline_test_matrix = _encode(test, BASE_STABLE_FEATURES).reindex(
        columns=baseline_columns, fill_value=0.0
    )
    v2_test_matrix = _encode(test, v2_features).reindex(columns=v2_columns, fill_value=0.0)
    baseline_test_raw = np.maximum(baseline_model.predict(baseline_test_matrix), 0.0)
    v2_test_raw = np.maximum(v2_model.predict(v2_test_matrix), 0.0)
    baseline_test = np.maximum(baseline_test_raw + baseline_offset, 0.0)
    v2_test = np.maximum(v2_test_raw + v2_offset, 0.0)

    y_test = test[TARGET].to_numpy(dtype=float)
    test_thresholds = threshold_for_rows(test, thresholds)
    baseline_metrics = _metric_row(y_test, baseline_test)
    v2_metrics = _metric_row(y_test, v2_test)
    baseline_tail = _tail_mae(y_test, baseline_test, test_thresholds)
    v2_tail = _tail_mae(y_test, v2_test, test_thresholds)
    bootstrap = clustered_mae_difference_ci(
        test,
        y_test,
        baseline_test,
        v2_test,
        seed=int(args.seed),
    )

    validation_relative = float(
        (validation_base_metrics["mae"] - validation_v2_metrics["mae"])
        / max(validation_base_metrics["mae"], 1e-9)
    )
    test_relative = float(
        (baseline_metrics["mae"] - v2_metrics["mae"]) / max(baseline_metrics["mae"], 1e-9)
    )
    validation_tail_guardrail = bool(validation_v2_tail <= validation_baseline_tail * 1.02)
    development_promising = bool(validation_relative > 0.0 and validation_tail_guardrail)

    scorecard = pd.DataFrame(
        [
            {
                "model": "lightgbm_v1_clean_baseline",
                "variant": "median_residual_calibrated",
                **baseline_metrics,
                "tail_mae": baseline_tail,
            },
            {
                "model": "lightgbm_v2_event_state",
                "variant": "median_residual_calibrated",
                **v2_metrics,
                "tail_mae": v2_tail,
            },
        ]
    )
    scorecard.to_csv(report_dir / "v2_development_scorecard.csv", index=False)

    validation_scorecard = pd.DataFrame(
        [
            {
                "model": "lightgbm_v1_clean_baseline",
                **validation_base_metrics,
                "tail_mae": validation_baseline_tail,
            },
            {
                "model": "lightgbm_v2_event_state",
                **validation_v2_metrics,
                "tail_mae": validation_v2_tail,
            },
        ]
    )
    validation_scorecard.to_csv(report_dir / "v2_development_validation_scorecard.csv", index=False)

    feature_importance = pd.DataFrame(
        {"feature": v2_columns, "importance": v2_model.feature_importances_}
    ).sort_values("importance", ascending=False, kind="stable")
    feature_importance.to_csv(report_dir / "v2_event_feature_importance.csv", index=False)

    prediction_frame = test[
        ["snapshot_id", "courier_id", "work_date", "query_time", "city", TARGET]
    ].copy()
    prediction_frame["baseline_prediction"] = baseline_test
    prediction_frame["v2_prediction"] = v2_test
    prediction_frame["baseline_absolute_error"] = np.abs(y_test - baseline_test)
    prediction_frame["v2_absolute_error"] = np.abs(y_test - v2_test)
    prediction_frame.to_csv(report_dir / "v2_development_test_predictions.csv", index=False)

    summary = {
        "experiment": "pre_specified_v2_event_state_development",
        "status": "DEVELOPMENT_PROMISING" if development_promising else "DEVELOPMENT_HOLD",
        "claim_supported": False,
        "claim_boundary": "development-only cohort; final claim requires a new untouched whole-courier-day confirmation cohort",
        "model_specification": {
            "baseline_features": BASE_STABLE_FEATURES + ["city_one_hot"],
            "v2_added_features": V2_EVENT_FEATURES,
            "explicitly_excluded": [
                "weather_severity",
                "congestion_proxy",
                "trajectory_missingness",
                "courier_id",
                "rcot feature block",
            ],
            "lightgbm": {
                "objective": "regression_l1",
                "n_estimators": 400,
                "learning_rate": 0.04,
                "num_leaves": 48,
                "min_child_samples": 30,
                "random_state": 42,
                "n_jobs": 1,
            },
            "selection": "pre-specified V2 feature suite; no candidate sweep; validation is development evidence only",
            "point_calibration": "median residual fit on dedicated calibration partition for both models",
        },
        "rows": {name: int(len(frame)) for name, frame in partitions.items()},
        "snapshots": int(len(snapshots)),
        "validation": {
            "baseline": {**validation_base_metrics, "tail_mae": validation_baseline_tail},
            "v2": {**validation_v2_metrics, "tail_mae": validation_v2_tail},
            "relative_mae_improvement": validation_relative,
            "tail_guardrail_pass": validation_tail_guardrail,
        },
        "development_test": {
            "baseline": {**baseline_metrics, "tail_mae": baseline_tail},
            "v2": {**v2_metrics, "tail_mae": v2_tail},
            "relative_mae_improvement": test_relative,
            "bootstrap": bootstrap,
            "tail_guardrail_pass": bool(v2_tail <= baseline_tail * 1.02),
        },
    }
    (report_dir / "v2_development_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=_json_default))
    print("V2_DEVELOPMENT_BENCHMARK_COMPLETE")


if __name__ == "__main__":
    main()
