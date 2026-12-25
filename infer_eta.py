"""Score precomputed ETA features with the frozen no-RCOT quantile models."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


def predict(folder, rows):
    spec = json.loads((folder / "eta.json").read_text(encoding="utf-8"))
    cities = spec["cities"]
    numeric = spec["columns"][:-(len(cities) + 1)]
    data = []
    for row in rows:
        city = row["city"]
        if not isinstance(city, str) or not city:
            raise ValueError("city must be a non-empty string")
        data.append([float(row[k]) for k in numeric] + [float(city == c) for c in cities]
                    + [float(city not in cities)])
    x = np.asarray(data, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("empty or non-finite feature matrix")
    result = []
    for key in ("q10", "q50", "q90"):
        model = lgb.Booster(model_file=str(folder / (key + ".txt")))
        if model.feature_name() != spec["columns"]:
            raise ValueError("Feature order differs from the registered order")
        result.append(model.predict(x, num_threads=1))
    lo, mid, hi = np.sort(np.maximum(np.column_stack(result), 0), axis=1).T
    c = spec["correction"]
    return np.column_stack([lo, mid, hi, np.minimum(np.maximum(lo - c, 0), mid),
                            np.maximum(np.maximum(hi + c, 0), mid)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--rows", type=Path, help="JSON array of snapshot features")
    parser.add_argument("--evaluate", action="store_true", help="Include the label in remaining_minutes")
    args = parser.parse_args()
    spec = json.loads((args.weights / "eta.json").read_bytes())
    numeric = spec["columns"][:-(len(spec["cities"]) + 1)]
    rows = json.loads(args.rows.read_bytes()) if args.rows else [dict.fromkeys(numeric, 0) | {"city": "Hangzhou"}]
    y = predict(args.weights, rows)
    if args.evaluate:
        target = np.array([float(row["remaining_minutes"]) for row in rows])
        if not np.isfinite(target).all():
            parser.error("invalid remaining_minutes")
        print(json.dumps({"n": len(y), "mae_minutes": np.abs(target - y[:, 1]).mean(),
                          "coverage": ((target >= y[:, 3]) & (target <= y[:, 4])).mean()}))
    else:
        for values in y:
            print(json.dumps(dict(zip(("q10", "q50", "q90", "lower", "upper"), values)), allow_nan=False))


if __name__ == "__main__":
    main()
