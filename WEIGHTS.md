# Reference-state ETA quantile models

The LaDe confirmatory run retained the baseline without RCOT. Download its three LightGBM quantile models, feature order and conformal correction to estimate remaining route time.

## Files and integrity

The original `quantile_champion.joblib` matches the local run manifest (SHA-256 `f5faaee9f19a23925a281607c4cc7ee1aec9a41ecb3a9392259fba942d7ae0ec`). Each text model contains 500 trees. The 80% interval uses a 14.197509 minute correction from 1,317 calibration snapshots. The release contains no courier histories, route records, database files or Python pickles. Obtain [LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe) separately.

Download [eta-weights-v1.zip](https://github.com/ReviveCoding/reference-state-last-mile-eta/releases/download/eta-weights-v1/eta-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/reference-state-last-mile-eta/releases/download/eta-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/eta-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.11 or later with LightGBM 4.6 and NumPy. The default is a numerical check on one synthetic row. For batch scoring provide a JSON array with `city` plus the 17 numeric features listed before the city indicators in `eta.json`. The output is in minutes. Unknown cities use the final indicator.

~~~sh
python -m pip install lightgbm==4.6.0 numpy
python infer_eta.py weights
python infer_eta.py weights --rows snapshots.json
~~~

For evaluation, use the exact chronological splits in the archived `lade_raw_confirmatory_baseline_v1` run. Start with `test_snapshots.csv` and repeat for `validation_snapshots.csv`.

~~~sh
python - <<'PY'
import csv, json
with open('test_snapshots.csv', encoding='utf-8-sig') as src:
    rows = list(csv.DictReader(src))
for row in rows:
    row['remaining_minutes'] = float(row['target_route_remaining_minutes'])
with open('eval.json', 'w') as f:
    json.dump(rows, f)
PY
python infer_eta.py weights --rows eval.json --evaluate
~~~

The score uses remaining route time. It excludes the next-stop target and outcome fields from the predictors. Predictions are clipped at zero and sorted before applying the conformal correction. Independently regenerated snapshots can differ from the archive.

## Verification scope

Replay on 2,106 validation snapshots reproduced 83.9822 minutes of median-model MAE. The 2,883 test snapshots yielded 84.8334 minutes of MAE and 82.4488% interval coverage. RCOT remained on hold. These results belong to the archived confirmatory cohort, separate from the packaged sample and any full-dataset claim.
