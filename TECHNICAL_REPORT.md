# Remaining route time from delivery events

Technical report · reference-state-last-mile-eta

The V2 study asks whether recent delivery events help predict the minutes remaining in a courier's workday. The matched comparison holds LightGBM and median-residual calibration fixed and changes the information used to represent the route.

## From workdays to snapshots

The final LaDe cohort contains 1,716 courier-days and 39,941 normalized rows. Earlier pilot, confirmation and development courier-days were excluded. The held-out comparison uses 2,921 snapshots. A snapshot can include elapsed time, completed delivery gaps and the ages of tasks visible at the query time. A later task cannot be counted as known work.

Snapshots from one courier-day share a trajectory. Resample whole courier-day groups together for the two models. Within each draw, concatenate the errors of the sampled groups before taking each mean. A longer group therefore contributes more snapshots.

## Two estimates of the change

| Error in minutes | V1 | V2 |
| --- | ---: | ---: |
| Validation MAE | 84.50 | 80.64 |
| Final MAE | 75.43 | 73.98 |
| Final median absolute error | 41.83 | 40.13 |
| Final tail MAE | 244.14 | 240.83 |

Subtracting the final MAEs gives −1.45 minutes, a 1.92% reduction. The bootstrap function returns the mean of the resampled differences in its point-estimate field. That quantity is −1.526 minutes in the evidence record. The two figures differ because the second averages resampled cohorts. Its percentile interval [−3.375, 0.343] crosses zero.

## Decision and replay

The rule required the upper bound to fall below zero. V1 remained the reference despite favorable mean and tail estimates. To verify the distinction, follow the confirmation runner through the grouped temporal split, compute the direct snapshot difference and compare it with the bootstrap output. The study measures forecast error. It contains no dispatch intervention from which to infer delays prevented.

## Source record

- [Project documentation at a7941ff76](https://github.com/ReviveCoding/reference-state-last-mile-eta/blob/a7941ff7653ce9387952a8eb308b20ef2c3df2c7/README.md)
- [docs/evidence/v2_final_confirmation.md](https://github.com/ReviveCoding/reference-state-last-mile-eta/blob/a7941ff7653ce9387952a8eb308b20ef2c3df2c7/docs/evidence/v2_final_confirmation.md)
- [scripts/run_lade_v2_final_confirmation.py](https://github.com/ReviveCoding/reference-state-last-mile-eta/blob/a7941ff7653ce9387952a8eb308b20ef2c3df2c7/scripts/run_lade_v2_final_confirmation.py)
- [src/reference_eta/evaluation/bootstrap.py](https://github.com/ReviveCoding/reference-state-last-mile-eta/blob/a7941ff7653ce9387952a8eb308b20ef2c3df2c7/src/reference_eta/evaluation/bootstrap.py)
- [src/reference_eta/data/v2_snapshots.py](https://github.com/ReviveCoding/reference-state-last-mile-eta/blob/a7941ff7653ce9387952a8eb308b20ef2c3df2c7/src/reference_eta/data/v2_snapshots.py)
