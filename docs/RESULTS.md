# Résultats — TODO

No final training results are recorded yet. The local baseline is a smoke-test
run and the other configured runs do not have complete training logs. The
finalizer refuses to evaluate or export unless every run has completed the
epochs configured in `params.yaml`.

TODO: after all four full runs are available, run `make final`. The script
generates this document from `reports/eval/comparison.csv`,
`reports/benchmark.csv`, and `reports/eval/parity.csv`; do not fill in scores
manually.

The requested model selection compares the configured runs on the reserved
test split. These scores therefore describe model selection and are not an
independent unbiased estimate. Use a new holdout set for future unbiased
performance claims.
