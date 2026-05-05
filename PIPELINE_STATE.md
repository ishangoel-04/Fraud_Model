# Pipeline build state (as delivered)

Code is complete and tested. End-to-end dry-run passes in ~14 s on synthetic
data (2,500 loans, 52 columns). All 8 segment × scenario cells produce:

- `feature_audit_<cell>.json` — NZV/missingness drops + rare-level counts
- `perm_importance_<cell>.csv` — full permutation-importance ranking
- `reduced_features_<cell>.csv` — the kept features
- one row per percentile in `percentile_metrics.csv`

## Validated against live Redshift (Apr 24 2026)

- `customer_details`: 19,344 loans, 665 raw columns
- `gsheet_repayment_repayment`: 270k rows through portfolio month 202603
- Fraud label SQL (Condition 1 OR Condition 2): 1,083 of 19,344
- After maturity filter: 10,173 mature loans, 902 fraud (8.87%)
- All 8 split cells have non-zero fraud in every fold

See `output/stakeholder_report_preview.md` for the pre-run report with these
real counts; the final report is overwritten when `run_pipeline.py` finishes.

## What the caller runs

```
pip install pandas scikit-learn scipy redshift_connector rapidfuzz
export REDSHIFT_HOST=... REDSHIFT_DB=turno-master \
       REDSHIFT_USER=... REDSHIFT_PASSWORD=...
cd src
python run_pipeline.py
```

Expect 20–40 minutes on 8 cores.

## Smoke tests (no Redshift required)

```
python dry_run.py              # full pipeline on synthetic data, ~15 s
python test_percentile_math.py # confusion-matrix invariants
python build_preview_report.py # regenerate the preview with real counts
```
