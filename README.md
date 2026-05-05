# Fraud Detection Model — Build Pipeline

Trains 8 RandomForestClassifier fraud models (4 segments × 2 scenarios) with
time-aware validation, permutation-importance feature selection, and
percentile-wise metric reporting. Built to spec against
`turno-master.loanops.customer_details` + `turno-master.loanops.gsheet_repayment_repayment`.

## Quick start

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn scipy redshift_connector rapidfuzz

# 2. Set Redshift credentials
export REDSHIFT_HOST=your-cluster.redshift.amazonaws.com
export REDSHIFT_PORT=5439
export REDSHIFT_DB=turno-master
export REDSHIFT_USER=your-user
export REDSHIFT_PASSWORD=your-pw

# 3. Run
cd src
python run_pipeline.py
```

Expected runtime: **20–40 minutes** on an 8-core machine. Most of the time
is in permutation importance (10 repeats × 500 trees × 8 cells).

## What it does

1. **Pulls** `customer_details` (≈641 columns after spec exclusions) and
   builds per-loan fraud labels from the repayment table, all in Redshift.
2. **Fuzzy-matches** raw `dealer`, `sales_agent`, `city` at ≥95% similarity.
3. **Applies the maturity filter** (loan must have completed `ceil(0.25 × T)`
   EMIs by portfolio month March 2026).
4. **Segments** into NTC (credit score ≤ 300 or null) vs ETC × CARGO vs PASSENGER.
5. **Splits time-ordered 60/20/20** by loan count per segment per scenario
   (past → train, middle → val, future → test).
6. **Prepares features:** drop near-zero-variance (>99% one value) and
   high-missingness (≥95% null) cols; collapse rare dealer/city levels to
   `__rare__`; one-hot via `DictVectorizer`; timestamps → days-since-reference;
   numeric NaNs → 0 with companion `_isnull` indicators.
7. **Trains** RandomForestClassifier with `class_weight='balanced_subsample'`.
8. **Runs permutation importance** on the validation set (ROC-AUC scoring,
   10 repeats); keeps features with mean importance > 0 AND mean > std.
9. **Retrains** on the reduced feature set.
10. **Reports** AUC + top 1/5/10/20% confusion matrix on the held-out test set
    for both full and reduced models.

## File layout

```
fraud_model/
├── README.md                       ← this file
├── src/
│   ├── config.py                   thresholds, paths, RF params
│   ├── db.py                       Redshift pulls (client-agnostic)
│   ├── fuzzy_match.py              ≥95% string clustering
│   ├── prep.py                     FeaturePrep transformer
│   ├── segments.py                 NTC/ETC + 60/20/20 time split
│   ├── train_eval.py               RF, perm importance, percentile reports
│   ├── report_template.py          stakeholder markdown
│   └── run_pipeline.py             orchestrator
├── sql/
│   └── fraud_label.sql             standalone label SQL (for audit)
├── dry_run.py                      end-to-end test on synthetic data
├── test_percentile_math.py         sanity check for confusion-matrix math
└── output/                         created on first run
    ├── fuzzy_match_summary.json
    ├── feature_audit_<cell>.json
    ├── perm_importance_<cell>.csv
    ├── reduced_features_<cell>.csv
    ├── percentile_metrics.csv      ← primary deliverable
    ├── overall_summary.json
    └── stakeholder_report.md       ← narrative report
```

Where `<cell>` = `{A,B}_{NTC,ETC}_{CARGO,PASSENGER}`.

## Output schema

### `percentile_metrics.csv` (primary deliverable)

One row per (scenario, segment, vehicle, model, top_pct):

| column | meaning |
|---|---|
| `scenario` | A (disb ≤ Mar 2025) or B (full) |
| `segment` | NTC / ETC |
| `vehicle_type` | CARGO / PASSENGER |
| `model` | `full` or `reduced` |
| `top_pct` | 1, 5, 10, 20 (% of test set flagged as fraud) |
| `n_predicted_pos` | ceil(n_test × top_pct / 100) |
| `score_cutoff` | predicted probability at the top_pct threshold |
| `TP, FP, TN, FN` | confusion matrix counts |
| `TPR` | = recall = TP / (TP + FN) |
| `FPR` | FP / (FP + TN) |
| `precision` | TP / (TP + FP) |
| `recall` | = TPR |
| `auc_full`, `auc_reduced` | test-set ROC-AUC per model |
| `n_features`, `n_features_reduced` | feature count before/after perm-imp selection |
| `n_train`, `n_val`, `n_test` | split sizes |
| `fraud_rate_test` | base rate in test set |

### `reduced_features_<cell>.csv`

One column (`feature`), rows = the permutation-selected features for that cell,
in order of importance.

## Overriding config for a specific run

`config.py` holds all thresholds. Common tweaks:

- `RF_PARAMS['n_estimators']` — fewer trees for faster iteration
- `PERM_N_REPEATS` — fewer perm repeats for faster iteration
- `RARE_MIN` — change rare-level threshold (spec: 20)
- `SPLIT_TRAIN_FRAC`, `SPLIT_VAL_FRAC` — split proportions (spec: 60/20/20)

## Production deployment

After reviewing the reduced feature sets per segment, promote the best
`(segment × scenario)` model per segment — typically:

1. Train Scenario A vs Scenario B models for each segment.
2. If Scenario A's test AUC holds up on Scenario B's test set, the population
   is stable → ship A (cleaner training data).
3. If B meaningfully outperforms A on recent test data, use B (portfolio shift
   has occurred).
4. Re-fit on `train + val` before shipping (the pipeline withholds val for
   feature selection; the production model should use all pre-test data).
5. Calibrate probabilities (isotonic or Platt scaling) before setting business
   thresholds — RF scores are not well-calibrated out of the box.

## Dry run (no Redshift required)

```bash
python dry_run.py      # runs on 2,500 rows of synthetic data
```

Takes ~20 seconds on a 2-core container; useful for verifying the pipeline
works end-to-end after code changes.

## Known limitations

See section 6 of `output/stakeholder_report.md` for the full list. The
most important ones:

- **Label captures early-life fraud only.** A loan that pays through
  `ceil(0.25 × T)` EMIs then defaults later is labeled *not fraud*. This is
  by design; thresholds in production must be set with this in mind.
- **Scenario B's test window includes recent disbursements** that have had
  less time to develop additional DPD past the checkpoint.
- **Probabilities are not calibrated.** Use them for ranking, not for
  thresholding, without post-hoc calibration.
- **No explicit co-applicant presence flag.** Null handling treats missing
  coapp data as a missingness indicator; if coapp presence itself is
  predictive, add an explicit `has_coapp` feature before retraining.
