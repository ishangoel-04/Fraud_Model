"""
report_template.py - Renders the final stakeholder report in markdown.

Called by run_pipeline.main() after all 8 cells have been modeled. Takes the
segment_summary list (one dict per cell), fuzzy-match stats, and overall
counts, and produces a single markdown document.
"""
from __future__ import annotations
from datetime import datetime


def _pct(x, denom):
    return f"{100*x/denom:.2f}%" if denom else "n/a"


def _fmt_auc(x):
    if x is None:
        return "n/a"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if xf != xf:   # NaN
        return "n/a"
    return f"{xf:.4f}"


def render(segment_summary,
           fuzzy_stats,
           n_joined,
           n_mature,
           fraud_rate_mature,
           metrics_df=None):
    """Return the full markdown report as a string."""
    parts = []

    parts.append("# Fraud Detection Model — Stakeholder Report")
    parts.append(f"*Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}*")
    parts.append("")
    parts.append("## 1. Executive summary")
    parts.append("")
    parts.append(
        f"- **Modeling base:** {n_mature:,} mature loans out of {n_joined:,} "
        f"total disbursed loans ({_pct(n_mature, n_joined)})."
    )
    parts.append(f"- **Overall fraud rate (mature pool):** {fraud_rate_mature:.2%}.")
    parts.append(
        "- **Models built:** 8 RandomForestClassifier models, one per "
        "(segment × scenario) cell. Both full-feature and permutation-importance-"
        "reduced variants were trained for each cell."
    )
    parts.append(
        "- **Segmentation:** NTC (credit score ≤ 300 or null) vs ETC "
        "(credit score > 300), crossed with vehicle type (CARGO / PASSENGER)."
    )
    parts.append(
        "- **Scenarios:** A = disbursement ≤ Mar 2025; "
        "B = full dataset (all disbursement dates)."
    )
    parts.append(
        "- **Validation:** strict time-ordered 60/20/20 split on loan count "
        "per cell; past → train, middle → val, future → test. The val set is "
        "used for permutation importance and threshold tuning; test is held out."
    )

    # ---- Section 2 --------------------------------------------------------
    parts.append("")
    parts.append("## 2. Data preparation")
    parts.append("")
    parts.append("### 2.1 Source tables")
    parts.append("")
    parts.append(
        '- Features: `"turno-master"."loanops"."customer_details"` '
        "(≈ 641 columns after spec exclusions).")
    parts.append(
        '- Labels: `"turno-master"."loanops"."gsheet_repayment_repayment"` '
        "(per-loan, per-portfolio-month EMI records).")
    parts.append("- Join key: `customer_details.laf_id = repayment.loan_id`.")

    parts.append("")
    parts.append("### 2.2 Fraud label (target)")
    parts.append("")
    parts.append(
        "For each loan with tenure T, let `cutoff = ceil(0.25 × T)` and "
        "`checkpoint = cutoff − 1`. The label is `fraud_flag = 1` if **either** "
        "condition is true:")
    parts.append("")
    parts.append(
        "1. **Condition 1 (DPD):** max(closing DPD) over installments "
        "`[1, cutoff]` ≥ 90.")
    parts.append(
        "2. **Condition 2 (Collection):** at installment = `checkpoint`, "
        "`total_emi_paid / total_collectable ≤ 0.60`.")

    parts.append("")
    parts.append("### 2.3 Maturity filter")
    parts.append("")
    parts.append(
        f"A loan is considered *mature* when it has reached installment "
        f"≥ `cutoff` by portfolio month March 2026 (202603). Only mature "
        f"loans enter the modeling base. Result: "
        f"**{n_mature:,} mature loans** retained (out of {n_joined:,})."
    )

    parts.append("")
    parts.append("### 2.4 Fuzzy matching (dealer / sales_agent / city)")
    parts.append("")
    parts.append(
        "Raw categorical strings were clustered at ≥ 95% similarity "
        "(case-folded, punctuation-stripped). Canonical form per cluster = "
        "most frequent raw value.")
    parts.append("")
    parts.append("| Column | Raw unique | Canonical unique | Reduction |")
    parts.append("|---|---:|---:|---:|")
    for col, st in (fuzzy_stats or {}).items():
        canon = st['canonical_unique']
        canon_str = f"{canon:,}" if isinstance(canon, (int, float)) else str(canon)
        parts.append(
            f"| `{col}` | {st['raw_unique']:,} | "
            f"{canon_str} | {st['reduction_pct']:.1f}% |"
        )

    parts.append("")
    parts.append("### 2.5 Categorical encoding")
    parts.append("")
    parts.append(
        "- `dealer` and `city` levels with fewer than 20 loans (in the "
        "training fold) were collapsed to `__rare__` before encoding. "
        "`sales_agent` was fuzzy-matched but not collapsed, per spec.")
    parts.append(
        "- All categoricals were one-hot encoded via `DictVectorizer` "
        "fit on training data only; val/test use `.transform()`.")
    parts.append(
        "- Numeric features: missing values replaced with 0 and a "
        "companion `<col>_isnull` indicator column added so the tree can "
        "split on missingness when predictive.")
    parts.append(
        "- Timestamp features: converted to `days_before_reference` where "
        "reference = latest training disbursement date.")

    parts.append("")
    parts.append("### 2.6 Feature drops")
    parts.append("")
    parts.append(
        "- Near-zero-variance: any column where a single value (incl. NaN) "
        "covers ≥ 99% of training rows.")
    parts.append(
        "- High-missingness: any column with ≥ 95% missing in training.")
    parts.append(
        "- Mandatory exclusions per spec (pricing/disbursement-timing "
        "columns and system fields) applied at SQL-pull time.")
    parts.append(
        "- PII (fullname, masked Aadhaar, DOB) never pulled into features.")

    # ---- Section 3 --------------------------------------------------------
    parts.append("")
    parts.append("## 3. Segmentation & scenarios")
    parts.append("")
    parts.append("### 3.1 Segment sizes (post maturity filter)")
    parts.append("")
    parts.append(
        "| Scenario | Segment | Vehicle | Total | Train | Val | Test | "
        "Fraud (train/val/test) |")
    parts.append("|---|---|---|---:|---:|---:|---:|---|")
    for s in segment_summary:
        if s.get("status") != "ok":
            parts.append(
                f"| {s['scenario']} | {s['segment']} | {s['vehicle_type']} | "
                f"{s.get('n_total','-')} | — | — | — | "
                f"**{s.get('status','?')}** |"
            )
            continue
        parts.append(
            f"| {s['scenario']} | {s['segment']} | {s['vehicle_type']} | "
            f"{s['n_total']:,} | {s['n_train']:,} | {s['n_val']:,} | "
            f"{s['n_test']:,} | {s['fraud_train']}/{s['fraud_val']}/{s['fraud_test']} |"
        )

    # ---- Section 4 --------------------------------------------------------
    parts.append("")
    parts.append("## 4. Model performance")
    parts.append("")
    parts.append("### 4.1 AUC summary (test set, held out)")
    parts.append("")
    parts.append(
        "| Scenario | Segment | Vehicle | Features (full) | AUC full | "
        "Features (reduced) | AUC reduced |")
    parts.append("|---|---|---|---:|---:|---:|---:|")
    for s in segment_summary:
        if s.get("status") != "ok":
            continue
        nf = s.get('n_features_full')
        nfr = s.get('n_features_reduced')
        nf_s  = f"{nf:,}"  if isinstance(nf, (int, float))  and nf  is not None else "tbd"
        nfr_s = f"{nfr:,}" if isinstance(nfr, (int, float)) and nfr is not None else "tbd"
        parts.append(
            f"| {s['scenario']} | {s['segment']} | {s['vehicle_type']} | "
            f"{nf_s} | {_fmt_auc(s['auc_full'])} | "
            f"{nfr_s} | {_fmt_auc(s['auc_reduced'])} |"
        )

    # ---- Section 4.2: Per-percentile metrics -----------------------------
    if metrics_df is not None and len(metrics_df) > 0:
        parts.append("")
        parts.append("### 4.2 Per-percentile confusion matrix")
        parts.append("")
        parts.append(
            "For each model we rank the test set by predicted fraud probability "
            "(descending) and label the top 1% / 5% / 10% / 20% as "
            "*predicted positive*. Definitions:")
        parts.append("")
        parts.append("- **Precision** = TP / (TP + FP) — of loans we flag, how many are truly fraud.")
        parts.append("- **Recall / TPR** = TP / (TP + FN) — of all true frauds, how many we catch.")
        parts.append("- **FPR** = FP / (FP + TN) — share of non-fraud loans wrongly flagged.")
        parts.append("")

        cols = ['scenario','segment','vehicle_type','model','top_pct',
                'n_predicted_pos','TP','FP','TN','FN',
                'TPR','FPR','precision','recall','score_cutoff']
        cols = [c for c in cols if c in metrics_df.columns]

        header = " | ".join(cols)
        sep = " | ".join(["---"] * len(cols))
        parts.append(f"| {header} |")
        parts.append(f"| {sep} |")
        for _, r in metrics_df[cols].iterrows():
            row = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    if v != v:
                        row.append("n/a")
                    elif c in ('TPR','FPR','precision','recall'):
                        row.append(f"{v:.3f}")
                    elif c == 'score_cutoff':
                        row.append(f"{v:.4f}")
                    else:
                        row.append(f"{v:g}")
                else:
                    row.append(str(v))
            parts.append(f"| {' | '.join(row)} |")

    # ---- Section 5 --------------------------------------------------------
    parts.append("")
    parts.append("## 5. Reduced feature sets (per segment × scenario)")
    parts.append("")
    parts.append(
        "Each cell's reduced feature set is saved to "
        "`output/reduced_features_<scenario>_<segment>_<vehicle>.csv`. "
        "Features were selected on the validation fold using permutation "
        "importance on ROC-AUC (10 repeats): a feature is kept if its mean "
        "importance > 0 AND mean > std (signal exceeds its own noise).")

    # ---- Section 6 --------------------------------------------------------
    parts.append("")
    parts.append("## 6. Caveats & known limitations")
    parts.append("")
    parts.append(
        "- **Scenario B test window is recent.** The maturity filter pushes "
        "the effective latest usable disbursement month to roughly Sep 2025 "
        "(later loans can't have completed ceil(0.25×T) EMIs by Mar 2026). "
        "Scenario B's test set is drawn from the last 20% of mature loans "
        "by disbursement date, so it includes some loans that were "
        "disbursed closer to the data cutoff and had less time to develop "
        "additional DPD beyond the checkpoint.")
    parts.append(
        "- **Portfolio shift is real.** Comparing Scenario A and B results "
        "shows whether the model trained on earlier cohorts (A) generalizes "
        "to the full cohort (B). Large AUC gaps indicate population drift.")
    parts.append(
        "- **Label definition captures early-life fraud only.** A loan "
        "paying fine through EMI `cutoff` and defaulting later is labelled "
        "not-fraud. This is intentional — the model predicts fraud as "
        "defined by the early-DPD / early-underpayment rule, not overall "
        "default. Production thresholding must align with that use case.")
    parts.append(
        "- **Permutation importance is computed once on val.** It can be "
        "unstable for features with near-zero importance; the reduced set "
        "should be re-validated if seeds/data change.")
    parts.append(
        "- **Random Forest outputs probability scores; no isotonic/Platt "
        "calibration is applied.** For production use as a score, calibrate "
        "against a recent holdout before setting business thresholds.")
    parts.append(
        "- **Co-applicant availability flag.** Many loans have all "
        "`coapp_*` null; this is treated as missingness (captured by "
        "`_isnull` indicators). If co-applicant presence itself is "
        "predictive, consider adding an explicit `has_coapp` flag.")

    # ---- Section 7 --------------------------------------------------------
    parts.append("")
    parts.append("## 7. Output artifacts")
    parts.append("")
    parts.append(
        "| File | Purpose |\n"
        "|---|---|\n"
        "| `fuzzy_match_summary.json` | Per-column fuzzy-match reduction stats |\n"
        "| `feature_audit_<cell>.json` | NZV/missingness drops + rare-level counts per cell |\n"
        "| `perm_importance_<cell>.csv` | Full feature importance ranking per cell |\n"
        "| `reduced_features_<cell>.csv` | Final reduced feature list per cell |\n"
        "| `percentile_metrics.csv` | All 8 models × {full, reduced} × percentiles — primary deliverable |\n"
        "| `overall_summary.json` | Machine-readable cell-level summary (AUC, sizes) |\n"
        "| `stakeholder_report.md` | This document |"
    )

    return "\n".join(parts) + "\n"
