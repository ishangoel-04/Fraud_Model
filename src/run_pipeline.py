"""
run_pipeline.py - Top-level runner.

Usage:
    cd src && python run_pipeline.py

Outputs (under ../output/):
    fuzzy_match_summary.json         - reduction stats per column
    feature_audit_<scen>_<seg>.json  - dropped cols (NZV/missingness)
    percentile_metrics.csv           - all 8 models, full + reduced, per percentile
    reduced_features_<scen>_<seg>.csv- per-segment reduced feature sets
    model_<scen>_<seg>_<vt>_reduced.pkl - trained reduced model + prep + test preds
    overall_summary.json             - segment sizes, fraud rates, AUC
    stakeholder_report.md            - final narrative report
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

# path juggling so this can be run from /src directly
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from config import EXCLUSIONS, PII_DROP, SEGMENTATION_DROP, FUZZY_COLS, FUZZY_THRESHOLD
from db import pull_customer_details, pull_fraud_labels
from fuzzy_match import apply_fuzzy_maps
from prep import FeaturePrep
from segments import add_segmentation, iter_segment_scenarios, time_split
from train_eval import (
    train_rf, safe_auc, percentile_report,
    run_permutation_importance, select_reduced_features,
)

OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def _save_reduced_model_pickle(path, *, clf, prep, full_feature_names,
                               reduced_feature_indices, reduced_feature_names,
                               y_test, y_score_test, tag, auc_test,
                               scenario, segment, vehicle_type,
                               fuzzy_maps=None):
    """Persist everything needed to score new loans with the reduced model
    later, without retraining or re-running the pipeline.

    Bundle contents:
      model                 - fitted RandomForestClassifier on reduced cols
      prep                  - fitted FeaturePrep transformer (full feature space)
      full_feature_names    - column order produced by prep.transform()
      reduced_feature_indices - column indices into the full prep output
                                that the reduced model expects (order matters)
      reduced_feature_names - same as above but as feature-name strings
      y_test, y_score_test  - held-out labels + predicted probs (for re-scoring
                              metrics at any percentile, no retraining needed)
      fuzzy_maps            - canonical-form lookup for dealer/sales_agent/city
                              applied BEFORE prep.transform() on new data
      cell, scenario, segment, vehicle_type, auc_test - metadata
    """
    bundle = {
        'model': clf,
        'prep': prep,
        'full_feature_names': full_feature_names,
        'reduced_feature_indices': reduced_feature_indices,
        'reduced_feature_names': reduced_feature_names,
        'y_test': np.asarray(y_test),
        'y_score_test': np.asarray(y_score_test),
        'cell': tag,
        'scenario': scenario,
        'segment': segment,
        'vehicle_type': vehicle_type,
        'auc_test': float(auc_test) if auc_test == auc_test else None,
        'fuzzy_maps': fuzzy_maps,
    }
    with open(path, 'wb') as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    log('=== STAGE 1: pull data from Redshift ===')
    # For customer_details we exclude the spec-forbidden columns at query time,
    # but KEEP disbursement_date (needed for splitting) even though it's in the
    # spec's exclusion list. We'll drop it right before modeling.
    pull_exclusions = EXCLUSIONS - {'disbursement_date'}
    cust = pull_customer_details(pull_exclusions)
    log(f'customer_details rows: {len(cust):,}  cols: {cust.shape[1]}')
    cust['disbursement_date'] = pd.to_datetime(cust['disbursement_date'], utc=True)

    labels = pull_fraud_labels()
    log(f'labels rows: {len(labels):,}  fraud: {labels["fraud_flag"].sum():,}  '
        f'mature: {labels["is_mature"].sum():,}')

    # Join labels onto customer_details (laf_id == loan_id)
    df = cust.merge(
        labels[['loan_id', 'is_mature', 'fraud_flag']],
        left_on='laf_id', right_on='loan_id', how='inner',
    ).drop(columns='loan_id')
    log(f'after join: {len(df):,} loans')

    # ---- Stage 2: fuzzy cleanup of dealer/sales_agent/city ----------------------
    log('=== STAGE 2: fuzzy-match dealer/sales_agent/city (>=95%) ===')
    df, fuzzy_maps, fuzzy_stats = apply_fuzzy_maps(df, FUZZY_COLS, threshold=FUZZY_THRESHOLD)
    log(f'fuzzy stats: {fuzzy_stats}')
    with open(OUT / 'fuzzy_match_summary.json', 'w') as f:
        json.dump(fuzzy_stats, f, indent=2)

    # ---- Stage 3: segmentation + maturity filter --------------------------------
    log('=== STAGE 3: segment + maturity filter ===')
    df = add_segmentation(df)
    mature = df[df['is_mature'] == 1].copy()
    log(f'mature loans: {len(mature):,} ({mature["fraud_flag"].mean():.2%} fraud)')

    all_metrics = []
    segment_summary = []

    # ---- Stage 4: per-cell pipeline (8 cells) -----------------------------------
    for scenario, seg, vt, cell in iter_segment_scenarios(mature):
        tag = f'{scenario}_{seg}_{vt}'
        log(f'--- cell {tag}: {len(cell):,} loans, {cell["fraud_flag"].mean():.2%} fraud ---')

        if len(cell) < 50:
            log(f'  SKIP {tag}: <50 loans')
            segment_summary.append({'scenario': scenario, 'segment': seg, 'vehicle_type': vt,
                                    'n_total': len(cell), 'status': 'too_few_loans'})
            continue

        train, val, test = time_split(cell)
        y_train = train['fraud_flag'].values
        y_val   = val['fraud_flag'].values
        y_test  = test['fraud_flag'].values

        log(f'  split: train={len(train)} (fraud={y_train.sum()})  '
            f'val={len(val)} (fraud={y_val.sum()})  '
            f'test={len(test)} (fraud={y_test.sum()})')

        # drop target + split-only from feature frames
        drop_before_fit = ['fraud_flag', 'is_mature', 'credit_seg']
        train_feat = train.drop(columns=drop_before_fit, errors='ignore')
        val_feat   = val.drop(columns=drop_before_fit, errors='ignore')
        test_feat  = test.drop(columns=drop_before_fit, errors='ignore')

        prep = FeaturePrep()
        X_train = prep.fit(train_feat)
        X_val   = prep.transform(val_feat)
        X_test  = prep.transform(test_feat)
        feat_names = prep.feature_names
        log(f'  feature count: {len(feat_names):,}  '
            f'(dropped {len(prep.drop_cols)} NZV/missingness cols)')

        audit = {
            'dropped_columns': sorted(prep.drop_cols),
            'feature_count_after_prep': len(feat_names),
            'rare_level_counts': {c: len(v) for c, v in prep.rare_levels.items()},
        }
        with open(OUT / f'feature_audit_{tag}.json', 'w') as f:
            json.dump(audit, f, indent=2)

        # --- Model 1: full features --------------------------------------------
        clf_full = train_rf(X_train, y_train)
        test_scores_full = clf_full.predict_proba(X_test)[:, 1]
        auc_full = safe_auc(y_test, test_scores_full)
        log(f'  AUC (full, test) = {auc_full:.4f}')

        # --- Permutation importance on VAL (for feature selection) -------------
        perm_df = run_permutation_importance(clf_full, X_val, y_val, feat_names)
        reduced_feats = select_reduced_features(perm_df)
        perm_df.to_csv(OUT / f'perm_importance_{tag}.csv', index=False)
        log(f'  permutation-selected features: {len(reduced_feats)} / {len(feat_names)}')

        # --- Model 2: reduced features -----------------------------------------
        reduced_feats_final = reduced_feats
        auc_red = float('nan')
        red_table = pd.DataFrame()
        if len(reduced_feats) >= 5:
            feat_idx = [feat_names.index(f) for f in reduced_feats]
            X_train_r = X_train[:, feat_idx]
            X_val_r   = X_val[:, feat_idx]
            X_test_r  = X_test[:, feat_idx]
            clf_red = train_rf(X_train_r, y_train)
            test_scores_red = clf_red.predict_proba(X_test_r)[:, 1]
            auc_red = safe_auc(y_test, test_scores_red)
            log(f'  AUC (reduced, test) = {auc_red:.4f}')
            red_table = percentile_report(y_test, test_scores_red)
            red_table.insert(0, 'model', 'reduced')

            # --- Persist the reduced model for production use ------------------
            pkl_path = OUT / f'model_{tag}_reduced.pkl'
            _save_reduced_model_pickle(
                pkl_path,
                clf=clf_red,
                prep=prep,
                full_feature_names=feat_names,
                reduced_feature_indices=feat_idx,
                reduced_feature_names=reduced_feats,
                y_test=y_test,
                y_score_test=test_scores_red,
                tag=tag,
                auc_test=auc_red,
                scenario=scenario,
                segment=seg,
                vehicle_type=vt,
                fuzzy_maps=fuzzy_maps,
            )
            log(f'  saved reduced model: {pkl_path.name}')
        else:
            log(f'  (skipping reduced: only {len(reduced_feats)} features survived)')

        # --- Save per-segment reduced features list ----------------------------
        pd.DataFrame({'feature': reduced_feats_final}).to_csv(
            OUT / f'reduced_features_{tag}.csv', index=False)

        # --- Percentile metrics table ------------------------------------------
        full_table = percentile_report(y_test, test_scores_full)
        full_table.insert(0, 'model', 'full')
        for col, val_ in (('scenario', scenario), ('segment', seg), ('vehicle_type', vt),
                          ('n_features', len(feat_names)),
                          ('n_features_reduced', len(reduced_feats)),
                          ('auc_full', auc_full), ('auc_reduced', auc_red),
                          ('n_train', len(train)), ('n_val', len(val)), ('n_test', len(test)),
                          ('fraud_rate_test', y_test.mean())):
            full_table[col] = val_
        if len(red_table):
            for col, val_ in (('scenario', scenario), ('segment', seg), ('vehicle_type', vt),
                              ('n_features', len(feat_names)),
                              ('n_features_reduced', len(reduced_feats)),
                              ('auc_full', auc_full), ('auc_reduced', auc_red),
                              ('n_train', len(train)), ('n_val', len(val)), ('n_test', len(test)),
                              ('fraud_rate_test', y_test.mean())):
                red_table[col] = val_
        all_metrics.append(pd.concat([full_table, red_table], ignore_index=True))
        segment_summary.append({
            'scenario': scenario, 'segment': seg, 'vehicle_type': vt,
            'n_total': len(cell),
            'n_train': len(train), 'n_val': len(val), 'n_test': len(test),
            'fraud_train': int(y_train.sum()), 'fraud_val': int(y_val.sum()),
            'fraud_test': int(y_test.sum()),
            'auc_full': auc_full, 'auc_reduced': auc_red,
            'n_features_full': len(feat_names),
            'n_features_reduced': len(reduced_feats),
            'status': 'ok',
        })

    # ---- Stage 5: write consolidated outputs ------------------------------------
    log('=== STAGE 5: write reports ===')
    metrics_df = None
    if all_metrics:
        metrics_df = pd.concat(all_metrics, ignore_index=True)
        metrics_df.to_csv(OUT / 'percentile_metrics.csv', index=False)
    with open(OUT / 'overall_summary.json', 'w') as f:
        json.dump(segment_summary, f, indent=2, default=str)

    write_stakeholder_report(segment_summary, fuzzy_stats, len(df), mature, metrics_df)
    log('DONE')


def write_stakeholder_report(segment_summary, fuzzy_stats, n_joined, mature, metrics_df=None):
    """Generate the markdown stakeholder report using computed numbers."""
    # deferred import to avoid circularity
    from report_template import render
    md = render(
        segment_summary=segment_summary,
        fuzzy_stats=fuzzy_stats,
        n_joined=n_joined,
        n_mature=len(mature),
        fraud_rate_mature=float(mature['fraud_flag'].mean()),
        metrics_df=metrics_df,
    )
    with open(OUT / 'stakeholder_report.md', 'w') as f:
        f.write(md)


if __name__ == '__main__':
    main()
