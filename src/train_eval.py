"""
train_eval.py - RandomForest training, permutation importance, and metrics.

Percentile reporting: for each top-k% cutoff, rank test-set loans by predicted
probability, label the top k% as "predicted positive", and compute confusion-
matrix metrics + rates with formulae.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

import config  # runtime attribute lookup so monkeypatches in tests are visible


def train_rf(X_train, y_train):
    clf = RandomForestClassifier(**config.RF_PARAMS)
    clf.fit(X_train, y_train)
    return clf


def safe_auc(y_true, y_score):
    """Return NaN if only one class present."""
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return roc_auc_score(y_true, y_score)


def percentile_confusion(y_true, y_score, top_pct):
    """
    Label the top `top_pct`% of y_score as predicted positive; the rest negative.
    Return dict with TP, FP, TN, FN, TPR, FPR, precision, recall.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = len(y_true)
    k = max(int(np.ceil(n * top_pct / 100.0)), 1)

    # top k by score -- use stable sort, desc
    order = np.argsort(-y_score, kind='mergesort')
    pred_pos_idx = order[:k]
    y_pred = np.zeros(n, dtype=int)
    y_pred[pred_pos_idx] = 1

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    p_pos = tp + fn
    n_neg = fp + tn

    tpr = tp / p_pos if p_pos > 0 else float('nan')
    fpr = fp / n_neg if n_neg > 0 else float('nan')
    precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    recall = tpr  # same as TPR for binary

    # threshold applied (score at kth row) -- useful for prod cutoff selection
    score_cutoff = float(y_score[order[k - 1]])

    return {
        'top_pct': top_pct,
        'n_predicted_pos': int(k),
        'score_cutoff': score_cutoff,
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
        'TPR': tpr, 'FPR': fpr,
        'precision': precision, 'recall': recall,
    }


def percentile_report(y_true, y_score, pcts=None):
    if pcts is None:
        pcts = config.TOP_PERCENTILES
    rows = [percentile_confusion(y_true, y_score, p) for p in pcts]
    return pd.DataFrame(rows)


def run_permutation_importance(clf, X_val, y_val, feature_names):
    """
    Return a dataframe of feature -> mean/std importance, sorted desc.
    Uses val set. If y_val has only one class, returns empty df.
    """
    if len(np.unique(y_val)) < 2:
        return pd.DataFrame(columns=['feature', 'importance_mean', 'importance_std'])
    # sklearn's permutation_importance requires dense X
    from scipy import sparse as _sp
    if _sp.issparse(X_val):
        X_val = X_val.toarray()
    r = permutation_importance(
        clf, X_val, y_val,
        n_repeats=config.PERM_N_REPEATS,
        random_state=config.PERM_RANDOM_STATE,
        scoring='roc_auc',
        n_jobs=config.RF_PARAMS.get('n_jobs', -1),
    )
    df = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': r.importances_mean,
        'importance_std': r.importances_std,
    }).sort_values('importance_mean', ascending=False).reset_index(drop=True)
    return df


def select_reduced_features(perm_df, min_mean=None):
    """Features whose mean importance is positive and > min_mean and mean > std."""
    if min_mean is None:
        min_mean = config.PERM_IMPORTANCE_MIN
    if len(perm_df) == 0:
        return []
    keep = perm_df[
        (perm_df['importance_mean'] > min_mean) &
        (perm_df['importance_mean'] > perm_df['importance_std'])
    ]['feature'].tolist()
    return keep
