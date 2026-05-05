"""
segments.py - Segmentation (NTC/ETC x CARGO/PASSENGER) + time-ordered count splits.

Scenario A: disbursement_date <= 2025-03-31
Scenario B: full dataset (no disbursement_date filter)

Within each (scenario, segment), sort by disbursement_date and split 60/20/20
(earliest -> train, middle -> val, latest -> test).
"""
import pandas as pd
from config import (
    NTC_CREDIT_CUTOFF, VEHICLE_TYPES, SCENARIO_A_MAX_DISB,
    SPLIT_TRAIN_FRAC, SPLIT_VAL_FRAC,
)


def add_segmentation(df):
    """Add credit_seg (NTC/ETC) using app_credit_score <=300 or null rule."""
    df = df.copy()
    cs = df['app_credit_score']
    df['credit_seg'] = 'ETC'
    df.loc[cs.isna() | (cs <= NTC_CREDIT_CUTOFF), 'credit_seg'] = 'NTC'
    return df


def iter_segment_scenarios(df_mature):
    """
    Yield (scenario, credit_seg, vehicle_type, subset_df) for each of 8 cells.
    df_mature must already be restricted to mature loans and have:
      'credit_seg', 'vehicle_type', 'disbursement_date'.
    """
    for scenario in ('A', 'B'):
        if scenario == 'A':
            sub = df_mature[df_mature['disbursement_date'] <= pd.Timestamp(SCENARIO_A_MAX_DISB,
                                                                            tz='UTC')]
        else:
            sub = df_mature  # full mature dataset

        for seg in ('NTC', 'ETC'):
            for vt in VEHICLE_TYPES:
                cell = sub[(sub['credit_seg'] == seg) & (sub['vehicle_type'] == vt)]
                yield scenario, seg, vt, cell.copy()


def time_split(df_cell, train_frac=SPLIT_TRAIN_FRAC, val_frac=SPLIT_VAL_FRAC):
    """Sort by disbursement_date, count-split into (train, val, test) frames."""
    df_cell = df_cell.sort_values('disbursement_date', kind='mergesort').reset_index(drop=True)
    n = len(df_cell)
    n_tr = int(train_frac * n)
    n_va = int(val_frac * n)
    train = df_cell.iloc[:n_tr]
    val   = df_cell.iloc[n_tr:n_tr + n_va]
    test  = df_cell.iloc[n_tr + n_va:]
    return train, val, test
