"""
prep.py - Data cleaning and feature engineering.

Pipeline (per segment x scenario):
  1. drop forbidden columns (exclusions, PII, segmentation flag)
  2. drop high-missingness features (>= MAX_MISSINGNESS null)    [fit on train only]
  3. drop near-zero-variance features (top value freq >= NZV)   [fit on train only]
  4. collapse rare dealer/city levels to '__rare__'              [fit on train only]
  5. separate numerics, booleans, timestamps, categoricals
  6. one-hot encode categoricals via DictVectorizer              [fit on train only]
  7. hstack numeric + boolean + timestamp-as-days + one-hot -> sparse X

The DictVectorizer is applied only to CATEGORICAL columns, per the spec
("One-hot encode via DictVectorizer"). Numeric/bool/datetime features stay
in their native dtypes to avoid a large dense feature-name space.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer

from config import (
    EXCLUSIONS, IDENTIFIERS, SPLIT_COLS, PII_DROP, SEGMENTATION_DROP,
    NZV_MAX_TOP_FREQ, MAX_MISSINGNESS, RARE_MIN, RARE_CATEGORICAL_COLS,
)


# ---------------------------------------------------------------------------
# Column-level filter helpers
# ---------------------------------------------------------------------------

def drop_forbidden(df: pd.DataFrame) -> pd.DataFrame:
    drop = (EXCLUSIONS | PII_DROP | SEGMENTATION_DROP) & set(df.columns)
    return df.drop(columns=list(drop))


def find_high_missingness(df: pd.DataFrame, threshold=MAX_MISSINGNESS) -> set:
    miss = df.isna().mean()
    return set(miss[miss >= threshold].index)


def find_nzv(df: pd.DataFrame, threshold=NZV_MAX_TOP_FREQ) -> set:
    """Columns where a single value (incl. NaN) covers >= threshold of rows."""
    nzv = set()
    for c in df.columns:
        s = df[c]
        top = s.value_counts(dropna=False, normalize=True)
        if len(top) == 0:
            nzv.add(c)
            continue
        if top.iloc[0] >= threshold:
            nzv.add(c)
    return nzv


def learn_rare_levels(series: pd.Series, min_count=RARE_MIN) -> set:
    """Return the set of levels appearing at least `min_count` times."""
    vc = series.value_counts(dropna=False)
    return set(vc[vc >= min_count].index)


def collapse_rare(series: pd.Series, common_levels: set,
                  placeholder='__rare__') -> pd.Series:
    return series.where(series.isin(common_levels), other=placeholder)


# ---------------------------------------------------------------------------
# Dtype routing
# ---------------------------------------------------------------------------

def _classify_cols(df: pd.DataFrame) -> tuple[list, list, list, list]:
    """Return (numeric_cols, bool_cols, ts_cols, cat_cols)."""
    numeric_cols, bool_cols, ts_cols, cat_cols = [], [], [], []
    for c in df.columns:
        if c in IDENTIFIERS or c in SPLIT_COLS:
            continue
        dt = df[c].dtype
        if pd.api.types.is_bool_dtype(dt):
            bool_cols.append(c)
        elif pd.api.types.is_datetime64_any_dtype(dt):
            ts_cols.append(c)
        elif pd.api.types.is_numeric_dtype(dt):
            numeric_cols.append(c)
        else:
            # Object column. Only try datetime parsing when the column NAME
            # looks date-like (avoids false positives on emails/strings and
            # silences spurious pandas "falling back to dateutil" warnings).
            name_hint = ('date' in c.lower()) or c.lower().endswith('_at') \
                        or c.lower().endswith('date')
            if name_hint:
                sample = df[c].dropna().head(10)
                try:
                    if len(sample) > 0:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pd.to_datetime(sample, errors='raise', utc=True)
                        ts_cols.append(c)
                        continue
                except (ValueError, TypeError):
                    pass
            cat_cols.append(c)
    return numeric_cols, bool_cols, ts_cols, cat_cols


# ---------------------------------------------------------------------------
# Main transformer
# ---------------------------------------------------------------------------

class FeaturePrep:
    """Fit on train, transform on val/test. Matches the spec:

      - DictVectorizer for categoricals only.
      - Rare-level collapse for dealer/city.
      - NZV + missingness drops learnt on train.
      - Timestamps -> days-before-reference numeric.
      - Missing-value indicators for numerics (companion `_isnull` flags).

    The `reference_date` for timestamps is the latest training disbursement
    so val/test use the same temporal anchor.
    """
    def __init__(self):
        self.drop_cols: set | None = None
        self.rare_levels: dict[str, set] = {}
        self.numeric_cols: list | None = None
        self.bool_cols: list | None = None
        self.ts_cols: list | None = None
        self.cat_cols: list | None = None
        self.reference_date: pd.Timestamp | None = None
        self.vec: DictVectorizer | None = None
        self.numeric_feature_names: list | None = None  # non-categorical feats
        self.feature_names: list | None = None          # full hstack order

    # ---- fit ---------------------------------------------------------------
    def fit(self, df_train: pd.DataFrame) -> sparse.csr_matrix:
        df = drop_forbidden(df_train)

        # Step 1+2: learn missingness/NZV drops on features only (exclude
        # identifiers + split cols from this check so they aren't pruned).
        feat_df = df.drop(columns=list((IDENTIFIERS | SPLIT_COLS) & set(df.columns)),
                          errors='ignore')
        miss_drop = find_high_missingness(feat_df)
        nzv_drop  = find_nzv(feat_df)
        self.drop_cols = miss_drop | nzv_drop
        df = df.drop(columns=list(self.drop_cols & set(df.columns)))

        # Step 3: rare-level learning for dealer/city
        for c in RARE_CATEGORICAL_COLS:
            if c in df.columns:
                self.rare_levels[c] = learn_rare_levels(df[c])
                df[c] = collapse_rare(df[c], self.rare_levels[c])

        # Step 4: classify dtypes
        self.numeric_cols, self.bool_cols, self.ts_cols, self.cat_cols = _classify_cols(df)

        # Reference date = latest training disbursement
        if 'disbursement_date' in df.columns:
            self.reference_date = pd.to_datetime(df['disbursement_date'], utc=True).max()
        else:
            self.reference_date = pd.Timestamp.utcnow()

        # Step 5: fit DictVectorizer on categoricals only
        cat_dicts = self._cat_dicts(df)
        self.vec = DictVectorizer(sparse=True, sort=True)
        X_cat = self.vec.fit_transform(cat_dicts) if cat_dicts else sparse.csr_matrix((len(df), 0))
        cat_names = self.vec.get_feature_names_out().tolist() if cat_dicts else []

        # Build numeric/bool/ts arrays
        X_num, num_names = self._build_numeric_block(df)

        # Full feature name order: numeric block first, then categorical one-hots
        self.numeric_feature_names = num_names
        self.feature_names = num_names + cat_names

        # Stack
        X = sparse.hstack([sparse.csr_matrix(X_num), X_cat], format='csr')
        return X

    # ---- transform ---------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        df = drop_forbidden(df)
        df = df.drop(columns=list(self.drop_cols & set(df.columns)))

        for c, common in self.rare_levels.items():
            if c in df.columns:
                df[c] = collapse_rare(df[c], common)

        cat_dicts = self._cat_dicts(df)
        X_cat = (self.vec.transform(cat_dicts) if cat_dicts
                 else sparse.csr_matrix((len(df), 0)))

        X_num, _ = self._build_numeric_block(df, fit=False)
        X = sparse.hstack([sparse.csr_matrix(X_num), X_cat], format='csr')
        return X

    # ---- helpers -----------------------------------------------------------
    def _cat_dicts(self, df: pd.DataFrame) -> list[dict]:
        cat_present = [c for c in self.cat_cols if c in df.columns]
        if not cat_present:
            return []
        cat = df[cat_present].astype('object').where(
            df[cat_present].notna(), '__missing__'
        )
        # DictVectorizer treats string values as categories (one-hot)
        return cat.to_dict(orient='records')

    def _build_numeric_block(self, df: pd.DataFrame, fit: bool = True):
        """Assemble the dense numeric/bool/ts block.

        Returns (2D float array, list of feature names) in a stable order.
        """
        frames = []
        names: list[str] = []

        # numeric
        num_present = [c for c in self.numeric_cols if c in df.columns]
        if num_present:
            num = df[num_present].apply(pd.to_numeric, errors='coerce')
            isnull = num.isna().astype('int8').to_numpy()
            num_vals = num.fillna(0.0).to_numpy(dtype=np.float32)
            frames.append(num_vals)
            names.extend(num_present)
            frames.append(isnull.astype(np.float32))
            names.extend([c + '_isnull' for c in num_present])

        # boolean
        bool_present = [c for c in self.bool_cols if c in df.columns]
        if bool_present:
            b = df[bool_present].astype('boolean').astype('float32').fillna(0.0).to_numpy()
            frames.append(b)
            names.extend(bool_present)

        # timestamps -> days-before-reference
        ts_present = [c for c in self.ts_cols if c in df.columns]
        if ts_present:
            ts_vals = np.zeros((len(df), len(ts_present)), dtype=np.float32)
            for j, c in enumerate(ts_present):
                s = pd.to_datetime(df[c], utc=True, errors='coerce')
                days = (self.reference_date - s).dt.days.astype('float32')
                ts_vals[:, j] = days.fillna(0.0).to_numpy()
            frames.append(ts_vals)
            names.extend([c + '_daysago' for c in ts_present])
            # companion missingness flags for timestamps
            ts_isnull = np.zeros_like(ts_vals, dtype=np.float32)
            for j, c in enumerate(ts_present):
                ts_isnull[:, j] = pd.to_datetime(df[c], utc=True, errors='coerce').isna().astype('float32').to_numpy()
            frames.append(ts_isnull)
            names.extend([c + '_daysago_isnull' for c in ts_present])

        if frames:
            X = np.hstack(frames).astype(np.float32)
        else:
            X = np.zeros((len(df), 0), dtype=np.float32)
        return X, names
