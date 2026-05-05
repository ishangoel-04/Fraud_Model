"""
dry_run.py - Full pipeline sanity check on synthetic data.

Runs every code path:
  - fuzzy matching on noisy strings
  - NZV / missingness drops
  - rare-level collapse
  - 60/20/20 time-split per cell
  - RF train + permutation importance + reduced retrain
  - percentile reporter
  - markdown report generation

Usage:
    cd src && python ../dry_run.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / 'src'
sys.path.insert(0, str(SRC))

# ---- synthetic generators -----------------------------------------------
rng = np.random.default_rng(42)

N_LOANS = 2500

def gen_customer_details(n=N_LOANS):
    """Mimic the real schema in miniature: 30ish numeric, a few categorical,
    a couple of datetimes, a few booleans. Plus the columns the pipeline
    specifically reads by name.
    """
    start = pd.Timestamp('2023-01-01', tz='UTC')
    disb_days = rng.integers(0, 1100, n)  # spread over ~3 years
    disb = start + pd.to_timedelta(disb_days, unit='D')

    tenure = rng.choice([24, 30, 36, 42, 48], size=n, p=[0.05, 0.05, 0.7, 0.1, 0.1])
    credit_score = rng.choice([np.nan] + list(range(200, 900, 20)),
                              size=n, p=[0.3] + [0.7/35]*35)

    # dealer / sales_agent / city with fuzzy-able noise
    base_dealers = ['Euler Motors', 'E Auto World', 'Padmashree',
                    'Volt Drive', 'ElectroRide', 'GreenWheels', 'Atumobile']
    dealer = [rng.choice(base_dealers) for _ in range(n)]
    # inject noise on 40%
    def noisy(s):
        r = rng.random()
        if r < 0.20: return s.lower()
        if r < 0.35: return s + ' '
        if r < 0.50: return s.replace(' ', '-')
        return s
    dealer = [noisy(d) for d in dealer]

    agents = ['rahul.sharma@x.com', 'priya.singh@x.com', 'amit.kumar@x.com',
              'suresh.yadav@x.com', 'anjali.nair@x.com']
    sales_agent = [rng.choice(agents) for _ in range(n)]
    sales_agent = [noisy(s) for s in sales_agent]

    cities = ['Bengaluru', 'Delhi', 'Mumbai', 'Hyderabad', 'Chennai',
              'Pune', 'Kolkata', 'Jaipur', 'Lucknow', 'Ahmedabad']
    city = [rng.choice(cities) for _ in range(n)]
    city = [noisy(c) for c in city]

    vehicle_type = rng.choice(['CARGO', 'PASSENGER'], size=n, p=[0.25, 0.75])

    df = pd.DataFrame({
        'laf_id': [f'L{i:05d}' for i in range(n)],
        'lms_id': np.arange(n) + 1000.0,
        'disbursement_date': disb,
        'dealer': dealer,
        'sales_agent': sales_agent,
        'city': city,
        'vehicle_type': vehicle_type,
        'tenure': tenure.astype(float),
        'app_credit_score': credit_score,
        'app_ntc': credit_score < 300,  # will be dropped per spec
        'state': rng.choice(['KA', 'DL', 'MH', 'TN', 'UP'], size=n),
        'house_ownership': rng.choice(['OWNED', 'RENTED', 'OTHER'], size=n),
        'loan_amount': rng.integers(50_000, 500_000, n).astype(float),
        'roi': rng.uniform(8, 24, n),
        'app_age': rng.integers(18, 65, n).astype(float),
    })
    # ~30 numeric bureau-like columns with varying missingness
    for i in range(30):
        col = rng.normal(0, 1, n)
        # 20% missing on some
        if i % 3 == 0:
            mask = rng.random(n) < 0.20
            col[mask] = np.nan
        df[f'app_bureau_num_{i}'] = col

    # a few near-zero-variance columns that should be dropped
    df['nzv_const'] = 0.0
    df['nzv_mostly_null'] = np.nan
    df.loc[df.sample(5, random_state=1).index, 'nzv_mostly_null'] = 1.0

    # a datetime column to exercise ts handling
    df['app_last3pymtmaxdpddate'] = pd.to_datetime(
        start + pd.to_timedelta(rng.integers(-500, 100, n), unit='D'), utc=True
    )

    # a pair of booleans
    df['app_isphonevalid'] = rng.random(n) < 0.95
    df['app_blacklisted']  = rng.random(n) < 0.05

    # PII columns (must be dropped)
    df['app_fullname'] = [f'Name{i}' for i in range(n)]
    df['app_dob'] = pd.to_datetime('1990-01-01', utc=True)

    return df


def gen_labels(cust):
    """Create is_mature + fraud_flag. Make fraud depend on a couple of
    real features so the RF actually learns something (AUC > 0.5)."""
    n = len(cust)
    score = cust['app_credit_score'].fillna(200)
    base_risk = 0.05 + 0.15 * (score < 400).astype(float) + 0.10 * (cust['app_blacklisted']).astype(float)
    noise = rng.random(n) * 0.1
    fraud_prob = (base_risk + noise).clip(0, 0.9)
    fraud = (rng.random(n) < fraud_prob).astype(int)
    # Maturity: 80% of loans mature (random)
    mature = (rng.random(n) < 0.85).astype(int)
    # Non-mature loans can't be labelled fraud=1 in production (no observation)
    fraud = fraud * mature
    return pd.DataFrame({
        'loan_id': cust['laf_id'].values,
        'is_mature': mature,
        'fraud_flag': fraud,
        'tenure_m': cust['tenure'].values.astype(int),
        'cutoff_installment': np.ceil(0.25 * cust['tenure'].values),
        'collection_checkpoint': np.ceil(0.25 * cust['tenure'].values) - 1,
        'max_dpd_window': rng.integers(0, 200, n),
        'coll_ratio_at_checkpoint': rng.uniform(0.3, 1.0, n),
        'cond1_dpd_flag': fraud,
        'cond2_coll_flag': 0,
    })


# ---- monkeypatch db before importing pipeline ---------------------------
import db  # noqa
import config  # noqa
# Shrink models for dry-run speed; the real run uses config defaults.
config.RF_PARAMS = dict(
    n_estimators=50, max_depth=8, min_samples_leaf=10,
    class_weight='balanced_subsample', n_jobs=1, random_state=42,
)
config.PERM_N_REPEATS = 3

cust_df = gen_customer_details()
labels_df = gen_labels(cust_df)

db.pull_customer_details = lambda extra_exclusions=(), runner=None: cust_df.copy()
db.pull_fraud_labels     = lambda runner=None: labels_df.copy()

# ---- run -----------------------------------------------------------------
import run_pipeline
run_pipeline.main()
