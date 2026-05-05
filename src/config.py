"""Configuration constants for the fraud model build.

Names here are the public interface used by every other module.
Changing a constant here ripples to all 8 model builds.
"""
from pathlib import Path

# ============================================================================
# Label rule parameters (from spec)
# ============================================================================
X = 0.25                     # fraction-of-tenure window
Z = 0.60                     # collection-ratio underpayment threshold
DPD_THRESHOLD = 90           # closing DPD for condition 1
PORTFOLIO_CUTOFF = 202603    # YYYYMM as the float key in repayment table

# ============================================================================
# Column rules (from spec)
# ============================================================================
# Mandatory exclusion list
EXCLUSIONS = {
    'registration_date', 'sl_date',
    'total_invoice_amount', 'taxable_amount', 'tax', 'cgst', 'sgst',
    'discount', 'accessory_charges_edge_case_handled',
    'insurance_assumption', 'final_invoice_price', 'xmart_special_fee',
    'rto_charges', 'insurance', 'handling_charges', 'rentola', 'subsidy',
    'disbursement_date', 'disbursment_month', 'disbursement_qtr',
    'disbursement_cohort',
    '__hevo__ingested_at', '__hevo__loaded_at', '__hevo__marked_deleted',
    '__hevo_id',
}

# PII / identity-like columns we do not want as features
PII_DROP = {
    'app_fullname', 'coapp_fullname',
    'app_maskedaadhaar', 'coapp_maskedaadhaar',
    'app_dob', 'coapp_dob',
}

# Existing app_ntc is dropped because we re-derive NTC/ETC from app_credit_score
SEGMENTATION_DROP = {'app_ntc'}

# Identifiers - pulled from Redshift but not used as features
IDENTIFIERS = {'laf_id', 'lms_id'}

# Columns needed for time-splitting only (not features)
SPLIT_COLS = {'disbursement_date'}

# Fuzzy matching
FUZZY_COLS = ('dealer', 'sales_agent', 'city')
FUZZY_THRESHOLD = 0.95        # >95% similarity per spec

# Spec: collapse Dealer and City levels with <20 loans into __rare__
# (sales_agent not in this collapse list per spec; fuzzy-matched then one-hot as-is)
RARE_CATEGORICAL_COLS = ('dealer', 'city')
RARE_MIN = 20

# Near-zero-variance / missingness thresholds
NZV_MAX_TOP_FREQ = 0.99       # drop feature if >99% one single value
MAX_MISSINGNESS = 0.95        # drop feature if >=95% null

# ============================================================================
# Segmentation
# ============================================================================
NTC_CREDIT_CUTOFF = 300       # <= 300 or null -> NTC, else ETC
VEHICLE_TYPES = ('CARGO', 'PASSENGER')

# ============================================================================
# Scenarios (temporal)
# ============================================================================
SCENARIO_A_MAX_DISB = '2025-03-31'   # Scenario A: disbursement_date <= March 2025
# Scenario B: no upper bound on disbursement_date (full dataset)

# ============================================================================
# Time split (60/20/20 on mature-loan count, past -> future)
# ============================================================================
SPLIT_TRAIN_FRAC = 0.60
SPLIT_VAL_FRAC   = 0.20
# test fraction = 1 - train - val

# ============================================================================
# RandomForest + permutation importance
# ============================================================================
RF_PARAMS = dict(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=10,
    class_weight='balanced_subsample',
    n_jobs=-1,
    random_state=42,
)

PERM_N_REPEATS = 10
PERM_RANDOM_STATE = 42
# Feature kept in reduced set iff mean importance > 0 AND mean > std
# (robustness: importance above its own noise floor).
PERM_IMPORTANCE_MIN = 0.0

# ============================================================================
# Reporting percentiles
# ============================================================================
TOP_PERCENTILES = (0.25, 0.5, 0.75, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)    # top-k percent cutoffs (integers)

# ============================================================================
# Paths
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_ROOT / 'data'
OUTPUT_DIR  = PROJECT_ROOT / 'output'

for _d in (DATA_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
