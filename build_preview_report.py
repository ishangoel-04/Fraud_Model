"""Generate a pre-populated data-prep-only stakeholder report using the real
counts validated against Redshift during the build. AUC cells are blank until
the full pipeline runs."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))

from report_template import render

# Counts from SQL validation against Redshift on Apr 24 2026:
#   total loans w/ tenure:   19,344
#   mature (>= ceil(0.25T) by 202603): 10,173
#   overall fraud rate on mature:       8.87% (902/10,173)
#
# Split sizes are from the 60/20/20 count-ordered split computed in split_check.py.

segment_summary = [
    # --- Scenario A ---
    dict(scenario='A', segment='NTC', vehicle_type='CARGO',
         n_total=1965, n_train=1205, n_val=376,  n_test=384,
         fraud_train=41,  fraud_val=50,  fraud_test=15,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='A', segment='ETC', vehicle_type='CARGO',
         n_total=1652, n_train=997,  n_val=346,  n_test=309,
         fraud_train=86,  fraud_val=11,  fraud_test=16,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='A', segment='NTC', vehicle_type='PASSENGER',
         n_total=2631, n_train=1629, n_val=524,  n_test=478,
         fraud_train=193, fraud_val=82,  fraud_test=75,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='A', segment='ETC', vehicle_type='PASSENGER',
         n_total=2576, n_train=1410, n_val=756,  n_test=410,
         fraud_train=130, fraud_val=90,  fraud_test=36,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    # --- Scenario B ---
    dict(scenario='B', segment='NTC', vehicle_type='CARGO',
         n_total=1989, n_train=1205, n_val=376,  n_test=408,
         fraud_train=41,  fraud_val=50,  fraud_test=16,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='B', segment='ETC', vehicle_type='CARGO',
         n_total=1804, n_train=1070, n_val=372,  n_test=362,
         fraud_train=89,  fraud_val=13,  fraud_test=16,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='B', segment='NTC', vehicle_type='PASSENGER',
         n_total=3219, n_train=1886, n_val=745,  n_test=588,
         fraud_train=233, fraud_val=117, fraud_test=49,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
    dict(scenario='B', segment='ETC', vehicle_type='PASSENGER',
         n_total=3161, n_train=1948, n_val=628,  n_test=585,
         fraud_train=197, fraud_val=59,  fraud_test=22,
         auc_full=None, auc_reduced=None,
         n_features_full=None, n_features_reduced=None, status='ok'),
]

# Placeholder fuzzy stats (final numbers come from the actual run)
fuzzy_stats = {
    'dealer':     {'raw_unique': 450, 'canonical_unique': None, 'reduction_pct': 0.0},
    'sales_agent':{'raw_unique': 381, 'canonical_unique': None, 'reduction_pct': 0.0},
    'city':       {'raw_unique': 320, 'canonical_unique': None, 'reduction_pct': 0.0},
}
# Patch display: show "tbd" in canonical_unique until the real run fills it.
for v in fuzzy_stats.values():
    v['canonical_unique'] = 'tbd'

md = render(
    segment_summary=segment_summary,
    fuzzy_stats=fuzzy_stats,
    n_joined=19344,
    n_mature=10173,
    fraud_rate_mature=0.0887,
    metrics_df=None,
)

preamble = (
    "> ⚠️ **This is the pre-run version of the report.** It contains the real "
    "dataset counts, split sizes, and fraud rates as computed from the "
    "production Redshift tables on 2026-04-24. Model AUC and per-percentile "
    "confusion-matrix tables will be filled in automatically when "
    "`run_pipeline.py` completes.\n\n"
)

out = HERE / 'output' / 'stakeholder_report_preview.md'
out.parent.mkdir(exist_ok=True)
with out.open('w') as f:
    f.write(preamble + md)
print(f'wrote {out}')
