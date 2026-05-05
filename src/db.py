"""
db.py - Pull customer_details + fraud labels from Redshift.

Supports multiple clients; picks the first one available:
    1. redshift_connector    (official Amazon Redshift driver)
    2. psycopg2              (Postgres-compatible)
    3. sqlalchemy engine     (via REDSHIFT_SQLALCHEMY_URL)

Configure via environment variables:
    REDSHIFT_HOST=...
    REDSHIFT_PORT=5439
    REDSHIFT_DB=turno-master
    REDSHIFT_USER=...
    REDSHIFT_PASSWORD=...
OR
    REDSHIFT_SQLALCHEMY_URL=redshift+redshift_connector://user:pw@host:5439/db

If you already have a query function of your own, use pull_customer_details_via(
runner_fn, ...)  directly.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Callable, Iterable

from dotenv import load_dotenv
import pandas as pd

load_dotenv(Path(__file__).resolve().parent.parent / '.env')

from config import EXCLUSIONS, IDENTIFIERS, SPLIT_COLS, PORTFOLIO_CUTOFF


# ============================================================================
# Connection helpers
# ============================================================================

def _get_runner() -> Callable[[str], pd.DataFrame]:
    """Return a function sql -> DataFrame using whichever client is installed."""
    # Option 1: redshift_connector
    try:
        import redshift_connector
        conn = redshift_connector.connect(
            host=os.environ['REDSHIFT_HOST'],
            port=int(os.environ.get('REDSHIFT_PORT', '5439')),
            database=os.environ['REDSHIFT_DB'],
            user=os.environ['REDSHIFT_USER'],
            password=os.environ['REDSHIFT_PASSWORD'],
        )
        def run(sql: str) -> pd.DataFrame:
            with conn.cursor() as cur:
                cur.execute(sql)
                return cur.fetch_dataframe()
        return run
    except (ImportError, KeyError):
        pass

    # Option 2: sqlalchemy URL
    url = os.environ.get('REDSHIFT_SQLALCHEMY_URL')
    if url:
        from sqlalchemy import create_engine
        engine = create_engine(url)
        return lambda sql: pd.read_sql_query(sql, engine)

    # Option 3: psycopg2
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=os.environ['REDSHIFT_HOST'],
            port=int(os.environ.get('REDSHIFT_PORT', '5439')),
            dbname=os.environ['REDSHIFT_DB'],
            user=os.environ['REDSHIFT_USER'],
            password=os.environ['REDSHIFT_PASSWORD'],
        )
        return lambda sql: pd.read_sql_query(sql, conn)
    except (ImportError, KeyError):
        pass

    raise RuntimeError(
        "No Redshift client available. Install one of "
        "(redshift_connector | sqlalchemy+driver | psycopg2) and set the "
        "REDSHIFT_* env vars."
    )


# ============================================================================
# Keeper-column discovery (runs against information_schema)
# ============================================================================

KEEPER_COLS_SQL = """
SELECT column_name
FROM information_schema.columns
WHERE table_schema = 'loanops'
  AND table_name   = 'customer_details'
ORDER BY ordinal_position
"""


def discover_keeper_cols(runner: Callable[[str], pd.DataFrame],
                         extra_exclusions: Iterable[str] = ()) -> list[str]:
    """Return the ordered list of columns to pull: all customer_details
    columns minus the spec-forbidden exclusions (and any extras).
    We keep `disbursement_date` for time-splitting even though it's in the
    spec exclusion list — we drop it before modeling, not before pulling.
    """
    df = runner(KEEPER_COLS_SQL)
    all_cols = df['column_name'].tolist()
    drop = (set(EXCLUSIONS) | set(extra_exclusions)) - {'disbursement_date'}
    return [c for c in all_cols if c not in drop]


# ============================================================================
# Label SQL (computes fraud_flag + is_mature per loan)
# ============================================================================

LABEL_SQL = f"""
SELECT
    lt.loan_id,
    lt.tenure_m,
    lt.cutoff_installment,
    lt.collection_checkpoint,
    CASE WHEN m.max_installment_seen >= lt.cutoff_installment THEN 1 ELSE 0 END AS is_mature,
    c1.max_dpd_window,
    c2.coll_ratio_at_checkpoint,
    CASE WHEN c1.max_dpd_window >= 90 THEN 1 ELSE 0 END AS cond1_dpd_flag,
    CASE WHEN c2.coll_ratio_at_checkpoint <= 0.60 THEN 1 ELSE 0 END AS cond2_coll_flag,
    CASE
        WHEN c1.max_dpd_window >= 90             THEN 1
        WHEN c2.coll_ratio_at_checkpoint <= 0.60 THEN 1
        ELSE 0
    END AS fraud_flag
FROM (
    SELECT
        laf_id AS loan_id,
        CAST(tenure AS INT)        AS tenure_m,
        CEIL(0.25 * tenure)        AS cutoff_installment,
        CEIL(0.25 * tenure) - 1    AS collection_checkpoint
    FROM "turno-master"."loanops"."customer_details"
    WHERE tenure IS NOT NULL AND tenure > 0 AND laf_id IS NOT NULL
) lt
LEFT JOIN (
    SELECT r.loan_id, MAX(r.closing_dpd) AS max_dpd_window
    FROM "turno-master"."loanops"."gsheet_repayment_repayment" r
    JOIN "turno-master"."loanops"."customer_details" cd
        ON cd.laf_id = r.loan_id
    WHERE r.portfolio_month_year <= {PORTFOLIO_CUTOFF}
      AND r.installment_number BETWEEN 1 AND CEIL(0.25 * cd.tenure)
    GROUP BY r.loan_id
) c1 ON c1.loan_id = lt.loan_id
LEFT JOIN (
    SELECT
        r.loan_id,
        CASE WHEN r.total_collectable IS NULL OR r.total_collectable = 0
             THEN NULL
             ELSE r.total_emi_paid / r.total_collectable
        END AS coll_ratio_at_checkpoint
    FROM "turno-master"."loanops"."gsheet_repayment_repayment" r
    JOIN "turno-master"."loanops"."customer_details" cd
        ON cd.laf_id = r.loan_id
    WHERE r.portfolio_month_year <= {PORTFOLIO_CUTOFF}
      AND r.installment_number = (CEIL(0.25 * cd.tenure) - 1)
      AND CEIL(0.25 * cd.tenure) - 1 >= 1
) c2 ON c2.loan_id = lt.loan_id
LEFT JOIN (
    SELECT loan_id, MAX(installment_number) AS max_installment_seen
    FROM "turno-master"."loanops"."gsheet_repayment_repayment"
    WHERE portfolio_month_year <= {PORTFOLIO_CUTOFF}
    GROUP BY loan_id
) m ON m.loan_id = lt.loan_id
"""


# ============================================================================
# Public API
# ============================================================================

def pull_customer_details(extra_exclusions: Iterable[str] = (),
                          runner: Callable[[str], pd.DataFrame] | None = None
                          ) -> pd.DataFrame:
    """Pull the entire customer_details table with the exclusion list removed.
    Returns ~19k rows x ~640 cols (typical)."""
    runner = runner or _get_runner()
    cols = discover_keeper_cols(runner, extra_exclusions)
    col_list = ", ".join(f'"{c}"' for c in cols)
    sql = f'SELECT {col_list} FROM "turno-master"."loanops"."customer_details"'
    df = runner(sql)
    # Ensure disbursement_date is tz-aware datetime
    if 'disbursement_date' in df.columns:
        df['disbursement_date'] = pd.to_datetime(df['disbursement_date'], utc=True)
    return df


def pull_fraud_labels(runner: Callable[[str], pd.DataFrame] | None = None
                      ) -> pd.DataFrame:
    """Pull per-loan fraud label + maturity flag. One row per loan (~19k)."""
    runner = runner or _get_runner()
    return runner(LABEL_SQL)
