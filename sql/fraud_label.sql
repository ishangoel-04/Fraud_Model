-- Fraud label construction, per-loan summary.
-- Runs entirely in Redshift and returns one row per loan.
--
-- Label rules (x=0.25, z=0.60):
--   cutoff_installment      = CEIL(0.25 * tenure)                -- Condition 1 window end
--   collection_checkpoint   = CEIL(0.25 * tenure) - 1            -- Condition 2 installment
--   Condition 1 (DPD):      max(closing_dpd) over installments 1..cutoff_installment  >= 90
--   Condition 2 (Coll):     total_emi_paid / total_collectable  at  installment = collection_checkpoint  <= 0.60
--   fraud_flag = Cond1 OR Cond2
--
-- Maturity filter: the loan must have a repayment row at installment_number >= cutoff_installment
--                  whose portfolio_month_year <= 202603 (March 2026). Else mature=FALSE.

WITH loan_tenure AS (
    SELECT
        laf_id AS loan_id,
        CAST(tenure AS INT) AS tenure_m,
        CEIL(0.25 * tenure)         AS cutoff_installment,
        CEIL(0.25 * tenure) - 1     AS collection_checkpoint
    FROM "turno-master"."loanops"."customer_details"
    WHERE tenure IS NOT NULL AND tenure > 0 AND laf_id IS NOT NULL
),
repay_joined AS (
    SELECT
        r.loan_id,
        r.installment_number,
        r.portfolio_month_year,
        r.total_emi_paid,
        r.total_collectable,
        r.closing_dpd,
        lt.tenure_m,
        lt.cutoff_installment,
        lt.collection_checkpoint
    FROM "turno-master"."loanops"."gsheet_repayment_repayment" r
    JOIN loan_tenure lt ON lt.loan_id = r.loan_id
    WHERE r.portfolio_month_year <= 202603
),
-- Condition 1: max DPD within the window [1, cutoff_installment]
cond1 AS (
    SELECT
        loan_id,
        MAX(closing_dpd) AS max_dpd_window
    FROM repay_joined
    WHERE installment_number BETWEEN 1 AND cutoff_installment
    GROUP BY loan_id
),
-- Condition 2: ratio at installment = collection_checkpoint
-- collection_checkpoint may be 0 if tenure is very short (e.g., T=3 -> ceil(0.75)-1 = 0)
-- so we only apply this when collection_checkpoint >= 1
cond2 AS (
    SELECT
        loan_id,
        CASE
            WHEN total_collectable IS NULL OR total_collectable = 0 THEN NULL
            ELSE total_emi_paid / total_collectable
        END AS coll_ratio_at_checkpoint,
        total_emi_paid       AS paid_at_checkpoint,
        total_collectable    AS collectable_at_checkpoint
    FROM repay_joined
    WHERE installment_number = collection_checkpoint
      AND collection_checkpoint >= 1
),
-- Maturity: does the loan have a row at or beyond cutoff_installment by 202603?
maturity AS (
    SELECT
        loan_id,
        MAX(installment_number) AS max_installment_seen
    FROM repay_joined
    GROUP BY loan_id
)
SELECT
    lt.loan_id,
    lt.tenure_m,
    lt.cutoff_installment,
    lt.collection_checkpoint,
    m.max_installment_seen,
    CASE WHEN m.max_installment_seen >= lt.cutoff_installment THEN 1 ELSE 0 END AS is_mature,
    c1.max_dpd_window,
    c2.coll_ratio_at_checkpoint,
    c2.paid_at_checkpoint,
    c2.collectable_at_checkpoint,
    -- Fraud conditions
    CASE WHEN c1.max_dpd_window >= 90 THEN 1 ELSE 0 END AS cond1_dpd_flag,
    CASE WHEN c2.coll_ratio_at_checkpoint <= 0.60 THEN 1 ELSE 0 END AS cond2_coll_flag,
    CASE
        WHEN c1.max_dpd_window >= 90 THEN 1
        WHEN c2.coll_ratio_at_checkpoint <= 0.60 THEN 1
        ELSE 0
    END AS fraud_flag
FROM loan_tenure lt
LEFT JOIN cond1   c1 ON c1.loan_id = lt.loan_id
LEFT JOIN cond2   c2 ON c2.loan_id = lt.loan_id
LEFT JOIN maturity m ON m.loan_id = lt.loan_id
;
