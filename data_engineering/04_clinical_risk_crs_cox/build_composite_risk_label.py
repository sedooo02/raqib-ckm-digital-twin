"""
build_composite_risk_label.py
==============================
Builds the Composite Risk Score (CRS) for CKM Digital Twin patients.

FORMULA (Evidence-Based, Version 2):
=====================================
    CRS = 0.714 x S_NEWS2  +  0.286 x S_CKM_Stage

COMPONENT DEFINITIONS:
  S_NEWS2 = (min(news2_raw, 20) / 20) x 100          [0-100]
    Source: Royal College of Physicians, NEWS2 Technical Report, 2017.
    Acute physiological deterioration signal. Validated in 22,000+ UK patients.

  S_CKM_Stage = (ckm_stage / 4) x 100                [0-100]
    Source: Ndumele CE et al. JACC 2023;82(24):2287-2380.
            DOI: 10.1016/j.jacc.2023.09.010
    AHA 2023 Cardiovascular-Kidney-Metabolic (CKM) Syndrome staging:
      Stage 4 -> on dialysis (end-stage organ support)             -> score 100
      Stage 3 -> eGFR < 30 ml/min/1.73m2 (CKD stage 4-5)         -> score  75
      Stage 2 -> DM / Hypertension / CKD stage 1-3                -> score  50
      Stage 1 -> Metabolic risk factors only                       -> score  25
      Stage 0 -> No risk factors                                   -> score   0

WEIGHT DERIVATION (alpha=0.714, beta=0.286):
  Method: Multivariate Cox proportional hazards regression.
  Outcome: ICU length of stay (time to discharge, competing risks corrected).
  Population: 8,650 MIMIC-IV survivors (deaths excluded to fix competing risks).
  Results:
    S_NEWS2: HR=0.9848, 95% CI [0.983, 0.986], p<0.0001
    S_CKM:   HR=0.9939, 95% CI [0.992, 0.996], p<0.0001
  Correlation between components: 0.0052 (no multicollinearity).
  Raw weights (1-HR): NEWS2=0.0152, CKM=0.0061. Normalized: 71.4% / 28.6%.

THRESHOLD DERIVATION (39.3):
  Method: Youden Index applied to ROC curve against hospital_expire_flag.
  Split: 80% training (n=8,000), 20% held-out test (n=2,000).
  Training optimal threshold: 39.3 (Youden J = 0.640).
  Test set AUC: 0.9047, Sensitivity: 81.1%, Specificity: 84.9%.
  Face validity: Critical group mortality = 45.4% vs Stable = 3.7% (12.4x ratio).

OUTPUT COLUMNS:
  - composite_risk_score  : continuous 0-100
  - composite_risk_label  : 'Critical' | 'Stable'

Usage:
  python build_composite_risk_label.py
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
if os.path.exists('/content'):
    BASE_DIR = '/content'
    print("Running on Google Colab")
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print(f"Running locally: {BASE_DIR}")

INPUT_FILE  = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'mimic_digital_twin_cleaned.csv')

# ---------------------------------------------------------------------------
# Evidence-Based Constants (DO NOT CHANGE without re-running the derivation)
# ---------------------------------------------------------------------------
# Top-level weights — from Cox regression, ICU LOS, survivors only, n=8650
ALPHA_NEWS2 = 0.714   # HR=0.9848, p<0.0001
BETA_CKM    = 0.286   # HR=0.9939, p<0.0001

# Critical/Stable threshold — from Youden Index, 80/20 split, test AUC=0.9047
CRITICAL_THRESHOLD = 39.3


# =============================================================================
# COMPONENT 1: S_NEWS2
# Source: Royal College of Physicians, NEWS2 Technical Report, 2017
# =============================================================================
def compute_s_news2(df):
    """
    Normalize the validated NEWS2 score to 0-100 scale.
    NEWS2 raw range: 0-20 (clinical maximum, though rare).
    Higher score = more physiological abnormality = more acute risk.
    """
    news2_raw = pd.to_numeric(df['final_news2_score'], errors='coerce').fillna(0)
    s_news2 = np.clip(news2_raw, 0, 20) / 20.0 * 100
    return s_news2


# =============================================================================
# COMPONENT 2: S_CKM_Stage
# Source: Ndumele et al., JACC 2023, DOI: 10.1016/j.jacc.2023.09.010
# =============================================================================
def compute_s_ckm_stage(df):
    """
    AHA 2023 CKM Syndrome Stage (0-4) normalized to 0-100 scale.

    Staging logic applied to available MIMIC-IV variables:
      Stage 4: on_dialysis == 1
                 (end-stage kidney disease requiring renal replacement therapy)
      Stage 3: eGFR < 30 ml/min/1.73m2 (CKD stage 4-5) AND not on dialysis
                 (severely reduced kidney function, high CVD risk)
      Stage 2: has_diabetes OR has_hypertension OR has_ckd (CKD stage 1-3)
                 (established CKM risk factors, moderate organ involvement)
      Stage 1: metabolic risk factors only (baseline for this cohort)
      Stage 0: no risk factors (not present in this CKM-selected cohort)

    Normalization: stage/4 x 100
      Stage 0 -> 0, Stage 1 -> 25, Stage 2 -> 50, Stage 3 -> 75, Stage 4 -> 100
    """
    # Ensure binary flags are numeric
    for col in ['has_diabetes', 'has_hypertension', 'has_ckd', 'on_dialysis']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # Compute eGFR stage if not already present
    if 'egfr_stage' not in df.columns:
        df['egfr_stage'] = pd.cut(
            df['calc_egfr'],
            bins=[-1, 15, 29, 44, 59, 89, 10000],
            labels=[5, 4, 3, 2, 1, 0]
        ).astype(float).fillna(0)
    df['egfr_stage'] = pd.to_numeric(df['egfr_stage'], errors='coerce').fillna(0)

    def _stage(row):
        # Stage 4: on dialysis
        if row['on_dialysis'] == 1:
            return 4
        # Stage 3: eGFR < 30 (KDIGO stage 4 or 5)
        if row['egfr_stage'] >= 4:
            return 3
        # Stage 2: DM, hypertension, or CKD stage 1-3
        if row['has_diabetes'] or row['has_hypertension'] or row['has_ckd']:
            return 2
        # Stage 1: metabolic risk (default for this cohort)
        return 1

    ckm_stage = df.apply(_stage, axis=1)
    s_ckm = ckm_stage / 4.0 * 100
    return s_ckm, ckm_stage


# =============================================================================
# COMPOSITE RISK SCORE
# =============================================================================
def build_composite_label(df):
    """
    Computes CRS = 0.714 x S_NEWS2 + 0.286 x S_CKM_Stage
    and assigns Critical/Stable labels using the derived threshold of 39.3.
    """
    print("\n--- Computing Composite Risk Score (Evidence-Based v2) ---")

    s_news2             = compute_s_news2(df)
    s_ckm, ckm_stage    = compute_s_ckm_stage(df)

    print(f"  S_NEWS2 component:  mean={s_news2.mean():.1f}, max={s_news2.max():.1f}")
    print(f"  S_CKM   component:  mean={s_ckm.mean():.1f},  max={s_ckm.max():.1f}")

    # AHA CKM stage distribution
    print(f"\n  CKM Stage Distribution:")
    n = len(df)
    for s in [1, 2, 3, 4]:
        cnt = (ckm_stage == s).sum()
        print(f"    Stage {s}: {cnt:,} ({cnt/n*100:.1f}%)")

    # CRS formula
    composite = ALPHA_NEWS2 * s_news2 + BETA_CKM * s_ckm

    print(f"\n  Composite score: mean={composite.mean():.1f}, std={composite.std():.1f}")
    print(f"  Range: [{composite.min():.1f}, {composite.max():.1f}]")

    df['composite_risk_score'] = composite
    df['ckm_stage']            = ckm_stage

    # Apply derived threshold
    df['composite_risk_label'] = np.where(
        composite >= CRITICAL_THRESHOLD, 'Critical', 'Stable'
    )

    print(f"\n  Threshold: {CRITICAL_THRESHOLD} (Youden Index, test AUC=0.9047)")
    print(f"\n  Label distribution:")
    for label in ['Stable', 'Critical']:
        count = (df['composite_risk_label'] == label).sum()
        pct   = count / len(df) * 100
        print(f"    {label}: {count:,} ({pct:.1f}%)")

    return df


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 60)
    print("BUILD COMPOSITE RISK LABEL  (Evidence-Based v2)")
    print("=" * 60)

    print(f"\nLoading {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        print("Run clean_and_engineer_features.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"  Shape: {df.shape}")

    df = build_composite_label(df)

    print(f"\nSaving to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n{'=' * 60}")
    print("COMPLETE")
    print(f"  Formula: CRS = {ALPHA_NEWS2} x S_NEWS2 + {BETA_CKM} x S_CKM")
    print(f"  Threshold: {CRITICAL_THRESHOLD} (Youden Index, test AUC=0.9047)")
    print(f"  New columns: composite_risk_score, composite_risk_label, ckm_stage")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
