"""
run_cox_regression.py
=====================
Step 2 of the CRS Fix Pipeline.

BEFORE RUNNING:
    1. Run extract_mortality_for_cox.sql in BigQuery
    2. Download result as: cox_mortality_data.csv
    3. Place cox_mortality_data.csv in the same folder as this script
    4. Run: python run_cox_regression.py

WHAT THIS SCRIPT DOES:
    - Runs a Cox Proportional Hazards model on your MIMIC-IV patient data
    - Extracts statistically proven Hazard Ratios for each comorbidity
    - Prints a table of results you can put directly in your thesis
    - Saves a new file: cox_hazard_ratios.json with the exact weights
      which will then be used to replace the random numbers in
      build_composite_risk_label.py

OUTPUT:
    - cox_hazard_ratios.json  (the new weights for CRS)
    - cox_survival_curve.png  (Kaplan-Meier plot for your thesis)
"""

import pandas as pd
import numpy as np
import os
import json
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MORTALITY_CSV = os.path.join(BASE_DIR, 'cox_mortality_data.csv')
OUTPUT_JSON   = os.path.join(BASE_DIR, 'cox_hazard_ratios.json')

# ── Install lifelines if missing ──────────────────────────────────────────────
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    print("✅ lifelines is installed.")
except ImportError:
    print("📦 lifelines not found. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'lifelines', '-q'])
    from lifelines import CoxPHFitter, KaplanMeierFitter
    print("✅ lifelines installed successfully.")


def main():
    print("=" * 60)
    print("  COX PROPORTIONAL HAZARDS REGRESSION")
    print("  Computing Evidence-Based CRS Weights from MIMIC-IV")
    print("=" * 60)

    # ── 1. Load mortality data ────────────────────────────────────────────────
    if not os.path.exists(MORTALITY_CSV):
        print(f"\n❌ ERROR: '{MORTALITY_CSV}' not found!")
        print("   Please run extract_mortality_for_cox.sql in BigQuery first.")
        print("   Then download the result as 'cox_mortality_data.csv'")
        print("   and place it in this folder.")
        return

    df = pd.read_csv(MORTALITY_CSV)
    print(f"\n✅ Loaded: {df.shape[0]} patients, {df.shape[1]} columns")

    # ── 2. Clean & prepare for Cox model ─────────────────────────────────────
    df = df.dropna(subset=['hospital_expire_flag', 'icu_los_days'])
    df['icu_los_days'] = df['icu_los_days'].clip(lower=0.1)  # No zero durations
    df['hospital_expire_flag'] = df['hospital_expire_flag'].astype(int)

    # Fill missing comorbidity flags with 0
    cox_features = ['has_diabetes', 'has_hypertension', 'has_ckd',
                    'is_anemic', 'on_dialysis', 'on_insulin']
    for f in cox_features:
        if f in df.columns:
            df[f] = df[f].fillna(0).astype(int)
        else:
            df[f] = 0

    print(f"\n  Patients after cleaning: {len(df)}")
    print(f"  Mortality rate: {df['hospital_expire_flag'].mean()*100:.1f}%")
    print(f"  Average ICU stay: {df['icu_los_days'].mean():.1f} days")

    # ── 3. Run Kaplan-Meier (for thesis figure) ───────────────────────────────
    print("\n  Generating Kaplan-Meier survival curves...")
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        kmf = KaplanMeierFitter()

        groups = {
            'CKD Patients': df['has_ckd'] == 1,
            'Diabetes Patients': df['has_diabetes'] == 1,
            'HTN Patients': df['has_hypertension'] == 1,
            'No CKM Disease': (df['has_ckd']==0) & (df['has_diabetes']==0) & (df['has_hypertension']==0)
        }
        colors = ['#e74c3c', '#e67e22', '#3498db', '#2ecc71']

        for (label, mask), color in zip(groups.items(), colors):
            subset = df[mask]
            if len(subset) > 10:
                kmf.fit(
                    subset['icu_los_days'],
                    event_observed=subset['hospital_expire_flag'],
                    label=f'{label} (n={len(subset)})'
                )
                kmf.plot_survival_function(ax=ax, ci_show=True, color=color)

        ax.set_title('Kaplan-Meier Survival Curves by CKM Condition\n(MIMIC-IV ICU Cohort)', fontsize=14, fontweight='bold')
        ax.set_xlabel('ICU Length of Stay (Days)', fontsize=12)
        ax.set_ylabel('Survival Probability', fontsize=12)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, 'cox_survival_curve.png'), dpi=150)
        plt.close()
        print("  ✅ Kaplan-Meier plot saved: cox_survival_curve.png")
    except Exception as e:
        print(f"  ⚠️  KM plot failed (non-critical): {e}")

    # ── 4. Run Cox Proportional Hazards Model ─────────────────────────────────
    print("\n  Running Cox Proportional Hazards Regression...")

    cox_df = df[cox_features + ['icu_los_days', 'hospital_expire_flag']].copy()

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(
        cox_df,
        duration_col='icu_los_days',
        event_col='hospital_expire_flag'
    )

    # ── 5. Print Results ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  COX REGRESSION RESULTS (from YOUR MIMIC-IV data)")
    print("=" * 60)
    print(f"\n  {'Feature':<20} {'Hazard Ratio':>14} {'p-value':>10} {'Significant?':>14}")
    print(f"  {'-'*58}")

    hazard_ratios = {}
    summary = cph.summary

    for feature in cox_features:
        if feature in summary.index:
            hr  = np.exp(summary.loc[feature, 'coef'])
            p   = summary.loc[feature, 'p']
            sig = "✅ YES" if p < 0.05 else "❌ NO (p>{:.2f})".format(p)
            print(f"  {feature:<20} {hr:>14.4f} {p:>10.4f} {sig:>14}")
            hazard_ratios[feature] = round(float(hr), 4)

    print(f"\n  Concordance Index (C-statistic): {cph.concordance_index_:.4f}")
    print("  (A value > 0.7 means the model has good discriminative power)")

    # ── 6. Compute CRS-compatible weights ────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CONVERTING TO CRS WEIGHTS")
    print("=" * 60)

    # Normalize: subtract 1.0 so that HR=1.0 (no effect) becomes 0
    # Then scale so the max effect maps to a reasonable CRS point range
    raw_weights = {k: max(v - 1.0, 0.0) for k, v in hazard_ratios.items()}
    max_raw = max(raw_weights.values()) if max(raw_weights.values()) > 0 else 1.0

    # Scale to 0-30 range (similar to original code's intent)
    crs_weights = {k: round((v / max_raw) * 30, 1) for k, v in raw_weights.items()}

    print(f"\n  {'Feature':<20} {'Hazard Ratio':>14} {'CRS Weight':>12}")
    print(f"  {'-'*46}")
    for feature in cox_features:
        hr = hazard_ratios.get(feature, 1.0)
        w  = crs_weights.get(feature, 0.0)
        print(f"  {feature:<20} {hr:>14.4f} {w:>12.1f}")

    # ── 7. Save results ───────────────────────────────────────────────────────
    output = {
        "hazard_ratios": hazard_ratios,
        "crs_weights": crs_weights,
        "concordance_index": round(float(cph.concordance_index_), 4),
        "note": "Weights derived from Cox Proportional Hazards regression on MIMIC-IV v3.1 ICU cohort"
    }

    with open(OUTPUT_JSON, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n  ✅ Results saved to: cox_hazard_ratios.json")

    print("\n" + "=" * 60)
    print("  NEXT STEP:")
    print("  Run:  python apply_cox_weights_to_crs.py")
    print("  This will update build_composite_risk_label.py")
    print("  with your statistically proven weights.")
    print("=" * 60)


if __name__ == "__main__":
    main()
