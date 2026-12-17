"""
RAQIB CKM Digital Twin — Synthetic Patient Quickstart Demo
==========================================================
100% synthetic (non-MIMIC) patient demonstration showcasing:
  1. Evidence-Based Composite Risk Score (CRS = 0.714 * S_NEWS2 + 0.286 * S_CKM_Stage)
     with Cox-derived weights (n=8,650 survivors) and Youden threshold (39.3).
  2. Tier-3 Clinical Guideline Drug Modulation (KDIGO 2022, ADA 2023, FDA, Beers Criteria)
     with 95% Prediction Intervals combining ATE + validated Seq2Seq GRU MAE.

Run:
    python demo_synthetic_patient.py
"""

import math

# Validated constants from Cox regression & Youden ROC (see results/crs_threshold_results.json)
ALPHA_NEWS2 = 0.714
BETA_CKM = 0.286
CRS_CRITICAL_THRESHOLD = 39.3

# Validated Seq2Seq GRU 6h forecast MAE (see results/prognosis_results.json)
GRU_MAE = {
    "heart_rate": 6.83,
    "sbp": 10.82,
    "glucose": 17.81,
}


def compute_news2(rr, spo2, on_o2, sbp, hr, temp_c, alert=True):
    """Royal College of Physicians (2017) NEWS2 raw score."""
    score = 0
    # Respiratory rate
    if rr <= 8 or rr >= 25:
        score += 3
    elif 21 <= rr <= 24:
        score += 2
    elif 9 <= rr <= 11:
        score += 1
    # SpO2
    if spo2 <= 91:
        score += 3
    elif 92 <= spo2 <= 93:
        score += 2
    elif 94 <= spo2 <= 95:
        score += 1
    # Supplemental O2
    if on_o2:
        score += 2
    # Systolic BP
    if sbp <= 90 or sbp >= 220:
        score += 3
    elif 91 <= sbp <= 100:
        score += 2
    elif 101 <= sbp <= 110:
        score += 1
    # Heart rate
    if hr <= 40 or hr >= 131:
        score += 3
    elif 111 <= hr <= 130:
        score += 2
    elif 41 <= hr <= 50 or 91 <= hr <= 110:
        score += 1
    # Consciousness & Temperature
    if not alert:
        score += 3
    if temp_c <= 35.0:
        score += 3
    elif temp_c >= 39.1:
        score += 2
    elif (35.1 <= temp_c <= 36.0) or (38.1 <= temp_c <= 39.0):
        score += 1
    return score


def compute_ckm_stage(on_dialysis, egfr, has_diabetes, has_hypertension, has_ckd):
    """AHA JACC (2023) CKM Stage 0-4 mapped to available clinical markers."""
    if on_dialysis:
        return 4
    if egfr < 30:
        return 3
    if has_diabetes or has_hypertension or has_ckd:
        return 2
    return 1


def compute_crs(patient):
    news2_raw = compute_news2(
        rr=patient["rr"],
        spo2=patient["spo2"],
        on_o2=patient["on_o2"],
        sbp=patient["sbp"],
        hr=patient["hr"],
        temp_c=patient["temp_c"],
        alert=patient["alert"],
    )
    ckm_stage = compute_ckm_stage(
        on_dialysis=patient["on_dialysis"],
        egfr=patient["egfr"],
        has_diabetes=patient["has_diabetes"],
        has_hypertension=patient["has_hypertension"],
        has_ckd=patient["has_ckd"],
    )
    s_news2 = min(max(news2_raw, 0), 20) / 20.0 * 100.0
    s_ckm = (ckm_stage / 4.0) * 100.0
    crs = round(ALPHA_NEWS2 * s_news2 + BETA_CKM * s_ckm, 2)
    status = "CRITICAL" if crs >= CRS_CRITICAL_THRESHOLD else "STABLE"
    return {
        "news2_raw": news2_raw,
        "s_news2": round(s_news2, 1),
        "ckm_stage": ckm_stage,
        "s_ckm": round(s_ckm, 1),
        "crs": crs,
        "risk_label": status,
    }


def simulate_drug_tier3(patient, drug, base_delta_t2h, n_events):
    """Apply Tier-3 clinical safety/guideline rules & compute 95% Prediction Interval."""
    delta = dict(base_delta_t2h)
    applied_rules = []

    if drug == "Metformin" and patient["egfr"] < 30:
        for k in delta:
            delta[k] = 0.0
        applied_rules.append("Rule 3 (FDA): eGFR < 30 -> Metformin contraindicated (lactic acidosis risk)")

    if drug == "Furosemide" and patient["egfr"] < 30:
        for k in delta:
            delta[k] *= 0.4
        applied_rules.append("Rule 7 (KDIGO): eGFR < 30 -> Loop diuretic effect attenuated (0.4x)")

    if drug == "Insulin" and patient["glucose"] > 250:
        factor = 1.4 * (patient["glucose"] / 180.0)
        delta["glucose"] *= factor
        applied_rules.append(f"Rule 2 (ADA 2023): Glucose > 250 -> Insulin effect scaled ({factor:.2f}x)")

    if drug == "Metoprolol" and patient["hr"] > 100:
        factor = 1.0 + (patient["hr"] - 100.0) / 100.0
        delta["heart_rate"] *= factor
        applied_rules.append(f"Rule 5 (Goodman & Gilman): HR > 100 -> Beta-blocker response amplified ({factor:.2f}x)")

    if patient["age"] >= 75 and drug in ("Metoprolol", "Furosemide"):
        for k in ("heart_rate", "sbp"):
            if k in delta:
                delta[k] *= 1.2
        applied_rules.append("Rule 10 (Beers Criteria): Age >= 75 -> Elderly sensitivity (1.2x)")

    projected = {}
    for vital, d_val in delta.items():
        base_val = patient[{"heart_rate": "hr", "sbp": "sbp", "glucose": "glucose"}[vital]]
        sigma_ate = abs(d_val) / math.sqrt(max(n_events, 1))
        sigma_total = math.sqrt(sigma_ate**2 + GRU_MAE[vital] ** 2)
        pi95 = 1.96 * sigma_total
        projected[vital] = (round(base_val + d_val, 1), round(pi95, 1))

    return projected, applied_rules


def main():
    synthetic_patients = [
        {
            "id": "SYNTH-001 (High-Acuity CKM Stage 3)",
            "age": 76, "hr": 116, "sbp": 158, "rr": 24, "spo2": 93, "temp_c": 37.8,
            "glucose": 285, "egfr": 24, "on_o2": True, "alert": True,
            "on_dialysis": False, "has_diabetes": True, "has_hypertension": True, "has_ckd": True,
        },
        {
            "id": "SYNTH-002 (Stable CKM Stage 2)",
            "age": 54, "hr": 78, "sbp": 128, "rr": 16, "spo2": 98, "temp_c": 36.8,
            "glucose": 135, "egfr": 72, "on_o2": False, "alert": True,
            "on_dialysis": False, "has_diabetes": True, "has_hypertension": True, "has_ckd": False,
        },
    ]

    print("=" * 72)
    print("  RAQIB CKM DIGITAL TWIN — SYNTHETIC PATIENT DEMO (NON-MIMIC DATA)")
    print("=" * 72)

    for p in synthetic_patients:
        res = compute_crs(p)
        print(f"\nPatient: {p['id']}")
        print(
            f"  Vitals: HR={p['hr']} bpm | SBP={p['sbp']} mmHg | SpO2={p['spo2']}% | "
            f"RR={p['rr']}/min | Glucose={p['glucose']} mg/dL | eGFR={p['egfr']}"
        )
        print(
            f"  CRS Breakdown: S_NEWS2={res['s_news2']} (raw {res['news2_raw']}) x 0.714 + "
            f"S_CKM={res['s_ckm']} (Stage {res['ckm_stage']}) x 0.286"
        )
        print(f"  => Composite Risk Score = {res['crs']} / 100  [{res['risk_label']}] (Cutoff >= {CRS_CRITICAL_THRESHOLD})")

    print("\n" + "-" * 72)
    print("  TIER-3 'WHAT-IF' DRUG SIMULATION FOR SYNTH-001 (T+2h Projected +/- 95% PI)")
    print("-" * 72)
    high_risk = synthetic_patients[0]
    scenarios = [
        ("Metoprolol", {"heart_rate": -11.0, "sbp": -9.0}, 320),
        ("Furosemide", {"sbp": -12.0}, 280),
        ("Insulin", {"glucose": -38.0}, 450),
        ("Metformin", {"glucose": -15.0}, 120),
    ]
    for drug, base_d, n_ev in scenarios:
        proj, rules = simulate_drug_tier3(high_risk, drug, base_d, n_ev)
        summary = ", ".join(f"{k}: {v[0]} (+/-{v[1]})" for k, v in proj.items())
        print(f"  * {drug:12s} -> {summary}")
        for r in rules:
            print(f"      - {r}")


if __name__ == "__main__":
    main()
