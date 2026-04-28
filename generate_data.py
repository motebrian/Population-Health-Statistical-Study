"""
Population Health Survey — Synthetic Data Generator
=====================================================
Generates 12,000 realistic records for a longitudinal population health study.
Variables mirror NHANES / BRFSS survey structure.

Author : Portfolio Project
Date   : 2026
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import os

RNG = np.random.default_rng(42)
N   = 12_000

# ─────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────

def trunc_normal(mean, sd, low, high, size):
    a, b = (low - mean) / sd, (high - mean) / sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, size=size, random_state=42)


# ─────────────────────────────────────────────
# 1. Demographics
# ─────────────────────────────────────────────

age = trunc_normal(mean=47, sd=17, low=18, high=90, size=N).astype(int)

sex = RNG.choice(["Male", "Female"], size=N, p=[0.487, 0.513])

race_probs = [0.596, 0.178, 0.133, 0.062, 0.031]
race       = RNG.choice(
    ["White", "Hispanic", "Black", "Asian", "Other"],
    size=N, p=race_probs
)

education_probs = [0.10, 0.27, 0.29, 0.22, 0.12]
education = RNG.choice(
    ["Less than High School", "High School/GED", "Some College",
     "Bachelor's Degree", "Graduate Degree"],
    size=N, p=education_probs
)

income_map = {
    "Less than High School": (25_000, 12_000),
    "High School/GED":       (42_000, 15_000),
    "Some College":          (55_000, 18_000),
    "Bachelor's Degree":     (78_000, 25_000),
    "Graduate Degree":       (105_000, 35_000),
}
income_household = np.array([
    max(10_000, int(RNG.normal(income_map[e][0], income_map[e][1])))
    for e in education
])

region = RNG.choice(["Northeast", "Midwest", "South", "West"], size=N,
                    p=[0.18, 0.21, 0.38, 0.23])

urban_rural = RNG.choice(["Urban", "Suburban", "Rural"], size=N,
                         p=[0.31, 0.52, 0.17])

# ─────────────────────────────────────────────
# 2. Health Behaviours
# ─────────────────────────────────────────────

# Smoking (age + education correlated)
smoke_base = 0.14 + 0.04 * (education == "Less than High School").astype(float)
smoke_base += 0.02 * (age > 45).astype(float)
smoking_status = np.where(
    RNG.random(N) < smoke_base, "Current",
    np.where(RNG.random(N) < 0.22, "Former", "Never")
)

# Alcohol (drinks per week)
alcohol_drinks_week = np.clip(
    RNG.gamma(shape=1.5, scale=2.2, size=N), 0, 50
).round(1)
alcohol_heavy = alcohol_drinks_week > 14  # heavy drinker flag

# Physical activity (minutes/week moderate-intensity equivalent)
pa_base = trunc_normal(150, 120, 0, 900, N)
pa_base *= (1 - 0.15 * (age > 65)) * (1 + 0.1 * (sex == "Male"))
physical_activity_min = np.clip(pa_base, 0, 900).round(0).astype(int)
pa_adequate = physical_activity_min >= 150

# Diet quality score (0–100, higher = better)
diet_base = trunc_normal(52, 18, 10, 95, N)
diet_score = np.clip(
    diet_base
    + 3 * (education == "Graduate Degree")
    - 4 * (income_household < 30_000)
    + 2 * (sex == "Female"),
    10, 100
).round(1)

# ─────────────────────────────────────────────
# 3. Clinical / Biometric Measures
# ─────────────────────────────────────────────

# BMI
bmi_mean = 28.0 + 0.04 * (age - 40) + 1.5 * (sex == "Female")
bmi = np.clip(trunc_normal(28, 6, 16, 60, N) + (bmi_mean - 28), 16, 60).round(1)
bmi_category = pd.cut(bmi, bins=[0, 18.5, 25, 30, np.inf],
                      labels=["Underweight", "Normal", "Overweight", "Obese"])

# Systolic Blood Pressure (mmHg)
sbp_mean = 118 + 0.3 * (age - 40) + 2 * (sex == "Male") + 3 * (bmi > 30)
sbp = np.clip(
    sbp_mean + RNG.normal(0, 14, N), 85, 220
).round(0).astype(int)
hypertension = sbp >= 130

# Diastolic BP
dbp = np.clip(
    sbp * 0.62 + RNG.normal(0, 8, N), 50, 130
).round(0).astype(int)

# Total cholesterol (mg/dL)
chol_mean = 195 + 0.15 * age + 5 * (sex == "Male") + 8 * (bmi > 30)
cholesterol_total = np.clip(
    chol_mean + RNG.normal(0, 35, N), 100, 380
).round(0).astype(int)

# Fasting glucose (mg/dL)
glucose_mean = 92 + 0.2 * (age - 40) + 4 * (bmi > 30) + 3 * (bmi > 35)
fasting_glucose = np.clip(
    glucose_mean + RNG.normal(0, 18, N), 60, 400
).round(0).astype(int)

# HbA1c (%)
hba1c = np.clip(
    4.8 + fasting_glucose / 100 + RNG.normal(0, 0.4, N), 4.0, 14.0
).round(1)

# ─────────────────────────────────────────────
# 4. Chronic Conditions (binary flags)
# ─────────────────────────────────────────────

def logistic(x):
    return 1 / (1 + np.exp(-x))

# Diabetes
diabetes_lp = (
    -3.5
    + 0.05 * (age - 40)
    + 0.15 * (bmi - 25)
    + 0.9  * (smoking_status == "Current").astype(float)
    + 0.6  * (income_household < 35_000).astype(float)
    - 0.4  * pa_adequate.astype(float)
)
diabetes = RNG.random(N) < logistic(diabetes_lp)

# Hypertension (clinical diagnosis)
htn_lp = (
    -4.0
    + 0.05 * (age - 40)
    + 0.10 * (bmi - 25)
    + 0.6  * (smoking_status == "Current").astype(float)
    + 0.4  * (sex == "Male").astype(float)
)
hypertension_dx = RNG.random(N) < logistic(htn_lp)

# CVD
cvd_lp = (
    -4.5
    + 0.06 * (age - 40)
    + 0.7  * diabetes.astype(float)
    + 0.5  * hypertension_dx.astype(float)
    + 0.9  * (smoking_status == "Current").astype(float)
    + 0.05 * (cholesterol_total - 200)
    - 0.5  * pa_adequate.astype(float)
)
cvd_disease = RNG.random(N) < logistic(cvd_lp)

# Mental Health (depression/anxiety diagnosis)
mental_lp = (
    -3.2
    + 0.5  * (sex == "Female").astype(float)
    + 0.4  * (income_household < 35_000).astype(float)
    + 0.3  * (smoking_status == "Current").astype(float)
    - 0.3  * pa_adequate.astype(float)
    - 0.01 * (diet_score - 50)
)
mental_health_dx = RNG.random(N) < logistic(mental_lp)

# Number of comorbidities
comorbidity_count = (
    diabetes.astype(int)
    + hypertension_dx.astype(int)
    + cvd_disease.astype(int)
    + mental_health_dx.astype(int)
)

# ─────────────────────────────────────────────
# 5. Healthcare Access & Utilisation
# ─────────────────────────────────────────────

insurance_type = np.array([
    RNG.choice(
        ["Uninsured", "Medicaid/CHIP", "Employer", "Medicare", "Marketplace"],
        p=[0.35, 0.25, 0.30, 0.05, 0.05] if income_household[i] < 30_000
          else [0.05, 0.10, 0.60, 0.15, 0.10]
    )
    for i in range(N)
])
has_insurance = insurance_type != "Uninsured"

# Doctor visits last 12 months
visit_base = 2.0 + 2 * comorbidity_count + RNG.poisson(1, N)
doctor_visits_year = np.clip(
    np.where(has_insurance, visit_base, visit_base * 0.4),
    0, 52
).round(0).astype(int)

# Preventive screening (binary)
screening_lp = (
    -1.5
    + 0.5  * has_insurance.astype(float)
    + 0.4  * (education == "Graduate Degree").astype(float)
    + 0.3  * (education == "Bachelor's Degree").astype(float)
    - 0.3  * (urban_rural == "Rural").astype(float)
    + 0.05 * (age - 40)
)
preventive_screening = RNG.random(N) < logistic(screening_lp)

# ─────────────────────────────────────────────
# 6. Survival / Follow-up Variables
# ─────────────────────────────────────────────

# Follow-up time in months (up to 10 years = 120 months)
followup_base = trunc_normal(72, 36, 1, 120, N)
followup_months = np.clip(followup_base.round(0), 1, 120).astype(int)

# Mortality hazard — Cox-style proportional hazard
mortality_lp = (
    -5.0
    + 0.06 * (age - 40)
    + 1.0  * cvd_disease.astype(float)
    + 0.7  * diabetes.astype(float)
    + 0.6  * (smoking_status == "Current").astype(float)
    + 0.3  * (bmi > 35).astype(float)
    - 0.5  * pa_adequate.astype(float)
    + 0.4  * (has_insurance == False).astype(float)
    - 0.01 * (diet_score - 50)
)
base_hazard  = 0.015  # monthly baseline hazard — gives ~12% 10yr mortality
hazard_ratio = np.exp(mortality_lp)
monthly_prob = 1 - np.exp(-base_hazard * hazard_ratio)
death_prob   = 1 - (1 - monthly_prob) ** followup_months

event_death  = RNG.random(N) < death_prob   # True = died during follow-up
# If censored, time is uniform in follow-up; if event, time is earlier
event_time   = np.where(
    event_death,
    np.clip(
        (RNG.beta(2, 5, N) * followup_months).astype(int) + 1, 1, followup_months
    ),
    followup_months
)

# ─────────────────────────────────────────────
# 7. Self-Reported Outcomes
# ─────────────────────────────────────────────

health_status = np.where(
    comorbidity_count == 0,
    RNG.choice(["Excellent", "Very Good", "Good", "Fair", "Poor"],
               size=N, p=[0.30, 0.40, 0.22, 0.06, 0.02]),
    np.where(
        comorbidity_count == 1,
        RNG.choice(["Excellent", "Very Good", "Good", "Fair", "Poor"],
                   size=N, p=[0.08, 0.25, 0.38, 0.22, 0.07]),
        RNG.choice(["Excellent", "Very Good", "Good", "Fair", "Poor"],
                   size=N, p=[0.02, 0.10, 0.28, 0.38, 0.22])
    )
)

# Quality of Life Score (EQ-5D proxy, 0–100)
qol_mean = (
    80
    - 5  * comorbidity_count
    - 0.2 * (age - 40)
    + 3  * (pa_adequate).astype(float)
    + 0.1 * (diet_score - 50)
    - 5  * mental_health_dx.astype(float)
)
qol_score = np.clip(
    qol_mean + RNG.normal(0, 10, N), 0, 100
).round(1)

# ─────────────────────────────────────────────
# 8. Assemble DataFrame
# ─────────────────────────────────────────────

df = pd.DataFrame({
    # IDs
    "participant_id": [f"PHS-{str(i+1).zfill(5)}" for i in range(N)],

    # Demographics
    "age":               age,
    "age_group":         pd.cut(age, bins=[17,29,44,59,74,90],
                                labels=["18-29","30-44","45-59","60-74","75+"]),
    "sex":               sex,
    "race_ethnicity":    race,
    "education":         education,
    "income_household":  income_household,
    "income_category":   pd.cut(income_household,
                                bins=[0,25000,50000,75000,100000,np.inf],
                                labels=["<$25k","$25-50k","$50-75k","$75-100k","$100k+"]),
    "region":            region,
    "urban_rural":       urban_rural,

    # Behaviours
    "smoking_status":          smoking_status,
    "alcohol_drinks_week":     alcohol_drinks_week,
    "alcohol_heavy_drinker":   alcohol_heavy.astype(int),
    "physical_activity_min_week": physical_activity_min,
    "physical_activity_adequate": pa_adequate.astype(int),
    "diet_quality_score":      diet_score,

    # Clinical
    "bmi":                     bmi,
    "bmi_category":            bmi_category,
    "systolic_bp":             sbp,
    "diastolic_bp":            dbp,
    "cholesterol_total_mgdl":  cholesterol_total,
    "fasting_glucose_mgdl":    fasting_glucose,
    "hba1c_pct":               hba1c,

    # Diagnoses
    "diabetes_dx":             diabetes.astype(int),
    "hypertension_dx":         hypertension_dx.astype(int),
    "cvd_disease_dx":          cvd_disease.astype(int),
    "mental_health_dx":        mental_health_dx.astype(int),
    "comorbidity_count":       comorbidity_count,

    # Healthcare
    "insurance_type":          insurance_type,
    "has_insurance":           has_insurance.astype(int),
    "doctor_visits_year":      doctor_visits_year,
    "preventive_screening":    preventive_screening.astype(int),

    # Survival
    "followup_months":         followup_months,
    "event_time_months":       event_time,
    "event_death":             event_death.astype(int),

    # Outcomes
    "health_status_self":      health_status,
    "qol_score":               qol_score,
})

# ─────────────────────────────────────────────
# 9. Export
# ─────────────────────────────────────────────

out_path = os.path.join(os.path.dirname(__file__), "population_health_survey.csv")
df.to_csv(out_path, index=False)
print(f"✓  Dataset saved  →  {out_path}")
print(f"   Shape          :  {df.shape}")
print(f"   Mortality rate :  {df['event_death'].mean():.1%}")
print(f"   Diabetes prev  :  {df['diabetes_dx'].mean():.1%}")
print(f"   CVD prev       :  {df['cvd_disease_dx'].mean():.1%}")
print(f"   Insured        :  {df['has_insurance'].mean():.1%}")

if __name__ == "__main__":
    pass
