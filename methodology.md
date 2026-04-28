# Methodology Notes — Population Health Statistical Study

## 1. Data Simulation Approach

The synthetic dataset was generated using a **causal simulation framework** where:

- Demographic variables are sampled from marginal distributions matching US Census and NHANES targets
- Clinical variables are generated with conditional means that depend on demographics and behaviours (e.g., BMI depends on age and sex)
- Disease outcomes use **logistic link functions** with realistic effect sizes drawn from published literature
- Survival times use a **proportional hazards framework** where the baseline hazard is constant and individual-level hazard ratios are derived from risk factor profiles

This approach ensures that:
1. Marginal distributions are realistic
2. Pairwise correlations between variables are biologically plausible
3. Statistical models applied to the data will recover known effect directions

## 2. Survival Analysis — Technical Details

### Kaplan–Meier Estimation
The KM estimator is non-parametric:

```
S(t) = ∏_{t_i ≤ t} (1 - d_i / n_i)
```

where `d_i` = number of deaths at time `t_i` and `n_i` = number at risk.

**Censoring assumption:** Random censoring is assumed (non-informative), meaning the reason for censoring is unrelated to the outcome. In this dataset, follow-up time was simulated independently of mortality risk.

### Cox Proportional Hazards
The Cox model assumes:

```
h(t|X) = h₀(t) · exp(β₁X₁ + β₂X₂ + ... + βₚXₚ)
```

- `h₀(t)` is the unspecified baseline hazard
- The hazard ratio (HR) for predictor `Xⱼ` is `exp(βⱼ)`
- **Partial likelihood** is used for parameter estimation

**Proportional hazards assumption** was tested using Schoenfeld residuals via `cox.zph()`. A non-significant global test confirms the PH assumption is not violated.

## 3. Logistic Regression — Technical Details

The binary outcome (CVD diagnosis) was modelled using:

```
log[P(CVD=1) / P(CVD=0)] = β₀ + β₁X₁ + ... + βₚXₚ
```

**Parameter estimation:** Maximum likelihood via iteratively reweighted least squares (IWLS)

**Model diagnostics:**
- AUC-ROC for discrimination
- McFadden pseudo-R² for overall fit
- Variance inflation factors (VIF) to check multicollinearity
- Hosmer-Lemeshow test for calibration (omitted from Rmd for brevity)

## 4. OLS Linear Regression — QoL Model

Standard OLS was used for the continuous QoL outcome.

**Assumptions checked via diagnostic plots:**
- Residuals vs Fitted: linearity
- Normal Q-Q: normality of residuals
- Scale-Location: homoscedasticity
- Cook's Distance: influential observations

The relatively large sample (N=12,000) means the central limit theorem ensures asymptotic normality of estimates even if residuals depart from normality.

## 5. Statistical Significance Thresholds

| Threshold | Notation |
|-----------|----------|
| p < 0.001 | *** |
| p < 0.01  | ** |
| p < 0.05  | * |
| p < 0.10  | † |

All reported CIs are 95% two-sided.

## 6. Variable Coding Reference

| Variable | Coding | Reference Level |
|----------|--------|----------------|
| Sex | Binary: Male=1 | Female |
| Smoking | 3-level: Never/Former/Current | Never |
| Education | 5-level ordered | Less than High School |
| Income | 5-level ordered | < $25k |
| Insurance | Binary: Yes=1 | Uninsured |
| Diagnoses | Binary: Yes=1 | No diagnosis |
| BMI Category | 4-level: Underweight/Normal/Overweight/Obese | Normal |
