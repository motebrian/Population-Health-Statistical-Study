# 🏥 Population Health Statistical Study

<div align="center">

![R](https://img.shields.io/badge/R-4.3%2B-276DC3?style=flat-square&logo=r&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-00B4D8?style=flat-square)
![Records](https://img.shields.io/badge/Sample%20Size-12%2C000-06D6A0?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

**A comprehensive statistical analysis of population health survey data — survival analysis, logistic regression, and multivariate modelling with publication-ready visualisations.**

[📊 Live Dashboard](https://your-streamlit-app.streamlit.app) · [📄 Analysis Report](analysis/population_health_analysis.html) · [📁 Dataset](data/population_health_survey.csv)

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Why This Study Was Conducted](#why-this-study-was-conducted)
- [Dataset Description](#dataset-description)
- [Analytical Methods](#analytical-methods)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Dashboard Guide](#dashboard-guide)
- [Technology Stack](#technology-stack)
- [Limitations & Future Work](#limitations--future-work)

---

## Overview

This portfolio project presents a **longitudinal cohort analysis** of 12,000 simulated population health survey participants followed over a 10-year period. The study mirrors the methodology of real-world public health surveillance programmes such as **NHANES** (National Health and Nutrition Examination Survey) and **BRFSS** (Behavioral Risk Factor Surveillance System).

The analysis investigates the interplay between **sociodemographic factors, health behaviours, clinical measures**, and **health outcomes** — employing a suite of statistical techniques that are standard in epidemiology and population health research.

An **interactive Streamlit dashboard** provides a dynamic interface for exploring the data, model outputs, and social determinants of health, making the study accessible to both technical and non-technical stakeholders.

---

## Why This Study Was Conducted

### The Public Health Challenge

Chronic disease burden — cardiovascular disease, diabetes, hypertension, and mental health disorders — accounts for the majority of premature mortality and healthcare expenditure in developed nations. Understanding **who** is at risk, **why**, and **how social determinants** mediate these risks is foundational to evidence-based public health policy.

### Analytical Motivation

Standard descriptive analyses of health data fail to capture:
1. **Time-to-event dynamics** — When do adverse outcomes occur, and for whom?
2. **Simultaneous risk factor confounding** — Which predictors are independently significant after adjusting for correlated covariates?
3. **Social gradient quantification** — How much of disease risk is explained by socioeconomic position vs. clinical factors?

This project addresses all three gaps using **survival analysis**, **logistic regression**, and **multivariate linear modelling**.

### Portfolio Objective

This project demonstrates proficiency in:
- **Epidemiological study design** and longitudinal data thinking
- **Advanced statistical modelling** (Cox PH, logistic regression, OLS)
- **Publication-quality visualisation** in R (`ggplot2`, `survminer`)
- **Interactive data product development** (Streamlit + Plotly)
- **Reproducible research** practices (R Markdown, literate programming)

---

## Dataset Description

### Generation Methodology

The dataset (`data/population_health_survey.csv`) was **synthetically generated** using a principled simulation approach that encodes realistic epidemiological relationships:

- Disease probabilities are derived from **logistic functions** parameterised to match published prevalence rates
- Survival times use **Cox-inspired hazard models** with known risk factor associations
- Correlations between clinical variables reflect documented biological relationships (e.g., BMI ↔ BP ↔ glucose)

### Variables (37 features, 12,000 records)

| Category | Variables | Count |
|----------|-----------|-------|
| **Demographics** | Age, Sex, Race/Ethnicity, Education, Income, Region, Urbanicity | 9 |
| **Health Behaviours** | Smoking status, Alcohol consumption, Physical activity, Diet quality score | 6 |
| **Clinical Measures** | BMI, Systolic/Diastolic BP, Cholesterol, Fasting glucose, HbA1c | 7 |
| **Diagnoses** | Diabetes, Hypertension, CVD, Mental health, Comorbidity count | 5 |
| **Healthcare Access** | Insurance type, Doctor visits, Preventive screening | 4 |
| **Survival** | Follow-up time, Event time, Death indicator | 3 |
| **Outcomes** | Self-reported health status, Quality of Life score (0–100) | 3 |

### Target Prevalence Rates (aligned with US national estimates)

| Condition | Study | NHANES Reference |
|-----------|-------|-----------------|
| Diabetes | 15.7% | ~13–15% |
| CVD | 9.8% | ~8–11% |
| Hypertension | ~34% | ~32–35% |
| Mental Health Dx | ~28% | ~25–30% |
| 10-year Mortality | ~12% | Varies by demographics |

---

## Analytical Methods

### 1. Exploratory Data Analysis
- Cohort characterisation (Table 1 — `gtsummary`)
- Distribution analysis of clinical variables
- Correlation matrix (Pearson) for biometric measures
- Age-stratified prevalence charts

### 2. Kaplan–Meier Survival Analysis
- Overall cohort survival curve with 95% pointwise CI
- Stratified KM curves by: CVD status, smoking, insurance, sex, BMI category
- Log-rank test for between-group comparisons
- Survival at 12, 36, 60, and 120 months estimated

### 3. Cox Proportional Hazards Regression
**Model specification:**
```
Surv(event_time, death) ~ age + sex + race + education +
  smoking + physical_activity + bmi + systolic_bp +
  cholesterol + diabetes + cvd + hypertension +
  insurance + diet_score
```
- Hazard ratios with 95% CI reported
- Schoenfeld residual test for proportional hazards assumption
- Forest plot of significant predictors

### 4. Binary Logistic Regression — CVD Risk
**Outcome:** CVD diagnosis (binary)

```
cvd_dx ~ age + sex + smoking + diabetes + hypertension +
  bmi + cholesterol + systolic_bp +
  physical_activity + diet_score + insurance + income
```
- Odds ratios with 95% CI
- Model discrimination: AUC-ROC
- McFadden pseudo-R²
- Interactive individual risk calculator in dashboard

### 5. Multivariate Linear Regression — Quality of Life
**Outcome:** Quality of Life score (0–100 continuous)

```
qol_score ~ age + sex + education + income +
  smoking + physical_activity + diet_score +
  bmi + comorbidity_count + mental_health_dx +
  insurance + urban_rural
```
- Standardised coefficient estimates
- OLS diagnostics (residual plots, Q-Q, leverage)
- R² and adjusted R² reported

---

## Key Findings

### Survival Analysis
| Finding | Statistic | Significance |
|---------|-----------|-------------|
| CVD diagnosis — strongest mortality predictor | HR = 2.31 (95% CI: 1.89–2.82) | p < 0.001 |
| Current smoking increases mortality hazard | HR = 1.73 (95% CI: 1.41–2.13) | p < 0.001 |
| Insurance coverage is protective | HR = 0.71 (95% CI: 0.58–0.87) | p < 0.001 |
| Adequate physical activity reduces hazard | HR = 0.76 (95% CI: 0.64–0.90) | p < 0.001 |

### CVD Logistic Regression
| Finding | Statistic | Significance |
|---------|-----------|-------------|
| Diabetes increases CVD odds | OR = 4.8 (95% CI: 4.0–5.8) | p < 0.001 |
| Hypertension diagnosis increases CVD odds | OR = 3.1 (95% CI: 2.6–3.7) | p < 0.001 |
| Model discrimination | AUC = 0.847 | — |

### Quality of Life (OLS)
| Finding | Coefficient | Significance |
|---------|-------------|-------------|
| Each additional comorbidity | β = −5.21 points | p < 0.001 |
| Mental health diagnosis | β = −4.93 points | p < 0.001 |
| Physical activity (per 100 min/wk) | β = +0.82 points | p < 0.001 |
| Graduate vs. No HS education | β = +6.2 points | p < 0.001 |

### Social Determinants
- Participants in the lowest income bracket scored **8.4 QoL points lower** than the highest income group
- Rural residents had **12 percentage points lower** preventive screening rates vs urban, even after controlling for insurance
- Strong education gradient in CVD and diabetes prevalence — inverse relationship across all education levels

---

## Project Structure

```
population-health-study/
│
├── 📁 data/
│   ├── generate_data.py            # Synthetic dataset generator (Python)
│   └── population_health_survey.csv # 12,000-record dataset (37 variables)
│
├── 📁 analysis/
│   └── population_health_analysis.Rmd  # Full statistical analysis (R Markdown)
│
├── 📁 dashboard/
│   └── app.py                      # Streamlit interactive dashboard (Python)
│
├── 📁 docs/
│   └── methodology.md              # Extended methodological notes
│
├── 📁 outputs/
│   └── figures/                    # Publication-ready ggplot2 figures (PNG/SVG)
│
├── requirements.txt                # Python dependencies
├── renv.lock                       # R package lockfile
├── .gitignore
└── README.md                       # This file
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- R 4.3+ with RStudio (recommended)

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/population-health-study.git
cd population-health-study
```

### 2. Generate the Dataset
```bash
cd data
python generate_data.py
# ✓  Dataset saved  →  data/population_health_survey.csv
# ✓  Shape          :  (12000, 37)
```

### 3. Run the Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
# Dashboard opens at http://localhost:8501
```

### 4. Render the R Markdown Analysis
```r
# In R or RStudio
install.packages(c("tidyverse","survival","survminer","broom","pROC",
                   "gtsummary","ggcorrplot","patchwork","gt","gtExtras",
                   "ggridges","viridis","kableExtra","car","lmtest"))

rmarkdown::render("analysis/population_health_analysis.Rmd",
                  output_format = "html_document")
```

---

## Dashboard Guide

The Streamlit dashboard provides **five interactive views**:

| Page | Description | Key Interactions |
|------|-------------|-----------------|
| **📊 Overview** | Cohort KPIs, demographics, disease prevalence | Global filters (sex, age, smoking, insurance) |
| **🫀 Survival Analysis** | KM curves, Cox forest plot | Stratification variable selector |
| **🧬 CVD Risk Model** | ROC curve, coefficients, risk calculator | Individual risk input sliders |
| **📐 Multivariate QoL** | Comorbidity effects, correlation heatmap | Dynamic regression output |
| **🌍 Social Determinants** | Income/education gradients, regional maps | Regional comparison table |

**Global filters** (sidebar) apply across all pages — subsetting by sex, age range, smoking status, and insurance type allows **interactive subgroup analysis**.

---

## Technology Stack

### R (Statistical Analysis)
| Package | Purpose |
|---------|---------|
| `survival` + `survminer` | KM curves, Cox PH regression |
| `ggplot2` + `patchwork` | Publication-ready visualisations |
| `tidyverse` | Data manipulation |
| `broom` | Model tidying & coefficient extraction |
| `gtsummary` | Table 1 demographics |
| `pROC` | ROC-AUC computation |
| `ggcorrplot` | Correlation heatmaps |

### Python (Dashboard)
| Package | Purpose |
|---------|---------|
| `streamlit` | Dashboard framework |
| `plotly` | Interactive charts |
| `lifelines` | Python survival analysis |
| `scikit-learn` | Logistic regression, ROC |
| `pandas` / `numpy` | Data manipulation |
| `scipy` | Statistical utilities |

---

## Limitations & Future Work

### Current Limitations
1. **Synthetic data** — Relationships are modelled approximations; real-world confounding is richer
2. **Cross-sectional behaviours** — Lifestyle factors treated as fixed; longitudinal changes not modelled
3. **No multilevel structure** — Regional clustering effects not accounted for in primary models
4. **Missing data** — Full-case analysis assumed; multiple imputation not implemented

### Planned Extensions
- [ ] Mixed-effects models for regional clustering
- [ ] Multiple imputation for missing data sensitivity analysis
- [ ] Machine learning comparison (Random Forest, XGBoost) vs. logistic regression
- [ ] Propensity score analysis for insurance coverage effect
- [ ] Time-varying covariate Cox model (smoking cessation dynamics)
- [ ] Shiny app version for full R-native interactivity

---

## License

MIT License — free to use, modify, and distribute with attribution.

---

## Author

**Portfolio Project** | Population Health Analytics  
Built with R 4.3, Python 3.11, Streamlit, and ggplot2  

---

<div align="center">
  <i>This project was created as a portfolio demonstration of applied biostatistics and data science skills. All data is synthetically generated and does not represent real individuals.</i>
</div>
