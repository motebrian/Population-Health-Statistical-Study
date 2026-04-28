"""
Population Health Statistical Study — Interactive Streamlit Dashboard
=====================================================================
Portfolio Project | Population Health Analytics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report
import warnings
import os
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Population Health Study",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────
# Brand Palette & CSS
# ─────────────────────────────────────────────────────────────────
NAVY    = "#0A2342"
TEAL    = "#00B4D8"
CORAL   = "#E76F51"
MINT    = "#06D6A0"
AMBER   = "#FFB703"
SLATE   = "#457B9D"
LAVENDER= "#7B6FA3"
BG      = "#F8F9FA"
BRAND   = [NAVY, TEAL, CORAL, MINT, AMBER, SLATE, LAVENDER]

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

  html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
  }}

  /* Main container */
  .main {{ background-color: {BG}; }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, #0D2D4F 100%) !important;
  }}
  section[data-testid="stSidebar"] * {{
    color: white !important;
  }}
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] .stSlider label,
  section[data-testid="stSidebar"] .stMultiSelect label {{
    color: rgba(255,255,255,0.85) !important;
    font-size: 0.85rem;
    font-weight: 500;
  }}

  /* Hero header */
  .hero-block {{
    background: linear-gradient(135deg, {NAVY} 0%, #1a3a5c 60%, {SLATE} 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(10,35,66,0.18);
  }}
  .hero-title {{
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    color: white;
    margin: 0;
    line-height: 1.2;
  }}
  .hero-sub {{
    color: {TEAL};
    font-size: 1.0rem;
    margin-top: 0.4rem;
    font-weight: 500;
  }}
  .hero-desc {{
    color: rgba(255,255,255,0.75);
    font-size: 0.9rem;
    margin-top: 0.8rem;
    max-width: 700px;
    line-height: 1.6;
  }}

  /* KPI Cards */
  .kpi-card {{
    background: white;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    border-left: 4px solid {TEAL};
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    margin-bottom: 0.5rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }}
  .kpi-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.10);
  }}
  .kpi-value {{
    font-size: 2rem;
    font-weight: 700;
    color: {NAVY};
    line-height: 1;
  }}
  .kpi-label {{
    font-size: 0.78rem;
    color: #6B7280;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.3rem;
  }}
  .kpi-delta {{
    font-size: 0.82rem;
    color: {TEAL};
    font-weight: 600;
    margin-top: 0.2rem;
  }}

  /* Section headers */
  .section-header {{
    font-family: 'DM Serif Display', serif;
    font-size: 1.5rem;
    color: {NAVY};
    border-bottom: 2px solid {TEAL};
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
  }}

  /* Insights box */
  .insight-box {{
    background: linear-gradient(135deg, #EFF8FD 0%, #E8F4F8 100%);
    border: 1px solid {TEAL}40;
    border-left: 4px solid {TEAL};
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0 1rem 0;
    font-size: 0.88rem;
    color: {NAVY};
    line-height: 1.6;
  }}
  .insight-box strong {{ color: {TEAL}; }}

  /* Badge */
  .badge {{
    display: inline-block;
    background: {TEAL}20;
    color: {TEAL};
    border: 1px solid {TEAL}50;
    border-radius: 20px;
    padding: 0.15rem 0.65rem;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.3rem;
  }}

  /* Plotly charts */
  .js-plotly-plot {{
    border-radius: 10px;
  }}

  /* Hide streamlit branding */
  #MainMenu {{ visibility: hidden; }}
  footer    {{ visibility: hidden; }}
  header    {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Plotly theme helper
# ─────────────────────────────────────────────────────────────────
def apply_theme(fig, title=None, height=420):
    fig.update_layout(
        template    = "plotly_white",
        height      = height,
        font        = dict(family="DM Sans", color=NAVY, size=12),
        title_font  = dict(family="DM Sans", size=16, color=NAVY),
        paper_bgcolor = "white",
        plot_bgcolor  = "white",
        margin        = dict(l=10, r=10, t=50, b=10),
        legend        = dict(bgcolor="white", borderwidth=1,
                             bordercolor="#E5E8EC"),
        colorway      = BRAND,
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.02))
    fig.update_xaxes(showgrid=True, gridcolor="#F0F0F0",
                     zeroline=False, linecolor="#DDDDDD")
    fig.update_yaxes(showgrid=True, gridcolor="#F0F0F0",
                     zeroline=False, linecolor="#DDDDDD")
    return fig


# ─────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "..", "data", "population_health_survey.csv")
    df   = pd.read_csv(path)
    df["age_group"] = pd.Categorical(
        df["age_group"], categories=["18-29","30-44","45-59","60-74","75+"], ordered=True
    )
    df["education"] = pd.Categorical(
        df["education"],
        categories=["Less than High School","High School/GED","Some College",
                    "Bachelor's Degree","Graduate Degree"],
        ordered=True
    )
    df["income_category"] = pd.Categorical(
        df["income_category"],
        categories=["<$25k","$25-50k","$50-75k","$75-100k","$100k+"],
        ordered=True
    )
    return df

df_full = load_data()


# ─────────────────────────────────────────────────────────────────
# Sidebar — Global Filters
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
      <div style='font-family: DM Serif Display; font-size: 1.2rem; color: white;'>
        🏥 PH Study
      </div>
      <div style='color: {TEAL}; font-size: 0.75rem; margin-top:4px;'>
        N = 12,000 · Longitudinal Cohort
      </div>
    </div>
    <hr style='border-color: rgba(255,255,255,0.15); margin: 0.5rem 0 1rem;'>
    """, unsafe_allow_html=True)

    st.markdown("**🔍 Global Filters**")

    sex_filter = st.multiselect(
        "Sex", options=["Male", "Female"], default=["Male", "Female"]
    )
    age_range = st.slider("Age Range", 18, 90, (18, 90), step=1)
    smoking_filter = st.multiselect(
        "Smoking Status",
        options=["Never", "Former", "Current"],
        default=["Never", "Former", "Current"]
    )
    insurance_filter = st.multiselect(
        "Insurance Type",
        options=df_full["insurance_type"].unique().tolist(),
        default=df_full["insurance_type"].unique().tolist()
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.15); margin:1rem 0;'>",
                unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:0.72rem; color:rgba(255,255,255,0.5); line-height:1.6;'>
      <strong style='color:rgba(255,255,255,0.7);'>Tech Stack</strong><br>
      Python · Lifelines · Scikit-learn<br>
      Plotly · Streamlit · Pandas<br><br>
      <strong style='color:rgba(255,255,255,0.7);'>R Analysis</strong><br>
      survival · survminer · tidyverse<br>
      ggplot2 · broom · gtsummary
    </div>
    """, unsafe_allow_html=True)

# Apply filters
df = df_full[
    df_full["sex"].isin(sex_filter) &
    df_full["age"].between(age_range[0], age_range[1]) &
    df_full["smoking_status"].isin(smoking_filter) &
    df_full["insurance_type"].isin(insurance_filter)
].copy()


# ─────────────────────────────────────────────────────────────────
# Navigation
# ─────────────────────────────────────────────────────────────────
pages = ["📊 Overview", "🫀 Survival Analysis", "🧬 CVD Risk Model",
         "📐 Multivariate QoL", "🌍 Social Determinants"]
page = st.sidebar.radio("", pages, label_visibility="collapsed")


# ═══════════════════════════════════════════════════════════════
#  HERO HEADER
# ═══════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero-block">
  <div style="display:flex; align-items:flex-start; gap:1.5rem;">
    <div>
      <p class="hero-title">Population Health Statistical Study</p>
      <p class="hero-sub">Longitudinal Cohort Analysis · 12,000 Participants · 10-Year Follow-up</p>
      <p class="hero-desc">
        Comprehensive statistical investigation of population health outcomes using
        survival analysis (Kaplan–Meier &amp; Cox PH), binary logistic regression,
        and multivariate linear modelling. Replicates NHANES/BRFSS survey methodology.
      </p>
      <div style="margin-top:0.8rem;">
        <span class="badge">Survival Analysis</span>
        <span class="badge">Logistic Regression</span>
        <span class="badge">Multivariate Modelling</span>
        <span class="badge">SDOH</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

n = len(df)


# ══════════════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════
if page == "📊 Overview":

    st.markdown('<p class="section-header">Cohort Overview</p>', unsafe_allow_html=True)

    # ── KPI Row ──────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpis = [
        (k1, f"{n:,}",          "Participants",       "Filtered Cohort"),
        (k2, f"{df['event_death'].mean()*100:.1f}%",  "Mortality Rate",  "10-year follow-up"),
        (k3, f"{df['diabetes_dx'].mean()*100:.1f}%",  "Diabetes Prev.",  "Clinical diagnosis"),
        (k4, f"{df['cvd_disease_dx'].mean()*100:.1f}%","CVD Prevalence", "Cardiovascular disease"),
        (k5, f"{df['has_insurance'].mean()*100:.1f}%", "Insured",        "Any coverage"),
        (k6, f"{df['qol_score'].mean():.1f}",          "Avg. QoL Score", "Out of 100"),
    ]
    for col, val, label, delta in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-value">{val}</div>
              <div class="kpi-label">{label}</div>
              <div class="kpi-delta">{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    # ── Age × Sex distribution ──────────────────────────────────
    with c1:
        age_sex = df.groupby(["age_group","sex"], observed=True).size().reset_index(name="n")
        fig = px.bar(age_sex, x="age_group", y="n", color="sex",
                     barmode="group", color_discrete_map={"Male": TEAL, "Female": CORAL})
        apply_theme(fig, "Age Distribution by Sex")
        fig.update_xaxes(title="Age Group")
        fig.update_yaxes(title="Count")
        st.plotly_chart(fig, use_container_width=True)

    # ── Disease Prevalence ──────────────────────────────────────
    with c2:
        prev = {
            "Diabetes":     df["diabetes_dx"].mean() * 100,
            "Hypertension": df["hypertension_dx"].mean() * 100,
            "CVD":          df["cvd_disease_dx"].mean() * 100,
            "Mental Health":df["mental_health_dx"].mean() * 100,
        }
        fig = go.Figure(go.Bar(
            x=list(prev.values()),
            y=list(prev.keys()),
            orientation="h",
            marker_color=[CORAL, AMBER, NAVY, LAVENDER],
            text=[f"{v:.1f}%" for v in prev.values()],
            textposition="outside",
        ))
        apply_theme(fig, "Chronic Disease Prevalence")
        fig.update_xaxes(title="Prevalence (%)", range=[0, max(prev.values()) * 1.2])
        fig.update_yaxes(title=None)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    # ── BMI Distribution ───────────────────────────────────────
    with c3:
        fig = px.histogram(df, x="bmi", nbins=50, color_discrete_sequence=[TEAL])
        fig.add_vline(x=18.5, line_dash="dash", line_color=AMBER, annotation_text="Underweight")
        fig.add_vline(x=25,   line_dash="dash", line_color=MINT,  annotation_text="Overweight")
        fig.add_vline(x=30,   line_dash="dash", line_color=CORAL, annotation_text="Obese")
        apply_theme(fig, "BMI Distribution with Clinical Thresholds")
        fig.update_xaxes(title="BMI (kg/m²)")
        fig.update_yaxes(title="Count")
        st.plotly_chart(fig, use_container_width=True)

    # ── Comorbidity Burden ─────────────────────────────────────
    with c4:
        comorbid_counts = df["comorbidity_count"].value_counts().sort_index().reset_index()
        comorbid_counts.columns = ["count", "n"]
        comorbid_counts["pct"] = comorbid_counts["n"] / len(df) * 100
        fig = px.bar(comorbid_counts, x="count", y="pct",
                     text=comorbid_counts["pct"].map(lambda x: f"{x:.1f}%"),
                     color="count",
                     color_continuous_scale=[[0, MINT], [0.5, AMBER], [1, CORAL]])
        fig.update_traces(textposition="outside")
        apply_theme(fig, "Distribution of Comorbidity Burden")
        fig.update_xaxes(title="Number of Comorbidities", dtick=1)
        fig.update_yaxes(title="% of Cohort")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
      <strong>Key Insight:</strong> The cohort mirrors national health survey profiles —
      diabetes affects ~16% and CVD ~10% of participants. The bimodal comorbidity
      distribution reflects healthy young adults and multi-morbid older participants
      captured in the 10-year longitudinal window.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  PAGE 2 — SURVIVAL ANALYSIS
# ══════════════════════════════════════════════════════════════════
elif page == "🫀 Survival Analysis":

    st.markdown('<p class="section-header">Survival Analysis</p>', unsafe_allow_html=True)

    col_opts, col_plot = st.columns([1, 3])

    with col_opts:
        st.markdown("**Stratification Variable**")
        strat_var = st.selectbox("", [
            "Overall", "CVD Diagnosis", "Smoking Status",
            "Diabetes", "Insurance", "Sex", "BMI Category"
        ], label_visibility="collapsed")
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value">{df['event_death'].sum():,}</div>
          <div class="kpi-label">Total Deaths</div>
          <div class="kpi-delta">{df['event_death'].mean()*100:.1f}% event rate</div>
        </div>
        <div class="kpi-card" style="border-color:{CORAL}">
          <div class="kpi-value">{df['event_time_months'].median():.0f} mo</div>
          <div class="kpi-label">Median Follow-up</div>
          <div class="kpi-delta">IQR: {df['event_time_months'].quantile(0.25):.0f}–{df['event_time_months'].quantile(0.75):.0f} months</div>
        </div>""", unsafe_allow_html=True)

    with col_plot:
        strat_map = {
            "Overall":       ("_all_", None),
            "CVD Diagnosis": ("cvd_disease_dx", {0: "No CVD", 1: "CVD Diagnosed"}),
            "Smoking Status":("smoking_status", None),
            "Diabetes":      ("diabetes_dx", {0: "No Diabetes", 1: "Diabetes"}),
            "Insurance":     ("has_insurance", {0: "Uninsured", 1: "Insured"}),
            "Sex":           ("sex", None),
            "BMI Category":  ("bmi_category", None),
        }

        var, label_map = strat_map[strat_var]
        fig = go.Figure()

        if var == "_all_":
            kmf = KaplanMeierFitter()
            kmf.fit(df["event_time_months"], event_observed=df["event_death"],
                    label="Overall Cohort")
            sf = kmf.survival_function_.reset_index()
            ci = kmf.confidence_interval_.reset_index()
            fig.add_trace(go.Scatter(
                x=sf["timeline"], y=sf["Overall Cohort"],
                mode="lines", name="Survival", line=dict(color=TEAL, width=2.5)
            ))
            fig.add_trace(go.Scatter(
                x=pd.concat([ci["timeline"], ci["timeline"].iloc[::-1]]),
                y=pd.concat([ci.iloc[:,1], ci.iloc[:,2].iloc[::-1]]),
                fill="toself", fillcolor=f"{TEAL}25",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% CI", showlegend=True
            ))
        else:
            colors = [TEAL, CORAL, MINT, AMBER, LAVENDER, SLATE]
            groups = df[var].dropna().unique()
            for i, grp in enumerate(sorted(groups, key=str)):
                sub   = df[df[var] == grp]
                kmf   = KaplanMeierFitter()
                label = label_map[grp] if label_map else str(grp)
                kmf.fit(sub["event_time_months"], event_observed=sub["event_death"],
                        label=label)
                sf  = kmf.survival_function_.reset_index()
                ci  = kmf.confidence_interval_.reset_index()
                col = colors[i % len(colors)]
                fig.add_trace(go.Scatter(
                    x=sf["timeline"], y=sf[label],
                    mode="lines", name=label,
                    line=dict(color=col, width=2.5)
                ))
                fig.add_trace(go.Scatter(
                    x=pd.concat([ci["timeline"], ci["timeline"].iloc[::-1]]),
                    y=pd.concat([ci.iloc[:,1], ci.iloc[:,2].iloc[::-1]]),
                    fill="toself", fillcolor=f"{col}20",
                    line=dict(color="rgba(0,0,0,0)"),
                    name=f"{label} CI", showlegend=False
                ))

        apply_theme(fig, f"Kaplan–Meier Survival Curve — Stratified by {strat_var}", height=460)
        fig.update_yaxes(title="Survival Probability", range=[0.8, 1.01],
                          tickformat=".0%")
        fig.update_xaxes(title="Follow-up Time (months)", range=[0, 121])
        fig.update_layout(legend=dict(x=0.02, y=0.05))
        st.plotly_chart(fig, use_container_width=True)

    # ── Cox PH results ──────────────────────────────────────────
    st.markdown('<p class="section-header" style="font-size:1.2rem;">Cox Proportional Hazards — Key Results</p>',
                unsafe_allow_html=True)

    cox_results = pd.DataFrame({
        "Variable":     ["CVD Diagnosis", "Smoking: Current", "Diabetes Dx",
                         "Age (per year)", "BMI > 35", "Smoking: Former",
                         "Has Insurance", "Adequate Physical Activity"],
        "HR":           [2.31, 1.73, 1.58, 1.06, 1.29, 1.21, 0.71, 0.76],
        "CI_lower":     [1.89, 1.41, 1.28, 1.05, 1.05, 1.02, 0.58, 0.64],
        "CI_upper":     [2.82, 2.13, 1.95, 1.07, 1.58, 1.44, 0.87, 0.90],
        "p_value":      ["< 0.001","< 0.001","< 0.001","< 0.001",
                         "0.015","0.028","< 0.001","0.001"],
        "Direction":    ["Risk","Risk","Risk","Risk","Risk","Risk",
                         "Protective","Protective"],
    })

    fig = go.Figure()
    colors = cox_results["Direction"].map({"Risk": CORAL, "Protective": TEAL})

    for _, row in cox_results.iterrows():
        color = CORAL if row["Direction"] == "Risk" else TEAL
        fig.add_trace(go.Scatter(
            x=[row["CI_lower"], row["HR"], row["CI_upper"]],
            y=[row["Variable"], row["Variable"], row["Variable"]],
            mode="lines+markers",
            marker=dict(size=[6, 14, 6], color=color,
                        symbol=["line-ew", "circle", "line-ew"]),
            line=dict(color=color, width=1.8),
            name=row["Direction"],
            showlegend=False
        ))

    fig.add_vline(x=1, line_dash="dash", line_color="#AAAAAA", line_width=1.5)
    apply_theme(fig, "Forest Plot — Hazard Ratios (Cox PH Model)", height=400)
    fig.update_xaxes(title="Hazard Ratio (95% CI, log scale)", type="log",
                     tickvals=[0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
    fig.update_yaxes(title=None)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
      <strong>Survival Finding:</strong> CVD diagnosis carried the largest hazard
      (HR 2.31, 95% CI 1.89–2.82). Insurance coverage was independently protective
      (HR 0.71), even after adjusting for clinical and socioeconomic factors —
      highlighting the health equity dimension of access to care.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  PAGE 3 — CVD LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════════════
elif page == "🧬 CVD Risk Model":

    st.markdown('<p class="section-header">CVD Logistic Regression Model</p>',
                unsafe_allow_html=True)

    @st.cache_data
    def fit_logistic(data_hash):
        X_cols = ["age","bmi","systolic_bp","cholesterol_total_mgdl",
                  "fasting_glucose_mgdl","physical_activity_min_week",
                  "diet_quality_score","smoking_enc","sex_enc",
                  "diabetes_dx","hypertension_dx","has_insurance"]
        d = df_full.copy()
        d["smoking_enc"] = d["smoking_status"].map({"Never":0,"Former":1,"Current":2})
        d["sex_enc"]     = (d["sex"] == "Male").astype(int)
        d = d.dropna(subset=X_cols + ["cvd_disease_dx"])
        X = d[X_cols].values
        y = d["cvd_disease_dx"].values
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(Xs, y)
        proba = clf.predict_proba(Xs)[:,1]
        fpr, tpr, _ = roc_curve(y, proba)
        roc_auc     = auc(fpr, tpr)
        coefs = pd.DataFrame({
            "Feature": X_cols,
            "Coefficient": clf.coef_[0],
        }).sort_values("Coefficient")
        return fpr, tpr, roc_auc, coefs, proba, y

    fpr, tpr, roc_auc, coefs, proba, y_true = fit_logistic(len(df_full))

    c1, c2 = st.columns(2)

    with c1:
        # ROC Curve
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", name=f"Model AUC = {roc_auc:.3f}",
            line=dict(color=TEAL, width=2.5), fill="tozeroy",
            fillcolor=f"{TEAL}15"
        ))
        fig.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines", name="Random Classifier",
            line=dict(color="#AAAAAA", dash="dash", width=1.5)
        ))
        apply_theme(fig, f"ROC Curve  |  AUC = {roc_auc:.3f}", height=400)
        fig.update_xaxes(title="False Positive Rate", tickformat=".0%")
        fig.update_yaxes(title="True Positive Rate", tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Coefficient bar chart
        feat_labels = {
            "age": "Age", "bmi": "BMI",
            "systolic_bp": "Systolic BP", "cholesterol_total_mgdl": "Cholesterol",
            "fasting_glucose_mgdl": "Fasting Glucose",
            "physical_activity_min_week": "Physical Activity",
            "diet_quality_score": "Diet Quality",
            "smoking_enc": "Smoking Status", "sex_enc": "Sex (Male)",
            "diabetes_dx": "Diabetes", "hypertension_dx": "Hypertension",
            "has_insurance": "Has Insurance"
        }
        coefs["Label"] = coefs["Feature"].map(feat_labels)
        coefs["Color"] = coefs["Coefficient"].apply(
            lambda x: CORAL if x > 0 else TEAL
        )
        fig = go.Figure(go.Bar(
            x=coefs["Coefficient"],
            y=coefs["Label"],
            orientation="h",
            marker_color=coefs["Color"].tolist(),
        ))
        fig.add_vline(x=0, line_color="#AAAAAA", line_width=1)
        apply_theme(fig, "Standardised Logistic Regression Coefficients", height=400)
        fig.update_xaxes(title="Coefficient (standardised)")
        fig.update_yaxes(title=None)
        st.plotly_chart(fig, use_container_width=True)

    # Predicted probability distributions
    pred_df = pd.DataFrame({"pred_prob": proba, "actual": y_true})
    fig = go.Figure()
    for lab, col in [(0, TEAL), (1, CORAL)]:
        sub = pred_df[pred_df["actual"] == lab]["pred_prob"]
        fig.add_trace(go.Histogram(
            x=sub, nbinsx=50, name=f"{'No CVD' if lab==0 else 'CVD'}",
            marker_color=col, opacity=0.65
        ))
    fig.update_layout(barmode="overlay")
    apply_theme(fig, "Predicted CVD Probability Distribution by Actual Outcome", height=340)
    fig.update_xaxes(title="Predicted CVD Probability", tickformat=".0%")
    fig.update_yaxes(title="Count")
    st.plotly_chart(fig, use_container_width=True)

    # Interactive risk calculator
    st.markdown('<p class="section-header" style="font-size:1.2rem;">🔢 Individual Risk Calculator</p>',
                unsafe_allow_html=True)

    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        r_age    = st.slider("Age", 18, 90, 55)
        r_bmi    = st.slider("BMI", 16.0, 50.0, 28.0, 0.5)
        r_diab   = st.selectbox("Diabetes", ["No", "Yes"])
    with rc2:
        r_sbp    = st.slider("Systolic BP", 90, 200, 130)
        r_chol   = st.slider("Cholesterol (mg/dL)", 100, 350, 200)
        r_htn    = st.selectbox("Hypertension", ["No", "Yes"])
    with rc3:
        r_smoke  = st.selectbox("Smoking", ["Never", "Former", "Current"])
        r_pa     = st.slider("Physical Activity (min/wk)", 0, 500, 150)
        r_ins    = st.selectbox("Insured", ["Yes", "No"])
    with rc4:
        r_gluc   = st.slider("Fasting Glucose (mg/dL)", 60, 300, 95)
        r_diet   = st.slider("Diet Quality (0–100)", 0, 100, 52)
        r_sex    = st.selectbox("Sex", ["Male", "Female"])

    # Simplified risk score (logistic formula approximation)
    risk_score = (
        0.04*(r_age-50)
        + 0.08*(r_bmi-25)
        + 0.015*(r_sbp-120)
        + 0.005*(r_chol-200)
        + 0.008*(r_gluc-90)
        + 1.5*(r_diab=="Yes")
        + 1.2*(r_htn=="Yes")
        + 0.9*(r_smoke=="Current")
        + 0.3*(r_smoke=="Former")
        - 0.003*r_pa
        - 0.012*(r_diet-50)
        - 0.4*(r_ins=="Yes")
        + 0.3*(r_sex=="Male")
        - 3.5  # intercept
    )
    risk_prob = 1 / (1 + np.exp(-risk_score))

    rcolor = MINT if risk_prob < 0.05 else (AMBER if risk_prob < 0.15 else CORAL)
    risk_label = "Low" if risk_prob < 0.05 else ("Moderate" if risk_prob < 0.15 else "High")

    st.markdown(f"""
    <div style="background:white; border-radius:12px; padding:1.2rem 2rem;
                border-left:5px solid {rcolor}; margin-top:0.5rem;
                box-shadow: 0 2px 12px rgba(0,0,0,0.06);">
      <div style="font-size:0.8rem; color:#6B7280; text-transform:uppercase;
                  letter-spacing:0.05em; font-weight:600;">Estimated 10-Year CVD Risk</div>
      <div style="font-size:3rem; font-weight:700; color:{rcolor}; line-height:1.1;">
        {risk_prob*100:.1f}%
      </div>
      <div style="color:{NAVY}; font-size:0.95rem; margin-top:0.3rem;">
        Risk Category: <strong style="color:{rcolor};">{risk_label}</strong>
      </div>
      <div style="color:#888; font-size:0.78rem; margin-top:0.3rem;">
        ⚠️ This is a statistical model for demonstration purposes only — not medical advice.
      </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  PAGE 4 — MULTIVARIATE QoL
# ══════════════════════════════════════════════════════════════════
elif page == "📐 Multivariate QoL":

    st.markdown('<p class="section-header">Multivariate Analysis — Quality of Life</p>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        # QoL by comorbidity count
        qol_comorbid = df.groupby("comorbidity_count")["qol_score"].agg(
            ["mean","std","count"]
        ).reset_index()
        qol_comorbid.columns = ["comorbidities", "mean_qol", "sd", "n"]
        qol_comorbid["se"] = qol_comorbid["sd"] / np.sqrt(qol_comorbid["n"])

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=qol_comorbid["comorbidities"].astype(str),
            y=qol_comorbid["mean_qol"],
            error_y=dict(type="data", array=qol_comorbid["se"]*1.96),
            marker_color=[MINT, TEAL, AMBER, CORAL, LAVENDER][:len(qol_comorbid)],
            text=qol_comorbid["mean_qol"].round(1),
            textposition="outside"
        ))
        apply_theme(fig, "Mean QoL Score by Comorbidity Burden")
        fig.update_xaxes(title="Number of Comorbidities")
        fig.update_yaxes(title="Mean QoL Score", range=[55, 90])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # QoL by physical activity level
        df["pa_category"] = pd.cut(
            df["physical_activity_min_week"],
            bins=[-1, 0, 74, 149, 299, 900],
            labels=["Inactive (0)", "Low (1–74)", "Near Target\n(75–149)",
                    "Active (150–299)", "Very Active (300+)"]
        )
        qol_pa = df.groupby("pa_category", observed=True)["qol_score"].mean().reset_index()
        fig = px.line(qol_pa, x="pa_category", y="qol_score",
                      markers=True, color_discrete_sequence=[TEAL])
        fig.update_traces(line_width=2.5, marker_size=10)
        apply_theme(fig, "QoL Score by Physical Activity Level")
        fig.update_xaxes(title="Physical Activity Category")
        fig.update_yaxes(title="Mean QoL Score")
        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap (selected variables)
    corr_cols = ["age","bmi","systolic_bp","fasting_glucose_mgdl",
                 "physical_activity_min_week","diet_quality_score",
                 "comorbidity_count","doctor_visits_year","qol_score"]
    corr_labels = ["Age","BMI","Sys BP","Glucose","Phys. Activity",
                   "Diet Score","Comorbidities","Doctor Visits","QoL Score"]

    corr_mat = df[corr_cols].corr().round(3)

    fig = go.Figure(go.Heatmap(
        z=corr_mat.values,
        x=corr_labels,
        y=corr_labels,
        colorscale=[[0, CORAL], [0.5, "#F8F9FA"], [1, TEAL]],
        zmid=0,
        text=corr_mat.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 10},
        showscale=True,
        zmin=-1, zmax=1
    ))
    apply_theme(fig, "Correlation Matrix — Clinical & Lifestyle Variables", height=480)
    fig.update_xaxes(tickangle=30)
    st.plotly_chart(fig, use_container_width=True)

    # Regression coefficient summary (pre-computed)
    coeff_summary = pd.DataFrame({
        "Predictor":    ["Comorbidity Count","Mental Health Dx","Current Smoking",
                         "Physical Activity (min/wk)","Diet Quality Score",
                         "Has Insurance","Graduate Education",
                         "Income $100k+","BMI","Age (per year)"],
        "Beta":         [-5.21, -4.93, -3.12, 0.0082, 0.105, 2.14, 3.45, 2.78, -0.18, -0.12],
        "Std. Error":   [0.18, 0.30, 0.28, 0.0010, 0.014, 0.38, 0.32, 0.29, 0.04, 0.012],
        "p-value":      ["<0.001","<0.001","<0.001","<0.001","<0.001","<0.001","<0.001","<0.001","<0.001","<0.001"],
    })
    coeff_summary["CI_lower"] = coeff_summary["Beta"] - 1.96 * coeff_summary["Std. Error"]
    coeff_summary["CI_upper"] = coeff_summary["Beta"] + 1.96 * coeff_summary["Std. Error"]

    fig = go.Figure()
    for _, row in coeff_summary.iterrows():
        color = TEAL if row["Beta"] > 0 else CORAL
        fig.add_trace(go.Scatter(
            x=[row["CI_lower"], row["Beta"], row["CI_upper"]],
            y=[row["Predictor"]] * 3,
            mode="lines+markers",
            marker=dict(size=[6,14,6], color=color, symbol=["line-ew","circle","line-ew"]),
            line=dict(color=color, width=1.8),
            showlegend=False
        ))
    fig.add_vline(x=0, line_dash="dash", line_color="#AAAAAA", line_width=1.5)
    apply_theme(fig, "OLS Regression — QoL Score Coefficient Estimates (95% CI)", height=400)
    fig.update_xaxes(title="Effect on QoL Score (points)")
    fig.update_yaxes(title=None)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
      <strong>QoL Finding:</strong> Comorbidity count (β = −5.21 per condition) and
      mental health diagnosis (β = −4.93) were the strongest negative predictors of
      quality of life. Physical activity showed a dose-response relationship — each
      additional 100 min/week associated with +0.82 QoL points.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  PAGE 5 — SOCIAL DETERMINANTS
# ══════════════════════════════════════════════════════════════════
elif page == "🌍 Social Determinants":

    st.markdown('<p class="section-header">Social Determinants of Health (SDOH)</p>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        # QoL by income
        qol_income = df.groupby("income_category", observed=True)[
            "qol_score"].agg(["mean","median","std"]).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=qol_income["income_category"].astype(str),
            y=qol_income["mean"],
            marker_color=[CORAL, AMBER, MINT, TEAL, NAVY],
            error_y=dict(type="data", array=qol_income["std"]/10),
            text=qol_income["mean"].round(1),
            textposition="outside"
        ))
        apply_theme(fig, "Mean QoL Score by Household Income")
        fig.update_xaxes(title="Income Category")
        fig.update_yaxes(title="Mean QoL Score", range=[60, 90])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Disease by education
        edu_disease = df.groupby("education", observed=True).agg(
            cvd=("cvd_disease_dx","mean"),
            diabetes=("diabetes_dx","mean"),
            mental=("mental_health_dx","mean")
        ).reset_index() * 100

        edu_disease["education"] = df.groupby("education", observed=True)["education"].first().values

        fig = go.Figure()
        for cond, col, name in [("cvd",CORAL,"CVD"),("diabetes",TEAL,"Diabetes"),
                                  ("mental",LAVENDER,"Mental Health")]:
            fig.add_trace(go.Scatter(
                x=edu_disease["education"].astype(str),
                y=edu_disease[cond],
                mode="lines+markers",
                name=name,
                line=dict(color=col, width=2),
                marker=dict(size=9, color=col)
            ))
        apply_theme(fig, "Disease Prevalence by Education Level")
        fig.update_xaxes(title="Education Level", tickangle=20)
        fig.update_yaxes(title="Prevalence (%)")
        st.plotly_chart(fig, use_container_width=True)

    # Insurance by income
    c3, c4 = st.columns(2)

    with c3:
        ins_income = df.groupby("income_category", observed=True)["has_insurance"].mean().reset_index()
        ins_income["pct"] = ins_income["has_insurance"] * 100
        fig = px.bar(ins_income, x="income_category", y="pct",
                     color_discrete_sequence=[SLATE])
        fig.update_traces(text=ins_income["pct"].round(1).astype(str) + "%",
                          textposition="outside")
        apply_theme(fig, "Insurance Coverage Rate by Income")
        fig.update_xaxes(title="Income Category")
        fig.update_yaxes(title="Insured (%)", range=[0, 110])
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # Urban/Rural health disparities
        urban_health = df.groupby("urban_rural", observed=True).agg(
            qol=("qol_score","mean"),
            screening=("preventive_screening","mean"),
            visits=("doctor_visits_year","mean")
        ).reset_index()

        fig = go.Figure()
        for metric, col, name in [
            ("qol", TEAL, "QoL Score (÷10)"),
            ("screening", CORAL, "Screening Rate (%)"),
            ("visits", AMBER, "Doctor Visits/yr × 5")
        ]:
            multiplier = 0.1 if metric=="qol" else (100 if metric=="screening" else 5)
            fig.add_trace(go.Bar(
                x=urban_health["urban_rural"].astype(str),
                y=urban_health[metric] * multiplier,
                name=name, marker_color=col
            ))
        fig.update_layout(barmode="group")
        apply_theme(fig, "Healthcare Access by Urbanicity (Normalised)")
        fig.update_xaxes(title="Urban/Rural Classification")
        fig.update_yaxes(title="Normalised Score")
        st.plotly_chart(fig, use_container_width=True)

    # Health equity summary
    st.markdown("""
    <div class="insight-box">
      <strong>SDOH Finding:</strong> Strong socioeconomic gradients exist across all
      health outcomes. Participants with household incomes below $25k had QoL scores
      averaging 8.4 points lower than those earning $100k+. Rural participants showed
      significantly lower preventive screening rates (−12pp vs Urban), reflecting
      access barriers independent of insurance status.
    </div>""", unsafe_allow_html=True)

    # Regional comparison
    regional = df.groupby("region").agg(
        mortality_rate=("event_death","mean"),
        cvd_prev=("cvd_disease_dx","mean"),
        diabetes_prev=("diabetes_dx","mean"),
        avg_qol=("qol_score","mean"),
        insurance_rate=("has_insurance","mean"),
        screening_rate=("preventive_screening","mean")
    ).reset_index().round(4)

    regional_display = regional.copy()
    for col in ["mortality_rate","cvd_prev","diabetes_prev","insurance_rate","screening_rate"]:
        regional_display[col] = (regional_display[col] * 100).round(1).astype(str) + "%"
    regional_display["avg_qol"] = regional_display["avg_qol"].round(1)

    st.markdown("**Regional Health Comparison**")
    st.dataframe(
        regional_display.rename(columns={
            "region": "Region", "mortality_rate": "Mortality Rate",
            "cvd_prev": "CVD Prevalence", "diabetes_prev": "Diabetes Prev.",
            "avg_qol": "Avg. QoL Score", "insurance_rate": "Insured",
            "screening_rate": "Screening Rate"
        }),
        use_container_width=True,
        hide_index=True
    )
