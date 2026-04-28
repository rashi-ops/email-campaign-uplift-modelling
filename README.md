# 📧 Email Campaign Uplift Modelling

### Hillstrom MineThatData Challenge — End-to-End Causal ML Project

<br>

> **Business Question:** _"Which customers should receive the email campaign to maximise incremental purchase revenue — and how much budget is wasted by targeting customers who would have purchased anyway?"_

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [What is Uplift Modelling?](#what-is-uplift-modelling)
- [Project Pipeline](#project-pipeline)
- [Key Results](#key-results)
- [Business Impact](#business-impact)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations & Next Steps](#limitations--next-steps)

---

## Project Overview

This project applies **Experimentation and Uplift Modelling** to an email marketing dataset to answer a question that standard A/B testing cannot: **not just whether the campaign worked on average, but for whom it worked — and for whom it backfired.**

Using a **T-Learner meta-learner** with XGBoost as the base model, the project estimates Individual Treatment Effects (ITE) for each customer and segments them into Persuadables, Sure Things, Lost Causes, and Sleeping Dogs — enabling targeted, ROI-optimised campaign decisions.

---

## Business Problem

A traditional email marketing campaign reports total conversion rate. This is misleading because it includes:

| Customer Type     | Description                                       | Campaign Decision                  |
| ----------------- | ------------------------------------------------- | ---------------------------------- |
| **Persuadables**  | Only convert _because_ of the email               | ✅ Target — this is the ROI        |
| **Sure Things**   | Would convert anyway — email adds no value        | ❌ Skip — budget waste             |
| **Lost Causes**   | Won't convert regardless                          | ❌ Skip — budget waste             |
| **Sleeping Dogs** | Convert without email; email actually churns them | 🚨 Never target — actively harmful |

**The problem:** Standard A/B testing gives one average number. It hides the fact that you're spending budget on Sure Things and potentially churning Sleeping Dogs.

**The solution:** Uplift modelling estimates the _causal_ effect of the treatment per individual — enabling you to target only the customers where the email actually makes a difference.

---

## Dataset

**Source:** [Kevin Hillstrom — MineThatData E-Mail Analytics Challenge (2008)](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv)

| Property           | Value                                          |
| ------------------ | ---------------------------------------------- |
| Total Rows         | 64,000 customers                               |
| Treatment Groups   | 3 (Men's email, Women's email, No email)       |
| Primary Outcome    | `conversion` (binary — did customer purchase?) |
| Secondary Outcomes | `visit` (website visit), `spend` (revenue)     |

### Features

| Feature    | Type        | Description                           |
| ---------- | ----------- | ------------------------------------- |
| `recency`  | Numeric     | Months since last purchase            |
| `history`  | Numeric     | Historical spend amount ($)           |
| `mens`     | Binary      | Previously bought men's merchandise   |
| `womens`   | Binary      | Previously bought women's merchandise |
| `zip_code` | Categorical | Urban / Suburban / Rural              |
| `newbie`   | Binary      | New customer flag                     |
| `channel`  | Categorical | Phone / Web / Multichannel            |

### Treatment Design

```
segment = 0  →  No Email (Control)
segment = 1  →  Men's Merchandise Email (Treatment)
segment = 2  →  Women's Merchandise Email (Treatment)

Project Decision: Collapsed to binary treatment
  treatment = 1  if segment in [Men's, Women's]
  treatment = 0  if segment = No Email
```

---

## What is Uplift Modelling?

Standard machine learning predicts **who will convert**. Uplift modelling predicts **who will convert _because of_ the treatment.**

```
Uplift Score (ITE) = P(convert | treated) − P(convert | not treated)
```

This difference — estimated per individual using the **T-Learner** — is the Individual Treatment Effect (ITE):

```
Step 1: Train Model_T on treatment group only
        → Learns P(purchase | features, got email)

Step 2: Train Model_C on control group only
        → Learns P(purchase | features, no email)

Step 3: For every customer:
        Uplift Score = Model_T(X) − Model_C(X)

Step 4: Rank customers by uplift score
        → Target the top N% (Persuadables)
        → Avoid the bottom N% (Sleeping Dogs)
```

### Why T-Learner over a single model?

A single model trained on all customers predicts _likelihood of conversion_ — not _causal response to treatment_. A high-probability converter might be a Sure Thing (buys regardless). The T-Learner separates treatment and control worlds so the subtraction isolates the causal effect.

---

## Project Pipeline

```
Stage 1: Exploratory Data Analysis
  ├── Basic inspection (shape, types, nulls)
  ├── Treatment group balance check
  ├── Feature distribution analysis
  ├── Class imbalance detection
  └── Propensity score check (randomization validation)

Stage 2: Data Preprocessing
  ├── Log transformation (recency, history — right-skewed)
  ├── High-value customer segment flag
  ├── One-hot encoding (zip_code, channel)
  ├── Stratified train/test split (80/20)
  │     → Stratified on: treatment AND conversion simultaneously
  └── Feature scaling (StandardScaler — train fit only)

Stage 3 + 4: Base Model Decision + T-Learner Training
  ├── Option A: Logistic Regression T-Learner
  │     → class_weight='balanced' for class imbalance
  ├── Option B: XGBoost T-Learner
  │     → scale_pos_weight for class imbalance
  │     → Hyperparameters: depth=5, lr=0.03, subsample=0.9
  └── Model selection: XGBoost (higher AUUC)

Stage 5: Evaluation
  ├── ATE sanity check (model avg ≈ observed ATE?)
  ├── Qini curve (model vs random baseline)
  ├── AUUC score with Bootstrap 95% CI
  ├── Decile analysis (predicted uplift vs actual lift)
  └── Statistical validation (Bonferroni-corrected t-test)

Stage 6: Business Interpretation
  ├── Four quadrant classification
  ├── ROI calculation: current vs optimised campaign
  ├── Persuadable customer profile
  └── Optimal targeting threshold curve

Stage 7: Limitations & Next Steps
```

---

## Key Results

### Model Performance

| Metric                     | Logistic Regression | XGBoost            |
| -------------------------- | ------------------- | ------------------ |
| AUUC                       | 24.9380             | 30.5736            |
| Bootstrap 95% CI           | [10.4666, 37.5762]  | [15.6757, 45.4679] |
| Log-loss (Treatment Model) | 0.6700              | 0.4534             |
| Log-loss (Control Model)   | 0.6370              | 0.1904             |
| **Winner**                 | —                   | **XGBoost** ✓      |

---

## Business Impact

### ROI Comparison: Current vs. Uplift-Optimised Campaign

| Metric                               | Current (Target Everyone) | Optimised (Persuadables Only) |
| ------------------------------------ | ------------------------- | ----------------------------- |
| Customers targeted                   | 8,539                     | 7,536                         |
| Campaign cost ($)                    | 12,808.50                 | 11,304.00                     |
| Incremental conversions              | 42.9                      | 38.6                          |
| Net ROI ($)                          | -9,590.68                 | -8,412.48                     |
| **Budget saved**                     | —                         | **$1,504.50**                 |
| **Customers removed from targeting** | —                         | **1,003 (11.7%)**             |

### Key Business Finding

> _By targeting only the `1,003` customers identified as Persuadables by the uplift model, the company retains approximately `4.3%` of incremental revenue while reducing campaign spend by `11.7%`. The remaining budget can be reallocated to higher-impact channels or new customer acquisition._

### Optimal Targeting Threshold

The model's ROI curve identifies the optimal targeting threshold at the **top `5%` of customers** ranked by uplift score, generating a maximum net ROI of **$-368.96**.

---

## Tech Stack

```
Language:       Python 3.12
Notebook:       Jupyter / Google Colab

Core Libraries:
  pandas        — Data manipulation
  numpy         — Numerical operations
  matplotlib    — Visualisation
  seaborn       — Statistical plots
  scipy         — Statistical tests (t-test, etc.)
  scikit-learn  — Preprocessing, Logistic Regression, train/test split
  xgboost       — Gradient boosting base model

Statistical Methods Applied:
  ├── Welch's t-test          (propensity score check)
  ├── Bonferroni correction   (multiple testing adjustment)
  ├── Bootstrap CI            (AUUC confidence interval)
  ├── Log transformation      (variance reduction for skewed features)
  └── Stratified sampling     (balanced train/test split)

Causal ML:
  ├── T-Learner (Meta-Learner)
  ├── Individual Treatment Effect (ITE) estimation
  ├── Qini Curve evaluation
  └── AUUC metric (Area Under Uplift Curve)
```

---

## Project Structure

```
email-campaign-uplift-modelling/
│
├── uplift_modelling_hillstrom.ipynb   ← Main notebook (all stages)
├── README.md                          ← This file
└── .gitignore                         ← Python gitignore
```

> **Note:** No local data file is required. The dataset is loaded directly from the MineThatData URL inside the notebook.

---

## How to Run

### Option 1 — Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/)
2. Click **File → Upload Notebook**
3. Upload `uplift_modelling_hillstrom.ipynb`
4. Click **Runtime → Run All**
5. Dataset loads automatically from URL — no download needed

---

## Limitations & Next Steps

### Current Limitations

| Limitation                    | Impact                                                             | Proposed Fix                                     |
| ----------------------------- | ------------------------------------------------------------------ | ------------------------------------------------ |
| Binary treatment collapse     | Merges Men's + Women's campaigns — loses campaign-specific signals | Build separate T-Learners per campaign type      |
| T-Learner separate model bias | Two models can overfit to their subsets independently              | Upgrade to X-Learner or Causal Forest            |
| No propensity weighting       | Assumes perfect randomization                                      | Add Inverse Probability Weighting (IPW)          |
| Static snapshot               | No temporal modelling of customer behaviour over time              | Add rolling recency windows, time-based features |
| 2008 dataset                  | Customer behaviour patterns have changed significantly             | Validate methodology on recent e-commerce data   |

### Causal Assumptions Made

| Assumption       | Description                                                       |
| ---------------- | ----------------------------------------------------------------- |
| **SUTVA**        | One customer's email response does not affect another's           |
| **Ignorability** | No hidden confounders affect both assignment and outcome          |
| **Overlap**      | Every customer had a non-zero probability of treatment or control |

### What the Next Version Looks Like

- **X-Learner:** Better ITE estimation for imbalanced treatment/control sizes
- **Causal Forest:** Non-parametric, no linearity assumption — production-grade
- **CATE by subgroup:** Separate analysis for Urban vs Rural, Newbie vs Existing, Men's vs Women's segment
- **Live deployment:** Score incoming customers in real-time before campaign send
- **Holdout validation:** Maintain a permanent 5% control group in production to continuously validate model lift

---

## References

- Hillstrom, K. (2008). _MineThatData E-Mail Analytics and Data Mining Challenge._ [minethatdata.com](http://www.minethatdata.com)
- Gutierrez, P., & Gérardy, J. Y. (2016). _Causal Inference and Uplift Modelling: A Review of the Literature._
- Künzel, S. R., et al. (2019). _Metalearners for Estimating Heterogeneous Treatment Effects using Machine Learning._ PNAS.
- Kohavi, R., Tang, D., & Xu, Y. (2020). _Trustworthy Online Controlled Experiments._ Cambridge University Press.
- Pearl, J. (2009). _Causality: Models, Reasoning, and Inference._ Cambridge University Press.

---

_Built as part of a structured self-learning journey in Causal ML and Experimentation — from statistical foundations through end-to-end project delivery._
