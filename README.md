# Stroke Risk Prediction under Class Imbalance and Missing Data

STAT 411 (Statistical Data Mining) term project, Middle East Technical University, Fall 2026.
Author: Pelin İşgör

A complete statistical data-mining pipeline for predicting stroke with logistic regression. The focus is on leak-free handling of missing data, confounding, model assumptions and a heavily imbalanced outcome (4.87% stroke).

## Data

- **Source:** [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano (Kaggle)
- **Size:** 5,110 patients, 12 variables (5,109 after cleaning)
- **Target:** `stroke` (1 = stroke, 0 = no stroke)
- **Missing values:** `bmi` (3.9%) and `smoking_status` (30.2% recorded as "Unknown")

The dataset is not included in this repository. Download it from Kaggle and save it as `411data.csv` next to `stroke_analysis.py`.

## Pipeline

1. **Cleaning:** duplicate and consistency checks, outlier review (1.5×IQR)
2. **Exploratory analysis:** distributions, Spearman correlations, chi-square tests, odds ratios, Cramér's V, Wilson confidence intervals, mosaic plots
3. **Confirmatory analysis:** assumption checks (Shapiro-Wilk, Levene, Q-Q plots), Mann-Whitney U, Kruskal-Wallis with Bonferroni post-hoc, Mantel-Haenszel stratification by age
4. **Missing data:** Little's MCAR test, missingness-indicator models, structural missingness rule for children under 10, stratified train/test split *before* imputation, Predictive Mean Matching for BMI, probabilistic multinomial imputation for smoking status (fitted on the training set only)
5. **Feature engineering and selection:** log transforms, clinical threshold and interaction terms; filter (ANOVA F, mutual information), wrapper (RFECV) and embedded (L1) selection with a consensus vote, plus an in-CV leakage check
6. **Dimension reduction:** PCA (11 components for 90% variance), t-SNE with perplexity tuning, and UMAP visualization
7. **Modelling:** logistic regression with assumption checks (VIF, Box-Tidwell, Cook's distance, EPV, Hosmer-Lemeshow, and test-set calibration), quadratic and spline age terms, Ridge / Lasso / Elastic Net with 5-fold CV tuning, cost-sensitive weighting vs. SMOTE (SMOTENC as a sensitivity check)
8. **Evaluation:** 5-fold CV AUC, test ROC-AUC with bootstrap CIs, sensitivity, specificity, F1, Cohen's kappa, paired bootstrap AUC comparisons, Youden threshold

## Key results

| Model | CV AUC | Test AUC [95% CI] | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic regression, all features, unweighted | 0.838 | 0.832 [0.774, 0.888] | 0.00 | 1.000 |
| Logistic regression, all features, cost-sensitive | 0.839 | 0.834 [0.777, 0.889] | 0.80 | 0.732 |
| **Final model: 5 terms, cost-sensitive** | **0.842** | **0.834 [0.776, 0.889]** | **0.80** | **0.703** |
| Lasso, cost-sensitive | 0.842 | 0.834 [0.777, 0.890] | 0.80 | 0.713 |
| PCA (11 components), cost-sensitive | 0.811 | 0.815 [0.757, 0.871] | 0.76 | 0.742 |

- **Final model terms:** age, age², high glucose (≥140 mg/dL), hypertension, heart disease
- **Main independent predictors:** age, high glucose (OR 1.77) and hypertension (OR 1.60)
- **Confounding:** the crude association of marital status with stroke (OR 4.18) disappears after adjusting for age (OR 0.84)
- **Imbalance handling:** it shifts the decision threshold rather than the ranking ability. All AUCs overlap, and the unweighted model reaches similar sensitivity once a CV-chosen threshold is used.

## How to run

```bash
pip install pandas numpy scipy matplotlib seaborn statsmodels scikit-learn imbalanced-learn pyampute umap-learn
python stroke_analysis.py
```

All tables are printed to the console and all figures are saved to `figs/`. The random seed is fixed (`SEED = 42`), so the numbers are reproducible. Jittered points and bootstrap error bars in two figures may differ slightly between runs.

## Repository structure

```
stroke_analysis.py   full analysis (steps 1-14 plus goodness-of-fit checks)
figs/                figures produced by the script
```

## Note

The project report (IEEE conference format) will be added after the course evaluation.
