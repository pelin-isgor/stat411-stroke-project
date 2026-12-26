# =============================================================================
# STAT 411 Term Project - Stroke Prediction (Pelin İŞGÖR)
# Requirements: pip install pandas numpy scipy matplotlib seaborn statsmodels scikit-learn imbalanced-learn pyampute umap-learn
# Data: download the Kaggle 'Stroke Prediction Dataset' (fedesoriano) and save it as 411data.csv
#       in the same folder as this script.
# Tested with: Python 3.12, scikit-learn 1.9, imbalanced-learn, statsmodels
# =============================================================================
import pandas as pd
import numpy as np

# ---------- Load data ----------
df_raw = pd.read_csv("411data.csv")
df = df_raw.copy()   # keep df_raw untouched; work on df

# ---------- First look ----------
print(df.shape)
print(df.dtypes)
print(df.isna().sum().sort_values(ascending=False))
print("Duplicates (all columns):", df.duplicated().sum())
print("Duplicates (excluding id):", df.drop(columns="id").duplicated().sum())
print(df["stroke"].value_counts(normalize=True))
print(df["smoking_status"].value_counts())
print(df.describe())





# ---------- Step 1: Sanity checks ----------

for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
    print(df[c].value_counts(dropna=False), "\n")

print("Duplicated ids:", df["id"].duplicated().sum())
print("age < 2     :", (df["age"] < 2).sum())
print("bmi < 12    :", (df["bmi"] < 12).sum())
print("bmi > 60    :", (df["bmi"] > 60).sum())

for c in ["age", "avg_glucose_level", "bmi"]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[c] < low) | (df[c] > high)).sum()
    print(f"{c}: bounds [{low:.1f}, {high:.1f}] -> {n_out} outliers")





# ---------- Step 2: Cleaning ----------

n_before = len(df)

df = df[df["gender"] != "Other"].copy()                              # 1 record
df["smoking_status"] = df["smoking_status"].replace("Unknown", np.nan)  # hidden missing value

print("\n===== AFTER CLEANING =====")
print("Before:", n_before, "| After:", len(df))
print(df["gender"].value_counts(), "\n")
missing = df.isna().sum()
print("Missing values:\n", missing[missing > 0])
print("Missing rate (%):\n", (df.isna().mean() * 100).round(2)[missing > 0])

# Do glucose outliers carry information?
q1, q3 = df["avg_glucose_level"].quantile([0.25, 0.75])
high = q3 + 1.5 * (q3 - q1)
out = df["avg_glucose_level"] > high
print("\nGlucose outlier? -> stroke rate:")
print(df.groupby(out)["stroke"].agg(["mean", "sum", "count"]).round(4))





# ---------- Step 3: EDA ----------

# Numeric univariate EDA

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

Path("figs").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

num_cols = ["age", "avg_glucose_level", "bmi"]

# 1) Descriptive statistics
desc = df[num_cols].describe().T
desc["skew"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurt()      # pandas: 0 for a normal distribution
desc["missing"] = df[num_cols].isna().sum()
print(desc.round(2).to_string())

# 2) Histogram + density (top), boxplot (bottom)
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for i, c in enumerate(num_cols):
    sns.histplot(df[c], kde=True, ax=ax[0, i], color="#4C72B0")
    sns.boxplot(x=df[c], ax=ax[1, i], color="#DD8452")
    ax[0, i].set_title(c)
plt.tight_layout()
plt.savefig("figs/f1_univariate_numeric.png", dpi=300)
plt.show()

# Categorical univariate EDA

cat_cols = ["gender", "ever_married", "work_type", "Residence_type",
            "smoking_status", "hypertension", "heart_disease", "stroke"]

# 1) Frequency + percentage table (including NaN)
for c in cat_cols:
    freq = df[c].value_counts(dropna=False)
    pct = (freq / len(df) * 100).round(2)
    print(pd.DataFrame({"n": freq, "%": pct}), "\n")

# 2) Age checks (top-coding and infant cluster)
print("age == max (", df["age"].max(), "):", (df["age"] == df["age"].max()).sum())
print("age >= 80:", (df["age"] >= 80).sum())
print("age < 1  :", (df["age"] < 1).sum())

# 3) Bar charts
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for a, c in zip(ax.ravel(), cat_cols):
    order = df[c].value_counts(dropna=False).index
    sns.countplot(x=df[c].fillna("NaN"), order=[str(o) if pd.notna(o) else "NaN" for o in order],
                  ax=a, color="#4C72B0")
    a.set_title(c)
    a.set_xlabel("")
    a.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("figs/f2_univariate_categorical.png", dpi=300)
plt.show()


# Numeric bivariate EDA

# --- 1) Summary by group (no stroke / stroke) ---
print(df.groupby("stroke")[num_cols].agg(["mean", "median", "std"]).round(2).T)

# --- 2) Boxplot + jitter (by stroke) ---
fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
for a, c in zip(ax, num_cols):
    sns.boxplot(x="stroke", y=c, hue="stroke", data=df, ax=a,
                showfliers=False, palette="Set2", legend=False)
    sns.stripplot(x="stroke", y=c, data=df.sample(1500, random_state=42),
                  ax=a, color="black", alpha=0.25, size=2, jitter=0.25)
    a.set_title(f"{c} by stroke")
plt.tight_layout()
plt.savefig("figs/f3_numeric_by_stroke.png", dpi=300)
plt.show()

# --- 3) Spearman correlation matrix ---
corr_cols = num_cols + ["hypertension", "heart_disease", "stroke"]
corr = df[corr_cols].corr(method="spearman")
print(corr.round(2))
plt.figure(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Spearman correlation")
plt.tight_layout()
plt.savefig("figs/f4_spearman.png", dpi=300)
plt.show()

# --- 4) Scatter plot: age x glucose, colored by stroke ---
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="age", y="avg_glucose_level", hue="stroke",
                alpha=0.5, s=18, palette={0: "#4C72B0", 1: "#C44E52"})
plt.title("Age vs glucose, colored by stroke")
plt.tight_layout()
plt.savefig("figs/f5_scatter_age_glucose.png", dpi=300)
plt.show()

# Categorical bivariate EDA

from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2

# For 2x2 tables: (exposed, reference)
exposure = {"gender": ("Male", "Female"), "ever_married": ("Yes", "No"),
            "Residence_type": ("Urban", "Rural"),
            "hypertension": (1, 0), "heart_disease": (1, 0)}

rows = []
for c in list(exposure) + ["work_type", "smoking_status"]:
    sub = df[[c, "stroke"]].dropna()                 # drop NaN rows from the test
    ct = pd.crosstab(sub[c], sub["stroke"])
    chi2, p, dof, exp = stats.chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))    # Cramér's V
    low_exp = (exp < 5).sum()                        # cells with expected count < 5
    or_txt = ""
    if c in exposure:
        a, b = exposure[c]
        t = Table2x2(ct.loc[[a, b], [1, 0]].values)
        lo, hi = t.oddsratio_confint()
        or_txt = f"{t.oddsratio:.2f} [{lo:.2f}, {hi:.2f}]"
    rows.append([c, n, round(chi2, 2), dof, f"{p:.2e}", round(v, 3), or_txt,
                 f"{low_exp}/{exp.size}", round(exp.min(), 1)])

res = pd.DataFrame(rows, columns=["variable", "n", "chi2", "df", "p", "CramersV",
                                  "OR [95% CI]", "cells_exp<5", "min_expected"])
print(res.to_string(index=False))

# Stroke count and rate in each category
for c in ["work_type", "smoking_status", "gender", "ever_married", "Residence_type",
          "hypertension", "heart_disease"]:
    g = df.dropna(subset=[c]).groupby(c)["stroke"].agg(["sum", "count", "mean"])
    g["mean"] = (g["mean"] * 100).round(2)
    print("\n", c, "\n", g.rename(columns={"sum": "stroke_n", "count": "n", "mean": "stroke_%"}))

# Relationship between work_type = children and age
print("\n", df.groupby("work_type")["age"].agg(["min", "median", "max"]).round(1))



# Mosaic plots and robustness checks

from statsmodels.graphics.mosaicplot import mosaic
from statsmodels.stats.proportion import proportion_confint

# --- 1) Monte Carlo (permutation) chi-square test for work_type ---
sub = df[["work_type", "stroke"]]
obs = stats.chi2_contingency(pd.crosstab(sub["work_type"], sub["stroke"]),
                             correction=False)[0]
rng = np.random.default_rng(42)
y = sub["stroke"].to_numpy().copy()
wt = sub["work_type"].to_numpy()
B, hits = 5000, 0
for _ in range(B):
    rng.shuffle(y)
    hits += stats.chi2_contingency(pd.crosstab(wt, y), correction=False)[0] >= obs
print(f"work_type chi2 = {obs:.2f} | Monte Carlo p = {(hits + 1) / (B + 1):.4f}")

# --- 2) children / age overlap ---
print("children, age > 16      :", ((df.work_type == "children") & (df.age > 16)).sum())
print("non-children, age <= 16 :", ((df.work_type != "children") & (df.age <= 16)).sum())

# --- 3) Mosaic plots ---
d = df.copy()
d["stroke_lbl"] = d["stroke"].map({0: "no", 1: "yes"})
d["work_type_s"] = d["work_type"].map({"Private": "Private", "Self-employed": "Self-emp.",
                                       "Govt_job": "Govt", "children": "child",
                                       "Never_worked": "Never"})

def props(key):                       # color = stroke status
    return {"color": "#C44E52" if key[-1] == "yes" else "#9DB4D6"}

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
for a, c in zip(ax.ravel(), ["smoking_status", "work_type_s", "hypertension", "ever_married"]):
    mosaic(d.dropna(subset=[c]), [c, "stroke_lbl"], ax=a, title=f"{c} vs stroke",
           properties=props, labelizer=lambda k: "", gap=0.02)
plt.tight_layout()
plt.savefig("figs/f6_mosaic.png", dpi=300)
plt.show()

# --- 4) Stroke rate with 95% Wilson confidence interval ---
cats = ["gender", "ever_married", "Residence_type", "hypertension",
        "heart_disease", "work_type", "smoking_status"]
rows = []
for c in cats:
    for lvl, g in df.dropna(subset=[c]).groupby(c):
        k, n = g["stroke"].sum(), len(g)
        lo, hi = proportion_confint(k, n, method="wilson")
        rows.append([f"{c}={lvl}", k / n * 100, lo * 100, hi * 100, n])
r = pd.DataFrame(rows, columns=["group", "rate", "lo", "hi", "n"]).iloc[::-1]
plt.figure(figsize=(7.5, 8))
plt.errorbar(r["rate"], range(len(r)),
             xerr=[r["rate"] - r["lo"], r["hi"] - r["rate"]], fmt="o", capsize=3)
plt.yticks(range(len(r)), [f"{g} (n={n})" for g, n in zip(r["group"], r["n"])])
plt.axvline(df["stroke"].mean() * 100, color="red", ls="--", label="overall 4.87%")
plt.xlabel("Stroke rate (%) with 95% Wilson CI")
plt.legend()
plt.tight_layout()
plt.savefig("figs/f7_stroke_rate_ci.png", dpi=300)
plt.show()





# ---------- Step 4: Missing data analysis ----------

print()
print()
print("Missing Data")

from pyampute.exploration.mcar_statistical_tests import MCARTest
import statsmodels.api as sm

df["bmi_miss"] = df["bmi"].isna().astype(int)
df["smk_miss"] = df["smoking_status"].isna().astype(int)

# 1) Missingness pattern (count per combination)
print(df[["bmi", "smoking_status"]].isna().astype(int).value_counts().rename("n"), "\n")

# 2) Little's MCAR test (numeric / binary columns only)
mt = MCARTest(method="little")
p_little = mt.little_mcar_test(df[["age", "avg_glucose_level", "bmi",
                                   "hypertension", "heart_disease", "stroke"]])
print("Little MCAR p-value:", "< 0.001" if p_little < 0.001 else round(p_little, 4), "\n")

# Smoking missingness by age: never recorded under age 10 (structural missingness)
for lo_, hi_ in [(0, 5), (5, 10), (10, 13), (13, 18), (18, 200)]:
    s_ = df[(df.age >= lo_) & (df.age < hi_)]
    print(f"age [{lo_},{hi_}) n={len(s_):5d} | smoking missing % = {s_.smoking_status.isna().mean()*100:.1f}")
print()

# 3) Does missingness depend on observed variables?
for ind, name in [("bmi_miss", "BMI"), ("smk_miss", "SMOKING")]:
    print(f"===== {name} missingness =====")
    for c in ["stroke", "gender", "ever_married", "work_type",
              "Residence_type", "hypertension", "heart_disease"]:
        ct = pd.crosstab(df[c], df[ind])
        chi2, p, _, exp = stats.chi2_contingency(ct, correction=False)
        rate = (ct[1] / ct.sum(axis=1) * 100).round(2).to_dict()
        print(f"{c:15s} p={p:.3g} | missing% = {rate}")
    for c in ["age", "avg_glucose_level"]:
        a, b = df.loc[df[ind] == 1, c], df.loc[df[ind] == 0, c]
        print(f"{c:15s} median missing={a.median():.1f} observed={b.median():.1f} "
              f"| Mann-Whitney p={stats.mannwhitneyu(a, b).pvalue:.3g}")
    print()

# 4) Logistic model for bmi missingness (MAR evidence)
X = pd.get_dummies(df[["age", "avg_glucose_level", "hypertension", "heart_disease",
                       "stroke", "gender", "ever_married"]], drop_first=True).astype(float)
m = sm.Logit(df["bmi_miss"], sm.add_constant(X)).fit(disp=0)
print(m.summary2().tables[1].round(4))
print("LLR p:", m.llr_pvalue)





# ---------- Step 5: Train/test split ----------

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer   # must be imported first
from sklearn.impute import KNNImputer, SimpleImputer, IterativeImputer
from sklearn.linear_model import LinearRegression

SEED = 42
data = df.drop(columns=["id", "bmi_miss", "smk_miss"]).reset_index(drop=True)

# --- 0) Structural missingness: ALL children under 10 are "Unknown" -> question not asked.
#        A deterministic rule that learns nothing from the data => applying it before the split causes no leakage.
STRUCT_AGE = 10
struct_mask = (data["age"] < STRUCT_AGE) & data["smoking_status"].isna()
data.loc[struct_mask, "smoking_status"] = "never smoked"
print("Assigned 'never smoked' structurally (age < 10):", struct_mask.sum())
print("Remaining smoking missing:", data["smoking_status"].isna().sum(),
      f"({data['smoking_status'].isna().mean()*100:.2f}%)")

# --- 1) Train/test split (stratified by stroke) ---
train, test = train_test_split(data, test_size=0.2, stratify=data["stroke"], random_state=SEED)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
print("train/test:", train.shape, test.shape)
print("stroke rate   :", round(train.stroke.mean() * 100, 2), round(test.stroke.mean() * 100, 2))
print("bmi missing % :", round(train.bmi.isna().mean() * 100, 2), round(test.bmi.isna().mean() * 100, 2))
print("smoking missing %:", round(train.smoking_status.isna().mean() * 100, 2),
      round(test.smoking_status.isna().mean() * 100, 2))

# --- 2) Imputation design matrix (stroke NOT included) ---
def design(d):
    Z = pd.DataFrame({"age": d.age, "avg_glucose_level": d.avg_glucose_level,
                      "hypertension": d.hypertension, "heart_disease": d.heart_disease,
                      "married": (d.ever_married == "Yes").astype(int),
                      "male": (d.gender == "Male").astype(int), "bmi": d.bmi})
    for w in ["Private", "Self-employed", "children", "Govt_job"]:
        Z["w_" + w] = (d.work_type == w).astype(int)
    return Z

Ztr = design(train)
obs = Ztr["bmi"].dropna()
ok = Ztr["bmi"].notna().values
col = list(Ztr.columns).index("bmi")
sc = StandardScaler().fit(Ztr)            # fits while ignoring NaNs

out = {}
out["mean"] = SimpleImputer().fit_transform(Ztr)[:, col]
out["knn_10"] = sc.inverse_transform(KNNImputer(n_neighbors=10).fit_transform(sc.transform(Ztr)))[:, col]
out["mice_like"] = IterativeImputer(sample_posterior=True, max_iter=10,
                                    random_state=SEED).fit_transform(Ztr)[:, col]

# PMM (k=5): bootstrap draw of coefficients, random pick among the 5 closest donors
rng = np.random.default_rng(SEED)
X, y = Ztr.drop(columns="bmi"), Ztr["bmi"]
b = rng.choice(np.where(ok)[0], size=ok.sum(), replace=True)
pred = LinearRegression().fit(X.iloc[b], y.iloc[b]).predict(X)
pmm = y.to_numpy().copy()
for i in np.where(~ok)[0]:
    nn = np.argsort(np.abs(pred[ok] - pred[i]))[:5]
    pmm[i] = y.to_numpy()[ok][rng.choice(nn)]
out["pmm_k5"] = pmm

# --- 3) Before / after distribution comparison ---
rows = [["observed (before)", len(obs), obs.mean(), obs.std(), obs.skew(), obs.min(), obs.max(), np.nan]]
for k, v in out.items():
    v = pd.Series(v)
    rows.append([k, len(v), v.mean(), v.std(), v.skew(), v.min(), v.max(),
                 stats.ks_2samp(obs, v).statistic])
print(pd.DataFrame(rows, columns=["method", "n", "mean", "sd", "skew", "min", "max", "KS_D"])
      .round(3).to_string(index=False))

plt.figure(figsize=(7.5, 4.5))
sns.kdeplot(obs, label="observed", color="black", lw=2.2)
for k in ["mean", "knn_10", "mice_like", "pmm_k5"]:
    sns.kdeplot(out[k], label=k, lw=1.2)
plt.xlim(5, 70); plt.legend(); plt.xlabel("bmi"); plt.title("bmi: observed vs completed (train)")
plt.tight_layout(); plt.savefig("figs/f8_bmi_imputation.png", dpi=300); plt.show()





# ---------- Step 6: Imputation ----------

from sklearn.linear_model import LogisticRegression

# 1) Fill bmi in train with PMM (result of the previous step)
train_imp = train.copy()
train_imp["bmi"] = out["pmm_k5"]

# 2) Smoking model: fitted only on train rows with observed smoking (stroke NOT included)
Zs = design(train_imp)
sc_s = StandardScaler().fit(Zs)
has = train_imp["smoking_status"].notna().values
clf = LogisticRegression(max_iter=3000).fit(sc_s.transform(Zs[has]),
                                            train_imp.loc[has, "smoking_status"])
print("classes:", list(clf.classes_))

# 3) Random draw from predicted probabilities for missing rows
rng = np.random.default_rng(SEED)
proba = clf.predict_proba(sc_s.transform(Zs[~has]))
draw = [rng.choice(clf.classes_, p=p) for p in proba]
train_imp.loc[~has, "smoking_status"] = draw
print("Remaining smoking NaN in train:", train_imp["smoking_status"].isna().sum())

# 4) Before / after distribution (by age group)
age_grp = pd.cut(train["age"], [0, 18, 60, 100], labels=["<18", "18-60", "60+"], right=False)
before = train.loc[has].groupby(age_grp[has], observed=True)["smoking_status"].value_counts(normalize=True).unstack().mul(100).round(1)
after = train_imp.groupby(age_grp, observed=True)["smoking_status"].value_counts(normalize=True).unstack().mul(100).round(1)
print("\nOBSERVED (before), % by age group:\n", before)
print("\nCOMPLETED (after), % by age group:\n", after)
print("\nOverall distribution % before:", train.loc[has, "smoking_status"].value_counts(normalize=True).mul(100).round(1).to_dict())
print("Overall distribution % after :", train_imp["smoking_status"].value_counts(normalize=True).mul(100).round(1).to_dict())
print("\nModel-imputed count by age group:\n", train["smoking_status"].isna().groupby(age_grp, observed=True).sum())
print("Check: number assigned 'smokes/formerly' under age 10:",
      ((train_imp.age < STRUCT_AGE) & (train_imp.smoking_status != "never smoked")).sum())



# ---------- Step 7: Confirmatory analysis (testing EDA findings) ----------

print(" ")
print("Confirmatory Analysis")
print(" ")


from statsmodels.stats.contingency_tables import StratifiedTable

# ---------- A) Assumption checks + tests: numeric variable ~ stroke ----------
rows = []
for c in num_cols:
    g0 = df.loc[df.stroke == 0, c].dropna()
    g1 = df.loc[df.stroke == 1, c].dropna()
    sh0 = stats.shapiro(g0.sample(min(len(g0), 4800), random_state=SEED)).pvalue   # n <= 5000 limit
    sh1 = stats.shapiro(g1).pvalue
    lev = stats.levene(g0, g1, center="median").pvalue
    welch = stats.ttest_ind(g1, g0, equal_var=False).pvalue
    mw = stats.mannwhitneyu(g1, g0)
    rb = 2 * mw.statistic / (len(g0) * len(g1)) - 1          # rank-biserial correlation
    rows.append([c, len(g0), len(g1), f"{sh0:.1e}", f"{sh1:.1e}", f"{lev:.1e}",
                 f"{welch:.1e}", f"{mw.pvalue:.1e}", round(rb, 3),
                 f"{g0.median():.1f} / {g1.median():.1f}"])
print(pd.DataFrame(rows, columns=["variable", "n0", "n1", "Shapiro p (no)", "Shapiro p (stroke)",
                                  "Levene p", "Welch p", "MannWhitney p", "rank-biserial r",
                                  "median (no/yes)"]).to_string(index=False))

# Q-Q plots
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for j, c in enumerate(num_cols):
    for i, s in enumerate([0, 1]):
        stats.probplot(df.loc[df.stroke == s, c].dropna(), dist="norm", plot=ax[i, j])
        ax[i, j].set_title(f"{c}, stroke={s}")
plt.tight_layout(); plt.savefig("figs/f9_qq.png", dpi=300); plt.show()

# ---------- B) ever_married ~ stroke: crude OR vs age-stratified OR ----------
d = df.copy()
d["agegrp"] = pd.cut(d["age"], [0, 40, 60, 100], labels=["<40", "40-60", "60+"], right=False)
ct = pd.crosstab(d.ever_married, d.stroke)
crude = (ct.loc["Yes", 1] * ct.loc["No", 0]) / (ct.loc["Yes", 0] * ct.loc["No", 1])
print("\nCrude OR (married/never married):", round(crude, 2))

tabs = []
for g, s in d.groupby("agegrp", observed=True):
    t = pd.crosstab(s.ever_married, s.stroke).reindex(index=["Yes", "No"], columns=[1, 0], fill_value=0)
    print(g, "| n =", len(s), "| table [[married: stroke, no],[never married: stroke, no]] =", t.values.tolist())
    tabs.append(t.values.astype(float))
st = StratifiedTable(tabs)
lo, hi = st.oddsratio_pooled_confint()
print("Mantel-Haenszel common OR = %.2f [%.2f, %.2f] | MH test p = %.3f" %
      (st.oddsratio_pooled, lo, hi, st.test_null_odds().pvalue))
print("Breslow-Day homogeneity p = %.3f" % st.test_equal_odds().pvalue)

# Age-adjusted logistic regression
Xm = sm.add_constant(pd.DataFrame({"married": (d.ever_married == "Yes").astype(int), "age": d.age}))
mm = sm.Logit(d.stroke, Xm).fit(disp=0)
print("Age-adjusted OR (married) = %.2f | p = %.3f" % (np.exp(mm.params["married"]), mm.pvalues["married"]))







### ------STEP 8: TEST IMPUTATION (LEAK-FREE) + FEATURE ENGINEERING + SELECTION + DR---------

print("\n===== STEP 8: TEST IMPUTATION, FEATURE ENGINEERING & DR =====")

from sklearn.feature_selection import mutual_info_classif, f_classif, RFECV
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegressionCV
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, f1_score, cohen_kappa_score,
    confusion_matrix, roc_curve
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings("ignore")

# ---------- 8A. Leak-Free Test Imputation ----------
test_imp = test.copy()
Zte = design(test_imp)
rng_te = np.random.default_rng(SEED + 1)

# Test BMI -> PMM (k=5) using the train bootstrap LR and train's observed donors
lr_bmi = LinearRegression().fit(X.iloc[b], y.iloc[b])
pred_tr_ok = lr_bmi.predict(X.loc[ok])
pred_te = lr_bmi.predict(Zte.drop(columns="bmi"))
y_tr_ok = y.to_numpy()[ok]

bmi_te = test_imp["bmi"].to_numpy().copy()
for i in np.where(np.isnan(bmi_te))[0]:
    nn = np.argsort(np.abs(pred_tr_ok - pred_te[i]))[:5]
    bmi_te[i] = y_tr_ok[rng_te.choice(nn)]
test_imp["bmi"] = bmi_te

# Test smoking_status -> probabilistic draw using sc_s and clf fitted on train
Zte_s = design(test_imp)
has_te = test_imp["smoking_status"].notna().values
proba_te = clf.predict_proba(sc_s.transform(Zte_s[~has_te]))
test_imp.loc[~has_te, "smoking_status"] = [rng_te.choice(clf.classes_, p=p) for p in proba_te]

print("Remaining NaN in train:", train_imp.isna().sum().sum(), "| in test:", test_imp.isna().sum().sum())

# ---------- 8B. Feature engineering + EDA of new features ----------
age_mean_tr = train_imp["age"].mean()

def add_features(d):
    out_d = d.copy()
    out_d["log_glucose"] = np.log(out_d["avg_glucose_level"])
    out_d["log_bmi"] = np.log(out_d["bmi"])
    out_d["high_glucose"] = (out_d["avg_glucose_level"] >= 140).astype(int)
    out_d["comorbidity_count"] = out_d["hypertension"] + out_d["heart_disease"]  # for EDA only
    out_d["ht_x_hd"] = out_d["hypertension"] * out_d["heart_disease"]
    out_d["age_c_x_high_gluc"] = (out_d["age"] - age_mean_tr) * out_d["high_glucose"]
    out_d["work_type_clean"] = out_d["work_type"].replace({"Never_worked": "Not_working", "children": "Not_working"})  # ages 13-23, 0 strokes: grouped with children as "not working"
    return out_d

train_fe = add_features(train_imp)
test_fe = add_features(test_imp)

print("\n--- Skewness: before vs after transformation (train) ---")
for raw_c, new_c in [("avg_glucose_level", "log_glucose"), ("bmi", "log_bmi")]:
    print(f"{raw_c:18s} skew={train_fe[raw_c].skew():.2f} -> {new_c:12s} skew={train_fe[new_c].skew():.2f}")

for c in ["high_glucose", "comorbidity_count", "work_type_clean"]:
    g = train_fe.groupby(c)["stroke"].agg(["sum", "count", "mean"])
    g["mean"] = (g["mean"] * 100).round(2)
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(train_fe[c], train_fe["stroke"]), correction=False)
    print(f"\n{c} (chi2={chi2:.2f}, p={p:.2e}):\n", g.rename(columns={"sum": "stroke_n", "count": "n", "mean": "stroke_%"}))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
sns.barplot(x="high_glucose", y="stroke", data=train_fe, ax=ax[0], color="#4C72B0", errorbar=("ci", 95))
ax[0].set_title("Stroke Rate by High Glucose (>=140)")
sns.barplot(x="comorbidity_count", y="stroke", data=train_fe, ax=ax[1], color="#DD8452", errorbar=("ci", 95))
ax[1].set_title("Stroke Rate by Comorbidity Count"); ax[1].set_ylabel("")
sns.histplot(data=train_fe, x="log_glucose", hue="stroke", stat="density", common_norm=False,
             kde=True, ax=ax[2], palette={0: "#4C72B0", 1: "#C44E52"})
ax[2].set_title("log(Glucose) Density by Stroke")
plt.tight_layout(); plt.savefig("figs/f10_fe_eda.png", dpi=300); plt.show()

# ---------- 8C. Model design matrix ----------
feature_cols = [
    "age", "log_glucose", "log_bmi",
    "hypertension", "heart_disease", "high_glucose",
    "ht_x_hd", "age_c_x_high_gluc",
    "gender", "ever_married", "Residence_type",
    "work_type_clean", "smoking_status"
]

X_tr_df = pd.get_dummies(train_fe[feature_cols], drop_first=True, dtype=float)
X_te_df = pd.get_dummies(test_fe[feature_cols], drop_first=True, dtype=float).reindex(columns=X_tr_df.columns, fill_value=0.0)
y_train = train_fe["stroke"].astype(int).to_numpy()
y_test = test_fe["stroke"].astype(int).to_numpy()

scaler_all = StandardScaler()
X_tr_sc = pd.DataFrame(scaler_all.fit_transform(X_tr_df), columns=X_tr_df.columns)
X_te_sc = pd.DataFrame(scaler_all.transform(X_te_df), columns=X_tr_df.columns)
print(f"\nModel matrix -> Train: {X_tr_sc.shape} | Test: {X_te_sc.shape}")

# ---------- 8D. Feature Selection (Filter, Wrapper, Embedded) ----------
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

f_vals, f_pvals = f_classif(X_tr_sc, y_train)
mi_vals = mutual_info_classif(X_tr_sc, y_train, random_state=SEED)

rfecv = RFECV(
    LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
    step=1, cv=cv5, scoring="roc_auc", min_features_to_select=3
).fit(X_tr_sc, y_train)

l1_cv = LogisticRegressionCV(
    Cs=np.logspace(-3, 1, 25), cv=cv5, penalty="l1", solver="liblinear",
    scoring="roc_auc", class_weight="balanced", max_iter=3000, random_state=SEED
).fit(X_tr_sc, y_train)
l1_abs = np.abs(l1_cv.coef_.ravel())

fs_df = pd.DataFrame({
    "feature": X_tr_sc.columns,
    "F_stat": np.round(f_vals, 2),
    "F_pval": [f"{p:.2e}" for p in f_pvals],
    "MI": np.round(mi_vals, 4),
    "RFECV": rfecv.support_,
    "Lasso_abs": np.round(l1_abs, 4),
    "Lasso_sel": l1_abs > 1e-4,
    "votes": (f_pvals < 0.05).astype(int) + rfecv.support_.astype(int) + (l1_abs > 1e-4).astype(int)
}).sort_values("F_stat", ascending=False)

selected_cols = fs_df.loc[fs_df["votes"] >= 2, "feature"].tolist()
print("\n--- Feature selection table ---")
print(fs_df.to_string(index=False))
print(f"RFECV optimal k={rfecv.n_features_} (CV ROC-AUC={rfecv.cv_results_['mean_test_score'].max():.4f})")
print(f"Consensus selection ({len(selected_cols)} features):", selected_cols)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(range(3, len(rfecv.cv_results_["mean_test_score"]) + 3), rfecv.cv_results_["mean_test_score"], marker="o")
ax[0].axvline(rfecv.n_features_, color="#C44E52", ls="--", label=f"Optimal={rfecv.n_features_}")
ax[0].set_title("RFECV: 5-Fold CV ROC-AUC"); ax[0].set_xlabel("Features"); ax[0].set_ylabel("ROC-AUC"); ax[0].legend()

l1_p = fs_df.sort_values("Lasso_abs")
ax[1].barh(l1_p["feature"], l1_p["Lasso_abs"], color="#DD8452")
ax[1].set_title("Embedded Selection: |Lasso Coefficients|")
plt.tight_layout(); plt.savefig("figs/f11_feature_selection.png", dpi=300); plt.show()

# ---------- 8E. Dimension Reduction (PCA + t-SNE + UMAP) ----------
pca_full = PCA(random_state=SEED).fit(X_tr_sc)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_pca_90 = int(np.argmax(cum_var >= 0.90) + 1)
print(f"\nPCA: components for 90% variance = {n_pca_90} (PC1={pca_full.explained_variance_ratio_[0]*100:.1f}%, PC2={pca_full.explained_variance_ratio_[1]*100:.1f}%)")
print("Loadings of the first 3 PCs:\n", pd.DataFrame(pca_full.components_[:3].T, index=X_tr_sc.columns, columns=["PC1", "PC2", "PC3"]).round(3))

X_tr_pca_vis = pca_full.transform(X_tr_sc)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].bar(range(1, len(cum_var) + 1), pca_full.explained_variance_ratio_ * 100, alpha=0.7, label="Individual")
ax[0].plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o", color="#C44E52", label="Cumulative")
ax[0].axhline(90, color="black", ls="--", lw=1); ax[0].set_title("PCA Scree Plot"); ax[0].legend()
sns.scatterplot(x=X_tr_pca_vis[:, 0], y=X_tr_pca_vis[:, 1], hue=y_train, palette={0: "#4C72B0", 1: "#C44E52"}, alpha=0.5, s=15, ax=ax[1])
ax[1].set_title("PCA Projection (PC1 vs PC2)")
plt.tight_layout(); plt.savefig("figs/f12_pca.png", dpi=300); plt.show()

# t-SNE & UMAP visualization subsample (all stroke=1 + 1200 stroke=0)
idx1 = np.where(y_train == 1)[0]
idx0 = np.random.default_rng(SEED).choice(np.where(y_train == 0)[0], size=1200, replace=False)
vis_idx = np.concatenate([idx0, idx1])
X_vis, y_vis = X_tr_sc.iloc[vis_idx].to_numpy(), y_train[vis_idx]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, p in zip(ax, [15, 30, 50]):
    emb = TSNE(n_components=2, perplexity=p, learning_rate="auto", init="pca", random_state=SEED).fit_transform(X_vis)
    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=y_vis, palette={0: "#4C72B0", 1: "#C44E52"}, alpha=0.55, s=15, ax=a, legend=(p == 50))
    a.set_title(f"t-SNE (perplexity={p})")
plt.tight_layout(); plt.savefig("figs/f13_tsne.png", dpi=300); plt.show()

try:
    import umap
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, (nn, md) in zip(ax, [(15, 0.05), (30, 0.1), (50, 0.3)]):
        emb = umap.UMAP(n_neighbors=nn, min_dist=md, random_state=SEED).fit_transform(X_vis)
        sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=y_vis, palette={0: "#4C72B0", 1: "#C44E52"}, alpha=0.55, s=15, ax=a, legend=(nn == 50))
        a.set_title(f"UMAP (n_neighbors={nn}, min_dist={md})")
    plt.tight_layout(); plt.savefig("figs/f14_umap.png", dpi=300); plt.show()
except ImportError:
    print("UMAP skipped (install with 'pip install umap-learn').")



### -------STEP 9: LOGISTIC REGRESSION ASSUMPTION CHECKS & MODELLING-----------


print("\n===== STEP 9: ASSUMPTION CHECKS & STATISTICAL MODELLING =====")

# ---------- 9A. Assumption 1: Multicollinearity (VIF) ----------
vif_df = pd.DataFrame({
    "feature": X_tr_df.columns,
    "VIF": [variance_inflation_factor(X_tr_sc.values, i) for i in range(X_tr_sc.shape[1])]
}).sort_values("VIF", ascending=False)
print("\n--- VIF (multicollinearity) ---")
print(vif_df.round(2).to_string(index=False))

# ---------- 9B. Assumption 2: Linearity of log-odds (Box-Tidwell test) ----------
# Continuous variables: age, log_glucose, log_bmi (must be positive; all > 0)
bt_df = X_tr_df.copy()
for c in ["age", "log_glucose", "log_bmi"]:
    bt_df[f"{c}_x_ln"] = bt_df[c] * np.log(bt_df[c])
bt_mod = sm.Logit(y_train, sm.add_constant(bt_df)).fit(disp=0, maxiter=200)
print("\n--- Box-Tidwell log-odds linearity test (p < 0.05 indicates violation) ---")
for c in ["age", "log_glucose", "log_bmi"]:
    t = f"{c}_x_ln"
    print(f"{c:14s}: coef={bt_mod.params[t]:8.4f} | p={bt_mod.pvalues[t]:.4f}")

# ---------- 9C. Assumption 3: Influential observations (Cook's distance) & coefficients (odds ratios) ----------
base_sm = sm.Logit(y_train, sm.add_constant(X_tr_df)).fit(disp=0, maxiter=200)
infl = base_sm.get_influence()
cooks_d = infl.cooks_distance[0]
print(f"\n--- Influential observations (Cook's distance) ---")
print(f"Max Cook's D = {cooks_d.max():.4f} | > 4/n ({4/len(y_train):.5f}) count: {(cooks_d > 4/len(y_train)).sum()} | > 0.5 count: {(cooks_d > 0.5).sum()}")

or_tbl = pd.DataFrame({
    "coef": base_sm.params,
    "OR": np.exp(base_sm.params),
    "CI_lo": np.exp(base_sm.conf_int()[0]),
    "CI_hi": np.exp(base_sm.conf_int()[1]),
    "p_value": base_sm.pvalues
}).round(4)
print("\n--- Base logistic regression coefficients and odds ratios (train) ---")
print(or_tbl.to_string())

# ---------- 9D. Model comparison with leak-free pipelines ----------
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("WARNING: 'imbalanced-learn' is not installed; SMOTE models will be skipped ('pip install imbalanced-learn').")

def eval_model(name, pipe, X_tr, X_te):
    pipe.fit(X_tr, y_train)
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = f1_score(y_test, pred, zero_division=0)
    kappa = cohen_kappa_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)
    return {
        "Model": name, "ROC_AUC": auc, "Sensitivity": sens,
        "Specificity": spec, "F1": f1, "Kappa": kappa,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn
    }, prob

results, roc_curves = [], {}

# 1) Base Logistic (All Features) — Imbalanced vs Cost-Sensitive vs SMOTE
models_all = [
    ("Base LR (All, Imbalanced)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))])),
    ("Base LR (All, Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))])),
]
if HAS_SMOTE:
    models_all.append(("Base LR (All, SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))])))

for name, pipe in models_all:
    r, pr = eval_model(name, pipe, X_tr_df, X_te_df)
    results.append(r); roc_curves[name] = pr

# 2) After feature selection (consensus features) — Cost-Sensitive & SMOTE
fs_models = [
    ("FS LR (Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))])),
]
if HAS_SMOTE:
    fs_models.append(("FS LR (SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))])))

for name, pipe in fs_models:
    r, pr = eval_model(name, pipe, X_tr_df[selected_cols], X_te_df[selected_cols])
    results.append(r); roc_curves[name] = pr

# 3) Dimension reduction (PCA, 90% variance) — Cost-Sensitive & SMOTE
pca_models = [
    (f"PCA-{n_pca_90} LR (Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca_90, random_state=SEED)), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))])),
]
if HAS_SMOTE:
    pca_models.append((f"PCA-{n_pca_90} LR (SMOTE)", ImbPipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca_90, random_state=SEED)), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))])))

for name, pipe in pca_models:
    r, pr = eval_model(name, pipe, X_tr_df, X_te_df)
    results.append(r); roc_curves[name] = pr

# 4) Regularization (Ridge, Lasso, Elastic Net — hyperparameter tuning with 5-fold CV, cost-sensitive)
reg_specs = [
    ("Ridge LR (L2, Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=3000, random_state=SEED))]), {"clf__C": np.logspace(-3, 2, 15)}),
    ("Lasso LR (L1, Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced", max_iter=3000, random_state=SEED))]), {"clf__C": np.logspace(-3, 2, 15)}),
    ("ElasticNet LR (Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="elasticnet", solver="saga", class_weight="balanced", max_iter=4000, random_state=SEED))]), {"clf__C": np.logspace(-3, 1, 8), "clf__l1_ratio": [0.2, 0.5, 0.8]}),
]

best_reg_params, best_reg_C = {}, {}
for name, pipe, grid in reg_specs:
    gs = GridSearchCV(pipe, grid, cv=cv5, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_tr_df, y_train)
    best_reg_params[name] = (gs.best_params_, gs.best_score_)
    best_reg_C[name.split(" ")[0]] = gs.best_params_
    r, pr = eval_model(name, gs.best_estimator_, X_tr_df, X_te_df)
    results.append(r); roc_curves[name] = pr




# ---------- STEP 10: FINAL COMPARISON TABLE & ROC CURVES ----------

print("\n===== STEP 10: FINAL MODEL COMPARISON (TEST SET) =====")
for k, (bp, bs) in best_reg_params.items():
    print(f"{k:32s} -> Best CV ROC-AUC={bs:.4f} | Params={bp}")

res_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
print("\n", res_df.round(4).to_string(index=False))

# ROC curve comparison
plt.figure(figsize=(8.5, 6.2))
for name in res_df["Model"]:
    fpr, tpr, _ = roc_curve(y_test, roc_curves[name])
    auc_v = roc_auc_score(y_test, roc_curves[name])
    plt.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={auc_v:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curves Comparison (Test Set)")
plt.legend(fontsize=8.2, loc="lower right")
plt.tight_layout(); plt.savefig("figs/f15_roc_comparison.png", dpi=300); plt.show()







### -------STEP 11: LOG-ODDS LINEARITY (AGE) - QUADRATIC & SPLINE-----------


print("\n===== STEP 11: AGE LOG-ODDS LINEARITY CORRECTION =====")

from sklearn.preprocessing import SplineTransformer

# 1) Quadratic age model (centered age_c + age_c^2 / 100)
X_tr_quad = X_tr_df.copy()
X_te_quad = X_te_df.copy()
X_tr_quad["age"] = X_tr_df["age"] - age_mean_tr
X_te_quad["age"] = X_te_df["age"] - age_mean_tr
X_tr_quad["age_sq"] = (X_tr_quad["age"] ** 2) / 100.0
X_te_quad["age_sq"] = (X_te_quad["age"] ** 2) / 100.0

quad_sm = sm.Logit(y_train, sm.add_constant(X_tr_quad)).fit(disp=0, maxiter=200)
lrt_stat = 2 * (quad_sm.llf - base_sm.llf)
lrt_p = stats.chi2.sf(lrt_stat, df=1)

print(f"Linear model    -> AIC={base_sm.aic:.2f} | LogLik={base_sm.llf:.2f}")
print(f"Quadratic model -> AIC={quad_sm.aic:.2f} | LogLik={quad_sm.llf:.2f}")
print(f"LRT (adding age^2): chi2={lrt_stat:.3f}, p={lrt_p:.4f}")
print(f"age_sq coefficient: coef={quad_sm.params['age_sq']:.4f}, p={quad_sm.pvalues['age_sq']:.4f}")

# 2) Cubic spline (age -> B-spline with 4 knots)
sp = SplineTransformer(n_knots=4, degree=3, include_bias=False)
sp_tr = pd.DataFrame(sp.fit_transform(X_tr_df[["age"]]), columns=[f"age_sp{i}" for i in range(sp.fit_transform(X_tr_df[["age"]]).shape[1])])
sp_te = pd.DataFrame(sp.transform(X_te_df[["age"]]), columns=sp_tr.columns)

X_tr_sp = pd.concat([X_tr_df.drop(columns="age").reset_index(drop=True), sp_tr], axis=1)
X_te_sp = pd.concat([X_te_df.drop(columns="age").reset_index(drop=True), sp_te], axis=1)

# 3) Test set comparison (cost-sensitive)
nl_results = []
for name, xtr, xte in [
    ("Base LR (Linear age, CS)", X_tr_df, X_te_df),
    ("Base LR (Quadratic age, CS)", X_tr_quad, X_te_quad),
    ("Base LR (Spline age, CS)", X_tr_sp, X_te_sp),
    ("FS LR (Quadratic age, CS)", X_tr_quad[selected_cols + ["age_sq"]], X_te_quad[selected_cols + ["age_sq"]]),
]:
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))])
    r, _ = eval_model(name, pipe, xtr, xte)
    nl_results.append(r)

print("\n--- Linear vs non-linear age models (test set) ---")
print(pd.DataFrame(nl_results).round(4).to_string(index=False))

# 4) Plot: empirical log-odds by age bins vs linear & quadratic fits
age_bins = pd.qcut(train_fe["age"], q=8, duplicates="drop")
emp = train_fe.groupby(age_bins, observed=True).agg(age_mid=("age", "median"), p=("stroke", "mean"))
emp["p_clip"] = emp["p"].clip(1e-4, 1 - 1e-4)
emp["logit"] = np.log(emp["p_clip"] / (1 - emp["p_clip"]))

# Univariate linear and quadratic logit curves (for visualization)
m_lin = sm.Logit(y_train, sm.add_constant(train_fe["age"])).fit(disp=0)
a_c = train_fe["age"] - age_mean_tr
m_qua = sm.Logit(y_train, sm.add_constant(pd.DataFrame({"a": a_c, "a2": a_c**2}))).fit(disp=0)
grid_a = np.linspace(train_fe["age"].min(), train_fe["age"].max(), 200)
lin_y = m_lin.params["const"] + m_lin.params["age"] * grid_a
qua_y = m_qua.params["const"] + m_qua.params["a"] * (grid_a - age_mean_tr) + m_qua.params["a2"] * ((grid_a - age_mean_tr)**2)

plt.figure(figsize=(7.5, 4.8))
plt.scatter(emp["age_mid"], emp["logit"], color="black", s=55, zorder=5, label="Empirical log-odds (age quantiles)")
plt.plot(grid_a, lin_y, color="#4C72B0", lw=2, ls="--", label="Linear logit fit")
plt.plot(grid_a, qua_y, color="#C44E52", lw=2, label="Quadratic logit fit")
plt.xlabel("Age (years)"); plt.ylabel("Log-Odds of Stroke")
plt.title("Log-Odds Linearity Check & Quadratic Correction for Age")
plt.legend(); plt.tight_layout()
plt.savefig("figs/f16_age_linearity.png", dpi=300); plt.show()







### -------------STEP 12: CV + TEST COMPARISON TABLE-------------------


print("\n===== STEP 12: CV + TEST COMPARISON & FINAL ODDS RATIOS =====")

from sklearn.model_selection import cross_val_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 1) Final model (FS + quadratic age): statistical summary and VIF
fs_quad_cols = selected_cols + ["age_sq"]
fs_quad_sm = sm.Logit(y_train, sm.add_constant(X_tr_quad[fs_quad_cols])).fit(disp=0, maxiter=200)
or_final = pd.DataFrame({
    "coef": fs_quad_sm.params,
    "OR": np.exp(fs_quad_sm.params),
    "CI_lo": np.exp(fs_quad_sm.conf_int()[0]),
    "CI_hi": np.exp(fs_quad_sm.conf_int()[1]),
    "p_value": fs_quad_sm.pvalues
}).round(4)
print("\n--- Final model (FS + quadratic age): coefficients & odds ratios ---")
print(or_final.to_string())

X_fq_sc = StandardScaler().fit_transform(X_tr_quad[fs_quad_cols])
vif_fq = pd.DataFrame({
    "feature": fs_quad_cols,
    "VIF": [variance_inflation_factor(X_fq_sc, i) for i in range(len(fs_quad_cols))]
}).round(2)
print("\n--- Final Model VIF ---\n", vif_fq.to_string(index=False))

# 2) 5-fold CV AUC (mean ± SD) + test metrics for all main models (including SMOTE)
final_models = [
    ("Base LR (All, Imbalanced)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("Base LR (All, Cost-Sensitive)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("Base LR (All, SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("FS LR (Linear age, CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_df[selected_cols], X_te_df[selected_cols]),
    ("FS LR (Quadratic age, CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_quad[fs_quad_cols], X_te_quad[fs_quad_cols]),
    ("FS LR (Quadratic age, SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]), X_tr_quad[fs_quad_cols], X_te_quad[fs_quad_cols]),
    (f"PCA-{n_pca_90} LR (CS)", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca_90, random_state=SEED)), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    (f"PCA-{n_pca_90} LR (SMOTE)", ImbPipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca_90, random_state=SEED)), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("Ridge LR (L2, CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l2", C=best_reg_C["Ridge"]["clf__C"], solver="lbfgs", class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("Lasso LR (L1, CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l1", C=best_reg_C["Lasso"]["clf__C"], solver="liblinear", class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_df, X_te_df),
    ("ElasticNet LR (CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="elasticnet", C=best_reg_C["ElasticNet"]["clf__C"], l1_ratio=best_reg_C["ElasticNet"]["clf__l1_ratio"], solver="saga", class_weight="balanced", max_iter=4000, random_state=SEED))]), X_tr_df, X_te_df),
]

rows_fin = []
for name, pipe, xtr, xte in final_models:
    cv_scores = cross_val_score(pipe, xtr, y_train, cv=cv5, scoring="roc_auc", n_jobs=-1)
    r, _ = eval_model(name, pipe, xtr, xte)
    r["CV_AUC"] = f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
    rows_fin.append(r)

fin_tbl = pd.DataFrame(rows_fin)[["Model", "CV_AUC", "ROC_AUC", "Sensitivity", "Specificity", "F1", "Kappa", "TP", "FP", "FN", "TN"]]
print("\n--- FINAL MODEL COMPARISON TABLE (FOR THE REPORT) ---")
print(fin_tbl.sort_values("ROC_AUC", ascending=False).round(4).to_string(index=False))

# 3) Re-test linearity for the clean final model (sparse-cell variable removed)
clean_cols = [c for c in fs_quad_cols if c != "work_type_clean_Not_working"]
clean_lin_cols = [c for c in clean_cols if c != "age_sq"]
m_clean_lin = sm.Logit(y_train, sm.add_constant(X_tr_quad[clean_lin_cols])).fit(disp=0)
m_clean_quad = sm.Logit(y_train, sm.add_constant(X_tr_quad[clean_cols])).fit(disp=0)
lrt_clean = 2 * (m_clean_quad.llf - m_clean_lin.llf)
lrt_clean_p = stats.chi2.sf(lrt_clean, df=1)
bt_c = X_tr_df[clean_lin_cols].copy()
bt_c["age_x_ln"] = bt_c["age"] * np.log(bt_c["age"])
bt_clean_p = sm.Logit(y_train, sm.add_constant(bt_c)).fit(disp=0).pvalues["age_x_ln"]
print(f"\nClean model -> Box-Tidwell age p={bt_clean_p:.4f} | LRT(age^2) chi2={lrt_clean:.3f}, p={lrt_clean_p:.4f} "
      f"| AIC linear={m_clean_lin.aic:.2f} vs quadratic={m_clean_quad.aic:.2f}")

# 4) Figure f16 (Haldane-Anscombe continuity correction avoids zero-cell problems)
age_bins2 = pd.cut(train_fe["age"], bins=[0, 35, 45, 55, 65, 75, 83], include_lowest=True)
emp2 = train_fe.groupby(age_bins2, observed=True).agg(age_mid=("age", "median"), k=("stroke", "sum"), n=("stroke", "count"))
emp2["p_adj"] = (emp2["k"] + 0.5) / (emp2["n"] + 1.0)
emp2["logit"] = np.log(emp2["p_adj"] / (1 - emp2["p_adj"]))

plt.figure(figsize=(7.5, 4.6))
plt.scatter(emp2["age_mid"], emp2["logit"], color="black", s=60, zorder=5, label="Empirical log-odds (age groups)")
plt.plot(grid_a, lin_y, color="#4C72B0", lw=2, ls="--", label="Linear logit fit (univariate)")
plt.plot(grid_a, qua_y, color="#C44E52", lw=2, label=f"Quadratic logit fit (univariate; final-model LRT p={lrt_clean_p:.3f})")
plt.xlabel("Age (years)"); plt.ylabel("Log-Odds of Stroke")
plt.title("Log-Odds Linearity Check & Quadratic Correction for Age")
plt.legend(); plt.tight_layout()
plt.savefig("figs/f16_age_linearity_clean.png", dpi=300); plt.show()











### -----------STEP 13: ADDITIONAL CHECKS, FINAL MODEL, BOOTSTRAP CI----------------

print("\n===== STEP 13: ADDITIONAL CHECKS & FINAL TABLES =====")

from itertools import combinations
from sklearn.feature_selection import SelectFromModel

# 1) Confirmatory: Kruskal-Wallis + Bonferroni Post-Hoc (work_type & smoking_status)
print("\n--- 1) Kruskal-Wallis tests (3+ groups) ---")
for cat in ["work_type", "smoking_status"]:
    for num in ["age", "avg_glucose_level", "bmi"]:
        groups = [g[num].dropna().values for _, g in df.dropna(subset=[cat]).groupby(cat)]
        stat, pval = stats.kruskal(*groups)
        print(f"{cat:15s} ~ {num:17s} | H={stat:8.2f} | p={pval:.2e}")

print("\n--- Post-Hoc (Bonferroni Mann-Whitney): smoking_status ~ age ---")
lvls = df["smoking_status"].dropna().unique()
pairs = list(combinations(lvls, 2))
for a, b in pairs:
    ga = df.loc[df["smoking_status"] == a, "age"].dropna()
    gb = df.loc[df["smoking_status"] == b, "age"].dropna()
    p_adj = min(stats.mannwhitneyu(ga, gb).pvalue * len(pairs), 1.0)
    print(f"{a:16s} vs {b:16s} | median: {ga.median():.1f} vs {gb.median():.1f} | p_bonf={p_adj:.2e}")

# 2) Standardized coefficient table of the regularized models (for comparison with EDA)
reg_coef_models = {
    "Base_CS": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]),
    "Ridge_CS": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l2", C=best_reg_C["Ridge"]["clf__C"], solver="lbfgs", class_weight="balanced", max_iter=3000, random_state=SEED))]),
    "Lasso_CS": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="l1", C=best_reg_C["Lasso"]["clf__C"], solver="liblinear", class_weight="balanced", max_iter=3000, random_state=SEED))]),
    "ElasticNet_CS": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty="elasticnet", C=best_reg_C["ElasticNet"]["clf__C"], l1_ratio=best_reg_C["ElasticNet"]["clf__l1_ratio"], solver="saga", class_weight="balanced", max_iter=4000, random_state=SEED))]),
}
coef_dict = {}
for k, m in reg_coef_models.items():
    m.fit(X_tr_df, y_train)
    coef_dict[k] = m.named_steps["clf"].coef_.ravel()
coef_df = pd.DataFrame(coef_dict, index=X_tr_df.columns).round(4)
print("\n--- 2) Standardized coefficients: Base vs Ridge vs Lasso vs ElasticNet ---")
print(coef_df.to_string())

# 3) Leak-free (in-CV) feature selection check
in_cv_fs = Pipeline([
    ("sc", StandardScaler()),
    ("fs", SelectFromModel(LogisticRegression(penalty="l1", C=best_reg_C["Lasso"]["clf__C"], solver="liblinear", class_weight="balanced", max_iter=3000, random_state=SEED))),
    ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))
])
cv_leakfree = cross_val_score(in_cv_fs, X_tr_df, y_train, cv=cv5, scoring="roc_auc", n_jobs=-1)
r_lf, prob_lf = eval_model("In-CV L1-FS LR (CS)", in_cv_fs, X_tr_df, X_te_df)
print(f"\n--- 3) In-CV leak-free feature selection check ---")
print(f"In-CV L1-FS LR (CS) | CV AUC={cv_leakfree.mean():.4f}±{cv_leakfree.std():.4f} | Test AUC={r_lf['ROC_AUC']:.4f} | Sens={r_lf['Sensitivity']:.2f} | Spec={r_lf['Specificity']:.4f}")

# 4) Clean final model (Not_working removed — structural overlap with age / sparse cell)
clean_sm = sm.Logit(y_train, sm.add_constant(X_tr_quad[clean_cols])).fit(disp=0, maxiter=200)
print("\n--- 4) Clean final model (Not_working removed): OR & VIF table ---")
or_clean = pd.DataFrame({
    "coef": clean_sm.params,
    "OR": np.exp(clean_sm.params),
    "CI_lo": np.exp(clean_sm.conf_int()[0]),
    "CI_hi": np.exp(clean_sm.conf_int()[1]),
    "p_value": clean_sm.pvalues
}).round(4)
print(or_clean.to_string())

X_cl_sc = StandardScaler().fit_transform(X_tr_quad[clean_cols])
print("\nClean final model VIF:\n", pd.DataFrame({"feature": clean_cols, "VIF": [round(variance_inflation_factor(X_cl_sc, i), 2) for i in range(len(clean_cols))]}).to_string(index=False))

# 5) 95% bootstrap confidence intervals (B=1000) for test ROC-AUC
def boot_auc_ci(y_true, y_prob, n_boot=1000, seed=SEED):
    rng_b = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng_b.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return lo, hi

print("\n--- 5) Test ROC-AUC 95% bootstrap confidence intervals (B=1000) ---")
boot_models = final_models + [
    ("Clean FS-Quad LR (CS)", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000, random_state=SEED))]), X_tr_quad[clean_cols], X_te_quad[clean_cols]),
    ("Clean FS-Quad LR (SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]), X_tr_quad[clean_cols], X_te_quad[clean_cols]),
]
for name, pipe, xtr, xte in boot_models:
    r, pr = eval_model(name, pipe, xtr, xte)
    lo, hi = boot_auc_ci(y_test, pr)
    print(f"{name:30s} | Test AUC={r['ROC_AUC']:.4f} [{lo:.4f}, {hi:.4f}] | Sens={r['Sensitivity']:.2f} | Spec={r['Specificity']:.4f} | F1={r['F1']:.4f} | Kappa={r['Kappa']:.4f}")







### ----------STEP 14: FINAL MODEL CV, THRESHOLD SELECTION, AUC DIFFERENCE TEST, SMOTENC SENSITIVITY-------------


print("\n===== STEP 14: FINAL MODEL CV + THRESHOLD + AUC DIFFERENCE + SMOTENC =====")
from sklearn.model_selection import cross_val_predict
from imblearn.over_sampling import SMOTENC


def lr_pipe(cw=None):
    return Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(penalty=None, class_weight=cw, max_iter=3000, random_state=SEED))])


# 1) 5-fold CV AUC of the final model itself
for nm, p in [("Clean FS-Quad LR (CS)", lr_pipe("balanced")),
              ("Clean FS-Quad LR (SMOTE)", ImbPipeline([("sc", StandardScaler()), ("smote", SMOTE(random_state=SEED)),
                                                        ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]))]:
    sc_ = cross_val_score(p, X_tr_quad[clean_cols], y_train, cv=cv5, scoring="roc_auc", n_jobs=-1)
    print(f"{nm:28s} CV AUC = {sc_.mean():.4f} ± {sc_.std():.4f}")

# 2) Youden threshold chosen out-of-fold (CV) for the imbalanced model -> evaluated on test
oof = cross_val_predict(lr_pipe(None), X_tr_df, y_train, cv=cv5, method="predict_proba")[:, 1]
fpr_, tpr_, th_ = roc_curve(y_train, oof)
thr = th_[np.argmax(tpr_ - fpr_)]
p_imb = lr_pipe(None).fit(X_tr_df, y_train).predict_proba(X_te_df)[:, 1]
pred_ = (p_imb >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred_).ravel()
print(f"\nImbalanced LR + Youden threshold ({thr:.4f}) | Sens={tp/(tp+fn):.2f} | Spec={tn/(tn+fp):.4f} "
      f"| F1={f1_score(y_test, pred_):.4f} | Kappa={cohen_kappa_score(y_test, pred_):.4f}")

# 3) Final model PPV / NPV (test)
p_fin = lr_pipe("balanced").fit(X_tr_quad[clean_cols], y_train).predict_proba(X_te_quad[clean_cols])[:, 1]
pred_f = (p_fin >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred_f).ravel()
print(f"Final model (CS) PPV={tp/(tp+fp):.3f} | NPV={tn/(tn+fn):.4f} | TP={tp} FP={fp} FN={fn} TN={tn}")

# 4) Paired bootstrap: 95% CI of AUC differences (not significant if it contains 0)
p_pca = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_pca_90, random_state=SEED)),
                  ("clf", LogisticRegression(penalty=None, class_weight="balanced", max_iter=3000))]
                 ).fit(X_tr_df, y_train).predict_proba(X_te_df)[:, 1]
rng_d = np.random.default_rng(SEED)
diffs = {"Final - Base(Imbalanced)": [], "Final - PCA": []}
for _ in range(2000):
    i = rng_d.integers(0, len(y_test), len(y_test))
    if y_test[i].sum() == 0:
        continue
    a = roc_auc_score(y_test[i], p_fin[i])
    diffs["Final - Base(Imbalanced)"].append(a - roc_auc_score(y_test[i], p_imb[i]))
    diffs["Final - PCA"].append(a - roc_auc_score(y_test[i], p_pca[i]))
for k, v in diffs.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"AUC difference {k:26s}: {np.mean(v):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

# 5) SMOTENC sensitivity analysis (generates binary variables as categorical)
cat_idx = [i for i, c in enumerate(X_tr_df.columns) if X_tr_df[c].nunique() == 2]
r_nc, _ = eval_model("Base LR (All, SMOTENC)",
                     ImbPipeline([("smote", SMOTENC(categorical_features=cat_idx, random_state=SEED)),
                                  ("sc", StandardScaler()),
                                  ("clf", LogisticRegression(penalty=None, max_iter=3000, random_state=SEED))]),
                     X_tr_df, X_te_df)
print(f"SMOTENC | Test AUC={r_nc['ROC_AUC']:.4f} | Sens={r_nc['Sensitivity']:.2f} | Spec={r_nc['Specificity']:.4f} "
      f"| F1={r_nc['F1']:.4f} | Kappa={r_nc['Kappa']:.4f}")







# ============================================================
# EXTRA: Hosmer-Lemeshow goodness-of-fit + Events per variable (EPV)
# ============================================================
def hosmer_lemeshow(y_true, y_prob, g=10):
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    d["grp"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    t = d.groupby("grp").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    hl = (((t["obs"] - t["exp"]) ** 2) / (t["exp"] * (1 - t["exp"] / t["n"]))).sum()
    return hl, stats.chi2.sf(hl, g - 2)

p_hl = clean_sm.predict(sm.add_constant(X_tr_quad[clean_cols]))
hl_stat, hl_p = hosmer_lemeshow(y_train, p_hl)
print(f"\n--- Hosmer-Lemeshow (clean final model, train, 10 groups) --- "
      f"chi2(8) = {hl_stat:.2f}, p = {hl_p:.4f}")

n_events = int(np.sum(y_train))
print(f"--- Events per variable --- events = {n_events}, terms = {len(clean_cols)}, "
      f"EPV = {n_events / len(clean_cols):.1f}")
for g in (8, 12):
    s_, p_ = hosmer_lemeshow(y_train, p_hl, g)
    print(f"HL g={g}: chi2({g-2}) = {s_:.2f}, p = {p_:.4f}")
p_te = clean_sm.predict(sm.add_constant(X_te_quad[clean_cols], has_constant="add"))
s_, p_ = hosmer_lemeshow(y_test, p_te)
print(f"HL TEST: chi2(8) = {s_:.2f}, p = {p_:.4f}")
lp = np.log(p_te / (1 - p_te))
cal = sm.Logit(np.asarray(y_test), sm.add_constant(np.asarray(lp))).fit(disp=0)
print(f"Calibration slope (test) = {cal.params[1]:.3f}, mean pred = {p_te.mean():.4f}, obs rate = {np.mean(y_test):.4f}")
d = pd.DataFrame({"y": np.asarray(y_train), "p": np.asarray(p_hl)}); d["g"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False)
print(d.groupby("g").agg(obs=("y","sum"), exp=("p","sum"), n=("y","size")).round(1).to_string())









