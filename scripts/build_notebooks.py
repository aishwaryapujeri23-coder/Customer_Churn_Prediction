"""Generate and execute the six project notebooks.   Run:  python scripts/build_notebooks.py"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = '''import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from src import config
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 160)
def md(text): display(Markdown(text))'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


M = lambda t: ("md", t)     # noqa: E731
C = lambda t: ("code", t)   # noqa: E731

# ---------------------------------------------------------------------------------------------- 01
NB01 = [
    M("# 01 - Data Understanding\nTelecom customer churn - IBM Telco dataset. This notebook only *inspects* the raw file; nothing is modified here."),
    C(SETUP),
    C("from src.data_loader import load_raw\nraw = load_raw()\nprint('Shape:', raw.shape)\nraw.head()"),
    M("## Feature descriptions"),
    C('''desc = {
 "customerID": "Unique customer identifier (identifier only - never a model feature)",
 "gender": "Female / Male", "SeniorCitizen": "1 if the customer is a senior citizen",
 "Partner": "Has a partner", "Dependents": "Has dependents", "tenure": "Months the customer has stayed",
 "PhoneService": "Has phone service", "MultipleLines": "Has multiple phone lines",
 "InternetService": "DSL / Fiber optic / No", "OnlineSecurity": "Online security add-on",
 "OnlineBackup": "Online backup add-on", "DeviceProtection": "Device protection add-on",
 "TechSupport": "Technical support add-on", "StreamingTV": "Streams TV", "StreamingMovies": "Streams movies",
 "Contract": "Month-to-month / One year / Two year", "PaperlessBilling": "Paperless billing",
 "PaymentMethod": "Payment method", "MonthlyCharges": "Current monthly charge",
 "TotalCharges": "Total charged to date", "Churn": "TARGET - customer left within the last month (Yes/No)"}
pd.DataFrame({"column": raw.columns, "dtype": raw.dtypes.astype(str).values, "description": [desc[c] for c in raw.columns]})'''),
    M("## Column validation against the expected schema"),
    C('''missing = [c for c in config.RAW_COLUMNS if c not in raw.columns]
extra = [c for c in raw.columns if c not in config.RAW_COLUMNS]
md(f"Expected columns missing from file: **{missing or 'none'}** - unexpected extra columns: **{extra or 'none'}** - order identical: **{list(raw.columns) == config.RAW_COLUMNS}**")'''),
    M("## Missing values, blank strings and duplicates\n`TotalCharges` is stored as text, so blank strings do not show up as NaN - they must be checked separately."),
    C('''blank = raw.apply(lambda s: s.astype(str).str.strip().eq("")).sum()
summary = pd.DataFrame({"NaN": raw.isna().sum(), "blank strings": blank})
display(summary[(summary > 0).any(axis=1)])
md(f"- Total NaN cells: **{int(raw.isna().sum().sum())}**\\n- Fully duplicated rows: **{int(raw.duplicated().sum())}**\\n- Duplicated customerID: **{int(raw[config.ID_COL].duplicated().sum())}**")'''),
    C('''b = raw[raw["TotalCharges"].astype(str).str.strip() == ""]
md(f"**{len(b)} blank `TotalCharges` rows.** Their tenure values: {sorted(b['tenure'].unique())}; churn labels: {b['Churn'].value_counts().to_dict()}")
b[["customerID", "tenure", "MonthlyCharges", "Contract", "TotalCharges", "Churn"]]'''),
    M("These are customers with zero tenure (not yet billed) - a structural, explainable gap rather than random missing data. They are **kept** and handled in notebook 02."),
    M("## Unique values"),
    C('''cat_cols = [c for c in raw.columns if raw[c].dtype == object or str(raw[c].dtype).startswith("str")]
rows = [{"column": c, "n_unique": raw[c].nunique(), "values": sorted(raw[c].unique())[:6] if c not in ("customerID", "TotalCharges") else "(high cardinality)"} for c in cat_cols]
pd.DataFrame(rows)'''),
    M("## Target distribution"),
    C('''vc = raw["Churn"].value_counts(); pct = raw["Churn"].value_counts(normalize=True).mul(100).round(2)
display(pd.DataFrame({"customers": vc, "percent": pct}))
ax = sns.countplot(data=raw, x="Churn", palette={"No": "#4C78A8", "Yes": "#E4572E"}); ax.set_title("Churn distribution")
md(f"The target is imbalanced: **{pct['Yes']}%** churned. Accuracy alone would be misleading (always predicting 'No' would score {pct['No']}%), so recall and PR-AUC are emphasised later.")'''),
    M("## Summary statistics"),
    C('''num = raw.copy(); num["TotalCharges"] = pd.to_numeric(num["TotalCharges"], errors="coerce")
display(num[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].describe().T)
display(raw[[c for c in cat_cols if c not in ("customerID", "TotalCharges")]].describe().T)'''),
    M("## Outlier investigation (IQR rule)\nIQR flags are informational. Tenure, monthly and total charges are bounded business quantities, so no value is removed."),
    C('''rows = []
for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
    s = num[c].dropna(); q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    rows.append({"feature": c, "min": s.min(), "max": s.max(), "IQR lower": q1 - 1.5 * i, "IQR upper": q3 + 1.5 * i,
                 "n outside": int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum())})
display(pd.DataFrame(rows))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, c in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]): sns.boxplot(x=num[c], ax=ax, color="#9ecae1")
plt.tight_layout()'''),
    M("## Data-consistency checks"),
    C('''from src.preprocessing import clean_data, consistency_report
report = consistency_report(clean_data(raw))
pd.Series(report, name="violations").to_frame()'''),
    C('''md("**Reading the table:** the only non-zero line compares `TotalCharges` with `tenure x MonthlyCharges`. That is expected, because customers can change plans over time, so it is informational and no value is altered.")'''),
]

# ---------------------------------------------------------------------------------------------- 02
NB02 = [
    M("# 02 - Data Cleaning\nReusable logic lives in `src/preprocessing.py`; this notebook demonstrates and verifies it. The raw CSV is never modified."),
    C(SETUP),
    C("import hashlib\nfrom src.data_loader import load_raw\nfrom src.preprocessing import clean_data, consistency_report, save_clean\nraw = load_raw()\nraw_hash_before = hashlib.sha256(config.RAW_DATA_PATH.read_bytes()).hexdigest()\nprint('raw sha256:', raw_hash_before[:16], '...')"),
    M("## Before cleaning"),
    C("print(raw.dtypes[['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']])\nprint('Non-numeric TotalCharges strings:', pd.to_numeric(raw['TotalCharges'], errors='coerce').isna().sum())"),
    M("## Cleaning steps\n1. Strip whitespace in text columns.\n2. Convert `TotalCharges` to numeric safely (`errors='coerce'`).\n3. Blank `TotalCharges` with `tenure == 0` -> `0.0` (no billing yet). Rows are **not** dropped.\n4. Any other missing `TotalCharges` would fall back to `tenure x MonthlyCharges` and be logged (none occur).\n5. Keep `customerID` as an identifier; keep `Churn` as Yes/No in the cleaned file (binary encoding happens in `prepare_xy`)."),
    C('''clean = clean_data(raw)
changed = raw["TotalCharges"].astype(str).str.strip().eq("")
display(pd.concat([raw.loc[changed, ["customerID", "tenure", "TotalCharges"]].rename(columns={"TotalCharges": "TotalCharges (raw)"}),
                   clean.loc[changed, ["TotalCharges"]].rename(columns={"TotalCharges": "TotalCharges (clean)"})], axis=1))
md(f"Rows before: **{len(raw)}**, after: **{len(clean)}** - nothing was dropped. Remaining NaN cells: **{int(clean.isna().sum().sum())}**.")'''),
    M("## Verification"),
    C('''checks = {
 "row count preserved": len(clean) == len(raw),
 "TotalCharges is float": pd.api.types.is_float_dtype(clean["TotalCharges"]),
 "no missing values": clean.isna().sum().sum() == 0,
 "customerID unique": clean["customerID"].is_unique,
 "no duplicated rows": not clean.duplicated().any(),
 "SeniorCitizen only 0/1": set(clean["SeniorCitizen"].unique()) <= {0, 1},
 "all categorical values valid": consistency_report(clean)["unexpected_category_values"] == 0,
}
pd.Series(checks, name="passed").to_frame()'''),
    C("pd.Series(consistency_report(clean), name='violations').to_frame()"),
    M("### Categorical consistency\n`MultipleLines = 'No phone service'` and add-ons `= 'No internet service'` are *structural* values implied by other columns. They are retained as their own category so the model sees exactly what the data records; the consistency report above confirms they are used coherently."),
    C("for c in ['MultipleLines', 'OnlineSecurity']:\n    display(pd.crosstab(clean[c], clean['PhoneService' if c == 'MultipleLines' else 'InternetService']))"),
    M("## Save cleaned data (raw stays untouched)"),
    C('''path = save_clean(clean)
raw_hash_after = hashlib.sha256(config.RAW_DATA_PATH.read_bytes()).hexdigest()
md(f"Cleaned file: `{path.relative_to(ROOT)}` - raw file unchanged: **{raw_hash_before == raw_hash_after}**")'''),
]

# ---------------------------------------------------------------------------------------------- 03
NB03 = [
    M("# 03 - Exploratory Data Analysis\nAll statements below describe **associations in historical data**. None of them proves that a feature *causes* churn."),
    C(SETUP),
    C('''from src.data_loader import load_clean
from src.stats_tests import chi_square_test, cramers_v_label, numeric_group_comparison, churn_rate_by
from src.feature_engineering import TENURE_BINS, TENURE_LABELS
df = load_clean()
df["tenure_group"] = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS).astype(str)
PAL = {"No": "#4C78A8", "Yes": "#E4572E"}
overall = (df.Churn == "Yes").mean() * 100
md(f"Customers: **{len(df):,}** - overall churn rate: **{overall:.2f}%**")'''),
    M("## Distributions (visualisations 1-8)"),
    C('''fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (col, title) in zip(axes.ravel(), [("Churn", "1. Churn distribution"), ("gender", "2. Gender distribution"),
                                           ("SeniorCitizen", "3. Senior citizen distribution"), ("Contract", "4. Contract distribution")]):
    order = df[col].value_counts().index
    sns.countplot(data=df, x=col, order=order, ax=ax, color="#4C78A8"); ax.set_title(title)
    for p in ax.patches: ax.annotate(f"{p.get_height()/len(df):.1%}", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
plt.tight_layout()'''),
    C('''fig, axes = plt.subplots(2, 2, figsize=(11, 8))
sns.countplot(data=df, x="InternetService", ax=axes[0,0], color="#4C78A8"); axes[0,0].set_title("5. Internet service distribution")
sns.histplot(df.tenure, bins=36, ax=axes[0,1], color="#4C78A8"); axes[0,1].set_title("6. Tenure distribution")
sns.histplot(df.MonthlyCharges, bins=40, kde=True, ax=axes[1,0], color="#4C78A8"); axes[1,0].set_title("7. Monthly charges distribution")
sns.histplot(df.TotalCharges, bins=40, kde=True, ax=axes[1,1], color="#4C78A8"); axes[1,1].set_title("8. Total charges distribution")
plt.tight_layout()
md(f"`TotalCharges` is right-skewed (median {df.TotalCharges.median():.0f}, mean {df.TotalCharges.mean():.0f}), consistent with it being roughly tenure x monthly charge. Tenure has a pile-up at both the short and long ends.")'''),
    M("## Churn versus key features (visualisations 9-15)"),
    C('''def churn_bar(ax, col, title, order=None):
    t = churn_rate_by(df, col)
    if order: t = t.set_index(col).loc[order].reset_index()
    sns.barplot(data=t, x=col, y="churn_rate_pct", ax=ax, color="#E4572E"); ax.axhline(overall, ls="--", c="k", lw=1)
    ax.set_title(title); ax.set_ylabel("Churn rate (%)"); ax.tick_params(axis="x", rotation=15)
    for p in ax.patches: ax.annotate(f"{p.get_height():.1f}", (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
churn_bar(axes[0,0], "Contract", "9. Churn vs Contract (dashed = overall rate)")
churn_bar(axes[0,1], "tenure_group", "10a. Churn vs Tenure group", TENURE_LABELS)
churn_bar(axes[1,0], "InternetService", "12. Churn vs InternetService")
churn_bar(axes[1,1], "PaymentMethod", "13. Churn vs PaymentMethod")
plt.tight_layout()'''),
    C('''fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, palette=PAL, ax=axes[0]); axes[0].set_title("10b. Churn vs Tenure (density)")
sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False, palette=PAL, ax=axes[1]); axes[1].set_title("11a. Churn vs MonthlyCharges (density)")
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette=PAL, ax=axes[2]); axes[2].set_title("11b. MonthlyCharges by Churn")
plt.tight_layout()'''),
    C('''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
churn_bar(axes[0], "TechSupport", "14. Churn vs TechSupport")
churn_bar(axes[1], "OnlineSecurity", "15. Churn vs OnlineSecurity")
plt.tight_layout()'''),
    M("## Statistical tests\n**Chi-square test of independence** for each categorical feature with Cramer's V as effect size, and **Mann-Whitney U / Welch t-test** for numeric features with Cohen's d and rank-biserial correlation. With this many tests, p-values are also Bonferroni-adjusted; with n = 7,043 almost any difference is 'significant', so **effect sizes matter more than p-values**."),
    C('''cats = config.RAW_CATEGORICAL + ["SeniorCitizen", "tenure_group"]
chi = pd.DataFrame([chi_square_test(df, c) for c in cats]).sort_values("cramers_v", ascending=False)
chi["p_bonferroni"] = (chi["p_value"] * len(chi)).clip(upper=1)
chi["effect"] = chi["cramers_v"].map(cramers_v_label)
chi.style.format({"chi2": "{:.1f}", "p_value": "{:.2e}", "p_bonferroni": "{:.2e}", "cramers_v": "{:.3f}"})'''),
    C('''numeric = pd.DataFrame([numeric_group_comparison(df, c) for c in ["tenure", "MonthlyCharges", "TotalCharges"]])
numeric.style.format({c: "{:.3f}" for c in numeric.columns if c != "feature"})'''),
    M("## Correlation analysis (visualisation 16)"),
    C('''d = df.copy(); d["Churn_bin"] = (d.Churn == "Yes").astype(int)
d["has_internet"] = (d.InternetService != "No").astype(int); d["is_month_to_month"] = (d.Contract == "Month-to-month").astype(int)
corr = d[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "has_internet", "is_month_to_month", "Churn_bin"]].corr(method="spearman")
plt.figure(figsize=(7, 5.5)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1); plt.title("16. Spearman correlation")
md(f"Spearman correlations with churn: tenure **{corr.loc['tenure','Churn_bin']:.2f}**, monthly charges **{corr.loc['MonthlyCharges','Churn_bin']:.2f}**, month-to-month contract **{corr.loc['is_month_to_month','Churn_bin']:.2f}**. "
   f"`tenure` and `TotalCharges` are strongly related to each other (**{corr.loc['tenure','TotalCharges']:.2f}**), so they carry overlapping information - relevant for linear models.")'''),
    M("## Findings in business language\nGenerated from the results above (no numbers typed by hand). Remember: association, not causation."),
    C('''top = chi.head(6)
lines = []
for _, r in top.iterrows():
    t = churn_rate_by(df, r.feature).sort_values("churn_rate_pct")
    hi, lo = t.iloc[-1], t.iloc[0]
    lines.append(f"- **{r.feature}** (Cramer's V = {r.cramers_v:.2f}, {r.effect} effect): churn is {hi.churn_rate_pct:.1f}% for *{hi.iloc[0]}* versus {lo.churn_rate_pct:.1f}% for *{lo.iloc[0]}* (overall {overall:.1f}%).")
g = chi[chi.feature == "gender"].iloc[0]; s = chi[chi.feature == "PhoneService"].iloc[0]
lines.append(f"- **gender** shows a {g.effect} association (V = {g.cramers_v:.3f}, p = {g.p_value:.2f}); **PhoneService** is {s.effect} (V = {s.cramers_v:.3f}).")
n = numeric.set_index("feature")
lines.append(f"- Churned customers have a median tenure of **{n.loc['tenure','median_churned']:.0f}** months versus **{n.loc['tenure','median_retained']:.0f}** for retained ones (Cohen's d = {n.loc['tenure','cohens_d']:.2f}).")
lines.append(f"- Median monthly charges: **${n.loc['MonthlyCharges','median_churned']:.2f}** (churned) versus **${n.loc['MonthlyCharges','median_retained']:.2f}** (retained).")
md("\\n".join(lines))'''),
    M("### Caveats\n- Groups differ in many ways at once (e.g. fiber customers also pay more), so single-feature rates are confounded; the multivariate models later partly address this but still do not establish causes.\n- The data is a single snapshot with a churn label, not a time series."),
]

# ---------------------------------------------------------------------------------------------- 04
NB04 = [
    M("# 04 - Feature Engineering\nEngineering functions live in `src/feature_engineering.py`. They are stateless row-wise transformations (no statistics learned from data), so they cannot leak test information. Scaling and encoding are fitted **inside the Pipeline on training data only**."),
    C(SETUP),
    C('''from src.data_loader import load_clean, load_split
from src.feature_engineering import (add_engineered_features, build_pipeline, build_preprocessor, transform_features,
                                     ENGINEERED_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES)
from src.preprocessing import prepare_xy
from sklearn.linear_model import LogisticRegression
train_df, test_df = load_split()
X_train, y_train = prepare_xy(train_df); X_test, y_test = prepare_xy(test_df)
print("train", X_train.shape, "test", X_test.shape, "- identical stratified split is shared by all four models")
print("churn rate train/test:", round(y_train.mean(), 4), round(y_test.mean(), 4))'''),
    M("## Engineered features\n| feature | definition |\n|---|---|\n| `tenure_group` | 0-12, 13-24, 25-48, 49+ months |\n| `num_services` | phone + internet + number of add-on services (0-8) |\n| `has_internet` | any internet service |\n| `has_multiple_lines` | MultipleLines = Yes |\n| `is_autopay` | payment method is automatic (bank transfer / credit card) |"),
    C('''eng = add_engineered_features(X_train)
display(eng[ENGINEERED_FEATURES + ["tenure", "InternetService", "PaymentMethod"]].head(8))'''),
    C('''e = eng.assign(Churn=y_train.values)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, col in zip(axes, ["tenure_group", "num_services", "is_autopay"]):
    t = e.groupby(col)["Churn"].agg(["mean", "size"]).reset_index()
    sns.barplot(data=t, x=col, y="mean", ax=ax, color="#E4572E", order=sorted(t[col].unique(), key=str)); ax.set_ylabel("Churn rate"); ax.set_title(f"Churn rate by {col} (train only)")
plt.tight_layout()
md("Engineered features are computed from the same row's raw fields only - the target is never used.")'''),
    M("## Preprocessing design (ColumnTransformer)"),
    C('''pd.DataFrame({"group": ["numeric -> StandardScaler", "categorical -> OneHotEncoder(handle_unknown='ignore', drop='if_binary')", "binary flags -> passthrough"],
              "columns": [NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES]})'''),
    C('''pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
Xt = transform_features(pipe, X_train)
print("Transformed training matrix:", Xt.shape); print(list(Xt.columns))'''),
    M("## Leakage and consistency checks"),
    C('''scaler = pipe.named_steps["preprocess"].named_transformers_["num"]
full_mean = pd.concat([X_train, X_test])["tenure"].mean()
checks = {
 "scaler mean(tenure) == TRAIN mean": bool(np.isclose(scaler.mean_[0], X_train["tenure"].mean())),
 "scaler mean(tenure) != train+test mean": bool(not np.isclose(scaler.mean_[0], full_mean)),
 "customerID not a feature": config.ID_COL not in X_train.columns,
 "target not a feature": config.TARGET not in X_train.columns,
 "test features have identical names/order": list(transform_features(pipe, X_test).columns) == list(Xt.columns),
}
pd.Series(checks, name="passed").to_frame()'''),
    C('''shuffled = X_test[list(reversed(X_test.columns))]
same = np.allclose(pipe.predict_proba(X_test)[:, 1], pipe.predict_proba(shuffled)[:, 1])
md(f"Predictions are identical when the input columns arrive in a different order: **{same}** (ColumnTransformer selects columns by name).")'''),
]

# ---------------------------------------------------------------------------------------------- 05
NB05 = [
    M("# 05 - Model Training\nExactly **four** primary classifiers are trained by `python -m src.train` on one shared stratified 80/20 split (`random_state=42`):\n\n1. Logistic Regression (baseline)\n2. Decision Tree\n3. Random Forest\n4. XGBoost\n\nHyper-parameters are tuned with `RandomizedSearchCV` using `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`, scored by **PR-AUC** on the **training split only**. The test split is not used for tuning or threshold selection. Per-model thresholds maximize F1 on averaged repeated out-of-fold training probabilities. XGBoost early stopping uses an inner holdout drawn from each training fold only, and preprocessing is fitted without that holdout.\n\nThe notebook inspects the artefacts produced by the training script. Set `RETRAIN = True` to re-run it (the expanded search can take longer on CPU; results will be overwritten)."),
    C(SETUP),
    C('''RETRAIN = False
if RETRAIN:
    from src.train import train_all
    train_all()
summary = json.loads(config.TRAINING_SUMMARY_PATH.read_text())
md(f"Trained with scikit-learn {summary['environment']['scikit_learn']}, XGBoost {summary['environment']['xgboost']}, Python {summary['environment']['python']}. Train rows: **{summary['n_train']:,}**, test rows (held out): **{summary['n_test']:,}**.")'''),
    M("## Search spaces"),
    C('''from src.train import get_estimator_and_space
from src.data_loader import load_split
from src.preprocessing import prepare_xy
_, y_tr = prepare_xy(load_split()[0])
rows = []
for n in config.MODEL_NAMES:
    est, space = get_estimator_and_space(n, y_tr)
    rows.append({"model": config.DISPLAY_NAMES[n], "n_iter": config.SEARCH_ITERATIONS[n],
                 "search space": str({k: (v if isinstance(v, list) else f"{type(v.dist).__name__}{v.args}") for k, v in space.items()})})
pd.DataFrame(rows).style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"})'''),
    M("## Selected hyper-parameters"),
    C('''pd.DataFrame({config.DISPLAY_NAMES[n]: pd.Series({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m["best_params"].items()}) for n, m in summary["models"].items()}).fillna("-")'''),
    M("## Cross-validation results (training folds only)\nThese repeated out-of-fold scores come from re-running CV with the chosen parameters. Because the same folds also guided the search, they are slightly optimistic; the held-out test set (notebook 06) is the unbiased check."),
    C('''rows = []
for n, m in summary["models"].items():
    r = {"model": m["display_name"]}
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        r[k] = f"{m['cv'][k]['mean']:.3f} ± {m['cv'][k]['std']:.3f}"
    r["OOF F1 threshold"] = round(m["threshold"], 4)
    r["tuning+CV time (s)"] = round(m["training_time_seconds"], 1); r["final fit (s)"] = round(m["final_fit_time_seconds"], 1)
    rows.append(r)
pd.DataFrame(rows).set_index("model")'''),
    C('''fig, axes = plt.subplots(1, 2, figsize=(11, 4))
names = [m["display_name"] for m in summary["models"].values()]
for ax, k in zip(axes, ["pr_auc", "recall"]):
    ax.bar(names, [m["cv"][k]["mean"] for m in summary["models"].values()], yerr=[m["cv"][k]["std"] for m in summary["models"].values()], capsize=4, color="#4C78A8")
    ax.set_title(f"CV {k}"); ax.tick_params(axis="x", rotation=20); ax.set_ylim(0, 1)
plt.tight_layout()'''),
    C('''from src.train import load_model
for n in config.MODEL_NAMES:
    p = config.MODELS_DIR / f"{n}.joblib"
    print(f"{n:22s} {p.stat().st_size/1024:8.0f} KB  steps: {[s for s, _ in load_model(n).steps]}")
md("Each saved file is a complete pipeline. XGBoost keeps preprocessing inside its estimator so the early-stopping validation holdout is not used to fit preprocessing.")'''),
    M("**Imbalance handling.** `class_weight` (sklearn models) and `scale_pos_weight` (XGBoost) are part of the search space, so the search itself decides whether re-weighting the minority class helps PR-AUC. Weighting generally trades precision for recall - compare the chosen values above with the test metrics in notebook 06."),
]

# ---------------------------------------------------------------------------------------------- 06
NB06 = [
    M("# 06 - Model Evaluation\nAll four models are evaluated once on the untouched test split. Metrics come from `reports/metrics.json` written by `python -m src.evaluate` (nothing is typed by hand). Train, repeated-CV and test metrics are compared; per-model decision thresholds are fixed from training-only repeated out-of-fold predictions. Test labels are used only for the final report, not tuning, threshold selection or model selection."),
    C(SETUP),
    C('''RERUN = False
if RERUN:
    from src.evaluate import evaluate_all
    evaluate_all()
from src.evaluate import load_metrics, comparison_table
metrics = load_metrics()
md(f"Train rows: **{metrics['n_train']:,}** - test rows: **{metrics['n_test']:,}** - test churn rate: **{metrics['test_churn_rate']:.1%}** - CV: **{metrics['cv_protocol']['splitter']} ({metrics['cv_protocol']['n_splits']}x{metrics['cv_protocol']['n_repeats']})")
comparison_table(metrics).set_index("model")'''),
    M("## ROC and Precision-Recall curves"),
    C('''from IPython.display import Image
display(Image(filename=str(config.FIGURES_DIR / "roc_comparison.png"), width=520)); display(Image(filename=str(config.FIGURES_DIR / "pr_comparison.png"), width=520))'''),
    M("## Confusion matrices and classification reports"),
    C('''display(Image(filename=str(config.FIGURES_DIR / "confusion_matrices.png")))
for n, m in metrics["models"].items():
    print(f"--- {m['display_name']} ---")
    print(pd.DataFrame(m["classification_report"]).T.round(3).to_string())'''),
    M("## Cross-validation comparison, learning curves and training time"),
    C('''display(Image(filename=str(config.FIGURES_DIR / "cv_comparison.png"))); display(Image(filename=str(config.FIGURES_DIR / "learning_curve_comparison.png"), width=620)); display(Image(filename=str(config.FIGURES_DIR / "training_time.png"), width=420))'''),
    M("## Final model selection\nRule (defined in `src.evaluate.select_model` **before** looking at test results and using training-set CV only): keep the models whose CV PR-AUC is within 0.005 of the best, then choose the one with the highest CV recall."),
    C('''sel = metrics["selected_model"]
md(f"**Selected model: {config.DISPLAY_NAMES[sel]}.**\\n\\n{metrics['selection_reason']}")
t = pd.DataFrame({m["display_name"]: m["test"] for m in metrics["models"].values()}).T[["recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy"]]
best_pr = t["pr_auc"].idxmax(); best_rec = t["recall"].idxmax(); best_prec = t["precision"].idxmax()
md(f"On the test set: highest recall **{best_rec}** ({t.loc[best_rec,'recall']:.3f}), highest PR-AUC **{best_pr}** ({t.loc[best_pr,'pr_auc']:.3f}), highest precision **{best_prec}** ({t.loc[best_prec,'precision']:.3f}).")'''),
    C('''best_pr = t["pr_auc"].idxmax()
best_recall = t["recall"].idxmax()
best_precision = t["precision"].idxmax()
md(f"Test-set leaders: PR-AUC **{best_pr}** ({t.loc[best_pr, 'pr_auc']:.3f}), "
   f"recall **{best_recall}** ({t.loc[best_recall, 'recall']:.3f}), "
   f"precision **{best_precision}** ({t.loc[best_precision, 'precision']:.3f}). "
   "These are descriptive final-test results only and do not determine the selected model.")'''),
    M("## Operating-point analysis (out-of-fold, training data only)\nTo see how precision and recall move with the decision threshold **without using the test set**, use the persisted repeated out-of-fold training predictions that selected the deployed model threshold."),
    C('''from sklearn.metrics import precision_score, recall_score, f1_score
oof_frame = pd.read_csv(config.REPORTS_DIR / "oof_training_predictions.csv")
y_tr = oof_frame["actual_churn"]
oof = oof_frame[f"{sel}_probability"]
rows = [{"threshold": th, "precision": precision_score(y_tr, oof >= th, zero_division=0), "recall": recall_score(y_tr, oof >= th, zero_division=0), "f1": f1_score(y_tr, oof >= th, zero_division=0), "flagged %": (oof >= th).mean() * 100} for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]]
pd.DataFrame(rows).round(3).set_index("threshold")'''),
    M("## SHAP (selected model)\nGenerated by `src/explainability.py` on a test sample. SHAP values explain the model's behaviour; they do not demonstrate causal effects."),
    C('''info = json.loads((config.REPORTS_DIR / "shap_info.json").read_text())
md(f"Model explained: **{config.DISPLAY_NAMES[info['model']]}** - unit: {info['unit']} - {info['n_samples']} test customers.")
display(Image(filename=str(config.FIGURES_DIR / "shap_bar.png"), width=560)); display(Image(filename=str(config.FIGURES_DIR / "shap_summary.png"), width=600))'''),
    M("## Limitations\n- One random train/test split: test metrics carry sampling uncertainty (n = 1,409, about 370 churners).\n- Snapshot data with no timestamps: results show historical **classification** performance, not validated prediction of future churn.\n- F1-maximizing thresholds reflect a generic statistical objective, not validated business costs; risk bands remain operational defaults."),
]


def build_and_run(execute: bool = True) -> None:
    NB_DIR.mkdir(exist_ok=True)
    books = {"01_data_understanding": NB01, "02_data_cleaning": NB02, "03_exploratory_data_analysis": NB03,
             "04_feature_engineering": NB04, "05_model_training": NB05, "06_model_evaluation": NB06}
    for name, cells in books.items():
        n = nb(cells)
        if execute:
            NotebookClient(n, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(n, NB_DIR / f"{name}.ipynb")
        errs = [o for c in n.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
        print(f"{name}: OK, {len(n.cells)} cells, errors={len(errs)}", flush=True)


if __name__ == "__main__":
    build_and_run(execute="--no-execute" not in sys.argv)
