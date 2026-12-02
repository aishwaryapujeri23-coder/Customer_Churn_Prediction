"""Statistical helpers for the EDA (chi-square, Cramer's V, Mann-Whitney, effect sizes)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def chi_square_test(df: pd.DataFrame, feature: str, target: str = config.TARGET) -> dict:
    """Chi-square test of independence with Cramer's V effect size."""
    table = pd.crosstab(df[feature], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")
    return {"feature": feature, "chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": v}


def cramers_v_label(v: float) -> str:
    """Conventional (Cohen-style) wording for Cramer's V with 1 df; a rule of thumb only."""
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


def numeric_group_comparison(df: pd.DataFrame, feature: str, target: str = config.TARGET) -> dict:
    """Churned vs retained: medians, Mann-Whitney U, Welch t-test, Cohen's d, rank-biserial r."""
    a = df.loc[df[target] == "Yes", feature].to_numpy(float)
    b = df.loc[df[target] == "No", feature].to_numpy(float)
    u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
    t, p_t = stats.ttest_ind(a, b, equal_var=False)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return {
        "feature": feature, "median_churned": float(np.median(a)), "median_retained": float(np.median(b)),
        "mean_churned": float(a.mean()), "mean_retained": float(b.mean()),
        "mannwhitney_u": float(u), "p_value_mannwhitney": float(p_u), "p_value_welch": float(p_t),
        "cohens_d": float((a.mean() - b.mean()) / pooled),
        "rank_biserial": float(2 * u / (len(a) * len(b)) - 1),
    }


def churn_rate_by(df: pd.DataFrame, feature: str, target: str = config.TARGET) -> pd.DataFrame:
    """Churn rate (%) and customer count for each level of a categorical feature."""
    g = df.groupby(feature)[target].agg(customers="size", churned=lambda s: (s == "Yes").sum())
    g["churn_rate_pct"] = (100 * g["churned"] / g["customers"]).round(2)
    return g.reset_index()
