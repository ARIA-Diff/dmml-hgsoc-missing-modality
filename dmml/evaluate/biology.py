"""Biological correlates: Spearman associations (Python) and inputs for the R analyses (limma, GSEA, ESTIMATE, CIBERSORT)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def spearman_table(df, score_cols, var_cols):
    rows = []
    for s in score_cols:
        for v in var_cols:
            d = df[[s, v]].dropna()
            if len(d) < 5:
                continue
            r, p = spearmanr(d[s], d[v])
            rows.append({"score": s, "variable": v, "n": len(d), "rho": float(r), "p": float(p)})
    return pd.DataFrame(rows)


def merge_biology(scores, til, hrd, estimate, cibersort):
    """scores: patient_id, dmml_os_risk, dmml_plat_logit, attention summaries.
    til: patient_id, til_fraction; hrd: patient_id, hrd_score; estimate: patient_id, stromal_score, immune_score;
    cibersort: patient_id, cd8_t_cells."""
    df = scores
    for t in (til, hrd, estimate, cibersort):
        df = df.merge(t, on="patient_id", how="left")
    return df


def risk_group_table(scores, thresholds_by_fold=None, fold_col="fold", score_col="dmml_os_risk"):
    """Risk groups by the fold-wise training median of the score; input to limma."""
    out = scores[["patient_id", fold_col, score_col]].copy()
    if thresholds_by_fold is None:
        out["group"] = np.where(out[score_col] > out[score_col].median(), "high", "low")
    else:
        out["group"] = np.where(out[score_col] > out[fold_col].map(thresholds_by_fold), "high", "low")
    return out
