"""Normalisation and encoding of the six clinical variables.

A variable that is not recorded in a cohort stays NaN and gets the missing state of that variable.
"""
import re

import numpy as np
import pandas as pd

from ..constants import CLIN_KIND, CLIN_VARS


def norm_stage(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).upper().replace("STAGE", "").strip()
    if not s or s in ("NAN", "[NOT AVAILABLE]", "[NOT APPLICABLE]"):
        return np.nan
    if s.startswith("IV") or s == "4":
        return "IV"
    if s.startswith("III") or s == "3":
        return "III"
    if re.match(r"^(II|I|1|2)", s):
        return "I-II"
    return np.nan


def norm_grade(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).upper().strip()
    if s in ("GX", "G-X", "X", "UNKNOWN", "GRADE X"):
        return "GX"
    m = re.search(r"([1-4])", s)
    return f"G{m.group(1)}" if m else np.nan


def norm_residual(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).lower().strip()
    if s in ("", "nan"):
        return np.nan
    if s in ("0", "r0", "complete", "no gross residual", "no macroscopic disease", "optimal_complete"):
        return "complete"
    return "residual"


def norm_ecog(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return np.nan
    return "2+" if v >= 2 else str(v)


class ClinicalEncoder:
    """Fit on training patients only; maps a table to (values [N,6], observed [N,6])."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.maps = {"stage": cfg.clinical.stage_map, "grade": cfg.clinical.grade_map,
                     "residual": cfg.clinical.residual_map, "ecog": cfg.clinical.ecog_map}
        self.stats = {}

    def _raw(self, df, v):
        if v not in df:
            return pd.Series(np.nan, index=df.index)
        col = df[v]
        if v == "ca125":
            c = pd.to_numeric(col, errors="coerce")
            return np.log(c.where(c > 0))
        if v == "age":
            return pd.to_numeric(col, errors="coerce")
        return col.map(lambda z: self.maps[v].get(z, np.nan) if isinstance(z, str) else np.nan)

    def fit(self, df):
        for v in CLIN_VARS:
            raw = self._raw(df, v)
            if CLIN_KIND[v] == "cont":
                self.stats[v] = {"mean": float(raw.mean(skipna=True)) if raw.notna().any() else 0.0,
                                 "std": float(raw.std(skipna=True)) if raw.notna().sum() > 1 else 1.0}
                if not self.stats[v]["std"]:
                    self.stats[v]["std"] = 1.0
            else:
                mode = raw.mode(dropna=True)
                self.stats[v] = {"mode": float(mode.iloc[0]) if len(mode) else 0.0}
        return self

    def transform(self, df):
        vals = np.zeros((len(df), len(CLIN_VARS)), dtype=np.float32)
        obs = np.zeros_like(vals, dtype=bool)
        for j, v in enumerate(CLIN_VARS):
            raw = self._raw(df, v).to_numpy(dtype=float)
            ok = ~np.isnan(raw)
            if CLIN_KIND[v] == "cont":
                raw = (raw - self.stats[v]["mean"]) / self.stats[v]["std"]
            vals[:, j] = np.where(ok, raw, 0.0)
            obs[:, j] = ok
        return vals, obs

    def fill_values(self):
        """Training mean (0 after standardisation) or mode per variable, for the mean-imputation baseline."""
        out = np.zeros(len(CLIN_VARS), dtype=np.float32)
        for j, v in enumerate(CLIN_VARS):
            out[j] = 0.0 if CLIN_KIND[v] == "cont" else self.stats[v]["mode"]
        return out
