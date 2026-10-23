"""Step 8. DMML risk groups, Kaplan-Meier and Cox analyses, survival calibration, and decision curves.

Risk-group thresholds come from TCGA-OV training data only: fold-wise training medians within TCGA-OV, and the
TCGA-OV median for the same modality combination in MSK.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.evaluate.downstream import (SurvivalCalibrator, calibration_quintiles, cox_hr, dca_binary, dca_survival,
                                      km_survival_at, logrank_p, risk_groups)
from dmml.utils import get_logger

log = get_logger()


def natural(cfg, cohort, name="dmml"):
    base = os.path.join(cfg.root, cfg.outputs, "predictions")
    if cohort == "tcga":
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(base, "tcga", name, "fold[0-9].csv")))])
    else:
        d = pd.read_csv(os.path.join(base, "external", name, f"{cohort}.csv"))
    return d[d["setting"] == "natural"].drop_duplicates("patient_id").set_index("patient_id")


def prep_covariates(df):
    d = df.copy()
    d["ca125"] = np.log(pd.to_numeric(d["ca125"], errors="coerce").where(lambda x: x > 0))
    return d


def main():
    args = parser(__doc__).parse_args()
    cfg = cfg_from(args)
    out = out_dir(cfg, "tables")
    H = cfg.evaluation.km_horizon_months
    base = os.path.join(cfg.root, cfg.outputs)
    tcga, msk, ptrc = (read_manifest(cfg, c) for c in ("tcga", "msk", "ptrc"))
    res = {}
    # ---- TCGA-OV: fold-wise training medians
    pt = natural(cfg, "tcga")
    thr = {k: pd.read_csv(os.path.join(base, "predictions", "tcga", "dmml", f"train_fold{k}.csv"))["risk"].median()
           for k in range(5)}
    t = tcga[tcga["os_valid"] & tcga["patient_id"].isin(pt.index)].copy()
    t["risk"] = pt.loc[t["patient_id"], "risk"].to_numpy()
    t["group"] = [int(r > thr[f]) for r, f in zip(t["risk"], t["fold"])]
    # ---- MSK: TCGA-OV median of the final model
    pm = natural(cfg, "msk")
    thr_ext = json.load(open(os.path.join(base, "thresholds", "dmml.json")))
    m = msk[msk["os_valid"] & msk["patient_id"].isin(pm.index)].copy()
    m["risk"] = pm.loc[m["patient_id"], "risk"].to_numpy()
    m["group"] = risk_groups(m["risk"], thr_ext["natural"])
    for name, d, adj in (("tcga", t, cfg.adjustment.tcga), ("msk", m, cfg.adjustment.msk)):
        d = prep_covariates(d)
        d["score_sd"] = (d["risk"] - d["risk"].mean()) / d["risk"].std()
        row = dict(cohort=name, n=len(d), n_high=int(d["group"].sum()),
                   logrank_p=logrank_p(d["os_months"].to_numpy(), d["os_event"].to_numpy(), d["group"].to_numpy()))
        u = cox_hr(d, "os_months", "os_event", "group")
        a = cox_hr(d, "os_months", "os_event", "group", adj)
        s = cox_hr(d, "os_months", "os_event", "score_sd", adj)
        row.update({f"hr_{k}": v for k, v in u.items()})
        row.update({f"hr_adj_{k}": v for k, v in a.items()})
        row.update({f"hr_score_adj_{k}": v for k, v in s.items()})
        pd.DataFrame([row]).to_csv(os.path.join(out, f"km_cox_{name}.csv"), index=False)
        res[name] = d
    # multivariable Cox with the continuous score for Table S3
    for name, d, adj in (("tcga", res["tcga"], cfg.adjustment.tcga), ("msk", res["msk"], cfg.adjustment.msk)):
        from lifelines import CoxPHFitter
        cols = ["score_sd"] + list(adj) + ["os_months", "os_event"]
        dd = pd.get_dummies(d[cols], columns=[c for c in adj if not pd.api.types.is_numeric_dtype(d[c])],
                            drop_first=True).dropna().astype(float)
        CoxPHFitter(penalizer=1e-4).fit(dd, "os_months", "os_event").summary.to_csv(
            os.path.join(out, f"cox_multivariable_{name}.csv"))
    # ---- survival calibration: Cox on the DMML score in TCGA-OV, applied unchanged to MSK
    cal = SurvivalCalibrator(H).fit(res["tcga"]["risk"], res["tcga"]["os_months"], res["tcga"]["os_event"])
    for name, d in res.items():
        p3 = cal.predict_event_prob(d["risk"])
        calibration_quintiles(p3, d["os_months"].to_numpy(), d["os_event"].to_numpy(), H).to_csv(
            os.path.join(out, f"calibration_{name}.csv"), index=False)
        a, b, c = cfg.evaluation.dca_thresholds
        th = np.arange(a, b + 1e-9, c)
        dca_survival(d["os_months"].to_numpy(), d["os_event"].to_numpy(), p3, th, H).to_csv(
            os.path.join(out, f"dca_os_{name}.csv"), index=False)
    # ---- platinum decision curves (predicted probability), TCGA-OV out-of-fold and PTRC
    for name, man, p in (("tcga", tcga, natural(cfg, "tcga")), ("ptrc", ptrc, natural(cfg, "ptrc"))):
        d = man[man["plat_valid"] & man["patient_id"].isin(p.index)]
        prob = 1 / (1 + np.exp(-p.loc[d["patient_id"], "plat_logit"].to_numpy()))
        a, b, c = cfg.evaluation.dca_thresholds
        dca_binary(d["plat"].to_numpy(int), prob, np.arange(a, b + 1e-9, c)).to_csv(
            os.path.join(out, f"dca_platinum_{name}.csv"), index=False)
    log.info("downstream tables written to %s", out)


if __name__ == "__main__":
    main()
