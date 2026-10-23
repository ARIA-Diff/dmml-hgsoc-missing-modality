"""Step 7. Benchmark tables: OS C-index and platinum AUC with bootstrap CIs and paired tests against DMML.

Settings: natural availability, the seven modality combinations (complete-modality subsets of TCGA-OV and MSK), and
random masking (mean and SD over draws; bootstrap on predictions pooled over draws).
TCGA-OV: pooled out-of-fold predictions, 2,000 bootstrap resamples of tissue source sites.
MSK and PTRC: 2,000 patient-level bootstrap resamples.
"""
import glob
import os

import numpy as np
import pandas as pd

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.constants import ALL_METHODS, COMBO_NAMES, COMBOS, SINGLE_MODALITY
from dmml.evaluate import bootstrap as bs
from dmml.evaluate.metrics import (auc, calibration_slope_intercept, delong_test, harrell_c, sens_spec, td_auc,
                                   youden_threshold)
from dmml.evaluate.settings import availability
from dmml.utils import get_logger

log = get_logger()
MODALITY_COL = {"W": 0, "T": 1, "C": 2}


def load_preds(cfg, name, cohort):
    base = os.path.join(cfg.root, cfg.outputs, "predictions")
    if cohort == "tcga":
        fs = sorted(glob.glob(os.path.join(base, "tcga", name, "fold[0-9].csv")))
    else:
        fs = [os.path.join(base, "external", name, f"{cohort}.csv")]
    fs = [f for f in fs if os.path.exists(f)]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


class Evaluator:
    def __init__(self, cfg, cohort, man):
        self.cfg, self.cohort = cfg, cohort
        self.man = man.set_index("patient_id")
        self.av = pd.DataFrame(availability(man, cfg), index=man["patient_id"], columns=list("WTC"))
        self.cache = {}

    def idxs(self, ids):
        key = hash(tuple(ids))
        if key not in self.cache:
            n_boot, seed = self.cfg.evaluation.n_boot, self.cfg.seed
            if self.cohort == "tcga":
                self.cache[key] = bs.cluster_indices(self.man.loc[list(ids), "site"].to_numpy(), n_boot, seed)
            else:
                self.cache[key] = bs.patient_indices(len(ids), n_boot, seed)
        return self.cache[key]

    def subset_for(self, name, setting, ids):
        """Single-modality models are evaluated only where their modality is present; CT alone in the complete subset."""
        if name not in SINGLE_MODALITY or not setting == "natural":
            return ids
        m = SINGLE_MODALITY[name]
        if m == "T":
            return [i for i in ids if self.av.loc[i].min() > 0]
        return [i for i in ids if self.av.loc[i, m] > 0]


def os_arrays(ev, pred, ids, setting):
    p = pred[(pred["setting"] == setting)].drop_duplicates("patient_id").set_index("patient_id")
    ids = [i for i in ids if i in p.index and np.isfinite(p.loc[i, "risk"])]
    m = ev.man.loc[ids]
    return ids, m["os_months"].to_numpy(float), m["os_event"].to_numpy(float), p.loc[ids, "risk"].to_numpy(float)


def os_table(cfg, cohort, preds, ev, settings, os_ids):
    rows = []
    for setting in settings:
        base = preds["dmml"]
        for name, pred in preds.items():
            ids0 = ev.subset_for(name, setting, os_ids if not setting.startswith("combo") else ev_complete(ev, os_ids))
            ids, t, e, r = os_arrays(ev, pred, ids0, setting)
            if len(ids) < 10:
                continue
            ix = ev.idxs(ids)
            c, lo, hi = bs.point_and_ci(lambda i: harrell_c(t[i], e[i], r[i]), len(ids), ix, cfg.evaluation.alpha)
            row = dict(cohort=cohort, setting=setting, method=name, n=len(ids), c=c, lo=lo, hi=hi, delta=np.nan, p=np.nan)
            if name != "dmml":
                ids_d, td, ed, rd = os_arrays(ev, base, ids, setting)
                if ids_d == ids:
                    d, _, _, p = bs.paired_difference(lambda i: harrell_c(t[i], e[i], r[i]),
                                                      lambda i: harrell_c(td[i], ed[i], rd[i]), len(ids), ix)
                    row.update(delta=d, p=p)
            rows.append(row)
    return pd.DataFrame(rows)


def ev_complete(ev, ids):
    return [i for i in ids if ev.av.loc[i].min() > 0]


def combo_table(cfg, cohort, preds, ev, os_ids):
    df = os_table(cfg, cohort, preds, ev, [f"combo:{COMBO_NAMES[c]}" for c in COMBOS], os_ids)
    mean = (df[~df["method"].isin(SINGLE_MODALITY)].groupby("method")["c"].mean()
            .rename("mean_over_combinations").reset_index())          # multimodal models only
    return df, mean


def masked_table(cfg, cohort, preds, ev, os_ids):
    """Mean and SD of the C-index over draws; loss relative to the full-input combination; pooled bootstrap p."""
    rows = []
    ids_all = ev_complete(ev, os_ids)
    for name, pred in preds.items():
        full_ids, t, e, r = os_arrays(ev, pred, ids_all, "combo:W+T+C")
        c_full = harrell_c(t, e, r) if len(full_ids) else np.nan
        for rate in cfg.evaluation.masking.rates:
            draws = sorted({s for s in pred["setting"].unique() if s.startswith(f"mask:{rate}:")},
                           key=lambda s: int(s.split(":")[2]))
            cs, pooled = [], []
            for s in draws:
                ids, t, e, r = os_arrays(ev, pred, ids_all, s)
                if len(ids) == len(ids_all):
                    cs.append(harrell_c(t, e, r))
                    pooled.append((t, e, r))
            if not cs:
                continue
            rows.append(dict(cohort=cohort, method=name, rate=rate, n=len(ids_all), mean_c=np.nanmean(cs),
                             sd_c=np.nanstd(cs, ddof=1), c_full=c_full, loss=c_full - np.nanmean(cs),
                             n_draws=len(cs)))
    df = pd.DataFrame(rows)
    return df


def masked_pvalues(cfg, cohort, preds, ev, os_ids):
    """Paired bootstrap on predictions pooled over draws (patients resampled, all their draws kept)."""
    rows = []
    ids = ev_complete(ev, os_ids)
    ix = ev.idxs(ids)
    for rate in cfg.evaluation.masking.rates:
        def pooled(pred):
            T, E, R = [], [], []
            for s in sorted(s for s in pred["setting"].unique() if s.startswith(f"mask:{rate}:")):
                i, t, e, r = os_arrays(ev, pred, ids, s)
                if len(i) != len(ids):
                    return None
                T.append(t), E.append(e), R.append(r)
            return np.stack(T), np.stack(E), np.stack(R)
        base = pooled(preds["dmml"])
        for name, pred in preds.items():
            if name == "dmml" or name in SINGLE_MODALITY:
                continue
            p = pooled(pred)
            if p is None or base is None:
                continue
            f = lambda arr: (lambda i: harrell_c(arr[0][:, i].ravel(), arr[1][:, i].ravel(), arr[2][:, i].ravel()))
            d, lo, hi, pv = bs.paired_difference(f(p), f(base), len(ids), ix)
            rows.append(dict(cohort=cohort, method=name, rate=rate, delta_vs_dmml=d, lo=lo, hi=hi, p=pv))
    return pd.DataFrame(rows)


def platinum_tables(cfg, preds, tcga_ev, ptrc_ev, tcga_pl, ptrc_pl):
    rows, extra = [], []
    for cohort, ev, pl in (("tcga", tcga_ev, tcga_pl), ("ptrc", ptrc_ev, ptrc_pl)):
        base = preds[cohort]["dmml"]
        b = base[base["setting"] == "natural"].drop_duplicates("patient_id").set_index("patient_id")
        for name, pred in preds[cohort].items():
            p = pred[pred["setting"] == "natural"].drop_duplicates("patient_id").set_index("patient_id")
            ids = [i for i in pl if i in p.index and np.isfinite(p.loc[i, "plat_logit"])]
            if name in SINGLE_MODALITY and name == "ct_mil":
                continue                                           # no CT alone model for platinum in PTRC
            if len(ids) < 10:
                continue
            y = ev.man.loc[ids, "plat"].to_numpy(int)
            s = p.loc[ids, "plat_logit"].to_numpy(float)
            ix = ev.idxs(ids)
            a, lo, hi = bs.point_and_ci(lambda i: auc(y[i], s[i]), len(ids), ix, cfg.evaluation.alpha)
            row = dict(cohort=cohort, method=name, n=len(ids), auc=a, lo=lo, hi=hi, p_delong=np.nan)
            if name != "dmml":
                sd = b.loc[ids, "plat_logit"].to_numpy(float)
                row["p_delong"] = delong_test(y, s, sd)[2]
            rows.append(row)
    # DMML details: Youden threshold from TCGA-OV, sensitivity/specificity, calibration, per-center AUC in PTRC
    td = preds["tcga"]["dmml"].query("setting == 'natural'").drop_duplicates("patient_id").set_index("patient_id")
    ids = [i for i in tcga_pl if i in td.index]
    y_t = tcga_ev.man.loc[ids, "plat"].to_numpy(int)
    thr = youden_threshold(y_t, td.loc[ids, "plat_logit"].to_numpy(float))
    pd_ = preds["ptrc"]["dmml"].query("setting == 'natural'").drop_duplicates("patient_id").set_index("patient_id")
    ids_p = [i for i in ptrc_pl if i in pd_.index]
    y_p = ptrc_ev.man.loc[ids_p, "plat"].to_numpy(int)
    s_p = pd_.loc[ids_p, "plat_logit"].to_numpy(float)
    sens, spec = sens_spec(y_p, s_p, thr)
    slope, icpt = calibration_slope_intercept(y_p, s_p)
    extra.append(dict(threshold_tcga_youden=thr, ptrc_sensitivity=sens, ptrc_specificity=spec,
                      ptrc_cal_slope=slope, ptrc_cal_intercept=icpt))
    centers = ptrc_ev.man.loc[ids_p, "site"].to_numpy()
    cen = pd.DataFrame([dict(center=c, n=int((centers == c).sum()), auc=auc(y_p[centers == c], s_p[centers == c]))
                        for c in np.unique(centers)])
    return pd.DataFrame(rows), pd.DataFrame(extra), cen


def main():
    p = parser(__doc__)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    args = p.parse_args()
    cfg = cfg_from(args)
    out = out_dir(cfg, "tables")
    man = {c: read_manifest(cfg, c) for c in ("tcga", "msk", "ptrc")}
    ev = {c: Evaluator(cfg, c, man[c]) for c in man}
    os_ids = {c: man[c].loc[man[c]["os_valid"], "patient_id"].tolist() for c in ("tcga", "msk")}
    pl_ids = {c: man[c].loc[man[c]["plat_valid"], "patient_id"].tolist() for c in ("tcga", "ptrc")}
    preds = {"tcga": {}, "msk": {}, "ptrc": {}}
    for name in args.methods:
        for c in preds:
            d = load_preds(cfg, name, c)
            if d is not None:
                preds[c][name] = d
    for cohort in ("tcga", "msk"):
        pc = preds[cohort]
        if "dmml" not in pc:
            continue
        os_table(cfg, cohort, pc, ev[cohort], ["natural"], os_ids[cohort]).to_csv(
            os.path.join(out, f"os_natural_{cohort}.csv"), index=False)
        ct, mean = combo_table(cfg, cohort, pc, ev[cohort], os_ids[cohort])
        ct.to_csv(os.path.join(out, f"os_combos_{cohort}.csv"), index=False)
        mean.to_csv(os.path.join(out, f"os_combos_mean_{cohort}.csv"), index=False)
        masked_table(cfg, cohort, pc, ev[cohort], os_ids[cohort]).to_csv(
            os.path.join(out, f"os_masked_{cohort}.csv"), index=False)
        masked_pvalues(cfg, cohort, pc, ev[cohort], os_ids[cohort]).to_csv(
            os.path.join(out, f"os_masked_p_{cohort}.csv"), index=False)
        # time-dependent AUC of DMML, natural availability
        d = pc["dmml"].query("setting == 'natural'").drop_duplicates("patient_id").set_index("patient_id")
        ids = [i for i in os_ids[cohort] if i in d.index]
        m = ev[cohort].man.loc[ids]
        a, mean_a = td_auc(m["os_months"].to_numpy(float), m["os_event"].to_numpy(float), m["os_months"].to_numpy(float),
                           m["os_event"].to_numpy(float), d.loc[ids, "risk"].to_numpy(float),
                           cfg.evaluation.td_auc_months)
        pd.DataFrame([dict(cohort=cohort, horizon=k, auc=v) for k, v in a.items()]).to_csv(
            os.path.join(out, f"os_td_auc_dmml_{cohort}.csv"), index=False)
    if "dmml" in preds["tcga"] and "dmml" in preds["ptrc"]:
        t, e, c = platinum_tables(cfg, preds, ev["tcga"], ev["ptrc"], pl_ids["tcga"], pl_ids["ptrc"])
        t.to_csv(os.path.join(out, "platinum_auc.csv"), index=False)
        e.to_csv(os.path.join(out, "platinum_ptrc_dmml_details.csv"), index=False)
        c.to_csv(os.path.join(out, "platinum_ptrc_by_center.csv"), index=False)


if __name__ == "__main__":
    main()
