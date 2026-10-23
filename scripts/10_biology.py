"""Step 10. Biological correlates of the DMML scores (Python part).

(a) Attention summaries of the out-of-fold DMML models for TCGA-OV patients.
(b) Risk groups (fold-wise training median) for the limma/GSEA analysis in r/biology_limma_gsea.R.
(c) Spearman correlation of immune, stromal, HRD, TIL, and CD8 variables with the DMML scores and attention summaries
    (run r/estimate_cibersort.R first to create the ESTIMATE and CIBERSORT table).
"""
import glob
import os

import pandas as pd
import torch

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.data.dataset import PatientDataset
from dmml.evaluate.biology import merge_biology, risk_group_table, spearman_table
from dmml.explain import explain_patient, summarize
from dmml.methods import TorchMethod
from dmml.utils import get_logger, load_json

log = get_logger()


def main():
    p = parser(__doc__)
    p.add_argument("--estimate-cibersort", default="outputs/biology/estimate_cibersort.csv")
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    tcga = read_manifest(cfg, "tcga")
    bio_dir = out_dir(cfg, "biology")
    base = os.path.join(cfg.root, cfg.outputs)
    pred = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(base, "predictions/tcga/dmml/fold[0-9].csv")))])
    nat = pred[pred["setting"] == "natural"].drop_duplicates("patient_id")
    rows = []
    for k in range(5):
        hp = load_json(os.path.join(base, "hp", "tcga", f"dmml_fold{k}.json"))
        m = TorchMethod("dmml", cfg, hp, device).load(os.path.join(base, "models", "tcga", f"dmml_fold{k}.pt"))
        test = tcga[(tcga["fold"] == k) & tcga["patient_id"].isin(nat["patient_id"])].reset_index(drop=True)
        ds = PatientDataset(test, m.cfg, m.enc, train=False)
        for i in range(len(ds)):
            exp = explain_patient(m.models, ds, i, device, cfg.ct.n_sites)
            r = summarize(exp, bool(ds.avail[i, 0]), bool(ds.avail[i, 1]))
            r.update(patient_id=test.loc[i, "patient_id"], fold=k)
            rows.append(r)
        log.info("fold %d: attention summaries for %d patients", k, len(test))
    att = pd.DataFrame(rows)
    scores = att.merge(nat[["patient_id", "risk", "plat_logit"]].rename(
        columns={"risk": "dmml_os_risk", "plat_logit": "dmml_plat_logit"}), on="patient_id")
    scores.to_csv(os.path.join(bio_dir, "dmml_scores_attention.csv"), index=False)
    thr = {k: pd.read_csv(os.path.join(base, "predictions/tcga/dmml", f"train_fold{k}.csv"))["risk"].median()
           for k in range(5)}
    risk_group_table(scores, thr).to_csv(os.path.join(bio_dir, "risk_groups.csv"), index=False)   # input of the R script
    est_path = os.path.join(cfg.root, args.estimate_cibersort)
    if os.path.exists(est_path):
        til = pd.read_csv(cfg.raw.til)
        hrd = pd.read_csv(cfg.raw.hrd)
        ec = pd.read_csv(est_path)
        df = merge_biology(scores, til, hrd, ec[["patient_id", "stromal_score", "immune_score"]],
                           ec[["patient_id", "cd8_t_cells"]])
        score_cols = ["dmml_os_risk", "dmml_plat_logit"] + [c for c in scores.columns if c.startswith(("attn_", "wsi_attn", "ct_site"))]
        var_cols = ["til_fraction", "hrd_score", "stromal_score", "immune_score", "cd8_t_cells"]
        spearman_table(df, score_cols, var_cols).to_csv(os.path.join(bio_dir, "spearman.csv"), index=False)


if __name__ == "__main__":
    main()
