"""Step 9. Ablation of DMML components (Table 6, Figures S3 and S4).

Variants: no [CLS] (mean pooling), no learned missing-modality embeddings, no modality dropout, no consistency loss,
CT branch = PyRadiomics-XGBoost scalar, CT branch = single token. Each variant uses the hyperparameters selected for
the full model, the same folds, five seeds, and the same random masks. Predictions are written under
predictions/{tcga,external}/dmml__<variant> and are evaluated with 07_evaluate.py --methods dmml dmml__<variant> ...
"""
import copy
import os

import pandas as pd
import torch

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.config import deep_update
from dmml.constants import ABLATIONS
from dmml.evaluate.settings import MaskBank
from dmml.pipeline import fit_and_predict, save_pred
from dmml.preprocess.radiomics import extract_features, radiomics_scalar
from dmml.utils import get_logger, load_json

log = get_logger()


def radiomics_table(cfg, manifest, work_dir):
    rows = []
    for pid in manifest.loc[manifest["ct_available"], "patient_id"]:
        img, msk = (os.path.join(work_dir, f"{pid}_{s}.nii.gz") for s in ("hu", "region"))
        if os.path.exists(img) and os.path.exists(msk):
            rows.append({"patient_id": pid, **extract_features(img, msk)})
    return pd.DataFrame(rows).set_index("patient_id")


def main():
    p = parser(__doc__)
    p.add_argument("--variants", nargs="+", default=list(ABLATIONS))
    p.add_argument("--work-dir", default="data/work/ct")
    p.add_argument("--extract-radiomics", action="store_true")
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    tcga, msk = read_manifest(cfg, "tcga"), read_manifest(cfg, "msk")
    feat_path = os.path.join(cfg.root, "data/features/radiomics_features.csv")
    feats = None
    if "ct_radiomics" in args.variants:
        if args.extract_radiomics or not os.path.exists(feat_path):
            allm = pd.concat([tcga, msk])
            radiomics_table(cfg, allm, os.path.join(cfg.root, args.work_dir)).to_csv(feat_path)
        feats = pd.read_csv(feat_path, index_col="patient_id")
    banks = {c: MaskBank.load(os.path.join(out_dir(cfg, "masks"), f"{c}_masks.npz")) for c in ("tcga", "msk")}
    for v in args.variants:
        for k in range(5):
            train, test = tcga[tcga["fold"] != k].reset_index(drop=True), tcga[tcga["fold"] == k].reset_index(drop=True)
            hp = copy.deepcopy(load_json(os.path.join(out_dir(cfg, "hp", "tcga"), f"dmml_fold{k}.json")))
            deep_update(hp, ABLATIONS[v])
            rad = radiomics_scalar(feats, train, test, cfg.tune.inner_folds) if v == "ct_radiomics" else None
            pred, tr, _ = fit_and_predict("dmml", cfg, train, test, banks["tcga"], device, hp, radiomics=rad)
            pred["fold"] = k
            tr["fold"] = k
            base = out_dir(cfg, "predictions", "tcga", f"dmml__{v}")
            save_pred(pred, os.path.join(base, f"fold{k}.csv"))
            save_pred(tr, os.path.join(base, f"train_fold{k}.csv"))
            log.info("ablation %s fold %d done", v, k)
        hp = copy.deepcopy(load_json(os.path.join(out_dir(cfg, "hp", "external"), "dmml.json")))
        deep_update(hp, ABLATIONS[v])
        rad = radiomics_scalar(feats, tcga, msk, cfg.tune.inner_folds) if v == "ct_radiomics" else None
        pred, _, _ = fit_and_predict("dmml", cfg, tcga, msk, banks["msk"], device, hp, radiomics=rad, train_risk=False)
        save_pred(pred, os.path.join(out_dir(cfg, "predictions", "external", f"dmml__{v}"), "msk.csv"))


if __name__ == "__main__":
    main()
