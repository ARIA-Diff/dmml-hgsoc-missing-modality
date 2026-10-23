"""Step 5. Site-grouped five-fold cross-validation in TCGA-OV for every method.

For each outer fold: hyperparameters by inner three-fold CV over the training sites, five seeds on the training
sites, predictions for natural availability, the seven modality combinations, and random masking of the held-out
sites. Pooled out-of-fold predictions are evaluated by 07_evaluate.py.
"""
import os

import torch

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.constants import ALL_METHODS
from dmml.evaluate.settings import MaskBank
from dmml.pipeline import fit_and_predict, save_pred, select_hp
from dmml.utils import get_logger

log = get_logger()


def main():
    p = parser(__doc__)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--no-tune", action="store_true", help="use the default hyperparameters")
    p.add_argument("--save-models", nargs="*", default=["dmml"], help="methods whose fold models are stored")
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    tcga = read_manifest(cfg, "tcga")
    bank = MaskBank.load(os.path.join(out_dir(cfg, "masks"), "tcga_masks.npz"))
    for k in args.folds:
        train, test = tcga[tcga["fold"] != k].reset_index(drop=True), tcga[tcga["fold"] == k].reset_index(drop=True)
        for name in args.methods:
            hp = select_hp(name, cfg, train, device, os.path.join(out_dir(cfg, "hp", "tcga"), f"{name}_fold{k}.json"),
                           not args.no_tune)
            log.info("fold %d %s hp=%s", k, name, hp)
            pred, tr, method = fit_and_predict(name, cfg, train, test, bank, device, hp)
            if name in args.save_models:
                method.save(os.path.join(out_dir(cfg, "models", "tcga"), f"{name}_fold{k}.pt"))
            pred["fold"] = k
            tr["fold"] = k
            base = out_dir(cfg, "predictions", "tcga", name)
            save_pred(pred, os.path.join(base, f"fold{k}.csv"))
            save_pred(tr, os.path.join(base, f"train_fold{k}.csv"))


if __name__ == "__main__":
    main()
