"""Step 6. Refit on all of TCGA-OV with the selected hyperparameters, freeze, and apply to MSK and PTRC-HGSOC.

No data from MSK or PTRC are used for any choice. Also stores, per method, the TCGA-OV training medians of the risk
score (natural availability and each modality combination), which define the risk groups in MSK.
"""
import os

import torch

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.constants import ALL_METHODS
from dmml.evaluate.settings import MaskBank, predict_settings
from dmml.pipeline import fit_and_predict, save_pred, select_hp
from dmml.utils import get_logger, save_json

log = get_logger()


def main():
    p = parser(__doc__)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    p.add_argument("--no-tune", action="store_true")
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    tcga, msk, ptrc = (read_manifest(cfg, c) for c in ("tcga", "msk", "ptrc"))
    bank = MaskBank.load(os.path.join(out_dir(cfg, "masks"), "msk_masks.npz"))
    for name in args.methods:
        hp = select_hp(name, cfg, tcga, device, os.path.join(out_dir(cfg, "hp", "external"), f"{name}.json"),
                       not args.no_tune)
        log.info("external %s hp=%s", name, hp)
        pred_msk, _, method = fit_and_predict(name, cfg, tcga, msk, bank, device, hp, train_risk=False)
        pred_ptrc = predict_settings(name, method, ptrc, cfg, None, with_combos=False, with_masks=False)
        if name == "dmml":
            method.save(os.path.join(out_dir(cfg, "models", "external"), "dmml_full.pt"))
        base = out_dir(cfg, "predictions", "external", name)
        save_pred(pred_msk, os.path.join(base, "msk.csv"))
        save_pred(pred_ptrc, os.path.join(base, "ptrc.csv"))
        ptrain = predict_settings(name, method, tcga, cfg, None, with_combos=True, with_masks=False)
        med = ptrain[ptrain["setting"].isin(["natural"] + [s for s in ptrain["setting"].unique()
                                                           if s.startswith("combo:")])]
        save_json(med.groupby("setting")["risk"].median().to_dict(),
                  os.path.join(out_dir(cfg, "thresholds"), f"{name}.json"))


if __name__ == "__main__":
    main()
