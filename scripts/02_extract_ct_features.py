"""Step 2. CT resampling, TotalSegmentator region, 64^3 sub-volumes, anatomical sites, frozen 3D ResNet-50 embeddings."""
import os

import pandas as pd
import torch

from _common import cfg_from, parser
from dmml.preprocess.ct import load_encoder, process_patient
from dmml.utils import get_logger

log = get_logger()


def main():
    p = parser(__doc__)
    p.add_argument("--cohorts", nargs="+", default=["tcga", "msk"])       # PTRC has no CT
    p.add_argument("--work-dir", default="data/work/ct")
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    net = load_encoder(cfg, device)
    out_dir = os.path.join(cfg.root, cfg.features.ct_dir)
    for c in args.cohorts:
        inv = pd.read_csv(cfg.raw[f"{c}_ct"])
        for _, r in inv.iterrows():
            out = process_patient(str(r["patient_id"]), r["ct_path"], cfg, net, device, out_dir,
                                  os.path.join(cfg.root, args.work_dir))
            log.info("%s %s -> %s", c, r["patient_id"], out)


if __name__ == "__main__":
    main()
