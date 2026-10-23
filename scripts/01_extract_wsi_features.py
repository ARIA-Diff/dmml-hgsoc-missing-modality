"""Step 1. Tissue segmentation, tiling, and UNI feature extraction for every slide in the three inventories."""
import os

import pandas as pd
import torch

from _common import cfg_from, parser
from dmml.preprocess.wsi import extract_slide, load_uni
from dmml.utils import get_logger

log = get_logger()


def main():
    p = parser(__doc__)
    p.add_argument("--cohorts", nargs="+", default=["tcga", "msk", "ptrc"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()
    cfg = cfg_from(args)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    model, tf = load_uni(cfg, device)
    out_dir = os.path.join(cfg.root, cfg.features.wsi_dir)
    for c in args.cohorts:
        inv = pd.read_csv(cfg.raw[f"{c}_slides"])
        for _, r in inv.iterrows():
            path = extract_slide(r["slide_path"], str(r["slide_id"]), out_dir, cfg, model, tf, device,
                                 args.batch_size, args.num_workers)
            log.info("%s %s -> %s", c, r["slide_id"], path)


if __name__ == "__main__":
    main()
