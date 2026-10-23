"""Step 4. Random masks shared by all methods (rates 0.2, 0.5, 0.8; 20 draws) for the complete-modality patients."""
import os

from _common import cfg_from, out_dir, parser, read_manifest
from dmml.evaluate.settings import MaskBank, complete_ids
from dmml.utils import get_logger

log = get_logger()


def main():
    args = parser(__doc__).parse_args()
    cfg = cfg_from(args)
    m = cfg.evaluation.masking
    for cohort in ("tcga", "msk"):
        df = read_manifest(cfg, cohort)
        ids = sorted(complete_ids(df, cfg))
        bank = MaskBank(ids, m.rates, m.n_draws, m.seed)
        path = os.path.join(out_dir(cfg, "masks"), f"{cohort}_masks.npz")
        bank.save(path)
        for r in m.rates:                                  # share of masked inputs per setting, as reported
            shares = 1 - bank.masks[r].mean((1, 2))
            log.info("%s rate %.1f: n=%d, masked share %.3f-%.3f", cohort, r, len(ids), shares.min(), shares.max())


if __name__ == "__main__":
    main()
