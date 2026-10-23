"""Step 3. Cohort manifests with the inclusion criteria, and the site-grouped five-fold split of TCGA-OV."""
import os

from _common import cfg_from, manifest_path, parser
from dmml.data.cohorts import build_msk, build_ptrc, build_tcga
from dmml.data.splits import assign_fold_column
from dmml.utils import ensure_dir, get_logger

log = get_logger()


def main():
    args = parser(__doc__).parse_args()
    cfg = cfg_from(args)
    ensure_dir(os.path.join(cfg.root, cfg.manifests))
    tcga = assign_fold_column(build_tcga(cfg), 5)
    msk = build_msk(cfg, tcga["patient_id"])
    ptrc = build_ptrc(cfg)
    for name, df in (("tcga", tcga), ("msk", msk), ("ptrc", ptrc)):
        df.to_csv(manifest_path(cfg, name), index=False)
        log.info("%s: %d patients, OS cohort %d (%d deaths), platinum cohort %d, CT %d, sites %d", name, len(df),
                 int(df["os_valid"].sum()), int(df.loc[df["os_valid"], "os_event"].sum()),
                 int(df["plat_valid"].sum()), int(df["ct_available"].sum()), df["site"].nunique())
    log.info("TCGA-OV fold sizes: %s", tcga.groupby("fold").size().to_dict())


if __name__ == "__main__":
    main()
