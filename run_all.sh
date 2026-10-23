#!/usr/bin/env bash
# Order of the analysis. Run from this directory after editing configs/paths.yaml. Each step is resumable.
set -euo pipefail
cd "$(dirname "$0")/scripts"

python 01_extract_wsi_features.py          # UNI tile features of every slide
python 02_extract_ct_features.py           # CT sub-volume embeddings (TotalSegmentator, frozen 3D ResNet-50)
python 03_build_manifests.py               # inclusion criteria, endpoints, site-grouped folds
python 04_make_masks.py                    # random masks shared by all methods
python 05_cross_validate_tcga.py           # tuning + 5 seeds per outer fold, all settings
python 06_external_test.py                 # refit on all TCGA-OV, apply to MSK and PTRC-HGSOC
python 09_ablation.py --extract-radiomics  # DMML ablations (after step 5 and 6)
python 07_evaluate.py --methods clinical uni_abmil ct_mil concat_mlp mcat pathomic survpath cmta \
    mean_imputation mean_embedding ldcvae dispro m2surv dmml \
    dmml__no_cls dmml__no_missing_embedding dmml__no_modality_dropout dmml__no_consistency \
    dmml__ct_radiomics dmml__ct_single_token
python 08_downstream.py
python 10_biology.py
cd ..
Rscript r/estimate_cibersort.R configs/paths.yaml outputs/biology/estimate_cibersort.csv
Rscript r/biology_limma_gsea.R configs/paths.yaml outputs/biology/risk_groups.csv outputs/biology
cd scripts && python 10_biology.py         # second pass adds the Spearman table
