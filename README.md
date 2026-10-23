# DMML and the HGSOC missing-modality benchmark: code

Code and configuration for "A multicohort benchmark of survival prediction from pathology, CT, and clinical data with
missing modalities in ovarian cancer". It follows the Materials and methods of `../manuscript.tex`. No figure scripts are
included.

**Status.** This package was written from the manuscript and has not been executed or unit-tested. Paths in
`configs/paths.yaml` and the raw-table column names must be adapted to the downloaded data before the first run.

## Layout

| Path | Content |
|---|---|
| `configs/default.yaml` | All hyperparameters. Values marked `impl.` are not fixed by the manuscript. |
| `configs/paths.yaml` | Raw-table locations and column names, feature and output directories. |
| `dmml/data/` | Cohort manifests and inclusion criteria, clinical encoding, site-grouped folds, dataset. |
| `dmml/preprocess/` | WSI tiling and UNI features; CT resampling, TotalSegmentator region, sub-volumes, 3D encoder; radiomics (ablation). |
| `dmml/models/` | DMML (`dmml.py`), ABMIL, clinical tokens, heads, and the ten comparison methods (`baselines.py`). |
| `dmml/train.py`, `losses.py`, `masking.py` | Training loop, modality dropout, consistency loss, masks. |
| `dmml/tune.py` | Inner three-fold hyperparameter selection. |
| `dmml/evaluate/` | Metrics, bootstrap, the three evaluation settings, KM/Cox/calibration/DCA, Spearman. |
| `scripts/01..10_*.py`, `r/*.R`, `run_all.sh` | Pipeline in execution order. |

## Pipeline

1. `01_extract_wsi_features.py`: CLAM-style tissue segmentation, 256x256 tiles at 20x, tiles with less than 50 % tissue dropped, UNI features (1,024-d).
2. `02_extract_ct_features.py`: 2 mm B-spline resampling, [-160, 240] HU window, TotalSegmentator region (union of organs dilated by 10 mm, diaphragm to pelvic floor), non-overlapping 64^3 sub-volumes with at least 30 % inside the region, five anatomical sites, frozen 3D ResNet-50.
3. `03_build_manifests.py`: TCGA-OV (grade 2-4 or GX, OS follow-up), MSK (TCGA-derived cases removed by barcode), PTRC-HGSOC (neoadjuvant and grade 2 excluded); five folds grouped by tissue source site.
4. `04_make_masks.py`: random masks at 20, 50, and 80 % (20 draws), shared by all methods.
5. `05_cross_validate_tcga.py`: per outer fold, inner three-fold tuning, five seeds, predictions for natural availability, the seven combinations, and random masking.
6. `06_external_test.py`: refit on all TCGA-OV, apply to MSK and PTRC without change; TCGA-OV training medians for MSK risk groups.
7. `09_ablation.py`: six DMML variants (Table 6).
8. `07_evaluate.py`: C-index and AUC with 2,000 site-level (TCGA-OV) or patient-level (MSK, PTRC) bootstrap resamples, paired bootstrap and DeLong tests against DMML, masking summaries.
9. `08_downstream.py`: risk groups, log-rank, Cox, 3-year calibration, decision curves.
10. `10_biology.py` with `r/estimate_cibersort.R` and `r/biology_limma_gsea.R`: attention summaries, limma, Hallmark GSEA, ESTIMATE, CIBERSORT, Spearman.

## Methods in the manuscript and where they are implemented

| Manuscript | Code |
|---|---|
| Gated ABMIL, Eq. 1 | `models/layers.py: GatedABMIL` |
| Missing tokens, `[CLS]`, 15 x d sequence, two-layer transformer (8 heads, FFN 512, dropout 0.15) | `models/dmml.py` |
| Discrete-time hazard head (12 x 6 months), risk = negative expected log time | `models/heads.py` |
| Class-weighted platinum loss, logistic recalibration on training-fold predictions | `losses.py`, `methods.py: _fit_calibrator` |
| Modality dropout (0.2, 0.3, 0.2), at least one modality kept | `masking.py: sample_dropout_keep` |
| Consistency loss and total loss, Eq. 4-5 (1, 0.5, 0.5) | `losses.py`, `train.py` |
| AdamW 1e-4 / 1e-2, cosine, 60 epochs, batch 32, five seeds | `train.py`, `methods.py` |
| Comparison methods (Table 2) | `models/baselines.py` (single-modality models and Cox/LR in `methods.py`) |
| Natural availability, seven combinations, random masking | `evaluate/settings.py` |
| Site-level and patient-level bootstrap, paired tests, DeLong | `evaluate/bootstrap.py`, `evaluate/metrics.py` |

## Choices the manuscript does not fix

Marked `impl.` in `configs/default.yaml` or in code comments: the search strategy of the inner cross-validation (one
factor at a time) and its metric (OS C-index); the diaphragm and pelvic-floor proxies and the organ-to-site map for CT;
the 2,048-d feature size of the CT encoder; the time assigned to survival mass beyond 72 months; the sizes of
comparison-method components (Pathomic dimension, memory and hyperedge counts, prompt length, VAE latent size); the
masking probability used while training DisPro and M2Surv; the exponential moving average used for the mean-embedding
baseline; time-dependent AUC horizons; the DCA threshold range. Tile-class enrichment of the attention (Figure 9B)
requires tile labels that the Methods do not define; `explain.tile_class_enrichment` accepts them if available.

## Data

Raw data are public (see Data availability in the manuscript): TCGA-OV at the GDC and TCIA, MSK at Synapse
(syn25946117), PTRC-HGSOC at TCIA (doi 10.7937/6RDA-P940). UNI weights need acceptance of the model terms on Hugging
Face; the CT encoder weights of Pai et al. and `CIBERSORT.R` with `LM22.txt` must be obtained separately.
