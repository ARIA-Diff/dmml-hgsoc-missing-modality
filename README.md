# DMML: multimodal survival prediction with missing modalities in HGSOC

Code for the multicohort benchmark (TCGA-OV, MSK, PTRC-HGSOC) and the DMML model. Not yet executed end to end; adapt
`configs/paths.yaml` to your data first.

## Setup

```bash
pip install -r requirements.txt   # Python 3.11, one GPU
```

## Run

```bash
bash run_all.sh
```

Steps (in `scripts/`): WSI and CT feature extraction, cohort manifests, random masks, TCGA-OV cross-validation,
external test on MSK and PTRC, ablations, evaluation tables, downstream analyses, biology (`r/` for R parts).

## Layout

- `configs/` hyperparameters (`default.yaml`) and data paths (`paths.yaml`)
- `dmml/` data, preprocessing, models (DMML and ten baselines), training, evaluation
- `scripts/`, `r/` pipeline entry points

## Data

Public: TCGA-OV (GDC, TCIA), MSK (Synapse syn25946117), PTRC-HGSOC (TCIA). UNI, the CT encoder weights, and
`CIBERSORT.R` must be obtained separately.
