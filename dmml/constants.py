"""Shared constants. Modality order is (W, T, C) = (WSI, CT, clinical) everywhere."""
import itertools

MODALITIES = ("W", "T", "C")
CLIN_VARS = ("age", "stage", "grade", "residual", "ca125", "ecog")
CLIN_KIND = {"age": "cont", "stage": "cat", "grade": "cat", "residual": "cat", "ca125": "cont", "ecog": "cat"}
CLIN_CARD = {"stage": 3, "grade": 4, "residual": 2, "ecog": 3}

# The seven non-empty availability patterns, in the order of the manuscript tables.
COMBOS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, 0, 1), (0, 1, 1),
    (1, 1, 1),
)
COMBO_NAMES = {c: "+".join(m for m, k in zip(MODALITIES, c) if k) for c in COMBOS}
ALL_PATTERNS = tuple(p for p in itertools.product((0, 1), repeat=3) if any(p))

# Methods of the benchmark (registry keys, see dmml/models/registry.py).
SINGLE_MODALITY = {"clinical": "C", "uni_abmil": "W", "ct_mil": "T"}
FUSION = ("concat_mlp", "mcat", "pathomic", "survpath", "cmta")
COMMON_STRATEGIES = ("mean_imputation", "mean_embedding")
MISSING_METHODS = ("ldcvae", "dispro", "m2surv")
ALL_METHODS = tuple(SINGLE_MODALITY) + FUSION + COMMON_STRATEGIES + MISSING_METHODS + ("dmml",)

ABLATIONS = {
    "no_cls": {"model": {"use_cls": False}},
    "no_missing_embedding": {"model": {"learned_missing": False}},
    "no_modality_dropout": {"train": {"modality_dropout": {"W": 0.0, "T": 0.0, "C": 0.0}}},
    "no_consistency": {"train": {"loss_weights": {"cons": 0.0}}},
    "ct_radiomics": {"model": {"ct_branch": "radiomics"}},
    "ct_single_token": {"model": {"ct_branch": "single"}},
}
