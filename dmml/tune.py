"""Hyperparameter selection by inner three-fold cross-validation over the training sites of each outer fold."""
import copy

import numpy as np

from .data.splits import inner_folds
from .evaluate.metrics import harrell_c
from .methods import make_method
from .utils import get_logger

log = get_logger()


def inner_score(name, cfg, hp, train_df, device, radiomics=None):
    """Mean inner-fold OS C-index (natural availability) of one configuration; one seed per inner fit."""
    scores = []
    for tr, va in inner_folds(train_df, cfg.tune.inner_folds):
        tr_df, va_df = train_df.iloc[tr], train_df.iloc[va]
        m = make_method(name, cfg, hp, device, radiomics).fit(tr_df, n_seeds=1)
        ev = va_df[va_df["os_valid"]].reset_index(drop=True)
        pr = m.predict(ev)
        scores.append(harrell_c(ev["os_months"].to_numpy(), ev["os_event"].to_numpy(), pr["risk"]))
    return float(np.nanmean(scores))


def _set(hp, path, value):
    cur = hp
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


def tune_dmml(cfg, train_df, device, radiomics=None):
    """One-factor-at-a-time search around the defaults: token number, modality dropout probabilities, loss weights."""
    ss = cfg.tune.search_space
    hp = {}
    factors = [
        ("token number", [("model", "q_w"), ("model", "q_t")], ss.q),
        ("p_W", [("train", "modality_dropout", "W")], ss.p_drop),
        ("p_T", [("train", "modality_dropout", "T")], ss.p_drop),
        ("p_C", [("train", "modality_dropout", "C")], ss.p_drop),
        ("w_plat", [("train", "loss_weights", "plat")], ss.w_plat),
        ("w_cons", [("train", "loss_weights", "cons")], ss.w_cons),
    ]
    for label, paths, grid in factors:
        best, best_v = -np.inf, None
        for v in grid:
            trial = copy.deepcopy(hp)
            for p in paths:
                _set(trial, p, v)
            s = inner_score("dmml", cfg, trial, train_df, device, radiomics)
            log.info("tune dmml %s=%s inner C-index %.4f", label, v, s)
            if s > best:
                best, best_v = s, v
        for p in paths:
            _set(hp, p, best_v)
    return hp


def tune_baseline(name, cfg, train_df, device):
    """Hidden size of a comparison method from {128, 256, 512}, same inner cross-validation as DMML."""
    if name == "clinical":
        return {}
    best, best_h = -np.inf, None
    for h in cfg.tune.baseline_hidden_grid:
        s = inner_score(name, cfg, {"hidden": h}, train_df, device)
        log.info("tune %s hidden=%d inner C-index %.4f", name, h, s)
        if s > best:
            best, best_h = s, h
    return {"hidden": best_h}


def tune(name, cfg, train_df, device, radiomics=None):
    if name == "dmml":
        return tune_dmml(cfg, train_df, device, radiomics)
    return tune_baseline(name, cfg, train_df, device)
