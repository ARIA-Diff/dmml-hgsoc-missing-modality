"""Method wrappers: fit on a training manifest, predict on any manifest under any availability setting."""
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from .config import deep_update
from .constants import CLIN_KIND, CLIN_VARS, SINGLE_MODALITY
from .data.clinical import ClinicalEncoder
from .data.dataset import PatientDataset
from .models.baselines import MODEL_CLASSES, SingleModality
from .models.dmml import DMML
from .train import predict, train_model


def build_model(name, cfg, hidden=None):
    if name == "dmml":
        return DMML(cfg)
    h = hidden or cfg.baselines.hidden_default
    if name in SINGLE_MODALITY:
        return SingleModality(cfg, h, SINGLE_MODALITY[name])
    return MODEL_CLASSES[name](cfg, h)


def apply_hp(cfg, hp):
    """hp: nested overrides of the configuration (DMML) and/or {'hidden': h} (comparison methods)."""
    if not hp:
        return cfg
    c = copy.deepcopy(cfg.to_dict())
    deep_update(c, {k: v for k, v in hp.items() if k != "hidden"})
    return type(cfg)(c)


class TorchMethod:
    """Ensemble of random seeds; fold predictions are the average over seeds."""

    def __init__(self, name, cfg, hp=None, device="cuda", radiomics=None):
        self.name, self.base_cfg, self.hp = name, cfg, hp or {}
        self.cfg = apply_hp(cfg, self.hp)
        self.device = device
        self.radiomics = radiomics
        self.models, self.calibrator = [], None

    def _ds(self, manifest, train):
        return PatientDataset(manifest, self.cfg, self.enc, train=train, radiomics=self.radiomics)

    def fit(self, manifest, n_seeds=None, seed0=0):
        n_seeds = n_seeds or self.cfg.n_seeds
        self.enc = ClinicalEncoder(self.cfg).fit(manifest)
        ds = self._ds(manifest, True)
        self.models = []
        for s in range(n_seeds):
            m = build_model(self.name, self.cfg, self.hp.get("hidden"))
            self.models.append(train_model(m, ds, self.cfg, self.device, self.cfg.seed + seed0 + s))
        self._fit_calibrator(manifest)
        return self

    def _fit_calibrator(self, manifest):
        """The platinum logit is recalibrated by a logistic regression fitted on training-fold predictions."""
        ev = manifest[manifest["plat_valid"]]
        if ev["plat"].nunique() < 2:
            self.calibrator = None
            return
        raw = self._raw_predict(self._ds(ev, False), None)["plat_logit"]
        self.calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), ev["plat"].astype(int))

    def _raw_predict(self, ds, keep, return_attn=False):
        outs = [predict(m, ds, self.cfg, self.device, keep, return_attn) for m in self.models]
        res = {k: np.mean([o[k] for o in outs], 0) for k in outs[0]}
        return res

    def predict(self, manifest, keep=None, return_attn=False, ds=None):
        ds = ds or self._ds(manifest, False)
        res = self._raw_predict(ds, keep, return_attn)
        res["plat_logit_raw"] = res["plat_logit"]
        if self.calibrator is not None:
            res["plat_logit"] = self.calibrator.decision_function(res["plat_logit_raw"].reshape(-1, 1))
        res["plat_prob"] = 1 / (1 + np.exp(-res["plat_logit"]))
        res.pop("hidden", None)
        return res

    def dataset(self, manifest):
        return self._ds(manifest, False)

    def save(self, path):
        torch.save({"states": [m.state_dict() for m in self.models], "clin_stats": self.enc.stats, "hp": self.hp}, path)

    def load(self, path):
        d = torch.load(path, map_location="cpu")
        self.enc = ClinicalEncoder(self.cfg)
        self.enc.stats = d["clin_stats"]
        self.models = []
        for sd in d["states"]:
            m = build_model(self.name, self.cfg, self.hp.get("hidden"))
            m.load_state_dict(sd)
            self.models.append(m.to(self.device).eval())
        return self


class ClinicalMethod:
    """Clinical Cox model (OS) and logistic regression (platinum) on the variables recorded in the training cohort."""

    def __init__(self, cfg, hp=None, **kw):
        self.cfg, self.hp = cfg, hp or {}

    def _features(self, enc, df, cols=None):
        vals, obs = enc.transform(df)
        fill = enc.fill_values()
        vals = np.where(obs, vals, fill)
        X = {}
        for j, v in enumerate(CLIN_VARS):
            if CLIN_KIND[v] == "cont":
                X[v] = vals[:, j]
            else:
                card = {"stage": 3, "grade": 4, "residual": 2, "ecog": 3}[v]
                for c in range(1, card):                     # dummy coding against the first category
                    X[f"{v}_{c}"] = (vals[:, j] == c).astype(float)
        X = pd.DataFrame(X, index=df.index)
        return X if cols is None else X.reindex(columns=cols, fill_value=0.0)

    def fit(self, manifest, **kw):
        from lifelines import CoxPHFitter
        self.enc = ClinicalEncoder(self.cfg).fit(manifest)
        _, obs = self.enc.transform(manifest)
        X = self._features(self.enc, manifest)
        self.cols = [c for c in X.columns if X[c].std() > 0 and obs[:, CLIN_VARS.index(c.split("_")[0])].any()]
        os = manifest["os_valid"].to_numpy(bool)
        d = X.loc[os, self.cols].copy()
        d["T"], d["E"] = manifest.loc[os, "os_months"].to_numpy(), manifest.loc[os, "os_event"].to_numpy()
        self.cox = CoxPHFitter(penalizer=self.cfg.baselines.clinical_cox_penalizer).fit(d, "T", "E")
        pl = manifest["plat_valid"].to_numpy(bool)
        self.lr = None
        if pl.sum() > 5 and manifest.loc[pl, "plat"].nunique() == 2:
            self.lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(
                X.loc[pl, self.cols], manifest.loc[pl, "plat"].astype(int))
        return self

    def dataset(self, manifest):
        return manifest

    def predict(self, manifest, keep=None, **kw):
        X = self._features(self.enc, manifest, self.cols)
        risk = self.cox.predict_log_partial_hazard(X).to_numpy()
        n = len(manifest)
        logit = self.lr.decision_function(X) if self.lr is not None else np.full(n, np.nan)
        if keep is not None:                                  # clinical absent -> not evaluable
            absent = np.asarray(keep)[:, 2] < 0.5
            risk = np.where(absent, np.nan, risk)
            logit = np.where(absent, np.nan, logit)
        return {"risk": risk, "plat_logit": logit, "plat_logit_raw": logit, "plat_prob": 1 / (1 + np.exp(-logit))}


def make_method(name, cfg, hp=None, device="cuda", radiomics=None):
    if name == "clinical":
        return ClinicalMethod(cfg, hp)
    return TorchMethod(name, cfg, hp, device, radiomics)
