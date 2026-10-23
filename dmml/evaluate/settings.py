"""The three evaluation settings: natural availability, modality combinations, and random masking."""
import numpy as np
import pandas as pd

from ..constants import COMBO_NAMES, COMBOS, MODALITIES, SINGLE_MODALITY
from ..data.clinical import ClinicalEncoder
from ..data.dataset import PatientDataset
from ..masking import combo_keep, random_masks


def availability(manifest, cfg):
    """Per-patient availability [N,3] (WSI features, CT features, any clinical variable)."""
    enc = ClinicalEncoder(cfg).fit(manifest)
    return PatientDataset(manifest, cfg, enc, cache=False).avail


def complete_ids(manifest, cfg):
    av = availability(manifest, cfg)
    return manifest.loc[av.min(1) > 0, "patient_id"].tolist()


class MaskBank:
    """Random keep-masks shared by all methods: rate -> [n_draws, n_patients, 3], patients in a fixed order."""

    def __init__(self, patient_ids, rates, n_draws, seed):
        self.ids = list(patient_ids)
        self.rates = list(rates)
        self.masks = {r: random_masks(len(self.ids), r, n_draws, seed + int(round(r * 100))) for r in rates}

    def get(self, rate, ids):
        pos = {p: i for i, p in enumerate(self.ids)}
        return self.masks[rate][:, [pos[p] for p in ids]]

    def save(self, path):
        np.savez_compressed(path, ids=np.array(self.ids), rates=np.array(self.rates),
                            **{f"r{r}": m for r, m in self.masks.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        o = cls.__new__(cls)
        o.ids, o.rates = z["ids"].tolist(), z["rates"].tolist()
        o.masks = {r: z[f"r{r}"] for r in o.rates}
        return o


def _evaluable(name, keep):
    """Single-modality models are evaluated only where their modality is present."""
    if name not in SINGLE_MODALITY:
        return np.ones(len(keep), bool)
    return np.asarray(keep)[:, MODALITIES.index(SINGLE_MODALITY[name])] > 0.5


def _frame(ids, pr, setting, ok):
    risk = np.where(ok, pr["risk"], np.nan)
    pl = np.where(ok, pr["plat_logit"], np.nan)
    df = pd.DataFrame({"patient_id": ids, "setting": setting, "risk": risk, "plat_logit": pl})
    if "cls_attn_groups" in pr:                           # share of [CLS] attention by token group (DMML)
        for j, g in enumerate(("cls", "W", "T", "C")):
            df[f"attn_{g}"] = pr["cls_attn_groups"][:, j]
    return df


def predict_settings(name, method, manifest, cfg, bank, with_combos=True, with_masks=True, attn=False):
    """Long table of predictions for every setting. Combinations and masking use patients with all three modalities."""
    frames = []
    nat = method.predict(manifest, return_attn=attn)
    frames.append(_frame(manifest["patient_id"].to_numpy(), nat, "natural", np.ones(len(manifest), bool)))
    cids = complete_ids(manifest, cfg)
    if not cids or not (with_combos or with_masks):
        return pd.concat(frames, ignore_index=True)
    sub = manifest[manifest["patient_id"].isin(cids)].reset_index(drop=True)
    ds = method.dataset(sub)
    ids = sub["patient_id"].to_numpy()
    if with_combos:
        for c in COMBOS:
            keep = combo_keep(c, len(sub)).numpy()
            frames.append(_frame(ids, method.predict(sub, keep=keep, ds=ds, return_attn=attn), f"combo:{COMBO_NAMES[c]}",
                                 _evaluable(name, keep)))
    if with_masks and bank is not None:
        for r in bank.rates:
            draws = bank.get(r, ids)
            for d in range(draws.shape[0]):
                keep = draws[d]
                frames.append(_frame(ids, method.predict(sub, keep=keep, ds=ds, return_attn=attn), f"mask:{r}:{d}",
                                     _evaluable(name, keep)))
    return pd.concat(frames, ignore_index=True)
