"""Patient-level dataset over pre-extracted tile and sub-volume features."""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..constants import CLIN_VARS


class PatientDataset(Dataset):
    def __init__(self, manifest, cfg, clin_enc, train=False, radiomics=None, cache=True):
        self.df = manifest.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.cache = {} if cache else None
        self.max_tiles = cfg.wsi.max_tiles_train
        self.max_sub = cfg.ct.max_subvolumes_train
        self.feature_dim = cfg.wsi.feature_dim
        self.ct_dim = cfg.ct.feature_dim
        self.clin_val, self.clin_obs = clin_enc.transform(self.df)
        self.clin_fill = clin_enc.fill_values()
        self.radiomics = None
        if radiomics is not None:                                   # Series indexed by patient_id
            self.radiomics = self.df["patient_id"].map(radiomics).to_numpy(dtype=np.float32)
        self.bin_months, self.n_bins = cfg.model.bin_months, cfg.model.n_bins
        self.has_wsi = np.array([self._wsi_files(i) != [] for i in range(len(self.df))])
        self.has_ct = np.array([self._ct_file(i) is not None for i in range(len(self.df))])
        self.has_clin = self.clin_obs.any(1)
        self.avail = np.stack([self.has_wsi, self.has_ct & self._ct_scalar_ok(), self.has_clin], 1).astype(np.float32)

    def _ct_scalar_ok(self):
        if self.radiomics is None:
            return np.ones(len(self.df), bool)
        return ~np.isnan(self.radiomics)

    def _wsi_files(self, i):
        ids = self.df.loc[i, "slide_ids"]
        if not isinstance(ids, str) or not ids:
            return []
        fs = [os.path.join(self.cfg.root, self.cfg.features.wsi_dir, f"{s}.pt") for s in ids.split("|")]
        return [f for f in fs if os.path.exists(f)]

    def _ct_file(self, i):
        if not bool(self.df.loc[i, "ct_available"]):
            return None
        f = os.path.join(self.cfg.root, self.cfg.features.ct_dir, f"{self.df.loc[i, 'patient_id']}.pt")
        return f if os.path.exists(f) else None

    def __len__(self):
        return len(self.df)

    def _load(self, path):
        if self.cache is not None and path in self.cache:
            return self.cache[path]
        x = torch.load(path, map_location="cpu")
        if self.cache is not None:
            self.cache[path] = x
        return x

    def __getitem__(self, i):
        r = self.df.loc[i]
        if self.avail[i, 0] > 0:                                    # slides of one patient are pooled into one bag
            wsi = torch.cat([self._load(f).float() for f in self._wsi_files(i)], 0)
            if self.train and wsi.shape[0] > self.max_tiles:
                wsi = wsi[torch.randperm(wsi.shape[0])[: self.max_tiles]]
        else:
            wsi = torch.zeros(1, self.feature_dim)                  # placeholder, masked by avail
        if self.has_ct[i]:
            d = self._load(self._ct_file(i))
            ct, site = d["emb"].float(), d["site"].long()
            if self.train and ct.shape[0] > self.max_sub:
                sel = torch.randperm(ct.shape[0])[: self.max_sub]
                ct, site = ct[sel], site[sel]
        else:
            ct, site = torch.zeros(1, self.ct_dim), torch.zeros(1, dtype=torch.long)
        time = float(r["os_months"]) if bool(r["os_valid"]) else 0.0
        event = float(r["os_event"]) if bool(r["os_valid"]) else 0.0
        b = min(int(time // self.bin_months), self.n_bins - 1)
        if time >= self.n_bins * self.bin_months:                   # beyond the last interval: censored there
            event = 0.0
        return {
            "idx": i, "wsi": wsi, "ct": ct, "ct_site": site,
            "ct_scalar": torch.tensor([0.0 if self.radiomics is None or np.isnan(self.radiomics[i])
                                       else self.radiomics[i]]),
            "clin_val": torch.from_numpy(self.clin_val[i]), "clin_obs": torch.from_numpy(self.clin_obs[i]),
            "avail": torch.from_numpy(self.avail[i]),
            "time": torch.tensor(time), "event": torch.tensor(event), "bin": torch.tensor(b),
            "os_valid": torch.tensor(bool(r["os_valid"])),
            "plat": torch.tensor(0.0 if pd.isna(r["plat"]) else float(r["plat"])),
            "plat_valid": torch.tensor(bool(r["plat_valid"])),
        }


def _pad(seqs, dim_pad=0):
    n = max(s.shape[0] for s in seqs)
    out = seqs[0].new_zeros((len(seqs), n) + tuple(seqs[0].shape[1:]))
    mask = torch.zeros(len(seqs), n, dtype=torch.bool)
    for k, s in enumerate(seqs):
        out[k, : s.shape[0]] = s
        mask[k, : s.shape[0]] = True
    return out, mask


def collate(items):
    b = {}
    b["wsi"], b["wsi_mask"] = _pad([it["wsi"] for it in items])
    b["ct"], b["ct_mask"] = _pad([it["ct"] for it in items])
    b["ct_site"], _ = _pad([it["ct_site"] for it in items])
    for k in ("idx", "ct_scalar", "clin_val", "clin_obs", "avail", "time", "event", "bin",
              "os_valid", "plat", "plat_valid"):
        b[k] = torch.stack([torch.as_tensor(it[k]) for it in items])
    # a modality that is absent keeps one padded dummy instance so that attention is defined
    b["wsi_mask"][:, 0] = True
    b["ct_mask"][:, 0] = True
    return b


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
