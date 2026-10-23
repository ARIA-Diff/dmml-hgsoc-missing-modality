"""Attention summaries of DMML: tile-level ABMIL attention, CT attention by anatomical site, [CLS] attention by token
group. Attention is averaged over the five seeds and over the queries of each pooling module."""
import numpy as np
import torch

from .data.dataset import collate, to_device


def _entropy(a):
    a = a / a.sum()
    return float(-(a * np.log(a + 1e-12)).sum() / np.log(len(a))) if len(a) > 1 else 0.0


@torch.no_grad()
def explain_patient(models, ds, i, device, n_sites):
    """Returns dict with tile attention [K], CT attention [J], CT share by site [n_sites], [CLS] share by group [4]."""
    b = to_device(collate([ds[i]]), device)
    wsi_a, ct_a, cls_g = [], [], []
    for m in models:
        m.eval()
        _, a_w = m.wsi_pool(b["wsi"], b["wsi_mask"], return_attn=True)               # [1,K,Q]
        wsi_a.append(a_w.mean(-1)[0].cpu().numpy())
        if m.ct_branch != "radiomics":
            c = m.ct_proj(b["ct"]) + m.site_emb(b["ct_site"])
            _, a_t = m.ct_pool(c, b["ct_mask"], return_attn=True)                    # [1,J,Q]
            ct_a.append(a_t.mean(-1)[0].cpu().numpy())
        res = m(b, return_attn=True)
        cls_g.append([float(res["cls_attn_groups"][g][0]) for g in ("cls", "W", "T", "C")])
    out = {"wsi_attn": np.mean(wsi_a, 0), "cls_groups": np.mean(cls_g, 0)}
    if ct_a:
        ct = np.mean(ct_a, 0)
        sites = b["ct_site"][0].cpu().numpy()
        out["ct_attn"] = ct
        out["ct_site_share"] = np.array([ct[sites == s].sum() for s in range(n_sites)]) / max(ct.sum(), 1e-12)
    return out


def summarize(exp, has_wsi, has_ct):
    """Per-patient attention summaries used in the Spearman analysis."""
    row = {"attn_cls_W": exp["cls_groups"][1], "attn_cls_T": exp["cls_groups"][2], "attn_cls_C": exp["cls_groups"][3]}
    if has_wsi:
        a = exp["wsi_attn"]
        k = max(int(np.ceil(0.1 * len(a))), 1)
        row["wsi_attn_entropy"] = _entropy(a)
        row["wsi_attn_top10_share"] = float(np.sort(a)[::-1][:k].sum() / a.sum())
    if has_ct and "ct_site_share" in exp:
        for s, v in enumerate(exp["ct_site_share"]):
            row[f"ct_site{s}_share"] = float(v)
    return row


def tile_class_enrichment(attn, coords, tile_labels, classes):
    """Attention share of each tile class divided by its share of tiles (1 = uniform attention).
    tile_labels: DataFrame with x, y, class for one slide."""
    key = {(int(x), int(y)): c for x, y, c in zip(tile_labels["x"], tile_labels["y"], tile_labels["class"])}
    cls = np.array([key.get((int(x), int(y)), "unlabeled") for x, y in coords])
    out = {}
    for c in classes:
        m = cls == c
        out[c] = float(attn[m].sum() / attn.sum() / m.mean()) if m.any() else np.nan
    return out
