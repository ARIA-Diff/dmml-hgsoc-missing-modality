"""Modality masking: training-time modality dropout, evaluation combinations, and random-masking draws."""
import numpy as np
import torch


def apply_modality_mask(b, keep):
    """Treat modality k as absent where keep[:, k] == 0. keep: float tensor [B,3]. Returns a shallow copy."""
    b = dict(b)
    keep = keep.to(b["avail"].device).float()
    b["avail"] = b["avail"] * keep
    wm = b["wsi_mask"] & (keep[:, 0:1] > 0.5)
    cm = b["ct_mask"] & (keep[:, 1:2] > 0.5)
    wm[:, 0] = True                                    # keep one dummy instance so that attention stays defined
    cm[:, 0] = True
    b["wsi_mask"], b["ct_mask"] = wm, cm
    b["clin_obs"] = b["clin_obs"] & (keep[:, 2:3] > 0.5)
    return b


def sample_dropout_keep(avail, p, generator=None):
    """Replace each available modality by its missing state with probability p_k, keeping at least one modality."""
    B = avail.shape[0]
    pk = torch.tensor([p["W"], p["T"], p["C"]], device=avail.device).expand(B, 3)
    drop = (torch.rand(B, 3, device=avail.device, generator=generator) < pk) & (avail > 0.5)
    keep = (~drop).float() * avail
    none = keep.sum(1) == 0                            # all available modalities dropped: restore one at random
    if none.any():
        w = avail[none] * torch.rand(int(none.sum()), 3, device=avail.device)
        restore = torch.zeros_like(w).scatter_(1, w.argmax(1, keepdim=True), 1.0)
        keep[none] = restore
    return torch.where(avail > 0.5, keep, torch.ones_like(keep))        # absent stays absent through avail itself


def combo_keep(combo, n):
    return torch.tensor(combo, dtype=torch.float32).expand(n, 3).clone()


def random_masks(n_patients, rate, n_draws, seed):
    """Keep-masks [n_draws, n_patients, 3]. Each modality is masked independently with probability `rate`;
    the draw is repeated for a patient when all three are masked."""
    rng = np.random.default_rng(seed)
    out = np.ones((n_draws, n_patients, 3), dtype=np.float32)
    for d in range(n_draws):
        for i in range(n_patients):
            while True:
                m = rng.random(3) < rate
                if not m.all():
                    break
            out[d, i] = (~m).astype(np.float32)
    return out
