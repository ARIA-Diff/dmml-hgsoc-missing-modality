import torch
import torch.nn.functional as F

from .models.heads import discrete_nll


def survival_loss(logits, b):
    m = b["os_valid"].float()
    nll = discrete_nll(logits, b["bin"], b["event"])
    return (nll * m).sum() / m.sum().clamp_min(1.0)


def platinum_class_weights(plat, valid):
    """Inverse-frequency class weights from the training fold (weighting rather than oversampling)."""
    y = plat[valid]
    n, n1 = len(y), float(y.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 1.0, 1.0
    return n / (2 * n0), n / (2 * n1)


def platinum_loss(logit, b, w_neg, w_pos):
    m = b["plat_valid"].float()
    w = torch.where(b["plat"] > 0.5, torch.full_like(logit, w_pos), torch.full_like(logit, w_neg))
    bce = F.binary_cross_entropy_with_logits(logit, b["plat"], reduction="none")
    return (bce * w * m).sum() / m.sum().clamp_min(1.0)


def consistency_loss(h_masked, h_full, complete):
    """|| h_cls(x^m) - sg[h_cls(x)] ||_2^2, over patients with all three modalities."""
    d = (h_masked - h_full.detach()).pow(2).sum(1)
    c = complete.float()
    return (d * c).sum() / c.sum().clamp_min(1.0)
