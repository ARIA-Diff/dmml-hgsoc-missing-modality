"""Prediction heads shared by every method: discrete-time hazard (OS) and logistic (platinum)."""
import math

import torch
import torch.nn as nn

from .layers import mlp


class SurvivalHead(nn.Module):
    """Discrete-time hazard network with n_bins intervals of bin_months months."""

    def __init__(self, d, n_bins=12, bin_months=6, tail_time=78.0, dropout=0.15):
        super().__init__()
        self.net = mlp(d, d, n_bins, dropout)
        mid = [(k + 0.5) * bin_months for k in range(n_bins)] + [tail_time]
        self.register_buffer("log_times", torch.log(torch.tensor(mid)))        # [n_bins + 1]

    def forward(self, h):
        return self.net(h)                                                      # hazard logits [B, n_bins]

    def risk(self, logits):
        """Risk score = negative expected log survival time under the discrete distribution."""
        haz = torch.sigmoid(logits)
        surv = torch.cumprod(1 - haz, dim=1)
        prev = torch.cat([torch.ones_like(surv[:, :1]), surv[:, :-1]], 1)
        p = torch.cat([haz * prev, surv[:, -1:]], 1)                            # last entry: beyond the final interval
        return -(p * self.log_times).sum(1)


class PlatinumHead(nn.Module):
    def __init__(self, d, dropout=0.15):
        super().__init__()
        self.net = mlp(d, d, 1, dropout)

    def forward(self, h):
        return self.net(h).squeeze(-1)                                          # logit


def discrete_nll(logits, bin_idx, event):
    """Negative log-likelihood of the discrete-time hazard model.

    Event in interval k: sum_{j<k} log(1-h_j) + log h_k. Censored in k: survived intervals 0..k.
    """
    logsig = nn.functional.logsigmoid
    k = bin_idx.long().unsqueeze(1)
    ar = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
    before = (ar < k).float()
    at = (ar == k).float()
    ll_before = (logsig(-logits) * before).sum(1)
    ll_at = torch.where(event > 0.5, (logsig(logits) * at).sum(1), (logsig(-logits) * at).sum(1))
    return -(ll_before + ll_at)
