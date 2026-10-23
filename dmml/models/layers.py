"""Building blocks shared by DMML and the comparison methods."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import CLIN_CARD, CLIN_KIND, CLIN_VARS


class GatedABMIL(nn.Module):
    """Gated attention-based MIL (Ilse et al.) with Q queries (Equation 1).

    a_k^(q) = softmax_k( w_q^T [tanh(V h_k) * sigmoid(U h_k)] ),  z^(q) = MLP( sum_k a_k^(q) h_k ).
    """

    def __init__(self, in_dim, out_dim, n_queries=1, attn_dim=256, dropout=0.15):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.U = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, n_queries, bias=False)
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(out_dim, out_dim))

    def forward(self, h, mask, return_attn=False):
        # h [B,K,in], mask [B,K] bool -> tokens [B,Q,out]
        logits = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))      # [B,K,Q]
        logits = logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        a = torch.softmax(logits, dim=1)                                       # sums to 1 over K per query
        pooled = torch.einsum("bkq,bkd->bqd", a, h)
        z = self.mlp(pooled)
        return (z, a) if return_attn else z


class ClinicalTokens(nn.Module):
    """One token per clinical variable: e_v(x_v) + u_v; an unrecorded variable gets its own learned missing embedding."""

    def __init__(self, d):
        super().__init__()
        self.cont = nn.ModuleDict({v: nn.Linear(1, d) for v in CLIN_VARS if CLIN_KIND[v] == "cont"})
        self.cat = nn.ModuleDict({v: nn.Embedding(CLIN_CARD[v], d) for v in CLIN_VARS if CLIN_KIND[v] == "cat"})
        self.var_id = nn.Parameter(torch.randn(len(CLIN_VARS), d) * 0.02)       # u_v
        self.var_missing = nn.Parameter(torch.randn(len(CLIN_VARS), d) * 0.02)  # per-variable missing embedding

    def forward(self, val, obs):
        toks = []
        for j, v in enumerate(CLIN_VARS):
            x = val[:, j]
            if CLIN_KIND[v] == "cont":
                e = self.cont[v](x.unsqueeze(-1))
            else:
                e = self.cat[v](x.long().clamp(0, CLIN_CARD[v] - 1))
            e = e + self.var_id[j]
            toks.append(torch.where(obs[:, j].unsqueeze(-1), e, self.var_missing[j].expand_as(e)))
        return torch.stack(toks, 1)                                             # [B,6,d]


class TransformerLayer(nn.Module):
    """Post-norm encoder layer that can return the head-averaged attention."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_attn=False):
        a, w = self.attn(x, x, x, need_weights=need_attn, average_attn_weights=True)
        x = self.n1(x + self.drop(a))
        x = self.n2(x + self.drop(self.ff(x)))
        return x, w


class Transformer(nn.Module):
    def __init__(self, d, layers, heads, ffn, dropout):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(d, heads, ffn, dropout) for _ in range(layers)])

    def forward(self, x, return_attn=False):
        w = None
        for i, l in enumerate(self.layers):
            x, w = l(x, need_attn=return_attn and i == len(self.layers) - 1)
        return (x, w) if return_attn else x


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


def mlp(i, h, o, dropout=0.15):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, o))
