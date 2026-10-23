"""DMML: deep missing-aware multimodal learning.

Tokens: [CLS] + Q_W WSI tokens + Q_T CT tokens + 6 clinical tokens = 15 x d (default).
An absent modality is replaced by learned missing tokens: Z~_k = a_k Z_k + (1 - a_k) M_k.
"""
import torch
import torch.nn as nn

from .heads import PlatinumHead, SurvivalHead
from .layers import ClinicalTokens, GatedABMIL, Transformer


class DMML(nn.Module):
    is_dmml = True
    needs_full = False
    stages = None
    p_mask = None

    def current_p_mask(self):
        return None                                  # modality dropout comes from cfg.train.modality_dropout

    def prepare(self, train_ds, device):
        pass

    def on_epoch_start(self, train_ds, device):
        pass

    def set_stage(self, name):
        pass

    def __init__(self, cfg, hp=None):
        super().__init__()
        m = cfg.model
        hp = hp or {}
        self.d = d = m.d
        self.q_w = hp.get("q_w", m.q_w)
        self.ct_branch = hp.get("ct_branch", m.ct_branch)
        self.q_t = {"tokens": hp.get("q_t", m.q_t), "single": 1, "radiomics": 1}[self.ct_branch]
        self.n_clin = m.n_clin_tokens
        self.use_cls = hp.get("use_cls", m.use_cls)
        self.learned_missing = hp.get("learned_missing", m.learned_missing)
        # tokenizers
        self.wsi_pool = GatedABMIL(cfg.wsi.feature_dim, d, self.q_w, m.attn_dim, m.dropout)
        if self.ct_branch == "radiomics":                          # PyRadiomics-XGBoost risk score -> one token
            self.ct_scalar = nn.Linear(1, d)
        else:
            self.ct_proj = nn.Linear(cfg.ct.feature_dim, d)
            self.site_emb = nn.Embedding(cfg.ct.n_sites, d)        # anatomical site of the sub-volume
            self.ct_pool = GatedABMIL(d, d, self.q_t, m.attn_dim, m.dropout)
        self.clin_tok = ClinicalTokens(d)
        # learned missing tokens M_k (one per token position); frozen zeros in the ablation
        shapes = {"W": self.q_w, "T": self.q_t, "C": self.n_clin}
        self.missing = nn.ParameterDict({k: nn.Parameter(torch.randn(n, d) * 0.02, requires_grad=self.learned_missing)
                                         if self.learned_missing else nn.Parameter(torch.zeros(n, d), requires_grad=False)
                                         for k, n in shapes.items()})
        self.n_tokens = 1 + self.q_w + self.q_t + self.n_clin
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)      # cls, W, T, C
        self.avail_emb = nn.Linear(3, d)                           # embedding of the availability vector a
        self.encoder = Transformer(d, m.n_layers, m.n_heads, m.ffn_dim, m.dropout)
        self.surv = SurvivalHead(d, m.n_bins, m.bin_months, m.tail_time_months, m.dropout)
        self.plat = PlatinumHead(d, m.dropout)
        self.group_slices = {"cls": (0, 1), "W": (1, 1 + self.q_w), "T": (1 + self.q_w, 1 + self.q_w + self.q_t),
                             "C": (1 + self.q_w + self.q_t, self.n_tokens)}

    def _tokens(self, b):
        B = b["avail"].shape[0]
        a = b["avail"]
        zw = self.wsi_pool(b["wsi"], b["wsi_mask"])
        if self.ct_branch == "radiomics":
            zt = self.ct_scalar(b["ct_scalar"]).unsqueeze(1)
        else:
            c = self.ct_proj(b["ct"]) + self.site_emb(b["ct_site"])
            zt = self.ct_pool(c, b["ct_mask"])
        zc = self.clin_tok(b["clin_val"], b["clin_obs"])
        out = []
        for k, (z, ak) in enumerate(zip((zw, zt, zc), a.unbind(1))):
            ak = ak.view(B, 1, 1)
            out.append(ak * z + (1 - ak) * self.missing["WTC"[k]].unsqueeze(0))   # Z~_k
        return out

    def forward(self, b, full=None, return_attn=False):
        zw, zt, zc = self._tokens(b)
        B = zw.shape[0]
        cls = self.cls.expand(B, -1, -1) + self.avail_emb(b["avail"]).unsqueeze(1)
        x = torch.cat([cls, zw, zt, zc], 1)
        types = torch.cat([self.type_emb[0:1].expand(1, -1), self.type_emb[1:2].expand(self.q_w, -1),
                           self.type_emb[2:3].expand(self.q_t, -1), self.type_emb[3:4].expand(self.n_clin, -1)], 0)
        x = x + types.unsqueeze(0)
        out = self.encoder(x, return_attn=return_attn)
        x, attn = out if return_attn else (out, None)
        h = x[:, 0] if self.use_cls else x.mean(1)                  # ablation: mean pooling instead of [CLS]
        res = {"hazard_logits": self.surv(h), "plat_logit": self.plat(h), "hidden": h, "aux": {}}
        if return_attn:                                             # last-layer [CLS] attention by token group
            row = attn[:, 0]                                        # [B, n_tokens]
            res["cls_attn"] = row
            res["cls_attn_groups"] = {g: row[:, s:e].sum(1) for g, (s, e) in self.group_slices.items()}
        return res

    def risk(self, res):
        return self.surv.risk(res["hazard_logits"])
