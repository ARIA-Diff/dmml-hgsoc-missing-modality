"""Comparison methods of the benchmark (Table 2), re-implemented on the shared inputs and heads.

All methods use the same UNI tile features, CT sub-volume embeddings, clinical variables, survival and platinum
heads, and loss. Interface: forward(batch, full=None) -> dict(hazard_logits, plat_logit, hidden, aux).
Where the original methods were written for pathology and genomics, the CT tokens and the six clinical tokens are
fed to the branch that receives genomic input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import ALL_PATTERNS
from .heads import PlatinumHead, SurvivalHead
from .layers import ClinicalTokens, GatedABMIL, Transformer, masked_mean, mlp


class Backbone(nn.Module):
    """Modality encoders shared by all baselines (hidden size h)."""

    def __init__(self, cfg, h):
        super().__init__()
        self.h, self.cfg = h, cfg
        dr = cfg.model.dropout
        self.tile_proj = nn.Sequential(nn.Linear(cfg.wsi.feature_dim, h), nn.GELU(), nn.Dropout(dr))
        self.wsi_pool = GatedABMIL(cfg.wsi.feature_dim, h, 1, cfg.model.attn_dim, dr)
        self.ct_proj = nn.Linear(cfg.ct.feature_dim, h)
        self.site_emb = nn.Embedding(cfg.ct.n_sites, h)
        self.ct_pool = GatedABMIL(h, h, 4, cfg.model.attn_dim, dr)               # four CT tokens
        self.clin_tok = ClinicalTokens(h)
        self.clin_vec = mlp(6 * h, h, h, dr)

    def wsi_vec(self, b):
        return self.wsi_pool(b["wsi"], b["wsi_mask"]).squeeze(1)

    def ct_tokens(self, b):
        return self.ct_pool(self.ct_proj(b["ct"]) + self.site_emb(b["ct_site"]), b["ct_mask"])

    def ct_vec(self, b):
        return self.ct_tokens(b).mean(1)

    def clin_tokens(self, b):
        return self.clin_tok(b["clin_val"], b["clin_obs"])

    def clin_vector(self, b):
        return self.clin_vec(self.clin_tokens(b).flatten(1))

    def vecs(self, b):
        return self.wsi_vec(b), self.ct_vec(b), self.clin_vector(b)


class Base(nn.Module):
    p_mask = None                      # modality masking prescribed by the method during training (None: none)
    needs_full = False
    stages = None

    def __init__(self, cfg, h):
        super().__init__()
        m = cfg.model
        self.cfg, self.h = cfg, h
        self.bb = Backbone(cfg, h)
        self.surv = SurvivalHead(h, m.n_bins, m.bin_months, m.tail_time_months, m.dropout)
        self.plat = PlatinumHead(h, m.dropout)

    def out(self, hid, aux=None):
        return {"hazard_logits": self.surv(hid), "plat_logit": self.plat(hid), "hidden": hid, "aux": aux or {}}

    def risk(self, res):
        return self.surv.risk(res["hazard_logits"])

    def current_p_mask(self):
        return self.p_mask

    def prepare(self, train_ds, device):
        pass

    def on_epoch_start(self, train_ds, device):
        pass

    def set_stage(self, name):
        pass

    def trainable(self, stage=None):
        return [p for p in self.parameters() if p.requires_grad]


def _a(b, k):
    return b["avail"][:, k].unsqueeze(-1)


# ----------------------------------------------------------------------------------------------------------
# Single-modality models
class SingleModality(Base):
    def __init__(self, cfg, h, modality):
        super().__init__(cfg, h)
        self.modality = modality

    def forward(self, b, full=None, return_attn=False):
        if self.modality == "W":
            z = self.bb.wsi_vec(b)                                   # UNI-ABMIL
        elif self.modality == "T":
            z = self.bb.ct_vec(b)                                    # CT multiple-instance model
        else:
            z = self.bb.clin_vector(b)
        return self.out(z)


# ----------------------------------------------------------------------------------------------------------
# Fusion models without missing-modality handling: zero embedding + availability flag
class ConcatMLP(Base):
    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        self.fuse = mlp(3 * h + 3, h, h, cfg.model.dropout)

    def embeddings(self, b):
        return self.bb.vecs(b)

    def flags(self, b):
        return b["avail"]

    def forward(self, b, full=None, return_attn=False):
        zw, zt, zc = self.embeddings(b)
        z = torch.cat([zw * _a(b, 0), zt * _a(b, 1), zc * _a(b, 2), self.flags(b)], -1)
        return self.out(self.fuse(z))


class MCAT(Base):
    """Clinical and CT tokens act as queries in co-attention over WSI tiles (genomic-guided co-attention)."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        n = cfg.baselines.mcat_heads
        self.coattn = nn.MultiheadAttention(h, n, batch_first=True)
        self.enc = Transformer(h, 1, n, 2 * h, cfg.model.dropout)
        self.pool = GatedABMIL(h, h, 1, cfg.model.attn_dim, cfg.model.dropout)
        self.fuse = mlp(3 * h + 3, h, h, cfg.model.dropout)

    def forward(self, b, full=None, return_attn=False):
        tiles = self.bb.tile_proj(b["wsi"])
        g = torch.cat([self.bb.ct_tokens(b) * _a(b, 1).unsqueeze(1), self.bb.clin_tokens(b) * _a(b, 2).unsqueeze(1)], 1)
        co, _ = self.coattn(g, tiles, tiles, key_padding_mask=~b["wsi_mask"])
        co = co * _a(b, 0).unsqueeze(1)                              # zero embedding when WSI is absent
        z_co = self.pool(self.enc(co), torch.ones(co.shape[:2], dtype=torch.bool, device=co.device)).squeeze(1)
        z_g = g.mean(1)
        z_w = self.bb.wsi_vec(b) * _a(b, 0)
        return self.out(self.fuse(torch.cat([z_co, z_g, z_w, b["avail"]], -1)))


class PathomicFusion(Base):
    """Gated Kronecker-product fusion of the three modality vectors."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        k = cfg.baselines.pathomic_dim
        self.k = k
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(h, k), nn.Tanh()) for _ in range(3)])
        self.gate = nn.ModuleList([nn.Linear(3 * h, k) for _ in range(3)])
        self.fuse = mlp((k + 1) ** 3 + 3, h, h, cfg.model.dropout)

    def forward(self, b, full=None, return_attn=False):
        zs = [z * _a(b, i) for i, z in enumerate(self.bb.vecs(b))]
        cat = torch.cat(zs, -1)
        v = []
        for i in range(3):
            g = torch.sigmoid(self.gate[i](cat))
            x = g * self.proj[i](zs[i])
            v.append(torch.cat([x, torch.ones_like(x[:, :1])], -1))
        kron = torch.einsum("bi,bj,bk->bijk", v[0], v[1], v[2]).flatten(1)
        return self.out(self.fuse(torch.cat([kron, b["avail"]], -1)))


class SurvPath(Base):
    """CT and clinical tokens replace the pathway tokens; cross-attention between the tokens and tiles."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        n = cfg.baselines.survpath_heads
        self.p2h = nn.MultiheadAttention(h, n, batch_first=True)
        self.h2p = nn.MultiheadAttention(h, n, batch_first=True)
        self.self_p = Transformer(h, 1, n, 2 * h, cfg.model.dropout)
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.fuse = mlp(2 * h + 3, h, h, cfg.model.dropout)

    def forward(self, b, full=None, return_attn=False):
        tiles = self.bb.tile_proj(b["wsi"])
        p = torch.cat([self.bb.ct_tokens(b) * _a(b, 1).unsqueeze(1), self.bb.clin_tokens(b) * _a(b, 2).unsqueeze(1)], 1)
        a_w = _a(b, 0).unsqueeze(1)
        p1 = self.n1(p + self.p2h(p, tiles, tiles, key_padding_mask=~b["wsi_mask"])[0] * a_w)
        p1 = self.self_p(p1)
        h1 = self.n2(tiles + self.h2p(tiles, p1, p1)[0])             # tiles attend to the pathway-like tokens
        bag = masked_mean(h1, b["wsi_mask"]) * _a(b, 0)
        return self.out(self.fuse(torch.cat([bag, p1.mean(1), b["avail"]], -1)))


class CMTA(Base):
    """Translation between the WSI branch and a joint CT-clinical branch through a shared memory, with alignment."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        dr = cfg.model.dropout
        self.joint = mlp(2 * h, h, h, dr)
        self.memory = nn.Parameter(torch.randn(cfg.baselines.cmta_memory, h) * 0.02)
        self.w2g = nn.MultiheadAttention(h, 4, batch_first=True)
        self.g2w = nn.MultiheadAttention(h, 4, batch_first=True)
        self.fuse = mlp(4 * h + 3, h, h, dr)

    def forward(self, b, full=None, return_attn=False):
        zw = self.bb.wsi_vec(b) * _a(b, 0)
        zg = self.joint(torch.cat([self.bb.ct_vec(b) * _a(b, 1), self.bb.clin_vector(b) * _a(b, 2)], -1))
        zg = zg * b["avail"][:, 1:].amax(1, keepdim=True)
        mem = self.memory.unsqueeze(0).expand(zw.shape[0], -1, -1)
        t_w2g = self.w2g(zw.unsqueeze(1), mem, mem)[0].squeeze(1)    # WSI features translated to the joint space
        t_g2w = self.g2w(zg.unsqueeze(1), mem, mem)[0].squeeze(1)
        both = (_a(b, 0) * b["avail"][:, 1:].amax(1, keepdim=True)).squeeze(-1)
        aux = {}
        if self.training and both.sum() > 0:                          # alignment of translated and real features
            al = ((t_w2g - zg.detach()).pow(2).mean(1) + (t_g2w - zw.detach()).pow(2).mean(1)) * both
            aux["align"] = self.cfg.baselines.aux_weight * al.sum() / both.sum().clamp_min(1.0)
        z = torch.cat([zw, zg, t_w2g, t_g2w, b["avail"]], -1)
        return self.out(self.fuse(z), aux)


# ----------------------------------------------------------------------------------------------------------
# Common strategies on the Concat-MLP backbone
class MeanImputation(ConcatMLP):
    """Absent inputs are replaced by training means: tile feature, per-site CT embedding, clinical mean/mode."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        self.register_buffer("mean_tile", torch.zeros(cfg.wsi.feature_dim))
        self.register_buffer("mean_ct_site", torch.zeros(cfg.ct.n_sites, cfg.ct.feature_dim))
        self.register_buffer("clin_fill", torch.zeros(6))

    @torch.no_grad()
    def prepare(self, train_ds, device):
        n_s = self.cfg.ct.n_sites
        tile_sum, tile_n = torch.zeros_like(self.mean_tile), 0
        site_sum = torch.zeros_like(self.mean_ct_site)
        site_n = torch.zeros(n_s)
        ct_all, ct_n = torch.zeros(self.cfg.ct.feature_dim), 0
        for i in range(len(train_ds)):
            it = train_ds[i]
            if train_ds.avail[i, 0] > 0:
                tile_sum += it["wsi"].mean(0)
                tile_n += 1
            if train_ds.has_ct[i]:
                for s in range(n_s):
                    sel = it["ct_site"] == s
                    if sel.any():
                        site_sum[s] += it["ct"][sel].sum(0)
                        site_n[s] += sel.sum()
                ct_all += it["ct"].sum(0)
                ct_n += it["ct"].shape[0]
        self.mean_tile.copy_(tile_sum / max(tile_n, 1))
        glob = ct_all / max(ct_n, 1)
        for s in range(n_s):
            self.mean_ct_site[s] = site_sum[s] / site_n[s] if site_n[s] > 0 else glob
        self.clin_fill.copy_(torch.from_numpy(train_ds.clin_fill))

    def impute(self, b):
        b = dict(b)
        B = b["wsi"].shape[0]
        absent_w = b["avail"][:, 0] < 0.5
        wsi = b["wsi"].clone()
        wmask = b["wsi_mask"].clone()
        wsi[absent_w, 0] = self.mean_tile
        wmask[absent_w] = False
        wmask[absent_w, 0] = True
        absent_t = b["avail"][:, 1] < 0.5
        ct, ctm, cts = b["ct"], b["ct_mask"], b["ct_site"]
        J = max(ct.shape[1], self.cfg.ct.n_sites)
        ct = F.pad(ct, (0, 0, 0, J - ct.shape[1])).clone()
        ctm = F.pad(ctm, (0, J - ctm.shape[1])).clone()
        cts = F.pad(cts, (0, J - cts.shape[1])).clone()
        ctm[absent_t] = False
        ct[absent_t, : self.cfg.ct.n_sites] = self.mean_ct_site            # one instance per anatomical site
        cts[absent_t, : self.cfg.ct.n_sites] = torch.arange(self.cfg.ct.n_sites, device=ct.device)
        ctm[absent_t, : self.cfg.ct.n_sites] = True
        cv = torch.where(b["clin_obs"], b["clin_val"], self.clin_fill.expand(B, -1))
        b.update(wsi=wsi, wsi_mask=wmask, ct=ct, ct_mask=ctm, ct_site=cts, clin_val=cv,
                 clin_obs=torch.ones_like(b["clin_obs"]), avail=torch.ones_like(b["avail"]))   # flags set to 1
        return b

    def forward(self, b, full=None, return_attn=False):
        return super().forward(self.impute(b))


class MeanEmbedding(ConcatMLP):
    """The pooled embedding of an absent modality is replaced by its mean over training patients having it."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        self.register_buffer("emb_mean", torch.zeros(3, h))
        self.register_buffer("emb_seen", torch.zeros(3))
        self.mom = cfg.baselines.mean_embedding_momentum

    def forward(self, b, full=None, return_attn=False):
        zs = list(self.bb.vecs(b))
        out = []
        for k, z in enumerate(zs):
            a = _a(b, k)
            if self.training and a.sum() > 0:
                m = (z * a).sum(0).detach() / a.sum()
                self.emb_mean[k] = m if self.emb_seen[k] == 0 else self.mom * self.emb_mean[k] + (1 - self.mom) * m
                self.emb_seen[k] += 1
            out.append(a * z + (1 - a) * self.emb_mean[k])
        z = torch.cat(out + [torch.ones_like(b["avail"])], -1)               # flags set to 1
        return self.out(self.fuse(z))


# ----------------------------------------------------------------------------------------------------------
# Missing-modality methods
class LDCVAE(Base):
    """Per-modality variational posteriors combined by a product of experts over the available modalities;
    absent CT and clinical embeddings are generated conditioned on the WSI posterior."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        L = cfg.baselines.ldcvae_latent
        dr = cfg.model.dropout
        self.L = L
        self.enc = nn.ModuleList([mlp(h, h, 2 * L, dr) for _ in range(3)])
        self.dec = nn.ModuleList([mlp(L, h, h, dr) for _ in range(3)])
        self.gen = nn.ModuleList([mlp(L, h, h, dr) for _ in range(3)])        # generators conditioned on z_W
        self.fuse = mlp(L + 3 * h, h, h, dr)
        self.beta = cfg.baselines.ldcvae_beta

    def forward(self, b, full=None, return_attn=False):
        zs = list(self.bb.vecs(b))
        a = b["avail"]
        mus, lvs = zip(*[self.enc[k](zs[k]).chunk(2, -1) for k in range(3)])
        prec = [torch.exp(-lv).clamp(max=1e4) * a[:, k:k + 1] for k, lv in enumerate(lvs)]
        total = 1.0 + sum(prec)                                               # standard-normal prior expert
        var = 1.0 / total
        mu = var * sum(p * m for p, m in zip(prec, mus))
        z = mu + torch.randn_like(mu) * var.sqrt() if self.training else mu
        # sample from the WSI posterior (or the joint one if WSI is absent) to condition the generators
        zw_post = mus[0] + torch.randn_like(mus[0]) * torch.exp(0.5 * lvs[0]) if self.training else mus[0]
        cond = torch.where(a[:, 0:1] > 0.5, zw_post, z)
        filled = []
        for k in range(3):
            gen = self.gen[k](cond) if k > 0 else self.dec[0](z)
            filled.append(a[:, k:k + 1] * zs[k] + (1 - a[:, k:k + 1]) * gen)
        aux = {}
        if self.training:
            kl = 0.5 * (var + mu.pow(2) - 1 - var.log()).sum(1).mean()
            rec = sum((self.dec[k](z) - zs[k].detach()).pow(2).mean(1) * a[:, k] for k in range(3)).mean()
            both = a[:, 0:1] * a[:, 1:]
            gen = sum(((self.gen[k](zw_post) - zs[k].detach()).pow(2).mean(1) * both[:, k - 1]) for k in (1, 2)).mean()
            aux["ldcvae"] = self.cfg.baselines.aux_weight * (self.beta * kl + rec + gen)
        return self.out(self.fuse(torch.cat([z] + filled, -1)), aux)


class DisPro(Base):
    """Unimodal prompts and one multimodal prompt per availability pattern, distilled from a complete-modality teacher."""

    needs_full = True

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        P = cfg.baselines.dispro_prompt_len
        n = 4
        dr = cfg.model.dropout
        self.P = P
        self.uni_prompt = nn.Parameter(torch.randn(3, P, h) * 0.02)
        self.multi_prompt = nn.Parameter(torch.randn(len(ALL_PATTERNS), P, h) * 0.02)
        self.pattern_ids = {p: i for i, p in enumerate(ALL_PATTERNS)}
        self.cls = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.student_enc = Transformer(h, 1, n, 2 * h, dr)
        self.teacher_enc = Transformer(h, 1, n, 2 * h, dr)
        self.teacher_cls = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.teacher_surv = SurvivalHead(h, cfg.model.n_bins, cfg.model.bin_months, cfg.model.tail_time_months, dr)
        self.teacher_plat = PlatinumHead(h, dr)
        self.stage = "student"
        self.stages = [("teacher", cfg.baselines.dispro_stage_epochs[0], "complete"),
                       ("student", cfg.baselines.dispro_stage_epochs[1], "all")]
        self.p_mask = cfg.baselines.m2surv_p_mask               # impl.: random masking during the student stage

    def current_p_mask(self):
        return self.p_mask if self.stage == "student" else None

    def set_stage(self, name):
        self.stage = name
        shared = list(self.bb.parameters())
        for p in self.parameters():
            p.requires_grad = True
        if name == "student":                                    # teacher and shared encoders are frozen
            for p in shared + list(self.teacher_enc.parameters()) + [self.teacher_cls] \
                    + list(self.teacher_surv.parameters()) + list(self.teacher_plat.parameters()):
                p.requires_grad = False
        else:                                                    # teacher stage: student parts are not used
            for p in [self.uni_prompt, self.multi_prompt, self.cls] + list(self.student_enc.parameters()) \
                    + list(self.surv.parameters()) + list(self.plat.parameters()):
                p.requires_grad = False

    def _tokens(self, b):
        zs = self.bb.vecs(b)
        return torch.stack([z * _a(b, k) for k, z in enumerate(zs)], 1)            # [B,3,h]

    def _teacher(self, b):
        t = self._tokens(b)
        x = self.teacher_enc(torch.cat([self.teacher_cls.expand(t.shape[0], -1, -1), t], 1))
        return x[:, 0]

    def _student(self, b):
        B = b["avail"].shape[0]
        t = self._tokens(b)
        a = b["avail"]
        uni = (self.uni_prompt.unsqueeze(0) * a.view(B, 3, 1, 1)).flatten(1, 2)    # prompts of present modalities
        pid = torch.tensor([self.pattern_ids[tuple(int(v) for v in row)] for row in a.round().long().tolist()],
                           device=a.device)
        multi = self.multi_prompt[pid]
        x = self.student_enc(torch.cat([self.cls.expand(B, -1, -1), t, uni, multi], 1))
        return x[:, 0]

    def forward(self, b, full=None, return_attn=False):
        if self.stage == "teacher":
            h = self._teacher(b)
            return {"hazard_logits": self.teacher_surv(h), "plat_logit": self.teacher_plat(h), "hidden": h, "aux": {}}
        h = self._student(b)
        res = self.out(h)
        if self.training and full is not None:                 # distillation from the teacher on the full view
            with torch.no_grad():
                ht = self._teacher(full)
            comp = full["avail"].min(1).values
            aux = ((h - ht).pow(2).mean(1) * comp).sum() / comp.sum().clamp_min(1.0)
            res["aux"]["distill"] = self.cfg.baselines.aux_weight * aux
        return res


class M2Surv(Base):
    """Memory bank of paired embeddings of complete training patients; an absent modality is the mean of the top-k
    bank entries by cosine similarity of the available modalities. Tiles are pooled by a hypergraph module."""

    def __init__(self, cfg, h):
        super().__init__(cfg, h)
        E = cfg.baselines.m2surv_hyperedges
        dr = cfg.model.dropout
        self.k = cfg.baselines.m2surv_topk
        self.p_mask = cfg.baselines.m2surv_p_mask
        self.proto = nn.Parameter(torch.randn(E, h) * 0.02)
        self.edge_pool = GatedABMIL(h, h, 1, cfg.model.attn_dim, dr)
        self.fuse = mlp(3 * h, h, h, dr)
        self.register_buffer("bank", torch.zeros(0, 3, h))
        self.register_buffer("bank_idx", torch.zeros(0, dtype=torch.long))

    def wsi_hyper(self, b):
        tiles = self.bb.tile_proj(b["wsi"])
        s = torch.softmax(tiles @ self.proto.t() / tiles.shape[-1] ** 0.5, dim=-1) * b["wsi_mask"].unsqueeze(-1)   # [B,K,E]
        edge = torch.einsum("bke,bkd->bed", s, tiles) / s.sum(1).unsqueeze(-1).clamp_min(1e-6)
        return self.edge_pool(edge, torch.ones(edge.shape[:2], dtype=torch.bool, device=edge.device)).squeeze(1)

    def vecs(self, b):
        return self.wsi_hyper(b), self.bb.ct_vec(b), self.bb.clin_vector(b)

    @torch.no_grad()
    def on_epoch_start(self, train_ds, device):
        """Rebuild the bank from the complete-modality training patients with the current encoders."""
        from ..data.dataset import collate, to_device
        was = self.training
        self.eval()
        keep = [i for i in range(len(train_ds)) if train_ds.avail[i].min() > 0]
        embs, idxs = [], []
        for s in range(0, len(keep), 8):
            b = to_device(collate([train_ds[i] for i in keep[s:s + 8]]), device)
            embs.append(torch.stack(self.vecs(b), 1))
            idxs.append(b["idx"])
        if embs:
            self.bank = torch.cat(embs, 0)
            self.bank_idx = torch.cat(idxs, 0)
        self.train(was)

    def forward(self, b, full=None, return_attn=False):
        zs = self.vecs(b)
        a = b["avail"]
        out = []
        have_bank = self.bank.shape[0] > 0
        for k in range(3):
            if not have_bank or bool((a[:, k] > 0.5).all()):
                out.append(zs[k])
                continue
            # query: available modalities; bank entries are compared on the same modalities
            sim = torch.zeros(a.shape[0], self.bank.shape[0], device=a.device)
            for j in range(3):
                if j == k:
                    continue
                q = F.normalize(zs[j], dim=-1) * a[:, j:j + 1]
                sim = sim + q @ F.normalize(self.bank[:, j], dim=-1).t() * 1.0
            n_av = (a.sum(1) - a[:, k]).clamp_min(1.0).unsqueeze(-1)
            sim = sim / n_av
            if self.training:                                    # leave the patient itself out of the bank
                sim = sim.masked_fill(b["idx"].unsqueeze(1) == self.bank_idx.unsqueeze(0), float("-inf"))
            kk = min(self.k, self.bank.shape[0])
            top = sim.topk(kk, dim=1).indices
            retrieved = self.bank[:, k][top].mean(1)
            out.append(torch.where(a[:, k:k + 1] > 0.5, zs[k], retrieved))
        return self.out(self.fuse(torch.cat(out, -1)))


MODEL_CLASSES = {
    "concat_mlp": ConcatMLP, "mcat": MCAT, "pathomic": PathomicFusion, "survpath": SurvPath, "cmta": CMTA,
    "mean_imputation": MeanImputation, "mean_embedding": MeanEmbedding,
    "ldcvae": LDCVAE, "dispro": DisPro, "m2surv": M2Surv,
}
