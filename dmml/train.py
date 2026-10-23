"""Training and inference loops shared by DMML and the comparison methods."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data.dataset import collate, to_device
from .losses import consistency_loss, platinum_class_weights, platinum_loss, survival_loss
from .masking import apply_modality_mask, sample_dropout_keep
from .utils import set_seed


def make_loader(ds, batch_size, shuffle, num_workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=num_workers, drop_last=False)


def train_model(model, ds, cfg, device, seed):
    """AdamW (lr 1e-4, weight decay 1e-2), cosine decay, 60 epochs, batch size 32.

    DMML: modality dropout (p_W, p_T, p_C) keeping at least one modality, and a consistency loss between the masked
    and the full view of patients with all three modalities. Total loss (Equation 5):
        L = L_surv + 0.5 L_plat + 0.5 L_cons.
    """
    t = cfg.train
    set_seed(seed)
    model.to(device)
    model.prepare(ds, device)
    lw = t.loss_weights
    valid = torch.tensor(ds.df["plat_valid"].to_numpy(bool))
    plat = torch.tensor(ds.df["plat"].fillna(0).to_numpy(dtype=np.float32))
    w_neg, w_pos = platinum_class_weights(plat, valid)
    is_dmml = getattr(model, "is_dmml", False)
    stages = model.stages or [("main", t.epochs, "all")]
    complete_idx = [i for i in range(len(ds)) if ds.avail[i].min() > 0]
    for name, n_ep, filt in stages:
        model.set_stage(name)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
        data = Subset(ds, complete_idx) if filt == "complete" and complete_idx else ds
        loader = make_loader(data, t.batch_size, True, t.num_workers)
        for ep in range(n_ep):
            model.on_epoch_start(ds, device)
            model.train()
            for b in loader:
                b = to_device(b, device)
                pm = dict(t.modality_dropout) if is_dmml else model.current_p_mask()
                if isinstance(pm, float):
                    pm = {"W": pm, "T": pm, "C": pm}
                bm = apply_modality_mask(b, sample_dropout_keep(b["avail"], pm)) if pm and any(pm.values()) else b
                res = model(bm, full=b if getattr(model, "needs_full", False) else None)
                loss = lw.surv * survival_loss(res["hazard_logits"], bm) \
                    + lw.plat * platinum_loss(res["plat_logit"], bm, w_neg, w_pos)
                for v in res["aux"].values():
                    loss = loss + v
                complete = b["avail"].min(1).values > 0.5
                if is_dmml and lw.cons > 0 and bool(complete.any()):
                    h_full = model(b)["hidden"]                         # full view; gradient is stopped in the loss
                    loss = loss + lw.cons * consistency_loss(res["hidden"], h_full, complete)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
    model.on_epoch_start(ds, device)                                    # final memory bank for M2Surv
    model.eval()
    return model


@torch.no_grad()
def predict(model, ds, cfg, device, keep=None, return_attn=False):
    """Inference with all tiles and sub-volumes. keep: optional [N,3] array, 0 where a modality is treated as absent."""
    model.eval().to(device)
    loader = make_loader(ds, cfg.train.eval_batch_size, False, cfg.train.num_workers)
    risk, plat, hid, attn = [], [], [], []
    keep_t = None if keep is None else torch.as_tensor(keep, dtype=torch.float32)
    for b in loader:
        b = to_device(b, device)
        if keep_t is not None:
            b = apply_modality_mask(b, keep_t[b["idx"].cpu()])
        res = model(b, return_attn=return_attn) if return_attn else model(b)
        risk.append(model.risk(res).cpu())
        plat.append(res["plat_logit"].cpu())
        hid.append(res["hidden"].cpu())
        if return_attn and "cls_attn_groups" in res:
            attn.append(torch.stack([res["cls_attn_groups"][g] for g in ("cls", "W", "T", "C")], 1).cpu())
    out = {"risk": torch.cat(risk).numpy(), "plat_logit": torch.cat(plat).numpy(), "hidden": torch.cat(hid).numpy()}
    if attn:
        out["cls_attn_groups"] = torch.cat(attn).numpy()
    return out
