"""Per-channel importance from every method, plus the interventional references.

Each function returns {channel_index: importance}. Attribution maps are reduced per cell to the share of
absolute attribution in each channel, then averaged over the fixed evaluation cells.
"""
import itertools, math, traceback

import numpy as np
import torch
from sklearn.metrics import f1_score

from .config import ATTR_BATCH, IG_STEPS, PERM_K
from .train import DEV, logits

# ------------------------------------------------------------------ interventional references


def _f1(model, X, y):
    return f1_score(y.numpy(), logits(model, X).argmax(1).numpy(), average="macro")


def permute_pixels(X, c, gen):
    X = X.clone()
    B, H, W = X.shape[0], X.shape[-2], X.shape[-1]
    flat = X[:, c].reshape(B, H * W)
    order = torch.rand(B, H * W, generator=gen).argsort(1)
    X[:, c] = torch.gather(flat, 1, order).reshape(B, H, W)
    return X


def _pred(model, X):
    return logits(model, X).argmax(1).numpy().astype(np.int16)


def reference_importance(model, X, y, C, k=PERM_K, seed=0, keep=None):
    """Drop in test macro-F1 when a channel is permuted (PXPermute) or set to its training mean.
    If `keep` is a dict, every prediction is stored in it so F1 can be bootstrapped over cells later."""
    yy = y.numpy()
    f1 = lambda p: f1_score(yy, p, average="macro")
    gen = torch.Generator().manual_seed(seed)
    base_p = _pred(model, X)
    perm_p = np.stack([np.stack([_pred(model, permute_pixels(X, c, gen)) for _ in range(k)]) for c in range(C)])
    mean_p = []
    for c in range(C):
        Xm = X.clone(); Xm[:, c] = 0          # 0 = training mean after normalisation
        mean_p.append(_pred(model, Xm))
    mean_p = np.stack(mean_p)
    base = f1(base_p)
    perm = {c: base - np.mean([f1(perm_p[c, r]) for r in range(k)]) for c in range(C)}
    mean = {c: base - f1(mean_p[c]) for c in range(C)}
    if keep is not None:
        keep.update(ref_y=yy.astype(np.int16), ref_pred_base=base_p, ref_pred_perm=perm_p, ref_pred_meanfill=mean_p)
    return base, {"Permutation": perm, "MeanFill": mean}


# ------------------------------------------------------------------ attribution methods

def _share(attr):
    """(B, C, H, W) attribution -> (B, C) share of absolute attribution per channel."""
    a = attr.detach().float().abs().sum((2, 3))
    return (a / a.sum(1, keepdim=True).clamp(min=1e-12)).cpu()


def _target_logit(model, x, t):
    return model(x).float().gather(1, t[:, None])[:, 0]


def _batches(X, y):
    for s in range(0, len(X), ATTR_BATCH):
        yield X[s:s + ATTR_BATCH].to(DEV).float(), y[s:s + ATTR_BATCH].to(DEV)


def captum_methods(model):
    from captum.attr import (Saliency, InputXGradient, IntegratedGradients, DeepLift, GuidedGradCam, LRP)
    m = {
        "Saliency": lambda x, t: Saliency(model).attribute(x, target=t, abs=True),
        "InputXGradient": lambda x, t: InputXGradient(model).attribute(x, target=t),
        "IntegratedGradients": lambda x, t: IntegratedGradients(model).attribute(
            x, baselines=torch.zeros_like(x), target=t, n_steps=IG_STEPS, internal_batch_size=ATTR_BATCH * 4),
        "DeepLift": lambda x, t: DeepLift(model).attribute(x, baselines=torch.zeros_like(x), target=t),
    }
    if getattr(model, "arch", "") == "resnet18":
        m["GuidedGradCAM"] = lambda x, t: GuidedGradCam(model, model.layer4).attribute(x, target=t)
        m["LRP"] = lambda x, t: LRP(model).attribute(x, target=t)
    return m


@torch.no_grad()
def channel_occlusion(model, x, t):
    """Per cell: target-logit drop when each channel is set to its training mean."""
    base = _target_logit(model, x, t)
    out = []
    for c in range(x.shape[1]):
        xm = x.clone(); xm[:, c] = 0
        out.append(base - _target_logit(model, xm, t))
    return torch.stack(out, 1)


@torch.no_grad()
def channel_shapley(model, x, t):
    """Exact Shapley values over channels (2^C coalitions; absent channels at training mean)."""
    C = x.shape[1]
    val = {}
    for S in range(1 << C):
        keep = torch.tensor([(S >> c) & 1 for c in range(C)], device=x.device, dtype=x.dtype)
        val[S] = _target_logit(model, x * keep[None, :, None, None], t)
    phi = torch.zeros(x.shape[0], C, device=x.device)
    for c in range(C):
        for S in range(1 << C):
            if (S >> c) & 1:
                continue
            s = bin(S).count("1")
            w = math.factorial(s) * math.factorial(C - s - 1) / math.factorial(C)
            phi[:, c] += w * (val[S | (1 << c)] - val[S])
    return phi


def attribution_importance(model, X, y, errors, keep=None):
    """Returns {method: (C,) mean share} and {method: (C,) mean signed value} over the evaluation cells.
    If `keep` is a dict, the per-cell shares are stored in it (for bootstrapping over cells)."""
    model.eval()
    C = X.shape[1]
    shares, signed = {}, {}
    for name, fn in captum_methods(model).items():
        try:
            acc, sg = [], []
            for xb, tb in _batches(X, y):
                a = fn(xb.requires_grad_(), tb)
                acc.append(_share(a)); sg.append(a.detach().float().sum((2, 3)).cpu())
                model.zero_grad(set_to_none=True)
            per = torch.cat(acc)
            shares[name] = per.mean(0).numpy()
            signed[name] = torch.cat(sg).mean(0).numpy()
            if keep is not None:
                keep[f"cell_share__{name}"] = per.numpy().astype(np.float16)
        except Exception as e:                       # method not supported for this architecture
            errors[name] = f"{type(e).__name__}: {str(e)[:300]}"
    for name, fn in (("ChannelOcclusion", channel_occlusion), ("ChannelShapley", channel_shapley)):
        if name == "ChannelShapley" and C > 10:
            errors[name] = "skipped: more than 10 channels"; continue
        vals = torch.cat([fn(model, xb, tb).float().cpu() for xb, tb in _batches(X, y)])
        a = vals.abs()
        per = a / a.sum(1, keepdim=True).clamp(min=1e-12)
        shares[name] = per.mean(0).numpy()
        signed[name] = vals.mean(0).numpy()
        if keep is not None:
            keep[f"cell_share__{name}"] = per.numpy().astype(np.float16)
    return shares, signed


# ------------------------------------------------------------------ attention (channel-adaptive ViT only)

@torch.no_grad()
def attention_importance(model, X, y, keep=None):
    """CLS attention summed per channel: last layer, mean over layers, and attention rollout."""
    C, N = model.C, model.N
    model.set_store(True)
    last, mean_l, roll = [], [], []
    for xb, _ in _batches(X, y):
        model(xb)
        maps = [b.attn.attn for b in model.blocks]              # each (B, T, T)
        per_ch = lambda row: row[:, 1:].reshape(row.shape[0], C, N).sum(2)
        last.append(per_ch(maps[-1][:, 0]).cpu())
        mean_l.append(torch.stack([per_ch(m[:, 0]) for m in maps]).mean(0).cpu())
        T = maps[0].shape[-1]
        R = torch.eye(T, device=xb.device).expand(xb.shape[0], T, T)
        for m in maps:
            A = 0.5 * m + 0.5 * torch.eye(T, device=xb.device)
            A = A / A.sum(-1, keepdim=True)
            R = A @ R
        roll.append(per_ch(R[:, 0]).cpu())
    model.set_store(False)
    out = {}
    for name, L in (("Attention_last", last), ("Attention_mean", mean_l), ("Attention_rollout", roll)):
        a = torch.cat(L); a = a / a.sum(1, keepdim=True)
        out[name] = a.mean(0).numpy()
        if keep is not None:
            keep[f"cell_share__{name}"] = a.numpy().astype(np.float16)
    return out
