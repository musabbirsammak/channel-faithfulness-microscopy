"""Numbers for the third review (v4).

    python -m cf.review4          # writes results/REVIEW4.md and results/review4/*.csv

1. Initialisation ablation, issue 1: top channel, second channel and margin per seed for IG, DeepLift,
   Input x Gradient and Saliency, and permutation's top channel, for ResNet18 on BBBC048 with the shared,
   independent and scratch first layer. Reads results/runs and results/init_ablation/runs only.
2. Fixed-model references, N8: rank agreement and top channel of permutation vs mean-fill (and vs the
   across-cell swap, where results/swap_decompose has it) for every dataset and architecture.
3. Synapse attention without padding, N9: channel-adaptive ViT attention summed only over tokens of
   patches that contain real image, compared with the stored attention and with the references.
   Needs data/synapse and results/models; skipped otherwise.
"""
import json, warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .config import RESULTS
from .data import available, prepare
from .magnitude import check_same_cells
from .review2 import real_area
from .swap_decompose import load_model, free_memory
from .train import DEV

warnings.filterwarnings("ignore", category=UserWarning)
OUT = RESULTS / "review4"
ARCH = {"resnet18": "ResNet18", "vit": "ViT (early fusion)", "cavit": "Channel-adaptive ViT"}


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return spearmanr(a, b)[0] if len(a) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def jl(p):
    return json.loads(p.read_text())


def counts(s):
    return ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())


# --------------------------------------------------------------------------- 1. ablation margins
def ablation_margins(name="bbbc048"):
    recs = [("shared", jl(p)) for p in sorted((RESULTS / "runs").glob(f"{name}__resnet18__s*__trained.json"))
            if not p.name.startswith(".")]
    recs += [(r["first_layer"], r) for r in (jl(p) for p in sorted((RESULTS / "init_ablation" / "runs").glob(f"{name}__resnet18-*.json"))
                                              if not p.name.startswith("."))]
    rows = []
    for variant, r in recs:
        ch = r["channels"]
        perm = np.asarray(r["references"]["Permutation"], float)
        for m in ("IntegratedGradients", "DeepLift", "InputXGradient", "Saliency"):
            v = np.asarray(r["methods"][m], float); v = v / v.sum()
            o = np.argsort(v)[::-1]
            rows.append(dict(first_layer=variant, seed=r["seed"], method=m, first=ch[o[0]], second=ch[o[1]],
                             margin=v[o[0]] - v[o[1]], **{f"share:{c}": v[i] for i, c in enumerate(ch)},
                             permutation_top=ch[int(np.argmax(perm))], test_f1=r["test"]["f1_macro"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. fixed-model references
def fixed_refs():
    swaps = {}
    for p in (RESULTS / "swap_decompose").glob("*.json"):
        if p.name.startswith("."):
            continue
        x = jl(p)
        if "swap" in x:
            swaps[(x["dataset"], x["arch"], x["seed"])] = x["swap"]
    rows = []
    for p in sorted((RESULTS / "runs").glob("*__trained.json")):
        if p.name.startswith("."):
            continue
        r = jl(p)
        if r.get("condition") != "trained":
            continue
        ch = r["channels"]
        P, M = r["references"]["Permutation"], r["references"]["MeanFill"]
        S = swaps.get((r["dataset"], r["arch"], r["seed"]))
        rows.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"],
                         perm_vs_meanfill=rho(P, M), perm_vs_swap=rho(P, S) if S else np.nan,
                         meanfill_vs_swap=rho(M, S) if S else np.nan,
                         top_perm=ch[int(np.argmax(P))], top_meanfill=ch[int(np.argmax(M))],
                         top_swap=ch[int(np.argmax(S))] if S else ""))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. attention without padding
@torch.no_grad()
def attention_real(model, X, area, P):
    """Like explain.attention_importance, but each channel's attention is summed only over its tokens whose
    patch contains real image. Returns per-cell shares (masked and unmasked) and the share on padding."""
    C, N = model.C, model.N
    B0, H, W = area.shape
    g = H // P
    real = area.reshape(B0, g, P, g, P).any(4).any(2).reshape(B0, N).float()        # (n, N), row-major patches
    model.set_store(True)
    out = {k: [] for k in ("last", "mean", "rollout")}
    full = {k: [] for k in out}
    pad = {k: [] for k in out}
    for s in range(0, len(X), 32):
        xb = X[s:s + 32].to(DEV).float()
        rb = real[s:s + 32].to(DEV)
        model(xb)
        maps = [b.attn.attn.float() for b in model.blocks]
        rows = {"last": maps[-1][:, 0], "mean": torch.stack([m[:, 0] for m in maps]).mean(0)}
        T = maps[0].shape[-1]
        R = torch.eye(T, device=xb.device).expand(xb.shape[0], T, T)
        for m in maps:
            A = 0.5 * m + 0.5 * torch.eye(T, device=xb.device)
            R = (A / A.sum(-1, keepdim=True)) @ R
        rows["rollout"] = R[:, 0]
        for k, row in rows.items():
            tok = row[:, 1:].reshape(row.shape[0], C, N)
            f = tok.sum(2); r = (tok * rb[:, None, :]).sum(2)
            full[k].append((f / f.sum(1, keepdim=True)).cpu())
            out[k].append((r / r.sum(1, keepdim=True).clamp(min=1e-12)).cpu())
            pad[k].append((1 - r.sum(1) / f.sum(1)).cpu())
    model.set_store(False)
    cat = lambda d: {k: torch.cat(v).mean(0).numpy() for k, v in d.items()}
    return cat(out), cat(full), {k: float(torch.cat(v).mean()) for k, v in pad.items()}, float(real.mean())


def synapse_attention():
    if not available("synapse"):
        print("review4: skip synapse attention (data/synapse not downloaded)", flush=True)
        return pd.DataFrame()
    d = prepare("synapse")
    check_same_cells(d)
    area = real_area("synapse", d)
    X = d.Xte[d.eval_idx]
    d.Xtr, d.Xva = d.Xtr[:1].clone(), d.Xva[:1].clone()
    rows = []
    for p in sorted((RESULTS / "runs").glob("synapse__cavit__s*__trained.json")):
        if p.name.startswith("."):
            continue
        r = jl(p)
        model, tag = load_model(r, d)
        if model is None:
            print(f"review4: no saved model for {tag}", flush=True); continue
        P = d.S // int(round(model.N ** 0.5))
        masked, full, pad, real_frac = attention_real(model, X, area, P)
        ch = d.channels
        for k, name in (("last", "Attention_last"), ("mean", "Attention_mean"), ("rollout", "Attention_rollout")):
            rows.append(dict(seed=r["seed"], score=name, real_patch_fraction=real_frac, attention_on_padding=pad[k],
                             rho_masked_vs_stored=rho(masked[k], r["methods"][name]),
                             rho_masked_vs_perm=rho(masked[k], r["references"]["Permutation"]),
                             rho_masked_vs_meanfill=rho(masked[k], r["references"]["MeanFill"]),
                             rho_stored_vs_perm=rho(r["methods"][name], r["references"]["Permutation"]),
                             top_masked=ch[int(np.argmax(masked[k]))], top_stored=ch[int(np.argmax(r["methods"][name]))],
                             max_share_masked=float(masked[k].max()), min_share_masked=float(masked[k].min()),
                             **{f"masked:{c}": float(v) for c, v in zip(ch, masked[k])}))
        del model
        free_memory()
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = lambda v: "n/a" if pd.isna(v) else f"{v:.2f}"
    md = ["# Numbers for the third review (v4)", ""]

    A = ablation_margins(); A.to_csv(OUT / "ablation_margins.csv", index=False)
    md += ["## 1. Initialisation ablation: top channel and margin (issue 1)", "",
           "ResNet18 on BBBC048. Margin: share of the top channel minus the second, per seed.", "",
           "| first layer | method | n | test F1 | top (seeds) | second (seeds) | margin mean [range] | mean shares | permutation top |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = {"shared": 0, "independent": 1, "scratch": 2}
    for (v, m), g in sorted(A.groupby(["first_layer", "method"]), key=lambda t: (order.get(t[0][0], 9), t[0][1])):
        sh = ", ".join(f"{c[6:]} {g[c].mean():.3f}" for c in g.columns if c.startswith("share:"))
        md.append(f"| {v} | {m} | {len(g)} | {g.test_f1.mean():.3f} | {counts(g['first'])} | {counts(g.second)} | "
                  f"{g.margin.mean():.3f} [{g.margin.min():.3f}, {g.margin.max():.3f}] | {sh} | {counts(g.permutation_top)} |")
    md.append("")

    F = fixed_refs(); F.to_csv(OUT / "fixed_refs.csv", index=False)
    G = F.groupby(["dataset", "arch"]).agg(n=("seed", "size"), pm=("perm_vs_meanfill", "mean"), ps=("perm_vs_swap", "mean"),
                                           ms=("meanfill_vs_swap", "mean"), tp=("top_perm", counts),
                                           tm=("top_meanfill", counts), ts=("top_swap", counts)).reset_index()
    md += ["## 2. Fixed-model references against each other (N8)", "",
           "Spearman between the references' channel drops, mean over seeds (n/a: 2 channels), and each one's "
           "top channel.", "",
           "| dataset | arch | n | perm vs mean-fill | perm vs swap | mean-fill vs swap | top: permutation | top: mean-fill | top: swap |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {ARCH.get(r.arch, r.arch)} | {r.n} | {f(r.pm)} | {f(r.ps)} | {f(r.ms)} | {r.tp} | {r.tm} | {r.ts or '-'} |"
           for r in G.itertuples()]
    md.append("")

    S = synapse_attention()
    md += ["## 3. Synapse attention without padding tokens (N9)", ""]
    if len(S):
        S.to_csv(OUT / "synapse_attention_real.csv", index=False)
        md += [f"Patches with real image: {S.real_patch_fraction.iat[0]:.0%} of each channel's tokens.", "",
               "| score | n | attention on padding | rho masked vs stored | rho masked vs permutation | rho stored vs permutation | "
               "rho masked vs mean-fill | top masked (seeds) | top stored (seeds) | shares masked: min-max |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for sc, g in S.groupby("score"):
            md.append(f"| {sc} | {len(g)} | {g.attention_on_padding.mean():.2f} | {g.rho_masked_vs_stored.mean():.2f} | "
                      f"{g.rho_masked_vs_perm.mean():.2f} | {g.rho_stored_vs_perm.mean():.2f} | {g.rho_masked_vs_meanfill.mean():.2f} | "
                      f"{counts(g.top_masked)} | {counts(g.top_stored)} | {g.min_share_masked.mean():.2f}-{g.max_share_masked.mean():.2f} |")
    else:
        md.append("Skipped.")
    (RESULTS / "REVIEW4.md").write_text("\n".join(md) + "\n")
    print(f"review4: wrote {RESULTS / 'REVIEW4.md'}", flush=True)


if __name__ == "__main__":
    main()
