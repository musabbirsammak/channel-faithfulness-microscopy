"""Checks for the second review (N1, N3, N4, N5, N6). No models, no GPU.

    python -m cf.review2        # writes results/REVIEW2.md and results/review2/*.csv

1. Padding (N5). BBBC048 (55 -> 64 px) and synapse are zero-padded before standardisation, so a padded
   pixel sits at about -mean/SD of its channel, not at the training-mean baseline. Recomputes the
   input-magnitude control on the real image area only, gives the share of |x - b| that falls on padding,
   and compares IG / DeepLift / Input x Gradient with both versions of the control. Needs data/<dataset>.
2. Top-two margin (N1): share of the top channel minus the second, per seed, for IG / DeepLift / IxG.
3. Retraining's signal (N4): channels whose retraining drop is positive in every seed and above the noise
   band; does each method put exactly those channels on top?
4. Mean-fill next to permutation (N3), and the spread of permutation drops across seeds.
5. Suppressor planted signals (N6): permutation and mean-fill drops of the planted and partner channels.
"""
import json

import numpy as np
import pandas as pd
import torch

from .config import ATTR_BATCH, DATA, RESULTS, TRAIN
from .data import available, prepare
from .followup import BASELINES, make_baseline
from .magnitude import PATH_METHODS, check_same_cells

OUT = RESULTS / "review2"
ARCHS = ["resnet18", "vit", "cavit"]
INPUT_X = ["IntegratedGradients", "DeepLift", "InputXGradient"]


def runs(condition=None):
    out = []
    for p in sorted((RESULTS / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        if condition is None or r.get("condition") == condition:
            out.append(r)
    return out


def tv(a, b):
    a, b = np.clip(np.asarray(a, float), 0, None), np.clip(np.asarray(b, float), 0, None)
    return 0.5 * float(np.abs(a / max(a.sum(), 1e-12) - b / max(b.sum(), 1e-12)).sum())


# --------------------------------------------------------------------------- 1. padding
def real_area(name, d):
    """(n_eval, H, W) bool: the real image rectangle of each evaluation cell (not zero padding)."""
    sp = json.loads((DATA / name / "split.json").read_text())
    te = np.array(sp["test"])
    if TRAIN["max_train"]:
        te = te[:TRAIN["max_train"] // 2]
    X = np.load(DATA / name / "X.npy", mmap_mode="r")
    idx = te[d.eval_idx]
    raw = np.stack([np.asarray(X[i]) for i in idx])                 # (n, C, H, W)
    nz = raw.max(1) > 0
    rows, cols = nz.any(2), nz.any(1)
    return torch.from_numpy(rows[:, :, None] & cols[:, None, :])


def controls(d, area):
    """Control shares with and without padding, and the share of |x - b| on padding, per baseline.
    Random training images are drawn in cf.followup's order, as in cf.magnitude."""
    X = d.Xte[d.eval_idx]
    black = torch.cat([d.Xtr[i:i + 4096].float().amin((0, 2, 3))[None]
                       for i in range(0, len(d.Xtr), 4096)]).amin(0)
    gen = torch.Generator().manual_seed(0)
    out = {}
    for m in PATH_METHODS:
        for kind in BASELINES:
            full, real, pad = [], [], []
            for s in range(0, len(X), ATTR_BATCH):
                x = X[s:s + ATTR_BATCH].float()
                a = (x - make_baseline(kind, x, d, black, gen)).abs()
                A = area[s:s + ATTR_BATCH][:, None].float()
                f, r = a.sum((2, 3)), (a * A).sum((2, 3))
                full.append(f / f.sum(1, keepdim=True).clamp(min=1e-12))
                real.append(r / r.sum(1, keepdim=True).clamp(min=1e-12))
                pad.append(1 - r / f.clamp(min=1e-12))                  # share of each channel's |x-b| on padding
            out[(m, kind)] = dict(full=torch.cat(full).mean(0).numpy(), real=torch.cat(real).mean(0).numpy(),
                                  pad=torch.cat(pad).mean(0).numpy())
    return out


def padding_check():
    rows, cmp = [], []
    for name in ("bbbc048", "synapse"):
        if not available(name):
            print(f"review2: skip padding check for {name} (not downloaded)", flush=True); continue
        d = prepare(name)
        check_same_cells(d)
        area = real_area(name, d)
        frac = 1 - area.float().mean().item()
        X = d.Xte[d.eval_idx].float()
        padval = [float(X[:, c][~area].median()) if (~area).any() else np.nan for c in range(d.C)]
        ctrl = controls(d, area)
        ch = list(d.channels)
        for (m, kind), v in ctrl.items():
            if m != "IntegratedGradients":
                continue
            for c, cn in enumerate(ch):
                rows.append(dict(dataset=name, baseline=kind, channel=cn, padding_fraction=frac,
                                 padded_value_z=padval[c], control_full=v["full"][c], control_real=v["real"][c],
                                 share_of_abs_on_padding=v["pad"][c]))
        for r in runs("trained"):
            if r["dataset"] != name:
                continue
            for m in INPUT_X:
                if m in r["methods"]:
                    k = ("IntegratedGradients", "mean")
                    cmp.append(dict(dataset=name, arch=r["arch"], seed=r["seed"], method=m,
                                    tv_full=tv(r["methods"][m], ctrl[k]["full"]),
                                    tv_real=tv(r["methods"][m], ctrl[k]["real"]),
                                    top_method=ch[int(np.argmax(r["methods"][m]))],
                                    top_full=ch[int(np.argmax(ctrl[k]["full"]))],
                                    top_real=ch[int(np.argmax(ctrl[k]["real"]))]))
        del d
    return pd.DataFrame(rows), pd.DataFrame(cmp)


# --------------------------------------------------------------------------- 2. top-two margin
def margins():
    rows = []
    for r in runs("trained"):
        for m in INPUT_X + ["Saliency"]:
            v = r["methods"].get(m)
            if v is None:
                continue
            v = np.asarray(v, float); v = v / v.sum()
            o = np.argsort(v)[::-1]
            rows.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=m,
                             first=r["channels"][o[0]], second=r["channels"][o[1]], margin=v[o[0]] - v[o[1]]))
    for p in sorted((RESULTS / "followup").glob("*.json")):
        r = json.loads(p.read_text())
        for key, aggs in r["methods"].items():
            m, kind = key.split("|")
            if m not in PATH_METHODS or kind == "mean":
                continue
            v = np.asarray(aggs["abs_share"], float); v = v / v.sum()
            o = np.argsort(v)[::-1]
            rows.append(dict(dataset=r["dataset"], arch="resnet18", seed=r["seed"], method=f"{m} ({kind})",
                             first=r["channels"][o[0]], second=r["channels"][o[1]], margin=v[o[0]] - v[o[1]]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. retraining's signal
def retrain_signal(noise=0.03):
    full, loco = {}, {}
    for r in runs():
        if r.get("arch") != "resnet18":
            continue
        if r["condition"] == "trained":
            full[(r["dataset"], r["seed"])] = r["test"]["f1_macro"]
        elif r["condition"] == "loco":
            loco.setdefault((r["dataset"], r["channels"][r["dropped"]]), {})[r["seed"]] = r["test"]["f1_macro"]
    drops = {}
    for (ds, c), per in loco.items():
        drops.setdefault(ds, {})[c] = [full[(ds, s)] - f for s, f in per.items() if (ds, s) in full]
    targets = {ds: {c for c, v in dd.items() if min(v) > 0 and np.mean(v) > noise} for ds, dd in drops.items()}
    rows = []
    for r in runs("trained"):
        T = targets.get(r["dataset"])
        if not T:
            continue
        for m, v in {**{f"ref:{k}": v for k, v in r["references"].items()}, **r["methods"]}.items():
            o = [r["channels"][i] for i in np.argsort(v)[::-1]]
            rows.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=m,
                             target=" + ".join(sorted(T)), top_set_equals_target=float(set(o[:len(T)]) == T),
                             top1_in_target=float(o[0] in T), top=", ".join(o[:len(T)])))
    return pd.DataFrame(rows), targets


# --------------------------------------------------------------------------- 4. permutation vs mean-fill
def references():
    rows = []
    for r in runs("trained"):
        for c, cn in enumerate(r["channels"]):
            rows.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], channel=cn,
                             permutation=r["references"]["Permutation"][c], meanfill=r["references"]["MeanFill"][c]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 5. suppressor
def suppressor(min_f1=0.7):
    rows = []
    for r in runs("planted"):
        if r["variant"] != "suppressor" or r["test"]["f1_macro"] < min_f1:
            continue
        ch = r["channels"]; k, j = ch.index(r["planted_channel"]), ch.index(r["partner_channel"])
        row = dict(arch=r["arch"], seed=r["seed"], strength=r["strength"], test_f1=r["test"]["f1_macro"])
        for ref in ("Permutation", "MeanFill"):
            v = np.asarray(r["references"][ref], float)
            row[f"{ref}:planted"], row[f"{ref}:partner"] = v[k], v[j]
            row[f"{ref}:top"] = "planted" if np.argmax(v) == k else ("partner" if np.argmax(v) == j else "other")
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Checks for the second review", ""]

    P, PC = padding_check()
    md += ["## 1. Padding (N5)", ""]
    if len(P):
        P.to_csv(OUT / "padding_control.csv", index=False); PC.to_csv(OUT / "padding_vs_methods.csv", index=False)
        for ds, g in P.groupby("dataset"):
            md += [f"### {ds}: {g.padding_fraction.iat[0]:.0%} of each evaluation image is padding", "",
                   "| baseline | channel | padded value (z) | control, full image | control, real area | share of the channel's \\|x-b\\| on padding |",
                   "|---|---|---|---|---|---|"]
            md += [f"| {r.baseline} | {r.channel} | {r.padded_value_z:+.2f} | {r.control_full:.3f} | {r.control_real:.3f} | "
                   f"{r.share_of_abs_on_padding:.2f} |" for r in g.itertuples()]
            md.append("")
        S = PC.groupby(["dataset", "arch", "method"]).agg(
            n=("seed", "size"), tv_full=("tv_full", "mean"), tv_real=("tv_real", "mean"),
            top_method=("top_method", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
            top_full=("top_full", "first"), top_real=("top_real", "first")).reset_index()
        md += ["Methods against the control with and without padding (training-mean baseline). If `TV real` is much "
               "larger than `TV full`, the method's match to the control came from the padding.", "",
               "| dataset | arch | method | n | TV full | TV real | method top (seeds) | control top: full / real |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.dataset} | {r.arch} | {r.method} | {r.n} | {r.tv_full:.3f} | {r.tv_real:.3f} | {r.top_method} | "
               f"{r.top_full} / {r.top_real} |" for r in S.itertuples()]
        md.append("")
    else:
        md += ["Skipped: no padded dataset downloaded.", ""]

    M = margins(); M.to_csv(OUT / "top_two_margin.csv", index=False)
    G = M.groupby(["dataset", "arch", "method"]).agg(
        n=("seed", "size"), margin_mean=("margin", "mean"), margin_sd=("margin", "std"),
        margin_min=("margin", "min"), margin_max=("margin", "max"),
        first=("first", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
        second=("second", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items()))).reset_index()
    md += ["## 2. Top-two margin (N1)", "", "Share of the top channel minus the second, per seed. Default baseline "
           "unless named.", "", "| dataset | arch | method | n | margin mean (SD) | range | top channel (seeds) | second (seeds) |",
           "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.arch} | {r.method} | {r.n} | {r.margin_mean:.3f} ({fmt(r.margin_sd)}) | "
           f"[{r.margin_min:.3f}, {r.margin_max:.3f}] | {r.first} | {r.second} |" for r in G.itertuples()]
    md.append("")

    R, T = retrain_signal(); R.to_csv(OUT / "retrain_signal.csv", index=False)
    md += ["## 3. Retraining's signal (N4)", "", "Target: channels whose retraining drop is positive in every seed and "
           "above 0.03 on average: " + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in T.items()) + ".",
           "`exact`: share of seeds whose top-|target| channels are exactly the target; `top-1 in`: top channel is "
           "in the target. Retraining was run for ResNet18 only; the ViT rows ask whether those models' explanations "
           "find the channels the data need.", "",
           "| dataset | arch | method | n | exact | top-1 in | top channels (first seed) |", "|---|---|---|---|---|---|---|"]
    if len(R):
        H = R.groupby(["dataset", "arch", "method"]).agg(n=("seed", "size"), exact=("top_set_equals_target", "mean"),
                                                           top1=("top1_in_target", "mean"), top=("top", "first")).reset_index()
        md += [f"| {r.dataset} | {r.arch} | {r.method} | {r.n} | {r.exact:.2f} | {r.top1:.2f} | {r.top} |"
               for r in H.itertuples()]
    md.append("")

    F = references(); F.to_csv(OUT / "permutation_vs_meanfill.csv", index=False)
    Q = F.groupby(["dataset", "arch", "channel"], sort=False).agg(
        permutation_mean=("permutation", "mean"), permutation_sd=("permutation", "std"),
        permutation_min=("permutation", "min"), permutation_max=("permutation", "max"),
        meanfill_mean=("meanfill", "mean"), meanfill_sd=("meanfill", "std")).reset_index()
    md += ["## 4. Permutation and mean-fill drops (N3)", "", "Drop in macro-F1 of the trained model, mean (SD) "
           "and range over seeds.", "", "| dataset | arch | channel | permutation | range | mean-fill |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.arch} | {r.channel} | {r.permutation_mean:.3f} ({fmt(r.permutation_sd)}) | "
           f"[{r.permutation_min:.3f}, {r.permutation_max:.3f}] | {r.meanfill_mean:.3f} ({fmt(r.meanfill_sd)}) |"
           for r in Q.itertuples()]
    md.append("")

    U = suppressor(); U.to_csv(OUT / "suppressor_drops.csv", index=False)
    md += ["## 5. Suppressor planted signals (N6)", "", "Learned models only (test macro-F1 >= 0.7). Drops in "
           "macro-F1 for the planted channel k and the partner (suppressor) channel j.", ""]
    if len(U):
        cols = list(U.columns)
        md += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join(fmt(v) if isinstance(v, float) else str(v) for v in r) + " |"
               for r in U.itertuples(index=False)]
    else:
        md.append("No learned suppressor models found.")
    (RESULTS / "REVIEW2.md").write_text("\n".join(md) + "\n")
    print(f"review2: wrote {RESULTS / 'REVIEW2.md'}", flush=True)


if __name__ == "__main__":
    main()
