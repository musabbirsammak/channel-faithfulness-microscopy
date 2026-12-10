"""Follow-up checks on ResNet18 (apoptosis and BBBC048, 5 seeds each). No GPU-heavy models.

1. Baseline sensitivity: Integrated Gradients and DeepLift with four baselines
   (training mean, per-channel black, blurred image, a random training image).
2. Aggregation: every attribution map summarised three ways
   (share of absolute attribution, signed sum, PXPermute-style median of pixel values).

The trained ResNet18 models of the main run are reused when results/models holds them; otherwise a model is
retrained with the main settings. The permutation reference is recomputed on the same model.
    python -m cf.followup            # runs what is missing, then writes results/FOLLOWUP.md
"""
import json, math, warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torchvision.transforms.functional import gaussian_blur

from . import explain
from .config import ATTR_BATCH, IG_STEPS, RESULTS, SEEDS
from .data import available, prepare
from .models import build
from .train import DEV, scores, train_model

warnings.filterwarnings("ignore", message=".*constant.*")
OUT = RESULTS / "followup"
DATASETS = ["apoptosis", "bbbc048"]
BASELINES = ["mean", "black", "blur", "train_image"]
AGGS = ["abs_share", "signed_sum", "pixel_median"]
PUBLISHED_TOP = {"apoptosis": {"IntegratedGradients": "Brightfield", "DeepLift": "Brightfield",
                               "LRP": "Brightfield", "GuidedGradCAM": "MFG-E8-eGFP"}}   # PXPermute, mean over folds


def make_baseline(kind, x, d, black, gen):
    if kind == "mean":                      # training mean = 0 after standardisation (main analysis)
        return torch.zeros_like(x)
    if kind == "black":                     # each channel at its training minimum
        return black.view(1, -1, 1, 1).expand_as(x).clone()
    if kind == "blur":                      # same cell, spatial detail removed
        sigma = d.S / 16
        k = 2 * math.ceil(3 * sigma) + 1
        return gaussian_blur(x, [k, k], [sigma, sigma])
    if kind == "train_image":               # a random training cell per input
        idx = torch.randint(0, len(d.Xtr), (x.shape[0],), generator=gen)
        return d.Xtr[idx].to(x.device).float()
    raise ValueError(kind)


def aggregate(A):
    """(B, C, H, W) attribution -> per-cell (B, C) values for each aggregation."""
    A = A.detach().float()
    a = A.abs().sum((2, 3))
    return {"abs_share": (a / a.sum(1, keepdim=True).clamp(min=1e-12)).cpu(),
            "signed_sum": A.sum((2, 3)).cpu(),
            "pixel_median": A.flatten(2).median(2).values.cpu()}


def summarise(per_cell):
    """Per-cell values -> one channel vector: mean over cells, except pixel_median (median over cells)."""
    return {g: (v.median(0).values if g == "pixel_median" else v.mean(0)).numpy().tolist()
            for g, v in per_cell.items()}


def attribute_all(model, d):
    from captum.attr import (IntegratedGradients, DeepLift, InputXGradient, Saliency, GuidedGradCam, LRP)
    X, y = d.Xte[d.eval_idx], d.yte[d.eval_idx]
    black = torch.cat([d.Xtr[i:i + 4096].float().amin((0, 2, 3), keepdim=False)[None]
                       for i in range(0, len(d.Xtr), 4096)]).amin(0).to(DEV)
    gen = torch.Generator().manual_seed(0)
    jobs = {f"IntegratedGradients|{b}": (lambda x, t, b=b: IntegratedGradients(model).attribute(
                x, baselines=make_baseline(b, x, d, black, gen), target=t, n_steps=IG_STEPS,
                internal_batch_size=ATTR_BATCH * 4)) for b in BASELINES}
    jobs.update({f"DeepLift|{b}": (lambda x, t, b=b: DeepLift(model).attribute(
                x, baselines=make_baseline(b, x, d, black, gen), target=t)) for b in BASELINES})
    jobs.update({"InputXGradient|none": lambda x, t: InputXGradient(model).attribute(x, target=t),
                 "Saliency|none": lambda x, t: Saliency(model).attribute(x, target=t, abs=True),
                 "GuidedGradCAM|none": lambda x, t: GuidedGradCam(model, model.layer4).attribute(x, target=t),
                 "LRP|none": lambda x, t: LRP(model).attribute(x, target=t)})
    out, errors = {}, {}
    for name, fn in jobs.items():
        try:
            parts = []
            for s in range(0, len(X), ATTR_BATCH):
                xb = X[s:s + ATTR_BATCH].to(DEV).float().requires_grad_()
                parts.append(aggregate(fn(xb, y[s:s + ATTR_BATCH].to(DEV))))
                model.zero_grad(set_to_none=True)
            out[name] = summarise({g: torch.cat([p[g] for p in parts]) for g in AGGS})
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {str(e)[:300]}"
    return out, errors


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        if not available(name):
            print(f"followup: skip {name} (not downloaded)", flush=True); continue
        d = prepare(name)
        for seed in SEEDS:
            f = OUT / f"{name}__resnet18__s{seed}.json"
            if f.exists():
                continue
            saved = RESULTS / "models" / f"{name}__resnet18__s{seed}__trained.pt"
            if saved.exists():                                   # the main run's own model
                model = build("resnet18", d.C, d.S, d.n_classes, pretrained=False).to(DEV)
                model.load_state_dict(torch.load(saved, map_location=DEV))
                model.eval()
                tr = {"source": "main run model"}
            else:
                model, tr = train_model("resnet18", d.Xtr, d.ytr, d.Xva, d.yva, d.n_classes, seed)
                tr["source"] = "retrained"
            base, refs = explain.reference_importance(model, d.Xte, d.yte, d.C)
            methods, errors = attribute_all(model, d)
            rec = dict(dataset=name, seed=seed, channels=d.channels, test=scores(model, d.Xte, d.yte),
                       references={k: [float(v[c]) for c in range(d.C)] for k, v in refs.items()},
                       methods=methods, errors=errors, train={k: v for k, v in tr.items() if k != "history"})
            f.write_text(json.dumps(rec, indent=1))
            print(f"followup: done {f.stem}  test F1 {rec['test']['f1_macro']:.3f}", flush=True)
        del d


def report():
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    if not recs:
        print("followup: no results"); return
    rows = []
    for r in recs:
        ch, perm = r["channels"], r["references"]["Permutation"]
        for key, aggs in r["methods"].items():
            m, b = key.split("|")
            for g, v in aggs.items():
                rho = spearmanr(v, perm)[0] if len(ch) >= 3 and np.ptp(v) > 0 else np.nan
                rows.append(dict(dataset=r["dataset"], seed=r["seed"], method=m, baseline=b, aggregation=g,
                                 top=ch[int(np.argmax(v))], perm_top=ch[int(np.argmax(perm))],
                                 top1=float(np.argmax(v) == np.argmax(perm)), spearman=rho))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "followup_long.csv", index=False)
    src = sorted({r["train"].get("source", "retrained") for r in recs})
    md = ["# Follow-up checks (ResNet18)", "", "Models: " + ", ".join(src) + ".", "",
          "Accuracy (test macro-F1): " + "; ".join(
              f"{ds} {np.mean([r['test']['f1_macro'] for r in recs if r['dataset'] == ds]):.3f}"
              f" (n={sum(r['dataset'] == ds for r in recs)})" for ds in sorted({r['dataset'] for r in recs})), ""]

    # 1. baseline sensitivity: absolute shares, agreement with permutation
    b = T[(T.aggregation == "abs_share") & T.method.isin(["IntegratedGradients", "DeepLift"])]
    tab = b.groupby(["dataset", "method", "baseline"]).agg(top1=("top1", "mean"), spearman=("spearman", "mean"),
                                                           top=("top", lambda s: s.mode().iat[0])).reset_index()
    tab.to_csv(OUT / "baseline_sensitivity.csv", index=False)
    md += ["## 1. Baseline sensitivity (share of absolute attribution)", "",
           "`top1`: share of seeds whose top channel matches permutation; `top`: most common top channel.", "",
           "| dataset | method | baseline | top-1 vs permutation | Spearman | most common top channel |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.method} | {r.baseline} | {r.top1:.2f} | "
           f"{'n/a' if np.isnan(r.spearman) else f'{r.spearman:.2f}'} | {r.top} |" for r in tab.itertuples()]

    # 2. aggregation: training-mean baseline (or none), all methods
    a = T[T.baseline.isin(["mean", "none"])]
    tab2 = a.groupby(["dataset", "method", "aggregation"]).agg(top1=("top1", "mean"),
                                                               top=("top", lambda s: s.mode().iat[0])).reset_index()
    tab2.to_csv(OUT / "aggregation.csv", index=False)
    md += ["", "## 2. Aggregation (training-mean baseline where a baseline is used)", "",
           "| dataset | method | aggregation | top-1 vs permutation | most common top channel | PXPermute published top |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.method} | {r.aggregation} | {r.top1:.2f} | {r.top} | "
           f"{PUBLISHED_TOP.get(r.dataset, {}).get(r.method, '')} |" for r in tab2.itertuples()]
    errs = {f"{r['dataset']} s{r['seed']}": r["errors"] for r in recs if r["errors"]}
    if errs:
        md += ["", "## Methods that could not run", "", "```", json.dumps(errs, indent=1)[:3000], "```"]
    (RESULTS / "FOLLOWUP.md").write_text("\n".join(md) + "\n")
    print(f"followup: wrote {RESULTS / 'FOLLOWUP.md'}", flush=True)


if __name__ == "__main__":
    print(f"device: {DEV}", flush=True)
    run()
    report()
