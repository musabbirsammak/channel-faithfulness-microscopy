"""Second review, N2 and N3. Needs data/<dataset> and the saved models in results/models (models.tar.gz).

1. Across-cell channel swap (N3): a third fixed-model reference. Channel c of every test cell is replaced
   by channel c of another, randomly chosen test cell, so the input stays on the data distribution of each
   channel (unlike shuffling pixels within a cell, or setting the channel to its mean). Drop in test
   macro-F1, averaged over repeats, next to the stored permutation, mean-fill and retraining drops.
2. Input x gradient decomposition (N2): for Integrated Gradients, DeepLift and Input x Gradient (baseline 0
   = training mean) the attribution is |A| = |x - b| * |g~| per pixel, so each cell's channel share is
   proportional to kappa_c * w_c, with
       kappa_c = sum |x_c - b_c| / sum over channels       (the input part; the control of cf.magnitude)
       w_c     = sum |A_c| / sum |x_c - b_c|               (the gradient part: |x - b|-weighted mean |g~|)
   w is reported normalised over channels, next to Saliency (sum |g| per channel, unweighted).

    python -m cf.swap_decompose                          # all datasets, all architectures
    python -m cf.swap_decompose --archs resnet18         # quicker
    CF_DEVICE=mps python -m cf.swap_decompose            # Apple GPU
Restartable: each model's result goes to results/swap_decompose/<tag>.json and is skipped next time.
Report: results/SWAP_DECOMPOSE.md.
"""
import argparse, gc, json, time, traceback, warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from . import explain
from .config import RESULTS
from .data import available, prepare
from .explain import captum_methods
from .magnitude import check_same_cells
from .models import build
from .train import DEV, logits

warnings.filterwarnings("ignore", category=UserWarning, module="captum")   # Captum's hook notices
OUT = RESULTS / "swap_decompose"
DATASETS = ["apoptosis", "bbbc048", "synapse"]
DECOMP = ["IntegratedGradients", "DeepLift", "InputXGradient"]
BATCH = 32                      # cells per attribution batch (IG runs BATCH x 4 path points at once)


def free_memory():
    gc.collect()
    if DEV.type == "mps":
        torch.mps.empty_cache()
    elif DEV.type == "cuda":
        torch.cuda.empty_cache()


def load_model(r, d):
    tag = f"{r['dataset']}__{r['arch']}__s{r['seed']}__trained"
    p = RESULTS / "models" / f"{tag}.pt"
    if not p.exists():
        return None, tag
    m = build(r["arch"], d.C, d.S, d.n_classes, pretrained=False)
    m.load_state_dict(torch.load(p, map_location="cpu"))
    return m.to(DEV).eval(), tag


def swap(model, X, y, C, repeats, seed=0):
    gen = torch.Generator().manual_seed(seed)
    yy = y.numpy()
    f1 = lambda p: f1_score(yy, p, average="macro")
    base = f1(logits(model, X).argmax(1).numpy())
    out = []
    n, bs = len(X), 128
    for c in range(C):
        vals = []
        for _ in range(repeats):
            perm = torch.randperm(n, generator=gen)
            same = perm == torch.arange(n)
            perm[same] = (perm[same] + 1) % n                       # never a cell's own channel
            pred = []
            for s0 in range(0, n, bs):                              # batch by batch: no copy of the test set
                xb = X[s0:s0 + bs].clone()
                xb[:, c] = X[perm[s0:s0 + bs], c]
                pred.append(logits(model, xb).argmax(1))
            vals.append(base - f1(torch.cat(pred).numpy()))
        out.append(float(np.mean(vals)))
    return base, out


def decompose(model, X, y):
    meths = captum_methods(model)
    acc = {m: dict(kappa=[], w=[], share=[]) for m in DECOMP}
    sal = []
    for s in range(0, len(X), BATCH):
        x, t = X[s:s + BATCH].to(DEV).float(), y[s:s + BATCH].to(DEV)
        absx = x.abs().sum((2, 3)).cpu()                                 # |x - b| with b = 0
        kap = absx / absx.sum(1, keepdim=True).clamp(min=1e-12)
        for m in DECOMP:
            A = meths[m](x, t).detach().float().abs().sum((2, 3)).cpu()
            w = A / absx.clamp(min=1e-12)
            acc[m]["kappa"].append(kap)
            acc[m]["w"].append(w / w.sum(1, keepdim=True).clamp(min=1e-12))
            acc[m]["share"].append(A / A.sum(1, keepdim=True).clamp(min=1e-12))
        g = meths["Saliency"](x, t).detach().float().abs().sum((2, 3)).cpu()
        sal.append(g / g.sum(1, keepdim=True).clamp(min=1e-12))
    res = {m: {k: torch.cat(v).mean(0).tolist() for k, v in a.items()} for m, a in acc.items()}
    res["Saliency"] = {"share": torch.cat(sal).mean(0).tolist()}
    return res


def run(datasets, archs, repeats, do_swap, do_decomp):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        if not available(name):
            print(f"swap_decompose: skip {name} (not downloaded)", flush=True); continue
        d = prepare(name)
        check_same_cells(d)
        d.Xtr, d.Xva = d.Xtr[:1].clone(), d.Xva[:1].clone()          # only the test set is needed: free the rest
        free_memory()
        for p in sorted((RESULTS / "runs").glob(f"{name}__*__s*__trained.json")):
            r = json.loads(p.read_text())
            if r["arch"] not in archs:
                continue
            out_p = OUT / p.name
            rec = json.loads(out_p.read_text()) if out_p.exists() else {}
            need_swap, need_dec = do_swap and "swap" not in rec, do_decomp and "decomposition" not in rec
            if not (need_swap or need_dec):
                continue
            model, tag = load_model(r, d)
            if model is None:
                print(f"swap_decompose: no saved model for {tag}; skipped", flush=True); continue
            try:
                t0 = time.time()
                rec.update(dataset=name, arch=r["arch"], seed=r["seed"], channels=d.channels)
                if need_swap:
                    base, sw = swap(model, d.Xte, d.yte, d.C, repeats)
                    rec.update(swap=sw, swap_base_f1=base, stored_base_f1=r.get("ref_base_f1"), repeats=repeats)
                if need_dec:
                    rec["decomposition"] = decompose(model, d.Xte[d.eval_idx], d.yte[d.eval_idx])
                out_p.write_text(json.dumps(rec, indent=1))
                print(f"[{time.strftime('%H:%M:%S')}] done {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            except Exception:
                traceback.print_exc()
            del model
            free_memory()
        del d
        free_memory()
    report()


def loco_drops():
    full, out = {}, {}
    for p in (RESULTS / "runs").glob("*__resnet18__s*__*.json"):
        r = json.loads(p.read_text())
        if r["condition"] == "trained":
            full[(r["dataset"], r["seed"])] = r["test"]["f1_macro"]
    for p in (RESULTS / "runs").glob("*__resnet18__s*__loco*.json"):
        r = json.loads(p.read_text())
        if (r["dataset"], r["seed"]) in full:
            out.setdefault((r["dataset"], r["seed"]), {})[r["dropped"]] = full[(r["dataset"], r["seed"])] - r["test"]["f1_macro"]
    return {k: [v[c] for c in sorted(v)] for k, v in out.items()}


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return spearmanr(a, b)[0] if len(a) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def report():
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    if not recs:
        print("swap_decompose: nothing to report"); return
    runs = {(r["dataset"], r["arch"], r["seed"]): r for r in
            (json.loads(p.read_text()) for p in (RESULTS / "runs").glob("*__trained.json"))}
    loco = loco_drops()
    md = ["# Across-cell swap and input x gradient decomposition (second review, N2, N3)", ""]

    # 1. swap
    rows, agree = [], []
    for x in recs:
        if "swap" not in x:
            continue
        r = runs[(x["dataset"], x["arch"], x["seed"])]
        P, M, S = r["references"]["Permutation"], r["references"]["MeanFill"], x["swap"]
        for c, cn in enumerate(x["channels"]):
            rows.append(dict(dataset=x["dataset"], arch=x["arch"], seed=x["seed"], channel=cn,
                             swap=S[c], permutation=P[c], meanfill=M[c]))
        a = dict(dataset=x["dataset"], arch=x["arch"], seed=x["seed"], swap_vs_perm=rho(S, P), swap_vs_meanfill=rho(S, M),
                 top_swap=x["channels"][int(np.argmax(S))], top_perm=x["channels"][int(np.argmax(P))],
                 top_meanfill=x["channels"][int(np.argmax(M))],
                 base_f1_diff=abs(x["swap_base_f1"] - x["stored_base_f1"]) if x.get("stored_base_f1") is not None else np.nan)
        L = loco.get((x["dataset"], x["seed"])) if x["arch"] == "resnet18" else None
        a["swap_vs_retrain"] = rho(S, L) if L else np.nan
        a["perm_vs_retrain"] = rho(P, L) if L else np.nan
        agree.append(a)
    if rows:
        D, A = pd.DataFrame(rows), pd.DataFrame(agree)
        D.to_csv(OUT / "swap_drops.csv", index=False); A.to_csv(OUT / "swap_agreement.csv", index=False)
        md += ["## 1. Across-cell channel swap (N3)", "",
               f"Largest difference between the base macro-F1 recomputed here and the stored one: "
               f"{A.base_f1_diff.max():.4f} (should be about 0).", "",
               "Drop in test macro-F1, mean (SD) over seeds.", "",
               "| dataset | arch | channel | swap | permutation | mean-fill |", "|---|---|---|---|---|---|"]
        G = D.groupby(["dataset", "arch", "channel"], sort=False).agg(
            s=("swap", "mean"), s_sd=("swap", "std"), p=("permutation", "mean"), m=("meanfill", "mean")).reset_index()
        md += [f"| {r.dataset} | {r.arch} | {r.channel} | {r.s:.3f} ({0 if pd.isna(r.s_sd) else r.s_sd:.3f}) | {r.p:.3f} | {r.m:.3f} |"
               for r in G.itertuples()]
        H = A.groupby(["dataset", "arch"]).agg(
            n=("seed", "size"), swap_vs_perm=("swap_vs_perm", "mean"), swap_vs_meanfill=("swap_vs_meanfill", "mean"),
            swap_vs_retrain=("swap_vs_retrain", "mean"), perm_vs_retrain=("perm_vs_retrain", "mean"),
            top_swap=("top_swap", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())),
            top_perm=("top_perm", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items()))).reset_index()
        f = lambda v: "n/a" if pd.isna(v) else f"{v:.2f}"
        md += ["", "Rank agreement (Spearman, mean over seeds; retraining: ResNet18, retrained seeds only).", "",
               "| dataset | arch | n | swap vs permutation | swap vs mean-fill | swap vs retraining | permutation vs retraining | top: swap | top: permutation |",
               "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.dataset} | {r.arch} | {r.n} | {f(r.swap_vs_perm)} | {f(r.swap_vs_meanfill)} | {f(r.swap_vs_retrain)} | "
               f"{f(r.perm_vs_retrain)} | {r.top_swap} | {r.top_perm} |" for r in H.itertuples()]
        md.append("")

    # 2. decomposition
    rows = []
    for x in recs:
        dec = x.get("decomposition")
        if not dec:
            continue
        r = runs[(x["dataset"], x["arch"], x["seed"])]
        for c, cn in enumerate(x["channels"]):
            row = dict(dataset=x["dataset"], arch=x["arch"], seed=x["seed"], channel=cn,
                       saliency=dec["Saliency"]["share"][c])
            for m in DECOMP:
                row[f"{m}:kappa"], row[f"{m}:w"], row[f"{m}:share"] = (dec[m][k][c] for k in ("kappa", "w", "share"))
                row[f"{m}:stored"] = np.asarray(r["methods"][m])[c] / max(sum(r["methods"][m]), 1e-12)
            rows.append(row)
    if rows:
        D = pd.DataFrame(rows)
        D.to_csv(OUT / "decomposition.csv", index=False)
        chk = max((D[f"{m}:share"] - D[f"{m}:stored"]).abs().max() for m in DECOMP)
        md += ["## 2. Decomposition of input-multiplied attributions (N2)", "",
               "Per channel, mean over evaluation cells and seeds: `kappa` input part (share of |x - b|), `w` gradient "
               "part (|x - b|-weighted mean |gradient|, normalised over channels), `share` the method's channel share "
               "(proportional to kappa x w per cell), and Saliency (unweighted |gradient|). A flat `w` means the method "
               "follows kappa; a `w` that ranks channels like Saliency means the model's gradients get through.",
               f"Largest difference between `share` recomputed here and the stored shares: {chk:.3f} (should be small).", ""]
        for m in DECOMP:
            G = D.groupby(["dataset", "arch", "channel"], sort=False).agg(
                k=(f"{m}:kappa", "mean"), w=(f"{m}:w", "mean"), w_sd=(f"{m}:w", "std"), s=(f"{m}:share", "mean"),
                sal=("saliency", "mean")).reset_index()
            md += [f"### {m}", "", "| dataset | arch | channel | kappa | w (SD) | share | Saliency |", "|---|---|---|---|---|---|---|"]
            md += [f"| {r.dataset} | {r.arch} | {r.channel} | {r.k:.3f} | {r.w:.3f} ({0 if pd.isna(r.w_sd) else r.w_sd:.3f}) | "
                   f"{r.s:.3f} | {r.sal:.3f} |" for r in G.itertuples()]
            md.append("")
    (RESULTS / "SWAP_DECOMPOSE.md").write_text("\n".join(md) + "\n")
    print(f"swap_decompose: wrote {RESULTS / 'SWAP_DECOMPOSE.md'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--archs", nargs="*", default=["resnet18", "vit", "cavit"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--no-decompose", action="store_true")
    ap.add_argument("--batch", type=int, default=BATCH, help="cells per attribution batch; lower it if memory runs out")
    ap.add_argument("--report", action="store_true", help="only write the report")
    a = ap.parse_args()
    BATCH = a.batch
    explain.ATTR_BATCH = a.batch            # captum_methods reads it for IG's internal batch
    print(f"device: {DEV}", flush=True)
    if a.report:
        report()
    else:
        run(a.datasets, a.archs, a.repeats, not a.no_swap, not a.no_decompose)
