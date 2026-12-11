"""Input-magnitude control (reviewer point W3). Needs data and saved results, no models, no GPU.

Input x Gradient, Integrated Gradients and DeepLift multiply by (x - baseline). Their channel shares
could therefore follow the size of |x - baseline| in each channel rather than the model's gradients.
This script computes that size directly, with the same cells, baselines and reduction as the attribution
methods (share of the absolute value per channel, per cell, averaged over cells):

    control_c = mean over cells of  sum_hw |x_c - b_c|  /  sum_c' sum_hw |x_c' - b_c'|

and compares it with the stored channel rankings of IG, DeepLift and Input x Gradient (and with
permutation and remove-and-retrain).

If the control reproduces the methods' rankings, those rankings are explained by input magnitude.

    python -m cf.magnitude            # writes results/MAGNITUDE.md and results/magnitude/
Inputs: data/<dataset>/ (python -m cf.download ...) and results/ from the main run (runs/, followup/, percell/).
"""
import json, warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .config import ATTR_BATCH, RESULTS
from .data import available, prepare
from .followup import BASELINES, make_baseline

warnings.filterwarnings("ignore", message=".*constant.*")
OUT = RESULTS / "magnitude"
DATASETS = ["apoptosis", "bbbc048", "synapse"]
PATH_METHODS = ["IntegratedGradients", "DeepLift"]     # use a baseline; order as in cf.followup


def check_same_cells(d):
    """Stop if the rebuilt split or evaluation subset differs from the one the results were computed on."""
    run = RESULTS / "runs" / f"{d.name}__resnet18__s0__trained.json"
    pc = RESULTS / "percell" / f"{d.name}__resnet18__s0__trained.npz"
    if not run.exists() or not pc.exists():
        raise SystemExit(f"magnitude: {run} or {pc} is missing: put the main run's results in {RESULTS}")
    r = json.loads(run.read_text())
    got = dict(n_train=len(d.ytr), n_val=len(d.yva), n_test=len(d.yte), n_eval=len(d.eval_idx))
    want = {k: r[k] for k in got}
    ev_y = np.load(pc)["eval_y"].astype(np.int64)
    same_y = len(ev_y) == len(d.eval_idx) and np.array_equal(ev_y, d.yte[d.eval_idx].numpy())
    if got != want or not same_y or list(d.channels) != list(r["channels"]):
        raise SystemExit(f"magnitude: {d.name}: split or evaluation cells differ from the stored results "
                         f"(rebuilt {got}, stored {want}, same eval labels: {same_y}). "
                         f"Delete data/{d.name}/split.json only if it was not made by the main run.")
    print(f"magnitude: {d.name}: same split and evaluation cells as the stored results "
          f"({got['n_eval']} cells)", flush=True)


def control(d):
    """Share of sum |x - b| per channel, for each baseline. Random training images are drawn in the same
    order as cf.followup (IG's four baselines, then DeepLift's), so train_image matches each method's draws."""
    X = d.Xte[d.eval_idx]
    black = torch.cat([d.Xtr[i:i + 4096].float().amin((0, 2, 3))[None]
                       for i in range(0, len(d.Xtr), 4096)]).amin(0)
    gen = torch.Generator().manual_seed(0)
    out = {}
    for m in PATH_METHODS:
        for kind in BASELINES:
            parts = []
            for s in range(0, len(X), ATTR_BATCH):
                x = X[s:s + ATTR_BATCH].float()
                a = (x - make_baseline(kind, x, d, black, gen)).abs().sum((2, 3))
                parts.append(a / a.sum(1, keepdim=True).clamp(min=1e-12))
            out[(m, kind)] = torch.cat(parts).mean(0).numpy()
    return out


def compare(ctrl, v, ch):
    ctrl, v = np.asarray(ctrl, float), np.asarray(v, float)
    rho = spearmanr(ctrl, v)[0] if len(ch) >= 3 and np.ptp(ctrl) > 0 and np.ptp(v) > 0 else np.nan
    vp = np.clip(v, 0, None)                    # retraining drops can be negative; TV needs shares
    return dict(control_top=ch[int(np.argmax(ctrl))], method_top=ch[int(np.argmax(v))],
                same_top=float(np.argmax(ctrl) == np.argmax(v)), spearman=rho,
                tv=0.5 * float(np.abs(ctrl / ctrl.sum() - vp / max(vp.sum(), 1e-12)).sum()))


def loco_vectors(name):
    """Remove-and-retrain drop per channel, per seed (ResNet18), from results/runs."""
    full, drop = {}, {}
    for p in (RESULTS / "runs").glob(f"{name}__resnet18__s*__*.json"):
        r = json.loads(p.read_text())
        if r["condition"] == "trained":
            full[r["seed"]] = r["test"]["f1_macro"]
        elif r["condition"] == "loco":
            drop.setdefault(r["seed"], {})[r["dropped"]] = r["test"]["f1_macro"]
    return {s: [full[s] - d[c] for c in sorted(d)] for s, d in drop.items() if s in full}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ctrl_rows = [], []
    for name in DATASETS:
        if not available(name):
            print(f"magnitude: skip {name} (not downloaded)", flush=True); continue
        d = prepare(name)
        check_same_cells(d)
        ch = list(d.channels)
        ctrl = control(d)
        for (m, kind), v in ctrl.items():
            ctrl_rows.append(dict(dataset=name, for_method=m, baseline=kind, top=ch[int(np.argmax(v))],
                                  **{f"share:{c}": float(x) for c, x in zip(ch, v)}))
        loco = loco_vectors(name)

        # (a) follow-up runs: IG and DeepLift with all four baselines (ResNet18; apoptosis and BBBC048)
        for p in sorted((RESULTS / "followup").glob(f"{name}__resnet18__s*.json")):
            r = json.loads(p.read_text())
            perm = r["references"]["Permutation"]
            for key, aggs in r["methods"].items():
                m, kind = key.split("|")
                if m not in PATH_METHODS:
                    continue
                c = compare(ctrl[(m, kind)], aggs["abs_share"], ch)
                rows.append(dict(dataset=name, source="followup", arch="resnet18", seed=r["seed"], method=m,
                                 baseline=kind, perm_top=ch[int(np.argmax(perm))],
                                 loco_top=ch[int(np.argmax(loco[r["seed"]]))] if r["seed"] in loco else "", **c))

        # (b) main runs: training-mean baseline, every architecture; Input x Gradient has baseline 0 = mean
        for p in sorted((RESULTS / "runs").glob(f"{name}__*__s*__trained.json")):
            r = json.loads(p.read_text())
            perm = r["references"]["Permutation"]
            for m in PATH_METHODS + ["InputXGradient"]:
                if m not in r["methods"]:
                    continue
                c = compare(ctrl[("IntegratedGradients", "mean")], r["methods"][m], ch)
                rows.append(dict(dataset=name, source="main", arch=r["arch"], seed=r["seed"], method=m,
                                 baseline="mean", perm_top=ch[int(np.argmax(perm))],
                                 loco_top=ch[int(np.argmax(loco[r["seed"]]))]
                                 if r["arch"] == "resnet18" and r["seed"] in loco else "", **c))
        # (c) the control itself against the references
        for s, lv in loco.items():
            c = compare(ctrl[("IntegratedGradients", "mean")], lv, ch)
            rows.append(dict(dataset=name, source="reference", arch="resnet18", seed=s, method="RemoveAndRetrain",
                             baseline="mean", perm_top="", loco_top=ch[int(np.argmax(lv))], **c))
        del d
    if not rows:
        print("magnitude: nothing to compare"); return
    T, C = pd.DataFrame(rows), pd.DataFrame(ctrl_rows)
    T.to_csv(OUT / "magnitude_long.csv", index=False)
    C.to_csv(OUT / "control_shares.csv", index=False)
    report(T, C)


def report(T, C):
    md = ["# Input-magnitude control (reviewer W3)", "",
          "Control: each channel's share of sum |x - baseline|, per cell, averaged over the same evaluation cells "
          "as the attribution methods. No model is used.", "",
          "## Control shares", "", "| dataset | baseline | top channel | shares |", "|---|---|---|---|"]
    for _, r in C[C.for_method == "IntegratedGradients"].iterrows():
        sh = {k[6:]: v for k, v in r.items() if k.startswith("share:") and not pd.isna(v)}
        md.append(f"| {r.dataset} | {r.baseline} | {r.top} | " + ", ".join(f"{k} {v:.3f}" for k, v in sh.items()) + " |")
    g = T.groupby(["dataset", "source", "arch", "method", "baseline"]).agg(
        n=("seed", "size"), same_top=("same_top", "mean"), spearman=("spearman", "mean"), tv=("tv", "mean"),
        control_top=("control_top", lambda s: s.mode().iat[0]), method_top=("method_top", lambda s: s.mode().iat[0]),
        perm_top=("perm_top", lambda s: s.mode().iat[0]), loco_top=("loco_top", lambda s: s.mode().iat[0])).reset_index()
    g.to_csv(OUT / "magnitude_summary.csv", index=False)
    md += ["", "## Does the control reproduce each method?", "",
           "`same top`: share of seeds where the method's top channel equals the control's. "
           "`TV`: total-variation distance between the two channel-share vectors (0 = identical, 1 = disjoint).", "",
           "| dataset | source | arch | method | baseline | n | same top | Spearman | TV | control top | method top | permutation top | retraining top |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.source} | {r.arch} | {r.method} | {r.baseline} | {r.n} | {r.same_top:.2f} | "
           f"{'n/a' if pd.isna(r.spearman) else f'{r.spearman:.2f}'} | {r.tv:.3f} | {r.control_top} | {r.method_top} | "
           f"{r.perm_top or '-'} | {r.loco_top or '-'} |" for r in g.itertuples()]
    md += ["", "Reading: if `same top` is near 1 and TV is small wherever IG/DeepLift agree with retraining, "
           "the agreement with retraining is explained by input magnitude."]
    (RESULTS / "MAGNITUDE.md").write_text("\n".join(md) + "\n")
    print(f"magnitude: wrote {RESULTS / 'MAGNITUDE.md'}", flush=True)


if __name__ == "__main__":
    run()
