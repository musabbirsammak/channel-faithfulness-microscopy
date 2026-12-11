"""Is the collapse of IG / DeepLift onto input magnitude caused by ResNet18's shared first-layer filter?
(Second review, N5.) Trains ResNet18 two more ways and compares with the main runs:

  shared       the main runs: ImageNet weights, every input channel starts from the same averaged RGB filter
  independent  ImageNet weights, but a randomly initialised first convolution (each channel its own filters)
  scratch      no pretraining at all

    python -m cf.init_ablation                      # BBBC048, 5 seeds x 2 variants = 10 trainings (needs a GPU,
    CF_DEVICE=mps python -m cf.init_ablation        #   or Apple's GPU on a Mac), then writes the report
    python -m cf.init_ablation --report             # report only, from what is already trained
    python -m cf.init_ablation --dataset apoptosis --variants independent --baselines
                                                    # third review, issue 4: does the baseline effect on
                                                    #   apoptosis survive an independent first layer?

Runs go to results/init_ablation/ (not results/runs/), so the main tables are unchanged. Restartable: a
finished seed is skipped. Report: results/INIT_ABLATION.md (BBBC048) or results/INIT_ABLATION_<dataset>.md.
--baselines also runs cf.followup's baseline and aggregation attributions on the ablation models and
compares them with the shared-initialisation models' results in results/followup/.
"""
import argparse, json, time, traceback

import numpy as np
import pandas as pd
import torch

from .config import RESULTS, SEEDS
from .data import prepare
from .followup import BASELINES, attribute_all
from .magnitude import check_same_cells, control
from .models import build
from .review2 import controls, real_area, tv
from .run import explain_all
from .train import DEV, scores, train_model

OUT = RESULTS / "init_ablation"
VARIANTS = {"independent": dict(pretrained=True, first_layer="independent"),
            "scratch": dict(pretrained=False, first_layer="independent")}
INPUT_X = ["IntegratedGradients", "DeepLift", "InputXGradient"]


def tag_of(name, variant, seed):
    return f"{name}__resnet18-{variant}__s{seed}__trained"


def train_all(name, seeds, variants):
    d = prepare(name)
    ev = d.eval_idx
    (OUT / "runs").mkdir(parents=True, exist_ok=True); (OUT / "models").mkdir(parents=True, exist_ok=True)
    for variant, kw in VARIANTS.items():
        if variant not in variants:
            continue
        for seed in seeds:
            tag = tag_of(name, variant, seed)
            if (OUT / "runs" / f"{tag}.json").exists():
                continue
            try:
                t0 = time.time()
                model, tr = train_model("resnet18", d.Xtr, d.ytr, d.Xva, d.yva, d.n_classes, seed, **kw)
                rec = dict(dataset=name, channels=d.channels, arch="resnet18", first_layer=variant, seed=seed,
                           condition="init_ablation", train=tr, test=scores(model, d.Xte, d.yte),
                           **explain_all(model, d, d.Xte[ev], d.yte[ev], d.Xte, d.yte, tag))
                torch.save(model.state_dict(), OUT / "models" / f"{tag}.pt")
                (OUT / "runs" / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
                print(f"[{time.strftime('%H:%M:%S')}] done {tag}  test F1 {rec['test']['f1_macro']:.3f}  "
                      f"({(time.time() - t0) / 60:.0f} min)", flush=True)
            except Exception:
                traceback.print_exc()
    del d


def baseline_runs(name):
    """cf.followup's attributions (four baselines for IG and DeepLift) on every saved ablation model."""
    d = prepare(name)
    (OUT / "followup").mkdir(parents=True, exist_ok=True)
    for p in sorted((OUT / "runs").glob(f"{name}__resnet18-*__trained.json")):
        if p.name.startswith("."):
            continue
        out_p = OUT / "followup" / p.name
        mpath = OUT / "models" / p.name.replace(".json", ".pt")
        if out_p.exists() or not mpath.exists():
            continue
        r = json.loads(p.read_text())
        model = build("resnet18", d.C, d.S, d.n_classes, pretrained=False).to(DEV)
        model.load_state_dict(torch.load(mpath, map_location=DEV)); model.eval()
        t0 = time.time()
        methods, errors = attribute_all(model, d)
        out_p.write_text(json.dumps(dict(dataset=name, first_layer=r["first_layer"], seed=r["seed"],
                                         channels=d.channels, references=r["references"], methods=methods,
                                         errors=errors), indent=1))
        print(f"[{time.strftime('%H:%M:%S')}] baselines done {p.stem} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        del model
    del d


def baseline_section(name, ctrl_all, ch):
    """Top channel and margin of IG / DeepLift for each baseline: shared (results/followup) vs ablation."""
    recs = []
    for p in sorted((RESULTS / "followup").glob(f"{name}__resnet18__s*.json")):
        if not p.name.startswith("."):
            r = json.loads(p.read_text()); recs.append(("shared", r))
    for p in sorted((OUT / "followup").glob(f"{name}__resnet18-*.json")):
        if not p.name.startswith("."):
            r = json.loads(p.read_text()); recs.append((r["first_layer"], r))
    rows = []
    for variant, r in recs:
        perm = np.asarray(r["references"]["Permutation"], float)
        for key, aggs in r["methods"].items():
            m, kind = key.split("|")
            if m not in ("IntegratedGradients", "DeepLift"):
                continue
            v = np.asarray(aggs["abs_share"], float); v = v / v.sum()
            o = np.argsort(v)[::-1]
            rows.append(dict(first_layer=variant, seed=r["seed"], method=m, baseline=kind, top=ch[o[0]],
                             margin=v[o[0]] - v[o[1]], tv=tv(v, ctrl_all[(m, kind)]),
                             control_top=ch[int(np.argmax(ctrl_all[(m, kind)]))],
                             permutation_top=ch[int(np.argmax(perm))]))
    if not rows:
        return []
    B = pd.DataFrame(rows)
    B.to_csv(OUT / f"baselines_{name}.csv", index=False)
    top = lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())
    md = ["", f"## Baselines on {name} (third review, issue 4)", "",
          "IG and DeepLift with four baselines (share of absolute attribution). `shared`: the main models "
          "(results/followup); the others: the ablation models. TV: distance to the input-magnitude control.", "",
          "| first layer | method | baseline | n | top (seeds) | margin mean [range] | TV to control | control top | permutation top |",
          "|---|---|---|---|---|---|---|---|---|"]
    order = {"shared": 0, "independent": 1, "scratch": 2}
    for (v, m, b), g in sorted(B.groupby(["first_layer", "method", "baseline"]),
                               key=lambda t: (t[0][1], BASELINES.index(t[0][2]), order.get(t[0][0], 9))):
        md.append(f"| {v} | {m} | {b} | {len(g)} | {top(g['top'])} | {g.margin.mean():.3f} [{g.margin.min():.3f}, "
                  f"{g.margin.max():.3f}] | {g.tv.mean():.3f} | {g.control_top.iat[0]} | {top(g.permutation_top)} |")
    return md


def conv1_similarity(path):
    """Mean pairwise cosine similarity of the first-layer filters of different input channels."""
    w = torch.load(path, map_location="cpu")["conv1.weight"].float()          # (64, C, 7, 7)
    v = w.permute(1, 0, 2, 3).reshape(w.shape[1], -1)
    v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)
    s = v @ v.T
    iu = torch.triu_indices(len(s), len(s), 1)
    return float(s[iu[0], iu[1]].mean())


def report(name):
    d = prepare(name)
    check_same_cells(d)
    ctrl = controls(d, real_area(name, d))[("IntegratedGradients", "mean")]
    ctrl_all = control(d)                                   # every baseline, in cf.followup's draw order
    ch = list(d.channels)
    del d
    recs = []
    for p in sorted((RESULTS / "runs").glob(f"{name}__resnet18__s*__trained.json")):
        recs.append(("shared", json.loads(p.read_text()), RESULTS / "models" / p.name.replace(".json", ".pt")))
    for p in sorted((OUT / "runs").glob(f"{name}__resnet18-*__trained.json")):
        r = json.loads(p.read_text())
        recs.append((r["first_layer"], r, OUT / "models" / p.name.replace(".json", ".pt")))
    rows = []
    recs = [x for x in recs if not x[2].name.startswith(".")]
    for variant, r, mpath in recs:
        row = dict(first_layer=variant, seed=r["seed"], test_f1=r["test"]["f1_macro"],
                   permutation_top=ch[int(np.argmax(r["references"]["Permutation"]))],
                   saliency_top=ch[int(np.argmax(r["methods"]["Saliency"]))],
                   conv1_cosine=conv1_similarity(mpath) if mpath.exists() else np.nan)
        for m in INPUT_X:
            v = r["methods"][m]
            row[f"{m}:tv_full"] = tv(v, ctrl["full"])
            row[f"{m}:tv_real"] = tv(v, ctrl["real"])
            row[f"{m}:top"] = ch[int(np.argmax(v))]
        rows.append(row)
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "init_ablation.csv", index=False)
    top = lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items())
    md = ["# ResNet18 first-layer initialisation (second review, N5)", "",
          f"Dataset: {name}. Control: share of |x - b| per channel, training-mean baseline; `full` over the whole "
          "image, `real` over the real image area (padding excluded). `conv1 cosine`: mean pairwise cosine "
          "similarity of the first-layer filters of different input channels after training (1 = identical; "
          "needs the saved models).", "",
          "Control shares, full image: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(ch, ctrl["full"])),
          "Control shares, real area: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(ch, ctrl["real"])), "",
          "| first layer | n | test F1 | conv1 cosine | IG TV full / real | DeepLift TV full / real | IxG TV full / real | "
          "IG top | Saliency top | permutation top |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v in ("shared", "independent", "scratch"):
        g = T[T.first_layer == v]
        if g.empty:
            continue
        cell = lambda m: f"{g[f'{m}:tv_full'].mean():.3f} / {g[f'{m}:tv_real'].mean():.3f}"
        md.append(f"| {v} | {len(g)} | {g.test_f1.mean():.3f} | {g.conv1_cosine.mean():.3f} | {cell('IntegratedGradients')} | "
                  f"{cell('DeepLift')} | {cell('InputXGradient')} | {top(g['IntegratedGradients:top'])} | "
                  f"{top(g.saliency_top)} | {top(g.permutation_top)} |")
    md += ["", "Reading: if `independent` and `scratch` stay as close to the control as `shared` (small TV), the "
           "collapse is a general property of these attribution methods on CNNs here; if they move away, it comes "
           "from the shared first-layer initialisation."]
    md += baseline_section(name, ctrl_all, ch)
    path = RESULTS / ("INIT_ABLATION.md" if name == "bbbc048" else f"INIT_ABLATION_{name}.md")
    path.write_text("\n".join(md) + "\n")
    print(f"init_ablation: wrote {path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bbbc048")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--baselines", action="store_true", help="also run the four-baseline attributions")
    ap.add_argument("--report", action="store_true", help="only write the report")
    a = ap.parse_args()
    print(f"device: {DEV}", flush=True)
    if not a.report:
        train_all(a.dataset, a.seeds, a.variants)
        if a.baselines:
            baseline_runs(a.dataset)
    report(a.dataset)
