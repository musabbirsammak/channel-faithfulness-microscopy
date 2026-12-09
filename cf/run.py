"""Run the experiments. Every unit writes results/runs/<tag>.json and is skipped if that file exists,
so the whole thing can be restarted after an interruption.

    python -m cf.run --datasets apoptosis bbbc048 synapse     # main grid, sanity checks, remove-and-retrain
    python -m cf.run --planted                                # planted-channel experiments
"""
import argparse, json, time, traceback

import numpy as np
import torch

from . import explain, planted
from .config import ARCHS, EPOCHS_OVERRIDE, LOCO_SEEDS, PLANTED, RESULTS, SEEDS
from .data import available, prepare
from .models import build
from .train import DEV, scores, train_model

RUNS = RESULTS / "runs"


def done(tag):
    return (RUNS / f"{tag}.json").exists()


def write(tag, rec):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(f"[{time.strftime('%H:%M:%S')}] done {tag}  test F1 {rec.get('test', {}).get('f1_macro', float('nan')):.3f}",
          flush=True)


def explain_all(model, d, Xev, yev, ref_X, ref_y, tag):
    errors, keep = {}, {}
    base, refs = explain.reference_importance(model, ref_X, ref_y, d.C, keep=keep)
    shares, signed = explain.attribution_importance(model, Xev, yev, errors, keep=keep)
    if getattr(model, "arch", "") == "cavit":
        shares.update(explain.attention_importance(model, Xev, yev, keep=keep))
    # per-cell values for bootstrap confidence intervals (small: float16 / int16)
    (RESULTS / "percell").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "percell" / f"{tag}.npz", eval_y=yev.numpy().astype(np.int16), **keep)
    tolist = lambda D: {k: [float(v[c]) for c in range(d.C)] if not isinstance(v, dict) else [float(v[c]) for c in range(d.C)]
                        for k, v in D.items()}
    return {"references": tolist(refs), "methods": tolist(shares), "signed": tolist(signed), "errors": errors,
            "ref_base_f1": float(base)}


def main_grid(names):
    for name in names:
        if not available(name):
            print(f"skip {name}: not downloaded", flush=True); continue
        d = prepare(name)
        ev = d.eval_idx
        info = dict(dataset=name, channels=d.channels, classes=d.classes, truth=d.truth,
                    n_train=len(d.ytr), n_val=len(d.yva), n_test=len(d.yte), n_eval=len(ev))
        for arch in ARCHS:
            for seed in SEEDS:
                tag = f"{name}__{arch}__s{seed}__trained"
                if done(tag):
                    continue
                try:
                    model, tr = train_model(arch, d.Xtr, d.ytr, d.Xva, d.yva, d.n_classes, seed, epochs=EPOCHS_OVERRIDE.get((name, arch)), patience=EPOCHS_OVERRIDE.get((name, arch)))
                    rec = dict(info, arch=arch, seed=seed, condition="trained", train=tr,
                               test=scores(model, d.Xte, d.yte),
                               **explain_all(model, d, d.Xte[ev], d.yte[ev], d.Xte, d.yte, tag))
                    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), RESULTS / "models" / f"{tag}.pt")
                    write(tag, rec)
                    # sanity check 1: same architecture, random weights (seed 0 only)
                    if seed == SEEDS[0]:
                        tag_r = f"{name}__{arch}__s{seed}__random_model"
                        torch.manual_seed(seed)
                        rm = build(arch, d.C, d.S, d.n_classes, pretrained=False).to(DEV).eval()
                        errors = {}
                        sh, sg = explain.attribution_importance(rm, d.Xte[ev], d.yte[ev], errors)
                        write(tag_r, dict(info, arch=arch, seed=seed, condition="random_model",
                                          methods={k: v.tolist() for k, v in sh.items()}, errors=errors))
                except Exception:
                    traceback.print_exc()
            # sanity check 2: trained on shuffled labels (seed 0)
            tag = f"{name}__{arch}__s{SEEDS[0]}__random_labels"
            if not done(tag):
                try:
                    model, tr = train_model(arch, d.Xtr, d.ytr, d.Xva, d.yva, d.n_classes, SEEDS[0], epochs=EPOCHS_OVERRIDE.get((name, arch)), patience=EPOCHS_OVERRIDE.get((name, arch)), label_shuffle=True)
                    errors = {}
                    sh, _ = explain.attribution_importance(model, d.Xte[ev], d.yte[ev], errors)
                    write(tag, dict(info, arch=arch, seed=SEEDS[0], condition="random_labels", train=tr,
                                    test=scores(model, d.Xte, d.yte),
                                    methods={k: v.tolist() for k, v in sh.items()}, errors=errors))
                except Exception:
                    traceback.print_exc()
        # remove-and-retrain reference (ResNet18): drop one channel, retrain, measure the F1 loss
        for seed in LOCO_SEEDS:
            for c in range(d.C):
                tag = f"{name}__resnet18__s{seed}__loco{c}"
                if done(tag):
                    continue
                try:
                    keep = [i for i in range(d.C) if i != c]
                    dd = prepare(name, keep)
                    model, tr = train_model("resnet18", dd.Xtr, dd.ytr, dd.Xva, dd.yva, dd.n_classes, seed)
                    write(tag, dict(info, arch="resnet18", seed=seed, condition="loco", dropped=c,
                                    dropped_name=d.channels[c], test=scores(model, dd.Xte, dd.yte)))
                except Exception:
                    traceback.print_exc()
        del d
        torch.cuda.empty_cache() if DEV.type == "cuda" else None


def planted_grid():
    base = next((n for n in [PLANTED["base"], "synapse", "apoptosis"] if available(n)), None)
    if base is None:
        print("planted: no dataset available", flush=True); return
    d = prepare(base)
    if d.C < 3:
        print("planted: needs a dataset with 3+ channels", flush=True); return
    total = len(d.ytr) + len(d.yva) + len(d.yte)
    n = min(PLANTED["n_cells"], total)
    k, j = d.C - 1, d.C - 2                     # plant into the last channel; partner = second last
    g = torch.Generator().manual_seed(0)
    pool = torch.cat([d.Xtr, d.Xva, d.Xte])[torch.randperm(total, generator=g)[:n]]
    for variant in PLANTED["variants"]:
        for strength in PLANTED["strengths"]:
            for seed in PLANTED["seeds"]:
                X, y = planted.make(pool, variant, strength, k, j, seed=100 + seed)
                a, b = int(0.7 * n), int(0.8 * n)
                for arch in ARCHS:
                    tag = f"planted__{base}__{variant}__a{strength}__{arch}__s{seed}"
                    if done(tag):
                        continue
                    try:
                        model, tr = train_model(arch, X[:a], y[:a], X[a:b], y[a:b], 2, seed, epochs=PLANTED["epochs"])
                        Xte, yte = X[b:], y[b:]
                        rec = dict(dataset=f"planted_{base}", base=base, variant=variant, strength=strength,
                                   arch=arch, seed=seed, condition="planted", channels=d.channels,
                                   planted_channel=d.channels[k], partner_channel=d.channels[j],
                                   train=tr, test=scores(model, Xte, yte),
                                   **explain_all(model, d, Xte, yte, Xte, yte, tag))
                        write(tag, rec)
                    except Exception:
                        traceback.print_exc()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    print(f"device: {DEV}", flush=True)
    if a.datasets:
        main_grid(a.datasets)
    if a.planted:
        planted_grid()
