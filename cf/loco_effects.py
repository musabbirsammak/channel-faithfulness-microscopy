"""Remove-and-retrain in detail (reviewer points W1, W5, W6). Reads results/runs only: no data, no models.

1. Effect sizes: macro-F1 drop when each channel is removed and ResNet18 retrained, per seed, with mean, SD
   and range, next to the permutation drop of the full model with the same seed.
2. Agreement of every method and reference with remove-and-retrain (ResNet18, the 3 retrained seeds):
   Spearman and top-1, per seed and averaged.

    python -m cf.loco_effects        # writes results/LOCO.md and results/tables/loco_*.csv
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import RESULTS

TAB = RESULTS / "tables"


def load():
    full, loco = {}, []
    for p in sorted((RESULTS / "runs").glob("*__resnet18__s*__*.json")):
        r = json.loads(p.read_text())
        if r.get("condition") == "trained":
            full[(r["dataset"], r["seed"])] = r
        elif r.get("condition") == "loco":
            loco.append(r)
    return full, loco


def main():
    full, loco = load()
    if not loco:
        raise SystemExit(f"loco_effects: no remove-and-retrain runs in {RESULTS / 'runs'}")
    TAB.mkdir(parents=True, exist_ok=True)

    # 1. effect sizes
    rows = []
    for r in loco:
        f = full.get((r["dataset"], r["seed"]))
        if f is None:
            continue
        c = r["dropped"]
        rows.append(dict(dataset=r["dataset"], seed=r["seed"], channel=r["channels"][c], channel_idx=c,
                         f1_full=f["test"]["f1_macro"], f1_without=r["test"]["f1_macro"],
                         retrain_drop=f["test"]["f1_macro"] - r["test"]["f1_macro"],
                         permutation_drop=f["references"]["Permutation"][c],
                         meanfill_drop=f["references"]["MeanFill"][c]))
    E = pd.DataFrame(rows).sort_values(["dataset", "channel_idx", "seed"])
    E.to_csv(TAB / "loco_effects_by_seed.csv", index=False)
    S = E.groupby(["dataset", "channel_idx", "channel"]).agg(
        n_seeds=("seed", "size"), retrain_mean=("retrain_drop", "mean"), retrain_sd=("retrain_drop", "std"),
        retrain_min=("retrain_drop", "min"), retrain_max=("retrain_drop", "max"),
        permutation_mean=("permutation_drop", "mean"), permutation_sd=("permutation_drop", "std")).reset_index()
    S.to_csv(TAB / "loco_effects.csv", index=False)
    tops = (E.loc[E.groupby(["dataset", "seed"]).retrain_drop.idxmax()].groupby("dataset").channel
            .agg(lambda s: ", ".join(f"{k} ({v}/{len(s)})" for k, v in s.value_counts().items())))

    md = ["# Remove-and-retrain in detail (ResNet18)", "",
          "Drop in test macro-F1 when a channel is removed and the model retrained (same seed and settings), "
          "next to the permutation drop of the full model with the same seed. Spread is over seeds only: "
          "per-cell predictions of the retrained models were not stored.", ""]
    for ds, g in S.groupby("dataset"):
        f1 = E[E.dataset == ds].drop_duplicates("seed").f1_full
        md += [f"## {ds}", "", f"Full-model macro-F1: {f1.mean():.3f} (seeds: {', '.join(f'{v:.3f}' for v in f1)}). "
               f"Top channel under retraining, per seed: {tops[ds]}.", "",
               "| channel | retrain drop: mean | SD | range | per seed | permutation drop: mean (SD) |",
               "|---|---|---|---|---|---|"]
        for r in g.itertuples():
            per = E[(E.dataset == ds) & (E.channel_idx == r.channel_idx)].retrain_drop
            md.append(f"| {r.channel} | {r.retrain_mean:+.3f} | {r.retrain_sd:.3f} | [{r.retrain_min:+.3f}, "
                      f"{r.retrain_max:+.3f}] | {', '.join(f'{v:+.3f}' for v in per)} | "
                      f"{r.permutation_mean:+.3f} ({r.permutation_sd:.3f}) |")
        md.append("")

    # 2. agreement with remove-and-retrain
    agree = []
    for (ds, seed), f in full.items():
        drops = E[(E.dataset == ds) & (E.seed == seed)].sort_values("channel_idx")
        if len(drops) != len(f["channels"]):
            continue
        lv = drops.retrain_drop.to_numpy()
        allm = {**{f"ref:{k}": v for k, v in f["references"].items()}, **f["methods"]}
        for m, v in allm.items():
            v = np.asarray(v, float)
            rho = spearmanr(v, lv)[0] if len(lv) >= 3 and np.ptp(v) > 0 and np.ptp(lv) > 0 else np.nan
            agree.append(dict(dataset=ds, seed=seed, method=m, spearman=rho,
                              top1=float(np.argmax(v) == np.argmax(lv)),
                              method_top=f["channels"][int(np.argmax(v))], loco_top=f["channels"][int(np.argmax(lv))]))
    A = pd.DataFrame(agree)
    A.to_csv(TAB / "agreement_with_loco_by_seed.csv", index=False)
    G = A.groupby(["dataset", "method"]).agg(n=("seed", "size"), spearman=("spearman", "mean"),
                                              spearman_min=("spearman", "min"), spearman_max=("spearman", "max"),
                                              top1=("top1", "mean"),
                                              method_top=("method_top", lambda s: ", ".join(s))).reset_index()
    G.to_csv(TAB / "agreement_with_loco.csv", index=False)
    md += ["## Agreement with remove-and-retrain (ResNet18)", "",
           "Per method: mean Spearman over the retrained seeds (range in brackets), share of seeds with the same "
           "top channel, and the method's top channel in each seed. Rows `ref:` are the fixed-model references.", "",
           "| dataset | method | n | Spearman [range] | top-1 | method's top channel per seed |", "|---|---|---|---|---|---|"]
    md += [f"| {r.dataset} | {r.method} | {r.n} | "
           f"{'n/a' if pd.isna(r.spearman) else f'{r.spearman:.2f} [{r.spearman_min:.2f}, {r.spearman_max:.2f}]'} | "
           f"{r.top1:.2f} | {r.method_top} |" for r in G.itertuples()]
    (RESULTS / "LOCO.md").write_text("\n".join(md) + "\n")
    print(f"loco_effects: wrote {RESULTS / 'LOCO.md'}", flush=True)


if __name__ == "__main__":
    main()
