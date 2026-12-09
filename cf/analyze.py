"""Turn results/runs/*.json into tables, figures and REPORT.md.   python -m cf.analyze"""
import itertools, json, warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr

from .config import RESULTS

warnings.filterwarnings("ignore")
TAB, FIG = RESULTS / "tables", RESULTS / "figures"
REFS = ["Permutation", "MeanFill", "LOCO"]


def load_runs():
    return [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob("*.json"))]


def rank_agree(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        rho = tau = np.nan
    else:
        rho, tau = spearmanr(a, b)[0], kendalltau(a, b)[0]
    return rho, tau, float(np.argmax(a) == np.argmax(b))


def md(df, floatfmt=".2f"):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    trained = [r for r in runs if r["condition"] == "trained"]
    report = ["# Channel-faithfulness audit: results", ""]

    # ---- accuracy
    acc = pd.DataFrame([dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], f1=r["test"]["f1_macro"],
                             accuracy=r["test"]["accuracy"]) for r in trained])
    if len(acc):
        a = acc.groupby(["dataset", "arch"]).agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std"), n_seeds=("f1", "size")).reset_index()
        a.to_csv(TAB / "accuracy.csv", index=False)
        report += ["## Test macro-F1 (mean and SD over seeds)", "", md(a, ".3f"), ""]

    # ---- LOCO reference: F1 loss when a channel is removed and the model retrained
    loco = {}
    full = {(r["dataset"], r["seed"]): r["test"]["f1_macro"] for r in trained if r["arch"] == "resnet18"}
    for r in runs:
        if r["condition"] == "loco" and (r["dataset"], r["seed"]) in full:
            loco.setdefault((r["dataset"], r["seed"]), [np.nan] * len(r["channels"]))[r["dropped"]] = \
                full[(r["dataset"], r["seed"])] - r["test"]["f1_macro"]

    # ---- long importance table and agreement with each reference
    long, agree = [], []
    for r in trained:
        refs = dict(r["references"])
        if r["arch"] == "resnet18" and (r["dataset"], r["seed"]) in loco and not np.isnan(loco[(r["dataset"], r["seed"])]).any():
            refs["LOCO"] = loco[(r["dataset"], r["seed"])]
        allm = {**{f"ref:{k}": v for k, v in refs.items()}, **r["methods"]}
        for m, v in allm.items():
            for c, val in enumerate(v):
                long.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=m, channel=r["channels"][c], importance=val))
        for m, v in r["methods"].items():
            for ref, rv in refs.items():
                rho, tau, top1 = rank_agree(v, rv)
                agree.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=m, reference=ref,
                                  spearman=rho, kendall=tau, top1_match=top1))
        for (r1, v1), (r2, v2) in itertools.combinations(refs.items(), 2):
            rho, tau, top1 = rank_agree(v1, v2)
            agree.append(dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=f"ref:{r1}", reference=r2,
                              spearman=rho, kendall=tau, top1_match=top1))
    long = pd.DataFrame(long); agree = pd.DataFrame(agree)
    long.to_csv(TAB / "importance_long.csv", index=False)
    agree.to_csv(TAB / "agreement_by_seed.csv", index=False)
    if len(agree):
        summ = agree.groupby(["dataset", "arch", "method", "reference"])[["spearman", "kendall", "top1_match"]].mean().reset_index()
        summ.to_csv(TAB / "agreement_summary.csv", index=False)
        for metric, title in (("top1_match", "Top-1 channel agrees with permutation (share of seeds)"),
                              ("spearman", "Spearman rank agreement with permutation (datasets with 3+ channels)")):
            p = summ[summ.reference == "Permutation"].pivot_table(index="method", columns=["dataset", "arch"], values=metric)
            p = p.dropna(how="all", axis=1)
            if p.size:
                fig, ax = plt.subplots(figsize=(1.0 + 0.75 * p.shape[1], 0.9 + 0.38 * p.shape[0]))
                im = ax.imshow(p.values, cmap="RdBu", vmin=-1 if metric == "spearman" else 0, vmax=1, aspect="auto")
                ax.set_xticks(range(p.shape[1]), [f"{d}\n{a}" for d, a in p.columns], fontsize=8)
                ax.set_yticks(range(p.shape[0]), p.index, fontsize=8)
                for i, j in itertools.product(range(p.shape[0]), range(p.shape[1])):
                    if not np.isnan(p.values[i, j]):
                        ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
                fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title(title, fontsize=9)
                fig.tight_layout(); fig.savefig(FIG / f"fig1_agreement_{metric}.png", dpi=200); plt.close(fig)
                flat = p.copy(); flat.columns = [f"{d}/{a}" for d, a in p.columns]
                report += [f"## {title}", "", f"![{metric}](figures/fig1_agreement_{metric}.png)", "", md(flat.reset_index()), ""]

    # ---- known-truth checks
    truth_rows = []
    for r in trained:
        t, ch = r.get("truth", {}), r["channels"]
        imp = [c for c in t.get("important", []) if c in ch]
        null = [c for c in t.get("null", []) if c in ch]
        for m, v in {**{f"ref:{k}": v for k, v in r["references"].items()}, **r["methods"]}.items():
            order = [ch[i] for i in np.argsort(v)[::-1]]
            row = dict(dataset=r["dataset"], arch=r["arch"], seed=r["seed"], method=m)
            if imp:
                row["true_in_top_k"] = len(set(order[:len(imp)]) & set(imp)) / len(imp)
            if null:
                row["null_in_bottom_k"] = len(set(order[-len(null):]) & set(null)) / len(null)
            truth_rows.append(row)
    if truth_rows:
        tr = pd.DataFrame(truth_rows).groupby(["dataset", "arch", "method"]).mean(numeric_only=True).drop(columns="seed").reset_index()
        tr.to_csv(TAB / "known_truth.csv", index=False)
        report += ["## Known-truth checks", "",
                   "`true_in_top_k`: share of the known important channels found among the method's top k (k = how many there are). "
                   "`null_in_bottom_k`: share of the no-information channels ranked last.", "", md(tr), ""]

    # ---- seed stability
    stab = []
    for (ds, arch, m), g in long[~long.method.str.startswith("ref:")].groupby(["dataset", "arch", "method"]) if len(long) else []:
        vecs = [gg.importance.values for _, gg in g.groupby("seed")]
        if len(vecs) > 1 and len(vecs[0]) >= 3:
            stab.append(dict(dataset=ds, arch=arch, method=m,
                             mean_pairwise_spearman=np.nanmean([spearmanr(a, b)[0] for a, b in itertools.combinations(vecs, 2)])))
    if stab:
        pd.DataFrame(stab).to_csv(TAB / "seed_stability.csv", index=False)

    # ---- sanity checks: does the ranking change when the model is randomised or trained on shuffled labels?
    san = []
    base = {(r["dataset"], r["arch"]): r for r in trained if r["seed"] == min(x["seed"] for x in trained)}
    for r in runs:
        if r["condition"] in ("random_model", "random_labels") and (r["dataset"], r["arch"]) in base:
            b = base[(r["dataset"], r["arch"])]
            for m, v in r["methods"].items():
                if m in b["methods"]:
                    x, y = np.asarray(b["methods"][m]), np.asarray(v)
                    rho = spearmanr(x, y)[0] if len(x) >= 3 else np.nan
                    san.append(dict(dataset=r["dataset"], arch=r["arch"], check=r["condition"], method=m,
                                    spearman_with_trained=rho, total_variation=0.5 * np.abs(x - y).sum()))
    if san:
        san = pd.DataFrame(san); san.to_csv(TAB / "sanity_checks.csv", index=False)
        s = san.groupby(["check", "method"])[["spearman_with_trained", "total_variation"]].mean().reset_index()
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, chk in zip(axs, ["random_model", "random_labels"]):
            ss = s[s.check == chk]
            ax.barh(ss.method, ss.total_variation, color="grey")
            ax.set_xlabel("total-variation distance from trained model (0 = identical ranking shares)")
            ax.set_title(chk.replace("_", " "), fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / "fig4_sanity.png", dpi=200); plt.close(fig)
        report += ["## Sanity checks", "", "Small distance = the explanation barely changes when the model "
                   "is randomised, so it does not reflect what the model learned.", "", "![sanity](figures/fig4_sanity.png)", "", md(s), ""]

    # ---- attention versus intervention (channel-adaptive ViT)
    cav = [r for r in trained if r["arch"] == "cavit"]
    if cav:
        dsets = sorted(set(r["dataset"] for r in cav))
        fig, axs = plt.subplots(1, len(dsets), figsize=(4.5 * len(dsets), 3.6), squeeze=False)
        for ax, ds in zip(axs[0], dsets):
            rs = [r for r in cav if r["dataset"] == ds]
            ch = rs[0]["channels"]
            def share(v):
                v = np.clip(np.asarray(v, float), 0, None); return v / v.sum() if v.sum() > 0 else v
            series = {"Permutation (drop in F1)": np.mean([share(r["references"]["Permutation"]) for r in rs], 0)}
            for m in ("Attention_last", "Attention_rollout", "IntegratedGradients", "ChannelShapley"):
                if m in rs[0]["methods"]:
                    series[m] = np.mean([r["methods"][m] for r in rs], 0)
            w = 0.8 / len(series)
            for i, (k, v) in enumerate(series.items()):
                ax.bar(np.arange(len(ch)) + i * w, v, w, label=k)
            ax.set_xticks(np.arange(len(ch)) + 0.4 - w / 2, ch, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("share of importance"); ax.set_title(ds, fontsize=9)
        axs[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / "fig3_attention_vs_intervention.png", dpi=200); plt.close(fig)
        report += ["## Attention versus intervention (channel-adaptive ViT)", "", "![attention](figures/fig3_attention_vs_intervention.png)", ""]

    # ---- planted-channel recovery
    pl = [r for r in runs if r["condition"] == "planted"]
    if pl:
        rows = []
        for r in pl:
            ch = r["channels"]; k, j = ch.index(r["planted_channel"]), ch.index(r["partner_channel"])
            for m, v in {**{f"ref:{x}": v for x, v in r["references"].items()}, **r["methods"]}.items():
                order = list(np.argsort(v)[::-1])
                ok = set(order[:2]) == {k, j} if r["variant"] == "redundant" else order[0] == k
                rows.append(dict(variant=r["variant"], strength=r["strength"], arch=r["arch"], seed=r["seed"], method=m,
                                 test_f1=r["test"]["f1_macro"], recovered=float(ok), share_planted=v[k] / max(sum(np.abs(v)), 1e-12),
                                 share_partner=v[j] / max(sum(np.abs(v)), 1e-12), partner_rank=order.index(j) + 1))
        pdf = pd.DataFrame(rows); pdf.to_csv(TAB / "planted.csv", index=False)
        ps = pdf.groupby(["variant", "arch", "method", "strength"])[["recovered", "test_f1", "share_partner"]].mean().reset_index()
        ps.to_csv(TAB / "planted_summary.csv", index=False)
        archs, variants = sorted(ps.arch.unique()), list(dict.fromkeys(pdf.variant))
        fig, axs = plt.subplots(len(archs), len(variants), figsize=(4 * len(variants), 3 * len(archs)), squeeze=False)
        for i, a in enumerate(archs):
            for j, vname in enumerate(variants):
                ax = axs[i][j]
                for m, g in ps[(ps.arch == a) & (ps.variant == vname)].groupby("method"):
                    ax.plot(g.strength, g.recovered, marker="o", label=m, lw=2 if m.startswith("ref:") else 1)
                ax.set_xscale("log"); ax.set_ylim(-0.05, 1.05)
                ax.set_title(f"{a} - {vname}", fontsize=9); ax.set_xlabel("signal strength (SD units)"); ax.set_ylabel("recovered")
        axs[0][-1].legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout(); fig.savefig(FIG / "fig2_planted_recovery.png", dpi=200); plt.close(fig)
        report += ["## Planted-channel recovery", "", "Recovered = the method ranks the planted channel first "
                   "(both planted channels top-2 for the redundant variant). Check `test_f1`: at low strength the model "
                   "may not have learned the signal at all.", "", "![planted](figures/fig2_planted_recovery.png)", ""]

    errs = {f"{r['dataset']}/{r['arch']}": r["errors"] for r in trained if r.get("errors")}
    if errs:
        report += ["## Methods that could not run", "", "```", json.dumps(errs, indent=1)[:4000], "```", ""]
    (RESULTS / "REPORT.md").write_text("\n".join(report))
    print(f"wrote {RESULTS / 'REPORT.md'}, {len(list(TAB.glob('*.csv')))} tables, {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
