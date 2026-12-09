"""Statistics and paper figures from the saved results. No GPU needed.   python -m cf.stats

Writes results/STATS.md, results/tables/stats_*.csv and results/figures_paper/fig*.png:
  - 95% bootstrap confidence intervals over cells and seeds (resample a seed, then cells within it)
  - tests of each method against the reference-vs-reference agreement, Holm-corrected
  - architecture comparisons per method
  - known-truth checks with intervals
  - planted-signal recovery with Wilson intervals
  - our ResNet18 rankings against PXPermute's published ones
"""
import itertools, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, norm

from .config import RESULTS, SMOKE

warnings.filterwarnings("ignore")
B = 50 if SMOKE else 1000
RNG = np.random.default_rng(12345)
TAB, FIGP = RESULTS / "tables", RESULTS / "figures_paper"
PUB = Path(__file__).parent / "published"
ARCH_NAME = {"resnet18": "ResNet18", "vit": "ViT (early fusion)", "cavit": "Channel-adaptive ViT"}
ARCH_COL = {"resnet18": "#0072B2", "vit": "#E69F00", "cavit": "#009E73"}     # Okabe-Ito, colour-vision safe


# ------------------------------------------------------------------ helpers
def macro_f1(y, P, n_classes):
    """Macro-F1 of predictions P (..., n) against y (n,), vectorised over leading axes."""
    P = np.asarray(P); y = np.asarray(y)
    f1s = []
    for c in range(n_classes):
        tp = ((P == c) & (y == c)).sum(-1); fp = ((P == c) & (y != c)).sum(-1); fn = ((P != c) & (y == c)).sum(-1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan))
    return np.nanmean(np.stack(f1s), 0)


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return spearmanr(a, b)[0]


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return (np.nan, np.nan) if len(x) == 0 else tuple(np.percentile(x, [2.5, 97.5]))


def p_two_sided(diff):
    d = np.asarray(diff, float); d = d[~np.isnan(d)]
    if len(d) == 0:
        return np.nan
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / (len(d) + 1))


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    idx = np.argsort(p[ok]); m = ok.sum(); adj = np.empty(m); running = 0
    for r, i in enumerate(idx):
        running = max(running, min(1, (m - r) * p[ok][i])); adj[i] = running
    out[ok] = adj
    return out


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(0.975); ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titleweight": "regular",
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
                         "pdf.fonttype": 42, "xtick.direction": "out", "ytick.direction": "out"})


def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ------------------------------------------------------------------ bootstrap draws per run
def boot_run(run, z):
    """For one trained run: B bootstrap draws of each reference's and each method's channel vector."""
    C, ncls = len(run["channels"]), len(run["classes"])
    y, base, perm, mfill = z["ref_y"], z["ref_pred_base"], z["ref_pred_perm"], z["ref_pred_meanfill"]
    n, ne = len(y), len(z["eval_y"])
    out = {"Permutation": np.zeros((B, C)), "MeanFill": np.zeros((B, C))}
    methods = [k.split("__", 1)[1] for k in z.files if k.startswith("cell_share__")]
    for m in methods:
        out[m] = np.zeros((B, C))
    for b in range(B):
        i = RNG.integers(0, n, n)
        f0 = macro_f1(y[i], base[i], ncls)
        out["Permutation"][b] = f0 - macro_f1(y[i], perm[:, :, i], ncls).mean(1)
        out["MeanFill"][b] = f0 - macro_f1(y[i], mfill[:, i], ncls)
        j = RNG.integers(0, ne, ne)
        for m in methods:
            out[m][b] = z[f"cell_share__{m}"][j].astype(float).mean(0)
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True); FIGP.mkdir(parents=True, exist_ok=True); style()
    runs = [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob("*.json"))]
    trained = [r for r in runs if r["condition"] == "trained"]
    md = ["# Statistics", "", f"Bootstrap: {B} draws; each draw picks a seed at random, then resamples that run's "
          "test cells (references) and evaluation cells (methods) with replacement. Intervals are 2.5-97.5 percentiles.", ""]

    # ---- bootstrap draws, pooled over seeds
    draws = {}                                   # (dataset, arch) -> list over seeds of {name: (B, C)}
    for r in trained:
        f = RESULTS / "percell" / f"{r['dataset']}__{r['arch']}__s{r['seed']}__trained.npz"
        if f.exists():
            draws.setdefault((r["dataset"], r["arch"]), []).append((r, boot_run(r, np.load(f))))
    pooled = {}
    for key, lst in draws.items():
        pick = RNG.integers(0, len(lst), B)
        names = set.intersection(*[set(d) for _, d in lst])
        pooled[key] = {m: np.stack([lst[pick[b]][1][m][b] for b in range(B)]) for m in names}
        pooled[key]["_run"] = lst[0][0]

    # ---- agreement with permutation, with intervals and tests against the reference-vs-reference level
    rows = []
    for (ds, arch), P in pooled.items():
        run, C = P["_run"], len(P["_run"]["channels"])
        ref = P["Permutation"]
        ceiling = np.array([rho(P["MeanFill"][b], ref[b]) for b in range(B)])
        for m in sorted(k for k in P if k not in ("_run", "Permutation")):
            r_b = np.array([rho(P[m][b], ref[b]) for b in range(B)])
            t_b = np.array([float(np.argmax(P[m][b]) == np.argmax(ref[b])) for b in range(B)])
            lo, hi = ci(r_b); tlo, thi = ci(t_b)
            rows.append(dict(dataset=ds, arch=arch, method=m, n_channels=C,
                             spearman=np.nanmean(r_b), spearman_lo=lo, spearman_hi=hi,
                             top1=t_b.mean(), top1_lo=tlo, top1_hi=thi,
                             p_vs_meanfill=np.nan if m == "MeanFill" else p_two_sided(r_b - ceiling)))
    agr = pd.DataFrame(rows)
    if len(agr):
        agr["p_holm"] = np.nan
        for _, g in agr.groupby(["dataset", "arch"]):
            agr.loc[g.index, "p_holm"] = holm(g.p_vs_meanfill.values)
        agr.to_csv(TAB / "stats_agreement.csv", index=False)
        md += ["## Agreement with permutation importance", "",
               "`spearman`: rank agreement (3+ channels only); `top1`: same most-important channel. "
               "`p_holm`: test that the method agrees with permutation as well as mean-fill does "
               "(the reference-vs-reference level), Holm-corrected within each dataset and architecture.", "",
               "| dataset | architecture | method | Spearman [95% CI] | top-1 [95% CI] | p (Holm) |", "|---|---|---|---|---|---|"]
        for _, r in agr.iterrows():
            sp = "n/a (2 channels)" if r.n_channels < 3 else f"{r.spearman:.2f} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}]"
            md.append(f"| {r.dataset} | {ARCH_NAME.get(r.arch, r.arch)} | {r.method} | {sp} | "
                      f"{r.top1:.2f} [{r.top1_lo:.2f}, {r.top1_hi:.2f}] | {r.p_holm:.3g} |")
        md.append("")

    # ---- architecture comparisons per method (Spearman with permutation, 3+ channels)
    arows = []
    for ds in sorted({k[0] for k in pooled}):
        archs = [a for a in ARCH_NAME if (ds, a) in pooled]
        for a1, a2 in itertools.combinations(archs, 2):
            P1, P2 = pooled[(ds, a1)], pooled[(ds, a2)]
            for m in sorted((set(P1) & set(P2)) - {"_run", "Permutation"}):
                d = np.array([rho(P1[m][b], P1["Permutation"][b]) - rho(P2[m][b], P2["Permutation"][b]) for b in range(B)])
                if np.isnan(d).all():
                    continue
                lo, hi = ci(d)
                arows.append(dict(dataset=ds, method=m, arch_a=a1, arch_b=a2, diff_spearman=np.nanmean(d),
                                  lo=lo, hi=hi, p=p_two_sided(d)))
    if arows:
        ar = pd.DataFrame(arows); ar["p_holm"] = holm(ar.p.values); ar.to_csv(TAB / "stats_architectures.csv", index=False)
        md += ["## Architecture differences", "", "Difference in Spearman agreement with permutation (A minus B); "
               "Holm-corrected over all comparisons. Full table: `tables/stats_architectures.csv`.", "",
               "| dataset | method | A vs B | difference [95% CI] | p (Holm) |", "|---|---|---|---|---|"]
        for _, r in ar.sort_values("p_holm").head(30).iterrows():
            md.append(f"| {r.dataset} | {r.method} | {ARCH_NAME[r.arch_a]} vs {ARCH_NAME[r.arch_b]} | "
                      f"{r.diff_spearman:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] | {r.p_holm:.3g} |")
        md.append("")

    # ---- known truth with intervals
    krows = []
    for (ds, arch), P in pooled.items():
        run = P["_run"]; ch = run["channels"]; t = run.get("truth", {})
        imp = [ch.index(c) for c in t.get("important", []) if c in ch]
        null = [ch.index(c) for c in t.get("null", []) if c in ch]
        for m in sorted(k for k in P if k != "_run"):
            rec = dict(dataset=ds, arch=arch, method=m)
            if imp:
                v = [len(set(np.argsort(P[m][b])[::-1][:len(imp)]) & set(imp)) / len(imp) for b in range(B)]
                rec.update(true_in_top=np.mean(v), true_lo=ci(v)[0], true_hi=ci(v)[1])
            if null:
                v = [len(set(np.argsort(P[m][b])[:len(null)]) & set(null)) / len(null) for b in range(B)]
                rec.update(null_in_bottom=np.mean(v), null_lo=ci(v)[0], null_hi=ci(v)[1])
            krows.append(rec)
    kt = pd.DataFrame(krows)
    if len(kt):
        kt.to_csv(TAB / "stats_known_truth.csv", index=False)
        md += ["## Known-truth checks", "", "Share of known important channels in the method's top k, and share of "
               "no-information channels in its bottom k, with 95% bootstrap intervals: `tables/stats_known_truth.csv`, "
               "figure 2.", ""]

    # ---- planted recovery with Wilson intervals over seeds
    pl = [r for r in runs if r["condition"] == "planted"]
    if pl:
        prow = []
        for r in pl:
            ch = r["channels"]; k, j = ch.index(r["planted_channel"]), ch.index(r["partner_channel"])
            for m, v in {**r["references"], **r["methods"]}.items():
                order = list(np.argsort(v)[::-1])
                ok = set(order[:2]) == {k, j} if r["variant"] == "redundant" else order[0] == k
                prow.append(dict(variant=r["variant"], strength=r["strength"], arch=r["arch"], seed=r["seed"],
                                 method=m, ok=float(ok), test_f1=r["test"]["f1_macro"]))
        pdf = pd.DataFrame(prow)
        ps = pdf.groupby(["variant", "strength", "method"]).agg(k=("ok", "sum"), n=("ok", "size"), f1=("test_f1", "mean")).reset_index()
        ps["rate"] = ps.k / ps.n
        ps[["lo", "hi"]] = [wilson(a, b) for a, b in zip(ps.k, ps.n)]
        ps.to_csv(TAB / "stats_planted.csv", index=False)
        md += ["## Planted-signal recovery", "", "Recovery rate over architectures and seeds with Wilson 95% intervals: "
               "`tables/stats_planted.csv`, figure 3.", ""]

    # ---- comparison with PXPermute's published rankings (ResNet18)
    crow = []
    for ds, f in (("apoptosis", "pxpermute_apoptosis.csv"), ("synapse", "pxpermute_synapse.csv")):
        if not (PUB / f).exists():
            continue
        pub = pd.read_csv(PUB / f)
        ours = [r for r in trained if r["dataset"] == ds and r["arch"] == "resnet18"]
        if not ours:
            continue
        ch = ours[0]["channels"]
        alias = {"BF": "Brightfield", "Ch0": "Brightfield", "Ch1": "MFG-E8-eGFP"}
        pub["channel"] = pub.channel.map(lambda c: alias.get(c, c))
        pm = pub.groupby("channel").mean(numeric_only=True).reindex(ch)
        for ours_m, pub_m in (("Permutation", "PXPermute"), ("DeepLift", "DeepLift"), ("IntegratedGradients", "IntegratedGradients"),
                              ("LRP", "LRP"), ("GuidedGradCAM", "GuidedGradCAM")):
            src = "references" if ours_m == "Permutation" else "methods"
            if pub_m not in pm or ours_m not in ours[0][src]:
                continue
            ov = np.mean([r[src][ours_m] for r in ours], 0)
            pv = pm[pub_m].values
            crow.append(dict(dataset=ds, method=ours_m, spearman_with_published=rho(ov, pv),
                             same_top_channel=ch[int(np.argmax(ov))] == ch[int(np.nanargmax(pv))],
                             our_top=ch[int(np.argmax(ov))], published_top=ch[int(np.nanargmax(pv))]))
    if crow:
        cp = pd.DataFrame(crow); cp.to_csv(TAB / "stats_vs_pxpermute.csv", index=False)
        md += ["## Reproduction of PXPermute (ResNet18)", "", "Our channel ranking (mean over seeds) against PXPermute's "
               "published per-fold results (mean over folds). Their LRP, DeepLift, Integrated Gradients and Guided "
               "Grad-CAM values are signed medians; ours are shares of absolute attribution, so compare those rankings "
               "with care. Permutation is the like-for-like check.", "",
               "| dataset | method | Spearman with published | same top channel | ours | published |", "|---|---|---|---|---|---|"]
        for _, r in cp.iterrows():
            sp = "n/a" if np.isnan(r.spearman_with_published) else f"{r.spearman_with_published:.2f}"
            md.append(f"| {r.dataset} | {r.method} | {sp} | {'yes' if r.same_top_channel else 'no'} | {r.our_top} | {r.published_top} |")
        md.append("")

    figures(agr, kt, pl and ps, pooled, trained)
    md += ["## Figures", "", "![Figure 1](figures_paper/fig1_agreement.png)", "",
           "Figure 1. Rank agreement (Spearman) between each method's channel importance and permutation importance, "
           "mean over bootstrap draws pooled across seeds; datasets with 3+ channels.", "",
           "![Figure 2](figures_paper/fig2_known_truth.png)", "",
           "Figure 2. Share of the channels known to matter that each method ranks on top, with 95% bootstrap intervals.", ""]
    if pl:
        md += ["![Figure 3](figures_paper/fig3_planted.png)", "",
               "Figure 3. Recovery of a planted signal by signal strength, pooled over architectures and seeds; "
               "bands are Wilson 95% intervals. Thick black line: permutation reference.", ""]
    md += ["![Figure 4](figures_paper/fig4_attention.png)", "",
           "Figure 4. Channel-adaptive ViT: agreement of attention scores and other methods with permutation importance, "
           "95% bootstrap intervals.", ""]
    (RESULTS / "STATS.md").write_text("\n".join(md))
    print(f"wrote {RESULTS / 'STATS.md'} and {len(list(FIGP.glob('*.png')))} paper figures")


def figures(agr, kt, ps, pooled, trained):
    # Figure 1: agreement heatmap (methods x dataset/architecture), Spearman, 3+ channels
    if len(agr):
        a = agr[agr.n_channels >= 3]
        if len(a):
            p = a.pivot_table(index="method", columns=["dataset", "arch"], values="spearman")
            p = p.loc[p.mean(1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=(7.2, 0.6 + 0.28 * len(p)))
            im = ax.imshow(p.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(p.shape[1]), [f"{d}\n{ARCH_NAME[a_]}" for d, a_ in p.columns], fontsize=7)
            ax.set_yticks(range(p.shape[0]), p.index, fontsize=7)
            for i, j in itertools.product(range(p.shape[0]), range(p.shape[1])):
                v = p.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else "black")
            cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[-1, -0.5, 0, 0.5, 1])
            cb.set_label("Spearman with permutation", fontsize=8); cb.ax.tick_params(labelsize=7)
            ax.set_title("Agreement of each method's channel ranking with permutation importance")
            for s in ax.spines.values():
                s.set_visible(False)
            fig.savefig(FIGP / "fig1_agreement.png"); plt.close(fig)

    # Figure 2: known-truth recovery, one panel per dataset, dots with intervals, colour = architecture
    if len(kt) and "true_in_top" in kt:
        k = kt.dropna(subset=["true_in_top"])
        dsets = sorted(k.dataset.unique())
        methods = sorted(k.method.unique())
        fig, axs = plt.subplots(1, len(dsets), figsize=(7.2, 0.8 + 0.2 * len(methods)), sharey=True, squeeze=False)
        for n_, (ax, ds) in enumerate(zip(axs[0], dsets)):
            for o, arch in enumerate(ARCH_NAME):
                g = k[(k.dataset == ds) & (k.arch == arch)].set_index("method").reindex(methods)
                y = np.arange(len(methods)) + (o - 1) * 0.22
                ax.errorbar(g.true_in_top, y, xerr=np.clip([g.true_in_top - g.true_lo, g.true_hi - g.true_in_top], 0, None),
                            fmt="o", ms=3, lw=0.8, color=ARCH_COL[arch], label=ARCH_NAME[arch] if n_ == 0 else None)
            ax.set_xlim(-0.05, 1.05); ax.set_title(ds); ax.set_xlabel("known channels ranked on top")
            ax.set_yticks(range(len(methods)), methods, fontsize=7); ax.invert_yaxis(); letter(ax, "abc"[n_])
        axs[0][0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
        fig.tight_layout(); fig.savefig(FIGP / "fig2_known_truth.png"); plt.close(fig)

    # Figure 3: planted recovery curves, one panel per variant
    if isinstance(ps, pd.DataFrame) and len(ps):
        variants = [v for v in ("single", "redundant", "suppressor") if v in set(ps.variant)]
        fig, axs = plt.subplots(1, len(variants), figsize=(7.2, 2.6), sharey=True, squeeze=False)
        methods = [m for m in ps.method.unique() if m not in ("Permutation", "MeanFill")]
        cmap = plt.get_cmap("tab20")
        for n_, (ax, v) in enumerate(zip(axs[0], variants)):
            for i, m in enumerate(sorted(methods)):
                g = ps[(ps.variant == v) & (ps.method == m)].sort_values("strength")
                ax.plot(g.strength, g.rate, marker="o", ms=2.5, lw=0.9, color=cmap(i % 20), label=m if n_ == 0 else None)
            g = ps[(ps.variant == v) & (ps.method == "Permutation")].sort_values("strength")
            ax.fill_between(g.strength, g.lo, g.hi, color="0.85", lw=0)
            ax.plot(g.strength, g.rate, color="black", lw=2, label="Permutation (reference)" if n_ == 0 else None)
            ax.set_xscale("log"); ax.set_ylim(-0.05, 1.05); ax.set_title(f"{v} signal")
            ax.set_xlabel("signal strength (SD units)"); letter(ax, "abc"[n_])
        axs[0][0].set_ylabel("recovery rate")
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7)
        fig.tight_layout(); fig.savefig(FIGP / "fig3_planted.png"); plt.close(fig)

    # Figure 4: channel-adaptive ViT, attention versus other methods
    if len(agr):
        a = agr[(agr.arch == "cavit") & (agr.n_channels >= 3)]
        if len(a):
            dsets = sorted(a.dataset.unique())
            fig, axs = plt.subplots(1, len(dsets), figsize=(7.2 if len(dsets) > 1 else 3.5, 2.8), sharey=True, squeeze=False)
            for n_, (ax, ds) in enumerate(zip(axs[0], dsets)):
                g = a[a.dataset == ds].sort_values("spearman")
                col = ["#D55E00" if m.startswith("Attention") else "0.4" for m in g.method]
                ax.errorbar(g.spearman, range(len(g)), xerr=np.clip([g.spearman - g.spearman_lo, g.spearman_hi - g.spearman], 0, None),
                            fmt="none", ecolor=col, lw=0.8)
                ax.scatter(g.spearman, range(len(g)), c=col, s=12, zorder=3)
                ax.axvline(0, color="0.7", lw=0.6)
                ax.set_yticks(range(len(g)), g.method, fontsize=7); ax.set_xlim(-1.05, 1.05)
                ax.set_xlabel("Spearman with permutation"); ax.set_title(ds); letter(ax, "abc"[n_])
            fig.tight_layout(); fig.savefig(FIGP / "fig4_attention.png"); plt.close(fig)


if __name__ == "__main__":
    main()
