"""Figures for the TMLR paper, drawn from results/ with plain matplotlib. No data, no models, no GPU.

Run after cf.stats, cf.loco_effects and cf.magnitude (they write the tables read here):

    python -m cf.figures          # writes results/figures_tmlr/*.pdf

Every figure is drawn at its final printed size (TMLR text width 6.5 in) with no text below 7 pt, so it
can be included at width=\\linewidth without scaling.

  fig_references.pdf  macro-F1 drop per channel: permutation of the trained model vs remove-and-retrain
  fig_magnitude.pdf   Integrated Gradients share vs input-magnitude control share, per channel and seed
  fig_attention.pdf   channel-adaptive ViT: agreement with permutation, attention vs other methods
  fig_planted.pdf     planted-signal recovery on models that learned the signal
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RESULTS

OUT = RESULTS / "figures_tmlr"
TAB = RESULTS / "tables"
WIDTH = 6.5                                       # TMLR text width, inches

ARCH = {"resnet18": "ResNet18", "vit": "ViT (early fusion)", "cavit": "Channel-adaptive ViT"}
ARCH_COL = {"resnet18": "#0072B2", "vit": "#E69F00", "cavit": "#009E73"}       # Okabe-Ito, colour-blind safe
DATASET = {"apoptosis": "Apoptosis", "bbbc048": "BBBC048", "synapse": "Synapse"}
CHANNEL = {"Ch3": "Brightfield", "Ch4": "PI", "Ch6": "Darkfield", "F-Actin": "F-actin", "MHCII": "MHC class II",
           "P-CD3zeta": "P-CD3$\\zeta$", "Live-Dead": "Live/dead"}
METHOD = {"MeanFill": "Mean-fill (reference)", "Permutation": "Permutation (reference)", "Saliency": "Saliency",
          "InputXGradient": "Input$\\times$Gradient", "IntegratedGradients": "Integrated Gradients",
          "DeepLift": "DeepLift", "GuidedGradCAM": "Guided Grad-CAM", "LRP": "LRP",
          "ChannelOcclusion": "Channel occlusion", "ChannelShapley": "Channel Shapley",
          "Attention_last": "Attention, last layer", "Attention_mean": "Attention, mean of layers",
          "Attention_rollout": "Attention rollout"}
PERM_COL, LOCO_COL, GREY = "#0072B2", "#D55E00", "0.45"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def ch(name):
    return CHANNEL.get(name, name)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"figures: wrote {OUT / name}.pdf", flush=True)


def load_runs(condition):
    out = []
    for p in sorted((RESULTS / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("condition") == condition:
            out.append(r)
    return out


# --------------------------------------------------------------------------- references
def fig_references():
    p = TAB / "loco_effects_by_seed.csv"
    if not p.exists():
        print("figures: skip fig_references (run python -m cf.loco_effects first)"); return
    E = pd.read_csv(p)
    order = [d for d in ("apoptosis", "bbbc048", "synapse") if d in set(E.dataset)]
    nch = {d: E[E.dataset == d].channel_idx.nunique() for d in order}
    fig = plt.figure(figsize=(WIDTH, 2.7))
    if len(order) == 3:                          # apoptosis over BBBC048 on the left, synapse on the right
        gs = fig.add_gridspec(2, 2, height_ratios=[nch[order[0]] + 1.2, nch[order[1]] + 1.2], hspace=0.9, wspace=0.55)
        axes = {order[0]: fig.add_subplot(gs[0, 0]), order[1]: fig.add_subplot(gs[1, 0]),
                order[2]: fig.add_subplot(gs[:, 1])}
    else:
        gs = fig.add_gridspec(1, len(order), wspace=0.55)
        axes = {d: fig.add_subplot(gs[0, i]) for i, d in enumerate(order)}
    for d, ax in axes.items():
        g = E[E.dataset == d]
        names = g.drop_duplicates("channel_idx").sort_values("channel_idx").channel.tolist()
        y = np.arange(len(names))[::-1]
        for col, key, off, mk, lab in ((PERM_COL, "permutation_drop", 0.14, "o", "Permutation of the trained model"),
                                       (LOCO_COL, "retrain_drop", -0.14, "D", "Removing the channel and retraining")):
            for i, c in enumerate(names):
                v = g[g.channel == c][key].to_numpy()
                ax.scatter(v, np.full(len(v), y[i] + off), s=7, color=col, alpha=0.35, lw=0)
                ax.scatter(v.mean(), y[i] + off, s=22, color=col, marker=mk, lw=0, zorder=3,
                           label=lab if (d == order[-1] and i == 0) else None)
        ax.axvline(0, color="0.7", lw=0.6, zorder=0)
        ax.set_yticks(y, [ch(c) for c in names])
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(DATASET.get(d, d))
        ax.set_xlabel("Drop in macro-F1")
        ax.margins(x=0.06)
    fig.legend(*axes[order[-1]].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.5)
    save(fig, "fig_references")


# --------------------------------------------------------------------------- input magnitude
def fig_magnitude(method="IntegratedGradients"):
    p = RESULTS / "magnitude" / "control_shares.csv"
    if not p.exists():
        print("figures: skip fig_magnitude (run python -m cf.magnitude first)"); return
    C = pd.read_csv(p)
    C = C[(C.for_method == "IntegratedGradients") & (C.baseline == "mean")]
    runs = load_runs("trained")
    order = [d for d in ("apoptosis", "bbbc048", "synapse") if d in set(C.dataset)]
    fig, axs = plt.subplots(1, len(order), figsize=(WIDTH, 2.35), squeeze=False)
    tv_rows = []
    for ax, d in zip(axs[0], order):
        row = C[C.dataset == d].iloc[0]
        rs = [r for r in runs if r["dataset"] == d and method in r["methods"]]
        if not rs:
            continue
        chans = rs[0]["channels"]
        ctrl = np.array([row[f"share:{c}"] for c in chans], float)
        hi = 0
        notes = []
        for a in ("resnet18", "vit", "cavit"):
            ra = [r for r in rs if r["arch"] == a]
            if not ra:
                continue
            tvs = []
            for r in ra:
                v = np.asarray(r["methods"][method], float)
                v = v / v.sum()
                tvs.append(0.5 * np.abs(v - ctrl).sum())
                ax.scatter(ctrl, v, s=10, color=ARCH_COL[a], alpha=0.75, lw=0, zorder=3)
                hi = max(hi, v.max(), ctrl.max())
            notes.append((a, np.mean(tvs)))
        lim = hi * 1.1
        ax.plot([0, lim], [0, lim], color="0.6", lw=0.7, ls="--", zorder=1)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
        tv_rows.append((DATASET.get(d, d), notes))
        ax.set_title(DATASET.get(d, d))
        ax.set_xlabel("Share of $|x - b|$ (no model)")
    axs[0][0].set_ylabel("Integrated Gradients share")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, color=ARCH_COL[a], label=ARCH[a])
               for a in ("resnet18", "vit", "cavit") if any(a == x for _, n in tv_rows for x, _ in n)]
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.2, columnspacing=1.5)
    save(fig, "fig_magnitude")
    for ds, notes in tv_rows:                    # the distances, for the caption
        print(f"figures: {ds}: mean TV to the control, " + ", ".join(f"{ARCH[a]} {tv:.3f}" for a, tv in notes))


# --------------------------------------------------------------------------- attention
def fig_attention():
    p = TAB / "stats_agreement.csv"
    if not p.exists():
        print("figures: skip fig_attention (run python -m cf.stats first)"); return
    A = pd.read_csv(p)
    A = A[(A.arch == "cavit") & (A.n_channels >= 3)]
    if A.empty:
        print("figures: skip fig_attention (no channel-adaptive ViT rows with 3+ channels)"); return
    keep = ["Attention_last", "Attention_mean", "Attention_rollout", "Saliency", "InputXGradient",
            "IntegratedGradients", "DeepLift", "ChannelOcclusion", "ChannelShapley", "MeanFill"]
    order = [d for d in ("bbbc048", "synapse") if d in set(A.dataset)]
    meths = [m for m in keep if m in set(A.method)]
    y = np.arange(len(meths))[::-1]
    fig, axs = plt.subplots(1, len(order), figsize=(WIDTH, 2.6), sharey=True, squeeze=False)
    for ax, d in zip(axs[0], order):
        g = A[A.dataset == d].set_index("method")
        for i, m in enumerate(meths):
            if m not in g.index:
                continue
            r = g.loc[m]
            col = LOCO_COL if m.startswith("Attention") else (GREY if m != "MeanFill" else "0.15")
            ax.plot([r.spearman_lo, r.spearman_hi], [y[i], y[i]], color=col, lw=1.0, solid_capstyle="butt")
            ax.scatter(r.spearman, y[i], s=18, color=col, zorder=3, marker="s" if m == "MeanFill" else "o", lw=0)
        ax.axvline(0, color="0.75", lw=0.6, zorder=0)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(DATASET.get(d, d))
        ax.set_xlabel("Spearman with permutation")
    axs[0][0].set_yticks(y, [METHOD.get(m, m) for m in meths])
    axs[0][0].set_ylim(-0.6, len(meths) - 0.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_attention")


# --------------------------------------------------------------------------- planted signals
def fig_planted(min_f1=0.7):
    runs = [r for r in load_runs("planted") if r["test"]["f1_macro"] >= min_f1]
    if not runs:
        print("figures: skip fig_planted (no planted-signal model reaches the F1 threshold)"); return
    rows = []
    for r in runs:
        chans = r["channels"]
        k, j = chans.index(r["planted_channel"]), chans.index(r["partner_channel"])
        for m, v in {**r["references"], **r["methods"]}.items():
            top = int(np.argmax(v))
            ok = top in (k, j) if r["variant"] == "redundant" else top == k
            rows.append(dict(variant=r["variant"], method=m, ok=float(ok), model=(r["arch"], r["seed"], r["strength"])))
    T = pd.DataFrame(rows)
    variants = [v for v in ("single", "redundant", "suppressor") if v in set(T.variant)]
    keep = ["Permutation", "MeanFill", "Saliency", "InputXGradient", "IntegratedGradients", "DeepLift",
            "GuidedGradCAM", "LRP", "ChannelOcclusion", "ChannelShapley", "Attention_last", "Attention_mean",
            "Attention_rollout"]
    meths = [m for m in keep if m in set(T.method)]
    chance = {"single": "1/3", "redundant": "2/3", "suppressor": "1/3"}
    n_models = {v: T[T.variant == v].model.nunique() for v in variants}
    K = np.full((len(meths), len(variants)), np.nan)
    lab = [["" for _ in variants] for _ in meths]
    for i, m in enumerate(meths):
        for jx, v in enumerate(variants):
            g = T[(T.method == m) & (T.variant == v)]
            if len(g):
                K[i, jx] = g.ok.mean()
                lab[i][jx] = f"{int(g.ok.sum())}/{len(g)}"
    fig, ax = plt.subplots(figsize=(3.6, 0.22 * len(meths) + 0.9))
    im = ax.imshow(K, cmap="Greys", vmin=0, vmax=1.25, aspect="auto")      # vmax > 1 keeps 1.0 cells readable
    for i in range(len(meths)):
        for jx in range(len(variants)):
            if lab[i][jx]:
                ax.text(jx, i, lab[i][jx], ha="center", va="center", fontsize=7,
                        color="white" if K[i, jx] > 0.6 else "black")
            else:
                ax.text(jx, i, "-", ha="center", va="center", fontsize=7, color="0.5")
    ax.set_xticks(range(len(variants)),
                  [f"{v.capitalize()}\n{n_models[v]} models\nchance {chance[v]}" for v in variants])
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0)
    ax.set_yticks(range(len(meths)), [METHOD.get(m, m) for m in meths])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_planted")


def main():
    style()
    fig_references()
    fig_magnitude()
    fig_attention()
    fig_planted()


if __name__ == "__main__":
    main()
