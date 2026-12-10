"""Check which BBBC048 file channel (Ch3, Ch4, Ch6) is brightfield, darkfield and PI (reviewer point W5).
Needs data/bbbc048 only: no models, no results.

cf.download assigns the roles from two image statistics. This script gives independent evidence:
1. A montage of cells per class and channel, to check by eye. Brightfield: grey background, dark cell
   outline. Darkfield: dark background, speckled scatter. PI: dark background, one compact nucleus, condensed
   chromosomes in mitosis.
2. Statistics measured inside the real image area (the zero padding from 55 to 64 px is excluded):
   background level at the image edge, contrast of the cell against it, and integrated signal per class.
3. Histograms of integrated signal per cell. For PI this is a DNA-content histogram: a G1 peak and a G2
   peak at higher signal, with S cells between them.

    python -m cf.check_channels      # writes results/channel_check/
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATA, RESULTS

OUT = RESULTS / "channel_check"


def image_area(X):
    """Per cell, the rows/columns that hold the real image (not zero padding), as a boolean (N, H, W) mask."""
    nz = X.max(1) > 0                                             # any channel non-zero
    rows, cols = nz.any(2), nz.any(1)
    return rows[:, :, None] & cols[:, None, :]


def shrink(area, k):
    """Each cell's image rectangle with k pixels taken off every side."""
    H, W = area.shape[1:]
    rows, cols = area.any(2), area.any(1)
    r0, r1 = rows.argmax(1), H - 1 - rows[:, ::-1].argmax(1)
    c0, c1 = cols.argmax(1), W - 1 - cols[:, ::-1].argmax(1)
    ii, jj = np.arange(H)[None, :, None], np.arange(W)[None, None, :]
    return ((ii >= (r0 + k)[:, None, None]) & (ii <= (r1 - k)[:, None, None]) &
            (jj >= (c0 + k)[:, None, None]) & (jj <= (c1 - k)[:, None, None]))


def md_table(T):
    fmt = lambda v: f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] +
                     ["| " + " | ".join(fmt(v) for v in r) + " |" for r in T.itertuples(index=False)])


def main(n_show=4, seed=0):
    d = DATA / "bbbc048"
    meta = json.loads((d / "meta.json").read_text())
    X = np.load(d / "X.npy")                                     # (N, C, 64, 64), uint8
    y = np.load(d / "y.npy")
    names, classes = meta["channels"], meta["classes"]
    assigned = {k: v for k, v in meta.get("channel_roles", {}).items() if isinstance(v, str)}
    roles = {v: k for k, v in assigned.items()}                  # channel name -> role
    guess_stats = meta.get("channel_roles", {}).get("_stats", {})
    label = [f"{n} ({roles.get(n, '?')})" for n in names]
    OUT.mkdir(parents=True, exist_ok=True)

    area = image_area(X)
    ring = area & ~shrink(area, 2)                               # 2-px edge of the real image
    sizes = area.sum((1, 2))
    print(f"check_channels: real image area per cell: median {np.median(sizes):.0f} px "
          f"(= {np.sqrt(np.median(sizes)):.0f} px square); padded to {X.shape[-1]}", flush=True)

    rows, integ = [], np.zeros((len(X), len(names)))
    for c, n in enumerate(names):
        bg = np.zeros(len(X)); contrast = np.zeros(len(X)); signed = np.zeros(len(X))
        for s in range(0, len(X), 4096):                        # in chunks, to keep memory low
            Xc, A, R = X[s:s + 4096, c].astype(np.float32), area[s:s + 4096], ring[s:s + 4096]
            b = np.array([np.median(x[r]) if r.any() else 0.0 for x, r in zip(Xc, R)])
            diff = Xc - b[:, None, None]
            npx = A.sum((1, 2)).clip(min=1)
            bg[s:s + 4096] = b
            contrast[s:s + 4096] = (np.abs(diff) * A).sum((1, 2)) / npx
            signed[s:s + 4096] = (diff * A).sum((1, 2)) / npx
            integ[s:s + 4096, c] = (np.clip(diff, 0, None) * A).sum((1, 2))
        r = dict(channel=n, assigned_role=roles.get(n, "?"), background_mean=bg.mean(),
                 abs_contrast_mean=contrast.mean(), bright_on_dark=float(signed.mean() > 0))
        for k, cl in enumerate(classes):
            r[f"integrated_{cl}"] = integ[y == k, c].mean()
        r["G2/G1 integrated"] = r["integrated_G2"] / max(r["integrated_G1"], 1e-6)
        r["Mitosis/G1 integrated"] = r["integrated_Mitosis"] / max(r["integrated_G1"], 1e-6)
        r["G2/G1 median ratio"] = np.median(integ[y == 2, c]) / max(np.median(integ[y == 0, c]), 1e-6)
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "channel_stats.csv", index=False)

    # montage: rows = channels, columns = n_show cells of each class; each channel on one fixed scale
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(np.where(y == k)[0], n_show, replace=False) for k in range(len(classes))])
    fig, axes = plt.subplots(len(names), len(pick), figsize=(len(pick) * 0.9, len(names) * 1.0))
    for c in range(len(names)):
        lo, hi = np.percentile(X[pick, c][area[pick]].astype(np.float32), [1, 99])
        for j, i in enumerate(pick):
            ax = axes[c, j]
            ax.imshow(X[i, c], cmap="gray", vmin=lo, vmax=hi)
            ax.set_xticks([]); ax.set_yticks([])
            if j % n_show == 0 and c == 0:
                ax.set_title(classes[y[i]], fontsize=7, loc="left")
            if j == 0:
                ax.set_ylabel(label[c], fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "montage.png", dpi=200)
    plt.close(fig)

    # integrated-signal histograms per channel, by class
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.6))
    for c, ax in enumerate(np.atleast_1d(axes)):
        v = integ[:, c]
        bins = np.linspace(*np.percentile(v, [0.5, 99.5]), 80)
        for k, cl in enumerate(classes):
            ax.hist(v[y == k], bins=bins, histtype="step", density=True, label=cl)
        ax.set_title(label[c], fontsize=9)
        ax.set_xlabel("integrated signal above background", fontsize=8)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "integrated_histograms.png", dpi=200)
    plt.close(fig)

    md = ["# BBBC048 channel identities", "",
          f"Roles assigned by cf.download: {assigned}", "",
          "Statistics cf.download used for that guess (`border` = mean of the top and bottom 3 rows of the "
          "64-px padded image; all 0 means brightfield was picked by default, not by the data):", "",
          "```", json.dumps(guess_stats, indent=1), "```", "",
          "Statistics inside the real image area (padding excluded). Background = median of the 2-px image edge. "
          "`bright on dark`: 1 if the cell is brighter than its background (fluorescence, darkfield), "
          "0 if darker (brightfield).", "",
          md_table(T), "",
          "Expected: brightfield has a high background and the cell darker than it; PI is bright on dark, with "
          "G2/G1 integrated signal near 2 and a two-peaked histogram (G1, G2); darkfield is bright on dark with "
          "no clear G1/G2 doubling.", "",
          "Figures: `montage.png` (check by eye) and `integrated_histograms.png`."]
    (OUT / "CHANNELS.md").write_text("\n".join(md) + "\n")
    print(T.to_string(index=False))
    print(f"check_channels: wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
