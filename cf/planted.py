"""Planted-channel ground truth on real cell images.

New balanced binary labels, unrelated to the real classes, are made learnable only through a synthetic
signal (bright puncta) placed in known channels:
  single      signal in channel k                                   truth: k
  redundant   the same signal in channels k and j                   truth: k and j
  suppressor  signal in k; distractor puncta in both k and j for     truth: k carries the label; j carries none
              every cell, so the model needs j to cancel them         but the model must use it
"""
import numpy as np
import torch


def puncta(n, S, count, rng, sigma=1.5):
    """n images of `count` Gaussian spots (peak about 1) inside the central 60% of an S x S frame."""
    yy, xx = np.mgrid[0:S, 0:S]
    out = np.zeros((n, S, S), np.float32)
    lo, hi = int(0.2 * S), int(0.8 * S)
    for i in range(n):
        cnt = count if np.isscalar(count) else count[i]
        for _ in range(int(cnt)):
            cy, cx = rng.integers(lo, hi, 2)
            out[i] += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    return np.clip(out, 0, 1.5)


def make(X, variant, strength, k, j, seed):
    """X: (n, C, S, S) normalised tensor. Returns planted X and labels."""
    rng = np.random.default_rng(seed)
    n, C, S, _ = X.shape
    y = np.zeros(n, np.int64); y[rng.permutation(n)[: n // 2]] = 1
    X = X.float().clone()
    sig = torch.from_numpy(puncta(n, S, 3, rng)) * strength * torch.from_numpy(y[:, None, None]).float()
    X[:, k] += sig
    if variant == "redundant":
        X[:, j] += sig
    if variant == "suppressor":
        d = torch.from_numpy(puncta(n, S, rng.integers(0, 4, n), rng)) * strength
        X[:, k] += d
        X[:, j] += d
    return X.half(), torch.from_numpy(y)
