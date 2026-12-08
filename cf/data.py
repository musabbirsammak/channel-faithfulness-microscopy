"""Load a cached dataset, make a fixed split, normalise per channel."""
import json
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .config import DATA, EVAL_N, TRAIN


@dataclass
class Prepared:
    name: str
    channels: list
    classes: list
    truth: dict
    Xtr: torch.Tensor
    ytr: torch.Tensor
    Xva: torch.Tensor
    yva: torch.Tensor
    Xte: torch.Tensor
    yte: torch.Tensor
    eval_idx: np.ndarray        # fixed subset of test cells for attribution methods

    @property
    def C(self): return self.Xtr.shape[1]

    @property
    def S(self): return self.Xtr.shape[-1]

    @property
    def n_classes(self): return len(self.classes)


def available(name):
    return (DATA / name / "meta.json").exists()


def split(y, groups, seed=0):
    """70 / 10 / 20, stratified on class x group (tissue or donor), fixed seed."""
    strata = y * 1000 + groups
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() < 10:
        strata = y
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=strata, random_state=seed)
    va, te = train_test_split(rest, test_size=2 / 3, stratify=strata[rest], random_state=seed)
    return tr, va, te


def prepare(name, keep_channels=None):
    d = DATA / name
    meta = json.loads((d / "meta.json").read_text())
    X = np.load(d / "X.npy", mmap_mode="r")
    y = np.load(d / "y.npy")
    g = np.load(d / "groups.npy")
    sp_file = d / "split.json"
    if sp_file.exists():
        sp = json.loads(sp_file.read_text())
        tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    else:
        tr, va, te = split(y, g)
        sp_file.write_text(json.dumps({"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}))
    if TRAIN["max_train"]:
        tr, va, te = tr[:TRAIN["max_train"]], va[:TRAIN["max_train"] // 4], te[:TRAIN["max_train"] // 2]
    ch = list(range(X.shape[1])) if keep_channels is None else list(keep_channels)

    # per-channel robust scaling from training cells: clip to [p1, p99] -> [0, 1], then z-score
    samp = np.sort(np.random.default_rng(0).choice(tr, size=min(2000, len(tr)), replace=False))
    S = np.asarray(X[samp][:, ch], dtype=np.float32)
    p1 = np.percentile(S, 1, axis=(0, 2, 3))
    p99 = np.percentile(S, 99, axis=(0, 2, 3))
    scale = lambda A: np.clip((A - p1[None, :, None, None]) / (p99 - p1 + 1e-6)[None, :, None, None], 0, 1)
    Ss = scale(S)
    mu, sd = Ss.mean((0, 2, 3)), Ss.std((0, 2, 3)) + 1e-6

    def to_t(idx):
        out = np.empty((len(idx), len(ch)) + X.shape[2:], dtype=np.float16)
        for s in range(0, len(idx), 2048):
            b = np.asarray(X[np.sort(idx[s:s + 2048])][:, ch], dtype=np.float32)
            order = np.argsort(np.argsort(idx[s:s + 2048]))
            out[s:s + len(b)] = ((scale(b) - mu[None, :, None, None]) / sd[None, :, None, None])[order]
        return torch.from_numpy(out)

    rng = np.random.default_rng(1)
    yte = y[te]
    # stratified fixed evaluation subset of the test set
    ev = []
    for c in np.unique(yte):
        pos = np.where(yte == c)[0]
        k = max(1, int(round(EVAL_N * len(pos) / len(yte))))
        ev.extend(rng.choice(pos, size=min(k, len(pos)), replace=False))
    return Prepared(name, [meta["channels"][c] for c in ch], meta["classes"], meta.get("truth", {}),
                    to_t(tr), torch.from_numpy(y[tr]), to_t(va), torch.from_numpy(y[va]),
                    to_t(te), torch.from_numpy(yte), np.sort(np.array(ev)))


def augment(x):
    """Random flips and 90-degree rotations, on the GPU batch."""
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    if torch.rand(1).item() < 0.5:
        x = x.flip(-2)
    k = int(torch.randint(0, 4, (1,)).item())
    return torch.rot90(x, k, (-2, -1)) if k else x
