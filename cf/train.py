"""Training with class-weighted cross-entropy, early stopping on validation macro-F1."""
import copy, math, os, time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score

from .config import TRAIN
from .data import augment
from .models import build

DEV = torch.device(os.environ.get("CF_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))  # CF_DEVICE=mps on a Mac


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEV.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def logits(model, X, bs=256):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        with autocast():
            out.append(model(X[s:s + bs].to(DEV, non_blocking=True).float()).float().cpu())
    return torch.cat(out)


def scores(model, X, y):
    p = logits(model, X).argmax(1).numpy()
    return {"f1_macro": float(f1_score(y.numpy(), p, average="macro")), "accuracy": float(accuracy_score(y.numpy(), p))}


def train_model(arch, Xtr, ytr, Xva, yva, n_classes, seed, epochs=None, label_shuffle=False, patience=None,
                pretrained=None, first_layer="shared"):
    torch.manual_seed(seed); np.random.seed(seed)
    C, S = Xtr.shape[1], Xtr.shape[-1]
    pretrained = TRAIN["pretrained_resnet"] if pretrained is None else pretrained
    model = build(arch, C, S, n_classes, pretrained, first_layer).to(DEV)
    if label_shuffle:
        ytr = ytr[torch.randperm(len(ytr), generator=torch.Generator().manual_seed(seed))]
        yva = yva[torch.randperm(len(yva), generator=torch.Generator().manual_seed(seed + 1))]  # no real labels in epoch choice
    epochs = epochs or TRAIN["epochs"]
    bs = TRAIN["batch"]
    steps = max(1, math.ceil(len(Xtr) / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"][arch], weight_decay=TRAIN["weight_decay"][arch])
    total, warm = epochs * steps, TRAIN["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / max(1, warm) if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))))
    counts = torch.bincount(ytr, minlength=n_classes).float().clamp(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (n_classes * counts)).to(DEV))
    best, best_state, bad, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl = 0.0
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            xb = augment(Xtr[idx].to(DEV, non_blocking=True).float())
            yb = ytr[idx].to(DEV)
            with autocast():
                loss = loss_fn(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tl += loss.item()
        va = scores(model, Xva, yva)["f1_macro"]
        hist.append({"epoch": ep, "loss": tl / steps, "val_f1": va})
        if va > best:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= (patience or TRAIN["patience"]):
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_f1": best, "epochs_run": len(hist), "train_seconds": time.time() - t0, "history": hist}
