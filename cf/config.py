"""All settings in one place. CF_SMOKE=1 shrinks everything for a quick test run."""
import os
from pathlib import Path

SMOKE = os.environ.get("CF_SMOKE") == "1"
ROOT = Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATASETS = ["apoptosis", "bbbc048", "synapse"]
ARCHS = ["resnet18", "vit", "cavit"]          # CNN, early-fusion ViT, channel-adaptive ViT
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
LOCO_SEEDS = [0] if SMOKE else [0, 1, 2]     # remove-and-retrain (ResNet18 only)
IMG = {"apoptosis": 32, "bbbc048": 64, "synapse": 128}   # every image becomes 8 x 8 = 64 patches per channel

TRAIN = dict(
    epochs=1 if SMOKE else 40,
    patience=10,
    batch=64 if SMOKE else 128,
    lr={"resnet18": 1e-3, "vit": 5e-4, "cavit": 5e-4},
    weight_decay={"resnet18": 1e-4, "vit": 0.05, "cavit": 0.05},
    warmup_epochs=0 if SMOKE else 3,
    pretrained_resnet=not SMOKE,
    max_train=512 if SMOKE else None,          # cap on training cells (smoke only)
)
VIT = dict(dim=192, depth=6, heads=3, mlp_ratio=4)   # ViT-Tiny width, 6 blocks, from scratch

EVAL_N = 64 if SMOKE else 1000        # cells used for attribution methods (stratified, fixed)
PERM_K = 2 if SMOKE else 20           # permutation repeats per channel
IG_STEPS = 4 if SMOKE else 32
ATTR_BATCH = 16 if SMOKE else 64

PLANTED = dict(
    base="bbbc048",                    # real backgrounds; falls back to synapse, then apoptosis
    n_cells=600 if SMOKE else 6000,
    strengths=[1.0] if SMOKE else [0.25, 0.5, 1.0, 2.0],
    variants=["single", "redundant", "suppressor"],
    seeds=[0] if SMOKE else [0, 1],
    epochs=1 if SMOKE else 25,
)

# Per (dataset, architecture) override of the epoch budget; early stopping is then off (best epoch kept).
# Main results use none. The appendix check of longer training used
#   EPOCHS_OVERRIDE = {("bbbc048", "vit"): 100}
# (BBBC048 early-fusion ViT, seed 0: test macro-F1 0.756 after 100 epochs, against 0.68-0.73 after 40).
EPOCHS_OVERRIDE = {}
