# Channel Faithfulness in Multichannel Microscopy

Post-hoc explanation methods, such as gradient attributions, perturbation scores and transformer attention, are often used to identify which fluorescence channel a microscopy model relies on. This repository tests whether the channels they identify match each channel's measured effect on accuracy, and the channels whose role is known in advance.

## The problem

A multichannel microscopy image stores one stain per channel. In the BBBC048 cell-cycle data, for
example, each cell in the public release has 3 channels: brightfield, darkfield and PI (a DNA
stain). A classifier sees all 3 at once. To find out which channel it used, researchers run an
explanation method such as Integrated Gradients, add up the attribution in each channel, and rank
the channels.

Those rankings are already used to decide which stains a lab can drop. They can be wrong. On the
apoptosis dataset used here, PXPermute (Shetab Boushehri et al. 2024) found that Integrated
Gradients, DeepLift and LRP ranked brightfield as the most important channel. Scrambling each
channel and retraining without it showed that the fluorescence channel matters more.

## What this repository tests

For each trained model we measure each channel's real effect directly, in three ways:

- **Permutation:** scramble a channel's pixels within each image (20 repeats) and measure the drop in test macro-F1.
- **Mean-fill:** replace a channel with its training mean and measure the drop.
- **Remove-and-retrain:** retrain ResNet18 without the channel (3 seeds) and measure the drop.

We then check whether 8 attribution methods and 3 attention scores give the same ranking. We do
this on 3 public datasets (2, 3 and 8 channels), 3 architectures and 5 random seeds.

Three tests have a known right answer:

1. **Planted signals.** Synthetic spots are added to one chosen BBBC048 channel and carry the only
   information about new random labels. A correct method ranks that channel first.
2. **Label-defining stain.** BBBC048's cell-cycle labels were created from PI and an MPM2 stain
   that is not in the public release, so PI is expected to rank highest. This is a weaker test
   than the planted signals: the released 8-bit images keep only part of PI's DNA-content signal.
3. **Empty channels.** In the synapse data, the antibody and live/dead channels carry no
   information about the 9 classes, so they should rank last.

For every method the outputs are: rank agreement with each measured effect (Spearman, with 95%
bootstrap intervals), how often it finds the known channels, its stability across seeds, and
whether its ranking changes when the model's weights or labels are randomised.

## Datasets

All three are public and download automatically.

| Dataset | Channels | Cells and classes | Image size | Source | Licence |
|---|---|---|---|---|---|
| Apoptosis (Kranich et al. 2020) | 2: brightfield, MFG-E8-eGFP | 15,311: apoptotic 8,884, EV-bound live 6,427 | 32×32 | [theislab/dali](https://github.com/theislab/dali) | none stated |
| BBBC048 Jurkat cell cycle (Eulenberg et al. 2017) | 3: brightfield, darkfield, PI | 32,266: G1 14,333, S 8,616, G2 8,601, mitosis 716 | 55×55, padded to 64 | [Broad BBBC](https://bbbc.broadinstitute.org/BBBC048) | CC BY-NC-SA 3.0 |
| Synapse formation (Essig et al.) | 8: BF, Ab, CD18, F-actin, MHCII, CD3, P-CD3ζ, live/dead | 5,221 labelled; 9 classes of 493–665; 9 donors | variable, padded or cropped to 128 | [Dryad](https://doi.org/10.5061/dryad.ht76hdrk7) | CC0 |

- **BBBC048:** the four mitotic phases (606, 68, 27 and 15 cells) are merged into one class.
  The images sit in `CellCycle.zip` inside the download, one JPEG per channel (`Ch3`, `Ch4`,
  `Ch6`). Which is which is inferred from intensities (brightfield has the brightest border; PI has
  the largest G2/G1 intensity ratio) and saved in `meta.json`: Ch3 brightfield, Ch4 PI,
  Ch6 darkfield. In the released JPEGs, G2 cells are only about 1.3 times brighter than G1 in PI,
  not the 2 times their DNA content implies.
- **Synapse:** the 5,221 labelled cells are spread across four zips of 19.6–42.7 GB. The pipeline
  downloads one zip at a time, keeps the labelled cells (about 1.4 GB) and deletes the zip. Dryad
  serves file downloads through its API only to accounts with a token: set `DRYAD_TOKEN` before the
  run, or use `SKIP_SYNAPSE=1`.
- **Apoptosis:** cells come from bone marrow (9,788) and spleen (5,523), with different class mixes.

## Methods

### Data
- Split 70/10/20 with a fixed seed, stratified on class and tissue (apoptosis) or class and donor (synapse).
- Per channel: clip at the 1st and 99th percentiles of training cells, scale to [0, 1], then
  z-score with the training mean and SD. A value of 0 is therefore the training mean.
- Augmentation: random horizontal and vertical flips and 90° rotations.

### Models
| Model | Details |
|---|---|
| ResNet18 | ImageNet weights; first layer rebuilt for C channels from the mean of the RGB filters |
| Early-fusion ViT | All channels in one patch token; width 192, 6 blocks, 3 heads; trained from scratch |
| Channel-adaptive ViT | One token per patch per channel, shared patch embedding plus a learned channel embedding (as in ChannelViT); same size; from scratch |

Images are cut into 8×8 = 64 patches per channel at every image size.

### Training
- AdamW with 3 warm-up epochs, then a cosine schedule; at most 40 epochs.
- Learning rate and weight decay: 1e-3 and 1e-4 for ResNet18; 5e-4 and 0.05 for the ViTs.
- Class-weighted cross-entropy; batch 128; bf16 mixed precision.
- Early stopping on validation macro-F1 with a patience of 10 epochs; the best epoch is kept.

### Attribution methods
All are computed for the true class's logit on a fixed, class-stratified subset of 1,000 test cells.
Each cell's attribution map is reduced to the share of absolute attribution in each channel, then
averaged over cells.

| Method | Architectures |
|---|---|
| Saliency, Input×Gradient, Integrated Gradients (32 steps, baseline = training mean), DeepLift | all |
| Guided Grad-CAM, LRP | ResNet18 |
| Channel occlusion: logit drop when one channel is set to its training mean | all |
| Exact channel Shapley values over all 2^C channel subsets | all |
| Attention: CLS attention per channel in the last layer, the mean over layers, and attention rollout | channel-adaptive ViT |

### Sanity checks
Seed 0 of each dataset and architecture is repeated with random weights and with shuffled training and validation labels.

### Planted signals
- 6,000 BBBC048 cells receive new balanced random labels. Class 1 gets 3 Gaussian spots in the last channel.
- **Single:** spots in one channel. **Redundant:** the same spots in two channels.
  **Suppressor:** distractor spots in both channels for every cell, so the model must use the
  second channel to cancel them.
- Strengths of 0.25, 0.5, 1 and 2 SD; 2 seeds; all three architectures; 25 epochs.

### Statistics
- 1,000 bootstrap draws: each draw picks a seed, then resamples that run's cells with replacement.
- Each method's agreement is tested against the agreement between permutation and mean-fill,
  Holm-corrected within each dataset and architecture.
- Architecture differences per method, Holm-corrected.
- Planted-signal recovery rates with Wilson 95% intervals.
- ResNet18 rankings are compared with PXPermute's published per-fold results.

### Scale
165 trainings in total: 45 main (3 datasets × 3 architectures × 5 seeds), 9 shuffled-label,
39 remove-and-retrain and 72 planted-signal.

## Quick start

Requirements: Python 3.10 or later, PyTorch 2.x with CUDA, a GPU with at least 24 GB of memory,
and about 60 GB of disk.

```bash
pip install -r requirements.txt

# quick test with tiny settings, about 15 minutes, kept in a separate folder
CF_SMOKE=1 CF_ROOT=./smoke SKIP_SYNAPSE=1 bash run_all.sh

# full run; run the same command again to resume after an interruption
nohup bash run_all.sh > run_all.log 2>&1 &
```

Set `SKIP_SYNAPSE=1` to leave out the synapse download. All settings are in `cf/config.py`.

### Checks that need no GPU
With the main run's `results/` in place and the data downloaded (`python -m cf.download apoptosis` and `python -m cf.download bbbc048`):

```bash
python -m cf.check_channels   # BBBC048 channel identities
python -m cf.loco_effects     # remove-and-retrain effect sizes and agreement
python -m cf.magnitude        # input-magnitude control
python -m cf.figures          # paper figures → results/figures_tmlr/*.pdf
python -m cf.review2          # second-review checks → results/REVIEW2.md
```

ResNet18 first-layer ablation (10 trainings; a GPU, or Apple's GPU with `CF_DEVICE=mps`):

```bash
python -m cf.init_ablation    # → results/INIT_ABLATION.md
```

Across-cell swap and decomposition (saved models in results/models; CPU works, CF_DEVICE=mps is faster):

```bash
python -m cf.swap_decompose   # → results/SWAP_DECOMPOSE.md
```

## Output

| Path | Contents |
|---|---|
| `results/MAGNITUDE.md` | Input-magnitude control: share of sum \|x - baseline\| per channel against IG, DeepLift and Input×Gradient |
| `results/LOCO.md` | Remove-and-retrain effect sizes per seed and every method's agreement with retraining |
| `results/channel_check/` | BBBC048 channel identities: montage, integrated-signal histograms, statistics |
| `results/FOLLOWUP.md` | Follow-up checks: IG/DeepLift baseline sensitivity and three ways of summing attributions (ResNet18) |
| `results/STATS.md` | Main results with confidence intervals and tests |
| `results/REPORT.md` | Accuracy, agreement, known-truth, sanity and planted-signal summaries |
| `results/figures_paper/` | 4 figures at journal page width (7.2 in, 400 dpi) |
| `results/tables/` | All tables as CSV |
| `results/runs/` | One JSON per trained model or experiment |
| `results/percell/` | Per-cell attributions and predictions, for bootstrapping |
| `results.tar.gz` | Everything above except model weights |

## Repository layout

```
cf/config.py      settings: seeds, epochs, image sizes, evaluation subset
cf/download.py    download and cache the three datasets
cf/data.py        splits, normalisation, augmentation
cf/models.py      ResNet18, early-fusion ViT, channel-adaptive ViT
cf/train.py       training with early stopping
cf/explain.py     attribution methods, interventional references, attention
cf/planted.py     planted-signal generator
cf/run.py         experiment runner with resume
cf/analyze.py     tables and summary figures
cf/stats.py       bootstrap statistics and paper figures
cf/followup.py    follow-up checks: attribution baselines and aggregation (ResNet18)
cf/magnitude.py   input-magnitude control for IG, DeepLift, Input×Gradient (no models, CPU)
cf/loco_effects.py  remove-and-retrain effect sizes and agreement (reads results/runs only)
cf/check_channels.py  BBBC048 channel identities (reads data/bbbc048 only)
cf/figures.py     paper figures at TMLR size from results/ (after stats, loco_effects, magnitude)
cf/review2.py     second-review checks: padding, top-two margin, retraining signal, mean-fill, suppressor
cf/init_ablation.py  ResNet18 with independent first-layer filters and from scratch (BBBC048; GPU or CF_DEVICE=mps)
cf/swap_decompose.py across-cell channel swap reference; input x gradient decomposition (needs results/models)
cf/published/     PXPermute's published results, for comparison
run_all.sh        one command for the whole pipeline
```

## Notes

- DeepLift on the ViTs falls back to Input×Gradient behaviour, because Captum has no DeepLift rule
  for GELU and softmax.
- BBBC048 is licensed for non-commercial use only. Share results and code, not images.

## Acknowledgements

Datasets: Kranich et al. 2020 (apoptosis), Eulenberg et al. 2017 (BBBC048), Essig et al. (synapse
formation). Published channel rankings: PXPermute, Shetab Boushehri et al. 2024, MIT License.