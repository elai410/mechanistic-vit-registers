# Baseline: register replacement on this project's data

`baseline.py` asks the question the project started from. If the content of the register
tokens is replaced at every block of a frozen DINOv2 model, do the model's answers about a
pet photo change?

## What it does

1. Runs the frozen model on Oxford-IIIT Pet trainval photos and keeps the final CLS
   embedding of each.
2. Fits two linear heads on those clean embeddings: cat versus dog, and 37 breeds. The
   heads are never changed afterwards.
3. Measures the mean and the per-dimension spread of every register (and of CLS) at the
   input of every block, on images of the same kind as the ones being tested (see below).
4. Runs the model on test photos once per condition and reads both heads.

| Condition | What replaces the tokens | Expectation from the literature |
| --- | --- | --- |
| `clean` | nothing | reference |
| `own_reg` | each register's own value | exactly equal to clean; a built-in check of the code |
| `zero_reg` | zeros | worse than clean |
| `mean_reg` | the register's mean over the calibration photos | flat |
| `noise_reg` | Gaussian noise with that mean and spread | flat |
| `other_reg` | the registers of a photo of the other species, the same donor at every site | flat |
| `mean_cls` | the CLS token's mean; a reference condition | not known in advance |
| `other_patch` | every patch token of that same donor photo; the positive control | the answers follow the donor |

Tokens are replaced at the input of every block after the first. Registers enter the first
block as the same learned vectors in every image, so there is nothing image-specific to
replace before that.

`other_patch` is what shows that the test can see a token that matters: the same heads, the
same sites, the same donor, and the answer should change to the donor's. `mean_cls` applies
the register test to the CLS token itself. In the first ViT-S run it left both heads
unchanged, so a flat line under this kind of replacement does not by itself show that a
token is unimportant: the last block can rebuild what the heads read from the patch tokens.

Two evaluation sets are used: untouched Pet test photos, and the composites that the main
experiments use (test-split cutouts on scene plates). The mean and noise statistics for the
photos come from Pet trainval photos. Those for the composites come from composites of
trainval cutouts on the same plates, so the replaced tokens stay within the same kind of
image.

## What it reports

For each condition: balanced accuracy of the cat versus dog head, accuracy of the breed
head, the mean logit margin of the true species, how often each prediction flips, and the
cosine similarity and relative shift of the CLS embedding against clean.

Each accuracy comes with its difference from clean and a 90% bootstrap interval. Photos are
resampled for the natural set. Animals and plates are resampled for the composites, because
each appears in many images. The verdict uses a margin fixed in advance (`--margin`, one
accuracy point by default):

- `flat`: the whole interval lies within the margin of zero
- `changed`: the whole interval lies outside it
- `inconclusive`: anything else

For `other_reg` and `other_patch` it also reports the transmitted fraction, with its
interval: how far the embedding moved toward the donor photo's embedding, from 0 (not at
all) to 1 (all the way). Next to it is how often each head gives the same answer as it gives
for the donor photo.

For the composites it adds one line and one table (`by_plate` in the results file): the
plate with the lowest clean breed accuracy, and how each condition changes accuracy plate by
plate. A background that misleads the heads shows up there.

## How this relates to Parodi et al. (2026)

The conditions and the every-block protocol follow Parodi et al., "Zero-Ablation Overstates
Register Content Dependence in DINO Vision Transformers" (arXiv:2604.14433). This is a
conceptual baseline on different data, not a reproduction.

| | Parodi et al. | This baseline |
| --- | --- | --- |
| Data | ImageNet subset for the probe, plus correspondence and segmentation sets | Oxford-IIIT Pet photos and this project's composites |
| Models | DINOv2 with registers and DINOv3, sizes S and B | DINOv2 with registers through timm, any size |
| Readout | linear probe on CLS over 1,000 classes, retrieval, dense tasks | two linear heads on CLS (cat versus dog, 37 breeds) and embedding-level measures |
| Mean and noise statistics | per layer, from ImageNet images | per site and per register, from Pet trainval photos, or from composites for the composite set |
| Cross-image source | registers permuted within a batch, independently at each layer | one donor photo of the other species, the same at every site |
| Statistics | bootstrap intervals and permutation tests | paired bootstrap with a margin fixed in advance |

## Run it

```bash
SET="--fg-per-breed 2 --bg-per-scene 4 --drop-bg 3 11 --drop-fg 5"      # example numbers
python baseline.py $SET --out runs/baseline_S_reg
python baseline.py $SET --model vit_base_patch14_reg4_dinov2.lvd142m --out runs/baseline_B_reg
python baseline.py $SET --model vit_large_patch14_reg4_dinov2.lvd142m --amp --out runs/baseline_L_reg
```

`SET` holds the image settings and the plates and cutouts left out after screening. Use the
same values as for `pilot.py`, so both scripts see the same composites. `PILOT.md` explains
the screening step.

A quick look on a small machine:

```bash
python baseline.py --train-per-breed 20 --test-per-breed 20 --sets natural --out runs/baseline_quick
```

Outputs: `baseline_results.json` (settings, environment, git commit, every number in the
table), `baseline_arrays.npz` (per-image values, so any interval can be recomputed) and
`baseline.png`.

## Reading the result

- `own_reg` must print `PASS`. If it does not, stop: the hooks are wrong.
- `other_patch` should give the donor's answers: both accuracies far below clean and the
  embedding most of the way to the donor's. If it does not, the heads cannot see a change
  of content and a flat line means nothing.
- `mean_reg`, `noise_reg` and `other_reg` flat on both heads is the published pattern.
- `mean_cls` is a reference. Read it next to `mean_reg`: the same replacement, applied to
  the token the answer is read from.
- `zero_reg` may hurt less on cat versus dog than on a 1,000-class task, because the task is
  easy. The breed head and the embedding shift are the more sensitive readouts.

## Status

The first run on pretrained weights is in `runs/unscreened/baseline_S_reg` (ViT-S/14 with
registers, Tesla T4, 2026-12-12). It was made before `other_patch` and the composite
calibration existed, and with no plates dropped. Those two additions are checked offline only, with
random weights and a stand-in dataset in the official folder layout.
