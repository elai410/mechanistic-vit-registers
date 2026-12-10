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
   input of every block, on a random sample of trainval photos.
4. Runs the model on test photos once per condition and reads both heads.

| Condition | What replaces the tokens | Expectation from the literature |
| --- | --- | --- |
| `clean` | nothing | reference |
| `own_reg` | each register's own value | exactly equal to clean; a built-in check of the code |
| `zero_reg` | zeros | worse than clean |
| `mean_reg` | the register's mean over the calibration photos | flat |
| `noise_reg` | Gaussian noise with that mean and spread | flat |
| `other_reg` | the registers of a photo of the other species, the same donor at every site | flat |
| `mean_cls` | the CLS token's mean; a reference condition | much worse than clean |

Tokens are replaced at the input of every block after the first. Registers enter the first
block as the same learned vectors in every image, so there is nothing image-specific to
replace before that.

Two evaluation sets are used: untouched Pet test photos, and the composites that the main
experiments use (test-split cutouts on scene plates).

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

For `other_reg` it also reports the transmitted fraction: how far the embedding moved
toward the donor photo's embedding, from 0 (not at all) to 1 (all the way).

## How this relates to Parodi et al. (2026)

The conditions and the every-block protocol follow Parodi et al., "Zero-Ablation Overstates
Register Content Dependence in DINO Vision Transformers" (arXiv:2604.14433). This is a
conceptual baseline on different data, not a reproduction.

| | Parodi et al. | This baseline |
| --- | --- | --- |
| Data | ImageNet subset for the probe, plus correspondence and segmentation sets | Oxford-IIIT Pet photos and this project's composites |
| Models | DINOv2 with registers and DINOv3, sizes S and B | DINOv2 with registers through timm, any size |
| Readout | linear probe on CLS over 1,000 classes, retrieval, dense tasks | two linear heads on CLS (cat versus dog, 37 breeds) and embedding-level measures |
| Mean and noise statistics | per layer, from ImageNet images | per site and per register, from Pet trainval photos |
| Cross-image source | registers permuted within a batch, independently at each layer | one donor photo of the other species, the same at every site |
| Statistics | bootstrap intervals and permutation tests | paired bootstrap with a margin fixed in advance |

## Run it

```bash
python baseline.py --out runs/baseline_S_reg
python baseline.py --model vit_base_patch14_reg4_dinov2.lvd142m --out runs/baseline_B_reg
python baseline.py --model vit_large_patch14_reg4_dinov2.lvd142m --amp --out runs/baseline_L_reg
```

A quick look on a small machine:

```bash
python baseline.py --train-per-breed 20 --test-per-breed 20 --sets natural --out runs/baseline_quick
```

Outputs: `baseline_results.json` (settings, environment, git commit, every number in the
table), `baseline_arrays.npz` (per-image values, so any interval can be recomputed) and
`baseline.png`.

## Reading the result

- `own_reg` must print `PASS`. If it does not, stop: the hooks are wrong.
- `mean_cls` should be far below clean. That shows the test can detect a token whose
  content matters.
- `mean_reg`, `noise_reg` and `other_reg` flat on both heads is the published pattern.
- `zero_reg` may hurt less on cat versus dog than on a 1,000-class task, because the task is
  easy. The breed head and the embedding shift are the more sensitive readouts.

## Status

Checked offline with random weights and a stand-in dataset in the official folder layout.
Not yet run on pretrained weights or real photos.

## Provenance

Drafted with AI assistance (Claude) on 2026-12-10.
