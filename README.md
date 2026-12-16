# Vision Transformers Need Registers, But Why?

*What the `[CLS]` embedding of DINOv2 takes from its registers.*

Code and results for my final project in CPSC 4710, Trustworthy Deep Learning (Yale, Fall 2026).
Working title of the repository: Mechanistic Interpretability of Vision Transformer Registers.

Register tokens hold global image information. This project measures whether the output of the
model uses it. I paste every animal cutout on every scene photograph, copy one group of tokens
between two images that differ only in the animal or only in the scene, and measure how far the
output embedding moves toward the other image (the *transmitted fraction*). The models are the
public DINOv2 checkpoints with four registers at four sizes (ViT-S, ViT-B, ViT-L, ViT-g), frozen.

| | ViT-S | ViT-B | ViT-L | ViT-g |
| --- | --- | --- | --- | --- |
| Probe on a register, breed (chance 0.027): last site a block reads / output | 0.45 / 0.75 | 0.55 / 0.86 | 0.86 / 0.91 | 0.81 / 0.91 |
| Attention of `[CLS]` on the registers | 0.28 | 0.30 | 0.32 | 0.33 |
| Registers set to zero: change in breed accuracy (points) | -13.2 | -15.0 | -91.3 | -91.0 |
| Registers set to their mean: change in breed accuracy (points) | +0.2 | -0.1 | +0.0 | +0.1 |
| **Transmitted fraction, animal** (90% interval) | 0.005 [0.003, 0.006] | 0.005 [0.003, 0.006] | 0.008 [0.005, 0.011] | 0.003 [0.002, 0.006] |
| verdict of the preset rule | negligible | negligible | negligible | negligible |
| **Transmitted fraction, scene** (90% interval) | 0.081 [0.067, 0.097] | 0.087 [0.067, 0.111] | 0.183 [0.152, 0.219] | 0.018 [0.010, 0.028] |
| verdict of the preset rule | used | used | used | inconclusive |

Probes, attention and zero ablation suggest that the output uses the registers. The interchange
measurement shows that the `[CLS]` embedding takes scene context from them and almost none of the
object, and that in ViT-g it takes neither detectably.

## 1. Reproduce every number, table and figure without a GPU

The repository stores the results of every run, down to the value of every image pair
(`runs/screened/`). Three commands rebuild everything the report quotes from those files. They
need no GPU, no dataset and no model weights, and take under a minute together.

```bash
git clone https://github.com/elai410/mechanistic-vit-registers
cd mechanistic-vit-registers
pip install numpy scipy pandas matplotlib      # all that this part needs

python interpret.py --runs runs/screened --out analysis_out     # 12 analysis tables (CSV), about 5 s
python figures.py runs/screened --out figures                   # every results figure and table, about 10 s
python paper/make_numbers.py runs/screened paper                # paper/numbers.tex and numbers.json, about 10 s
```

What each one writes, and how to check it against the stored copy:

| Command | Writes | Stored copy to compare with |
| --- | --- | --- |
| `interpret.py` | `analysis_out/*.csv`: the preset tests (`confirmatory.csv`), controls, single registers, depth, geometry | `runs/screened/analysis/` (identical files: `diff -r analysis_out runs/screened/analysis` lists only the five `extra_*.csv`, which `python extras.py show` writes) |
| `figures.py` | `figures/main_*.png`, `detail_*.png`, `table_*`, and a `.csv` beside every figure with the values it shows | `runs/screened/figures/` (the `.csv`, `.tex` and `.md` files are identical) |
| `paper/make_numbers.py` | `paper/numbers.tex` and `paper/numbers.json`: every number the report quotes, one key per number (4,008 keys) | the committed `paper/numbers.tex` (`git status` shows no change after the command) |

The report reads its numbers from `numbers.tex` through keys such as `\V{reg.scene.L}`, so no
result in it is typed by hand. `make_numbers.py` also checks the sentences of the report that count
or compare (for example "in ViT-L only") and stops with an error if a stored result no longer bears
one out. All intervals come from a seeded bootstrap, so the output is the same on every machine.

## 2. Where each result of the report comes from

| In the report | Experiment script | Stored results (`runs/screened/`) | Analysis that reads them |
| --- | --- | --- | --- |
| Table 1, dataset statistics | `fbx.py` (stimuli), run by `pilot.py` | `pilot_*/pilot_results.json` | `paper/make_numbers.py` |
| Table 2, baselines B1 and B2 (replacement, zeros) | `baseline.py` | `baseline_*_reg/` | `figures.py` (`table_baseline`, `main_baseline`) |
| Table 2, baseline B3 (linear probes) | `probes.py` | `probes_*/` | `figures.py` (`detail_probes`) |
| Table 2, baseline B4 (attention) and transmitted fractions | `pilot.py` | `pilot_*/pilot_results.json`, `pilot_arrays.npz` (per pair) | `interpret.py`, `figures.py` (`main_registers`) |
| Table 3, source of the registers, token groups, models without registers | `pilot.py` | `pilot_*_reg/`, `pilot_*_noreg/`, `control_box62_*` | `interpret.py`, `figures.py` (`main_patches`, `table_matched`) |
| Table 3, size of the animal | `pilot.py --box-frac` (`cluster/controls_cell.py`) | `control_box45_*`, `control_box80_*` | `figures.py` (`main_controls`) |
| Table 3 and Figure 2c, patch outputs | `dense.py` | `dense_*/` | `extras.py show`, `figures.py` (`main_summary`) |
| Figure 2a and 2b, single registers | `pilot.py`, `probes.py` | `pilot_*_reg/`, `probes_*_reg/` | `figures.py` (`main_summary`, `main_two_kinds`) |
| Section 5.3, erased animal (unread or backup copy) | `unread.py` | `unread_*/` | `paper/make_numbers.py` |
| Appendix: edits of what `[CLS]` reads, gates, shortcut head, single tokens, steering, LayerNorm, single reads | `mechanism.py`, `gate.py`, `shortcut.py`, `tokens.py`, `dream.py`, `normalized.py`, `reads.py` | folders of the same names | `interpret.py`, `extras.py show`, `paper/make_numbers.py` |

Folder names are `<script>_<size>_<reg|noreg>`, for example `pilot_L_reg`. Each holds the
results as JSON, with the command-line arguments, the software versions, the GPU and the git
commit of the run, and where pairs are involved an NPZ file with the value of every pair.

## 3. Test the code without data or weights

Every experiment script has a test that runs on random weights and stand-in images. The tests
check the machinery (hooks, masks, the bootstrap, the heads), not the results.

```bash
pip install -r requirements.txt
for t in test_*.py; do python $t; done
```

Each ends with a line such as `52 of 52 checks passed`. On two CPU cores the 13 tests take
about 5 minutes together. To run the whole main experiment end to end on synthetic images (no
download, about 5 minutes on a CPU):

```bash
python pilot.py --synthetic --pairs 16 --boot 200 --out runs/smoke
```

## 4. Rerun the experiments on a GPU

A GPU with 24 GB runs every size. The scripts download the DINOv2 weights through `timm`,
Oxford-IIIT Pet (about 0.8 GB) and the Places365 validation set at 256 px (about 0.5 GB) on
first use. The image set of the stored runs is fixed by the seed and by the lists of plates and
cutouts that I removed after screening them by eye:

```bash
pip install -r requirements.txt
python test_sanity.py --pretrained        # the 52 invariants on the real weights

SET="--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"

# ViT-S/14: the main experiment, the baseline and the probes (about 12 minutes on an RTX A5000)
python pilot.py    $SET --pairs 1000 --out runs/pilot_S_reg
python pilot.py    $SET --pairs 1000 --model vit_small_patch14_dinov2.lvd142m --out runs/pilot_S_noreg
python baseline.py $SET --out runs/baseline_S_reg
python probes.py   $SET --out runs/probes_S_reg

python figures.py runs --skip screen --out figures      # figures and tables of the runs you just made
```

`pilot.py` prints the transmitted fraction of every token group with its interval and verdict.
For ViT-S with registers the stored run gives 0.005 for the registers on animal pairs and 0.081
on scene pairs. A rerun on another GPU repeats the stored fractions to about five decimals
(the runs of `dense.py` were made on a different GPU and repeat the stored `[CLS]` fractions
to within 1e-5).

The commands for ViT-B, ViT-L and ViT-g, for every other experiment, and the settings of each
stored run are in [`PILOT.md`](PILOT.md) ("Run it" and the sections after it). The baseline is
described in [`BASELINE.md`](BASELINE.md). The folder `cluster/` holds the notebook cells that
ran everything on a SLURM cluster, and `run_extra.py` runs the three latest scripts (`dense.py`,
`reads.py`, `normalized.py`) for any set of sizes.

Run times of the stored runs on one NVIDIA RTX A5000 (24 GB), in minutes:

| | ViT-S | ViT-B | ViT-L | ViT-g |
| --- | --- | --- | --- | --- |
| `pilot.py`, with registers | 5 | 13 | 23 | 48 |
| `pilot.py`, without registers | 3 | 7 | 13 | 29 |
| `baseline.py` | 2 | 6 | 21 | 70 |
| `probes.py`, with registers | 2 | 3 | 4 | 9 |

All 80 stored runs together took 12.4 GPU hours. Software of the stored runs: Python 3.11,
PyTorch 2.15, torchvision 0.29, timm 1.0.32.

## 5. The method in brief

- **Stimuli** (`fbx.py`). 65 animal cutouts from Oxford-IIIT Pet (23 cats, 42 dogs, all 37 breeds)
  pasted on 29 scene photographs from Places365 (10 scene categories): a full grid of 1,885
  images. An animal pair shares the scene and differs in the animal. A scene pair shares the
  animal and differs in the scene.
- **Intervention** (`regpatch.py`). The model runs on one image while a group of tokens (the
  class token, the four registers, or a set of patches) is overwritten, at the input of every
  block from a chosen block on, with its values from the run on the other image.
- **Metric.** The transmitted fraction: the movement of the output along the line to the output
  of the other image, as a share of the distance between the two, pooled over pairs. It is 0
  when the swap changes nothing along that line and 1 when it reproduces the other image.
- **Controls.** Registers from an unrelated image, registers from an image that shares only the
  scene (or only the animal) with the paired image, and four ordinary patch tokens instead of
  the four registers.
- **Decision rule, fixed before the runs** (`stats.py`). Intervals come from a bootstrap that
  resamples animals and scenes, not pairs. A fraction is negligible if its 90% interval lies
  inside 0.02 of zero, used if it lies above 0.05, present if it lies above 0.02, and
  inconclusive otherwise. The bounds and the verdict rule have been in the history of this
  repository since commit `f7cee5d`, one day before the runs they judge.
- **Baselines.** Replacement of the registers by zeros, their mean, noise or another photograph's
  registers (`baseline.py`), linear probes with a shuffled-label control (`probes.py`), and the
  attention of the class token.

Nothing is trained except linear heads and probes on frozen features (and, in `gate.py`, a set
of gates on a frozen model).

## 6. Files

| File | What it is |
| --- | --- |
| `regpatch.py` | The intervention engine: holds a token group at another image's values, splits a block's attention update by source, computes the transmitted fraction. |
| `fbx.py` | The stimuli: cutouts, plates, the factorial grid, the pairs, the label of every patch. |
| `stats.py` | The bootstrap over animals and scenes, the variance partition, the preset verdict rule. |
| `pilot.py` | The main experiment for one model: what is stored, what is used, the controls, the heads. |
| `baseline.py`, `probes.py` | The baselines: register replacement, and linear probes. |
| `mechanism.py`, `unread.py`, `tokens.py`, `shortcut.py`, `gate.py`, `dream.py` | Further experiments (see section 2 and `PILOT.md`). |
| `dense.py`, `reads.py`, `normalized.py`, `run_extra.py`, `extras.py` | The read-out on the patch outputs, single reads, the constant share after LayerNorm, and the scripts that run, check and store them. |
| `interpret.py`, `figures.py`, `tex.py`, `paper/make_numbers.py` | The analysis: tables, figures and the numbers of the report, from the stored results. |
| `examples.py` | Draws example stimuli. They show dataset photographs and are not stored here. |
| `test_*.py` | One test per script, on random weights. |
| `cluster/` | Notebook cells that ran the experiments on a SLURM cluster. |
| `runs/screened/` | The stored results of every run, the analysis tables and the figures. |
| `runs/unscreened/` | An early trial run before the images were screened. It is not part of the results. |

The datasets are not redistributed here. Oxford-IIIT Pet and Places365 are downloaded by the
scripts under their own terms.
