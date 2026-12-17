# Vision Transformers Need Registers, But Why?

*What the `[CLS]` embedding of DINOv2 takes from its registers.*

**Paper:** [Vision Transformers Need Registers, But Why? (PDF, 27 pages)](paper/Vision_Transformers_Need_Registers_But_Why.pdf).
This is the complete version of the 15-page course report and has the same results. Where this
README names a table, a figure or a section, it means the course report.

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
object. In ViT-g the scene fraction is inconclusive.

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
| Table 2, baselines B1 and B2 (replacement, zeros); Table 6 | `baseline.py` | `baseline_*_reg/` | `figures.py` (`table_baseline`, `main_baseline`) |
| Table 2, baseline B3 (linear probes) | `probes.py` | `probes_*/` | `figures.py` (`detail_probes`) |
| Table 2, baseline B4 (attention) and transmitted fractions | `pilot.py` | `pilot_*/pilot_results.json`, `pilot_arrays.npz` (per pair) | `interpret.py`, `figures.py` (`main_registers`) |
| Table 3, source of the registers, token groups, models without registers | `pilot.py` | `pilot_*_reg/`, `pilot_*_noreg/`, `control_box62_*` | `interpret.py`, `figures.py` (`main_patches`, `table_matched`) |
| Table 3, size of the animal | `pilot.py --box-frac` (`cluster/controls_cell.py`) | `control_box45_*`, `control_box80_*` | `figures.py` (`main_controls`) |
| Table 3, Figure 2c and Table 8, patch outputs | `dense.py` | `dense_*/` | `extras.py show`, `figures.py` (`main_summary`) |
| Figure 2a, 2b and Table 7, single registers | `pilot.py`, `probes.py`, `normalized.py` | `pilot_*_reg/`, `probes_*_reg/`, `normalized_*_reg/` | `figures.py` (`main_summary`, `table_registers`), `extras.py show` |
| Section 5.3 and Appendix C, erased animal (unread or redundant copy) | `unread.py` | `unread_*/` | `paper/make_numbers.py` |
| Table 4 and Section 5.4, edits of what `[CLS]` reads from the registers | `mechanism.py` | `mechanism_*_reg/` | `interpret.py`, `figures.py` (`main_remove_replace`) |
| Table 4 and Section 5.4, learned gates | `gate.py` | `gate_*_reg/` | `paper/make_numbers.py` |
| Section 5.4 and Figure 4, attention and depth | `pilot.py`, `mechanism.py` | `analysis/reads_by_depth.csv` (written by `interpret.py`) | `figures.py` (`main_depth`) |
| Section 5.4, steering the registers through the pixels | `dream.py` | `dream_*_reg/` | `paper/make_numbers.py` |
| Table 5, tests fixed in advance | the scripts above | the folders above | `figures.py` (`table_preset_tests`) |
| Appendix D: shortcut head, single background tokens, single reads | `shortcut.py`, `tokens.py`, `reads.py` | folders of the same names | `interpret.py`, `extras.py show`, `paper/make_numbers.py` |
| Figures 1 and 3, example stimuli | `examples.py` | not stored as image files: they show photographs from the two datasets | |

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
| `paper/Vision_Transformers_Need_Registers_But_Why.pdf` | The complete paper. |
| `examples.py` | Draws example stimuli. They show dataset photographs, so the image files are not stored here. |
| `test_*.py` | One test per script, on random weights. |
| `cluster/` | Notebook cells that ran the experiments on a SLURM cluster. |
| `runs/screened/` | The stored results of every run, the analysis tables and the figures. |
| `runs/unscreened/` | An early trial run before the images were screened. It is not part of the results. |

The datasets are not redistributed here. Oxford-IIIT Pet and Places365 are downloaded by the
scripts under their own terms.

## 7. Results beyond the report

The report keeps its appendix to what a reader needs to check the main text. The results below
belong to the project and are left out of the report. Every number is in `paper/numbers.json`
under the keys given in brackets, and `python paper/make_numbers.py runs/screened paper`
rebuilds it from the stored runs. Brackets after a value are 90% intervals.

### 7.1 Implementation checks in detail

Every run checks three things: overwriting a token group with its own values leaves the output
unchanged; holding the patches that differ, from the first site on, gives a transmitted
fraction of exactly 1; and an intervened run that starts from recorded activations (the fast
route, used for speed) agrees with a full forward pass. The tolerance of the last check is 1e-3
times the mean absolute activation, and at least 1e-3.

The last check failed in four runs, all of models without registers: `pilot.py` at ViT-B/14 and
ViT-g/14, and `shortcut.py` at ViT-B/14 and ViT-L/14. The largest difference over all output
tokens was 3.1e-3 to 5.2e-3 in three of them and 4.9e-2 in the pilot at ViT-g/14 (`check.*`).
The check looks at every element of every output token, and a transmitted fraction reads the
class token only, so a failure need not change any reported number. To test this, a route
check ran one set of pairs through both routes, under a rule fixed before the first of them:
the stored results stand if no transmitted fraction differs by more than 0.002.

| Route check (200 pairs for the pilot runs) | Stored in `runs/screened/` |
| --- | --- |
| `pilot.py`, ViT-B/14 without registers | `routecheck_B_noreg_fast`, `routecheck_B_noreg_full` |
| `pilot.py`, ViT-L/14 without registers (not flagged, checked as well) | `routecheck_L_noreg_fast`, `routecheck_L_noreg_full` |
| `pilot.py`, ViT-g/14 without registers | `routecheck_G_noreg_fast`, `routecheck_G_noreg_full` |
| `shortcut.py`, ViT-B/14 without registers | `routecheck_shortcut_B_noreg_fast`, `routecheck_shortcut_B_noreg_full` |
| `shortcut.py`, ViT-L/14 without registers | `routecheck_shortcut_L_noreg_fast`, `routecheck_shortcut_L_noreg_full` |

The routes agree in all five. The largest difference in any transmitted fraction is 1.3e-6
(`route.diff.max`). For ViT-g/14 without registers the 200 pairs of the route check are a
separate draw from the 300 pairs of the main run. Run in full, they give 0.005 [0.002, 0.010]
for the animal through background patches and 0.095 [0.056, 0.144] for the scene through
animal patches, against 0.007 [0.003, 0.012] and 0.074 [0.045, 0.109] in the main run. The
intervals overlap. Under the preset rule the scene fraction is "used" in the route check and
"present" in the main run.

### 7.2 Where the embedding is formed

Holding the `[CLS]` token at the values of the paired image at the input of every block leaves
only the last block to write from the base image. The transmitted fraction then says how much
of the output is in the `[CLS]` token before its last block (`cls.*`, from `pilot.py`).

| `[CLS]` token held | ViT-S | ViT-B | ViT-L | ViT-g |
| --- | --- | --- | --- | --- |
| Animal pairs, with registers | 0.043 [0.037, 0.052] | 0.101 [0.090, 0.111] | 0.741 [0.707, 0.772] | 0.908 [0.893, 0.922] |
| Animal pairs, without registers | 0.084 [0.078, 0.092] | 0.379 [0.350, 0.409] | 0.533 [0.500, 0.567] | 0.957 [0.950, 0.964] |
| Scene pairs, with registers | 0.410 [0.369, 0.453] | 0.233 [0.204, 0.267] | 0.387 [0.340, 0.435] | 0.842 [0.825, 0.857] |
| Scene pairs, without registers | 0.218 [0.196, 0.240] | 0.330 [0.292, 0.373] | 0.508 [0.467, 0.549] | 0.906 [0.892, 0.918] |

In the two small models the last block writes most of the animal into the embedding. In ViT-g
the embedding is nearly final before its last block, with or without registers. This is
consistent with late reads mattering little in ViT-g, but it does not explain why earlier reads
of its registers pass on nothing either.

### 7.3 When the animal enters the registers

At the pre-output site (the last start site of the interchange run), what varies in a register
of the three smaller models follows mostly the scene: the scene accounts for 0.58 to 0.95 of the
image-specific variance in 11 of their 12 registers. In ViT-S and ViT-B the animal is written in
at the end. Across the last block the share of the animal in the image-specific variance rises
in every register, on average from 0.10 to 0.41 in ViT-S and from 0.16 to 0.30 in ViT-B, and probe
accuracy for the breed rises to between 0.71 and 0.86. No block reads the registers after that
point, so in these two models a probe on the output registers is most accurate exactly where it
says least about use. Lateness is not the general explanation. In ViT-g the breed can be read
from every register, more than 10 points above the shuffled-label control, from site 12 of 40
on, and still almost none of it is passed on (`time.*`, `r.animalshare.*`, `probe.breed.*`;
`probes.py`, `interpret.py`).

### 7.4 How stable the pooled fraction is

The transmitted fraction pools over pairs. For the registers on scene pairs (`pp.*`, `rob.*`):

| Registers, scene pairs | ViT-S | ViT-B | ViT-L | ViT-g |
| --- | --- | --- | --- | --- |
| Pooled fraction | 0.081 | 0.087 | 0.183 | 0.018 |
| Median over pairs | 0.076 | 0.073 | 0.171 | 0.008 |
| Pairs that move away from the paired image | 3% | 4% | 1% | 35% |
| Share of the summed squared distance held by the most distant tenth of the pairs | 21% | 23% | 23% | 23% |
| Lowest and highest fraction over the 29 base plates | 0.033 and 0.193 | 0.040 and 0.204 | 0.094 and 0.322 | -0.010 and 0.094 |
| Pooled value with any one plate left out | 0.077 to 0.084 | 0.082 to 0.093 | 0.177 to 0.197 | 0.016 to 0.019 |

With one plate left out only the pooled value was recomputed, not its interval.

The size of the animal (`box.*`; `control_box45_*`, `control_box62_*`, `control_box80_*`):

| Animal at | Patches inside the animal | Scene fraction, ViT-S | ViT-B | ViT-L | Largest animal fraction |
| --- | --- | --- | --- | --- | --- |
| 45% of the image side | 8.5 | 0.069 [0.057, 0.083] | 0.067 [0.052, 0.085] | 0.153 [0.123, 0.186] | 0.007 |
| 62% (the main experiment) | 21.8 | 0.081 [0.067, 0.097] | 0.087 [0.067, 0.111] | 0.183 [0.152, 0.219] | 0.008 |
| 80% | 43.7 | 0.088 [0.074, 0.104] | 0.092 [0.072, 0.118] | 0.200 [0.168, 0.238] | 0.010 |

![Fractions passed on by the registers for three sizes of the animal](runs/screened/figures/main_controls.png)

In absolute terms a register swap moves the embedding 2.6, 2.1 and 2.4 times as far for a change
of scene as for a change of animal in ViT-S, ViT-B and ViT-L, although two animals lie 1.7 to 1.8
times as far apart in the embedding as two scenes (`geo.*`).

### 7.5 The baseline and the edits of the read, as figures

![Baseline: change in accuracy when the registers are replaced](runs/screened/figures/main_baseline.png)

Baseline: change in accuracy from clean when the four registers are replaced at the input of
every block after the first, for both heads on photographs and on composites. The shaded band
is the margin of one point fixed in advance. The mean, noise and another photograph's registers
leave both heads flat. Zeros do not.

![Removing what the class token reads from the registers against replacing it](runs/screened/figures/main_remove_replace.png)

Removing what the `[CLS]` token reads from the registers against replacing it: breed accuracy
on composites when the register part of the attention update of the `[CLS]` token is edited in
the last 1, 2 or 4 blocks or in all blocks. Removing the read in the last block alone costs at
most 2 points at any size (`mech.*`; Table 4 of the report gives the values for all blocks).

### 7.6 The learned gains of the LayerNorm

A block reads a token through its first LayerNorm. The rank correlation between the constant
share of a register and the scene it passes on is -0.84 on the residual stream, -0.84 with the
constant share taken after that LayerNorm, and -0.88 when the ten largest dimensions of each
register are set to zero on the stream instead. The learned gains do not single out these
dimensions in one direction. Relative to the mean absolute gain, the gain on the ten largest
dimensions of a register is 0.52 to 0.89 half way through the blocks (sites 6, 6, 12, 20 in the
four models). At the last two sites that were measured it is 0.89 to 1.85 in ViT-L and
0.85 to 1.49 in ViT-g, above one in 14 of these 16 cases. In these late blocks the scaling down
that Lappe and Giese (2025) show thus comes from the normalization and not from the gains
(`norm.*`; `normalized.py`).

### 7.7 Conditions that are stored and not reported

| Stored in `runs/screened/` | What it holds beyond the report |
| --- | --- |
| `dream_*_reg/dream_results.json` | The steering test also with a bound of 8/255, with the perturbation limited to the animal instead of the background, on scene pairs, and for random noise of the same size and region. |
| `gate_*_reg/gate_results.json` | The gates for penalties from 0.03 to 3 times the reference value (0.1 and 1 in ViT-L), and gates on the reads of the registers by the `[CLS]` token and all patch tokens together. |
| `tokens_*/tokens_results.json` | Single background tokens swapped at two sites, alone and in sets of 4, 16, 64 and all, chosen at random, by norm and by the attention of the `[CLS]` token. |
| `reads_*_reg/` | What the `[CLS]` token reads from each register in each block. |
| `runs/screened/figures/` | `main_registers.png`, `main_patches.png` and `main_two_kinds.png`, figures of the complete paper. Figure 2 of the report (`main_summary.png`) shows their main content. |
