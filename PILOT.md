# Experiment harness

The code that runs the study on a frozen DINOv2 ViT. Inference only: nothing is trained
except linear heads and probes on frozen features.

| File | What it is |
| --- | --- |
| `regpatch.py` | The intervention engine. Swaps a token group (CLS, registers, any set of patches) for a donor image's, at one depth or clamped across depths. Also splits a block's attention update by source group, and computes the transmitted fraction. |
| `fbx.py` | The stimuli. Cuts animals out of Oxford-IIIT Pet with the trimaps, pastes them at a fixed place and scale onto Places365 scenes, and labels each 14 px patch as object interior, pure background or boundary. Builds the test grid and the separate training composites. |
| `stats.py` | Variance partition for the crossed design, a bootstrap that resamples animals and backgrounds (not pairs), and a verdict fixed in advance: "negligible" (90% interval inside 0.02 of zero), "used" (wholly beyond 0.05), "present" (wholly beyond 0.02 but not beyond 0.05) or "inconclusive". |
| `pilot.py` | The swap experiments for one model: stored, used, replication, read-out. Writes `pilot_results.json`, `pilot_arrays.npz` (per-pair values) and three quick figures. |
| `probes.py` | Linear probes for cat or dog, breed and scene from every token at every depth, each with a shuffled-label control. |
| `baseline.py` | Register replacement at every block, read through two heads. See `BASELINE.md`. |
| `shortcut.py` | Plants a background shortcut in a cat-versus-dog head and traces which tokens carry it. See "The shortcut route" below. |
| `mechanism.py` | Edits only what CLS receives from the registers through attention: dropped, forbidden, replaced by its mean or by another image's. See "Remove versus replace" below. |
| `unread.py` | Tests whether registers that transmit nothing are unread or a redundant copy: erases part of the animal, swaps groups jointly, swaps everything but the registers. See "Unread or redundant" below. |
| `tokens.py` | Swaps one background token at a time: the map of where object information sits outside the object, dose curves, outliers, and whether attention, norm or similarity to CLS predict it. See "Single tokens" below. |
| `normalized.py` | Takes the constant share of the class token, every register and a few patch tokens before and after the LayerNorm of the block that reads them, and without their largest dimensions. Nothing is intervened on. Optional; see `cluster/normalized_cell.py`. |
| `reads.py` | Splits what the class token reads through attention by source, one register at a time, and takes the constant share and the size of the image-specific part of each read. Nothing is intervened on. Optional; see `cluster/extra_cell.py`. |
| `dense.py` | Reads the register swap on the final patch tokens instead of the class token: registers held at the paired image, an unrelated image, their mean or zeros, read on the patches with identical pixels, the patches that differ and all patches. A linear head that names every patch (background, cat or dog) gives the same swap a dense task to be read on. Also describes the clean patch outputs (similarity to the class token inside and outside the animal, norm outliers), for models with and without registers. Optional; see "Optional runs" below. |
| `run_extra.py` | Runs the three optional scripts for any set of model sizes on any machine and packs their results. `cluster/extra_cell.py` runs the same list on the cluster. |
| `extras.py` | Checks what the optional runs sent back, stores the runs that pass under `runs/screened/`, and prints and tabulates what they show. No model is run. |
| `gate.py` | Learns one gate per block and register on what CLS (or CLS and the patches) take from the registers, to find which reads the output needs. See "Learned read gates" below. |
| `dream.py` | Changes the pixels of an image, within a small bound, so that its registers match another image's, and reads what CLS and the heads do. See "Steering the registers through the pixels" below. |
| `figures.py` | Draws the paper's tables and figures from the saved results of any set of runs. |
| `tex.py` | Writes a table as a LaTeX tabular; used by `figures.py`. |
| `examples.py` | Draws example stimuli for the paper: a pair of each kind with its sham image and its matched image. No model is run. |
| `test_sanity.py` | 52 invariants that must hold for any weights. Run it before trusting any number. |
| `test_baseline.py`, `test_probes.py`, `test_shortcut.py`, `test_mechanism.py`, `test_unread.py`, `test_tokens.py`, `test_gate.py`, `test_dream.py`, `test_normalized.py`, `test_reads.py`, `test_dense.py`, `test_extras.py` | 35, 24, 32, 26, 21, 16, 15, 12, 14, 7, 21 and 19 checks, most on planted data, where the right answer is known. |

## Status: what was and was not verified

**On pretrained weights (Tesla T4, 2026-12-12):** the 41 invariants that existed then pass on
DINOv2 ViT-S/14 with and without registers, and the pilot ran end to end on ViT-S/14 with
registers. Its output is in `runs/unscreened/pilot_S_reg` (37 cutouts on 20 plates, 400
pairs). That run used every plate and cutout, before screening.

**On pretrained weights (RTX A5000, 2026-12-13 and 2026-12-14):** every script ran for ViT-S/14,
ViT-B/14 and ViT-L/14 on the screened image set (65 cutouts on 29 plates). The outputs are in
`runs/screened`. The two controls of the register result ran for the three sizes. For ViT-g/14
the pilot with registers, remove against replace and the baseline ran with smaller settings
and passed their checks, the pilot without registers ran with the same settings, and the
probes ran with and without registers at every third site.

The built-in comparison of the fast route with the full run failed in four runs, all of models
without registers: the pilot at ViT-B/14 and at ViT-g/14, and the shortcut script at ViT-B/14
and ViT-L/14. The largest difference over all output tokens was 3.1e-3 to 5.2e-3 in three of
them and 4.9e-2 in the pilot at ViT-g/14. The tolerance is 1e-3 times the mean absolute
activation, and at least 1e-3. That comparison looks at every element of every output token,
and a transmitted fraction reads the class token only, so a failure need not change any
reported number. For each of the four, and for the pilot at ViT-L/14 without registers as
well, a route check ran the same pairs through both routes and compared every transmitted
fraction, under a rule fixed before the first of them: the routes agree if none differs by more
than 0.002. They agree in all five (`runs/screened/routecheck_*`); the largest difference in
any of them is 1.3e-6. The pilot without registers at ViT-g/14 was kept out of `runs/screened`
until its route check had run, and is stored now. Its route check drew its own 200 pairs,
which are not the first 200 of the 300 pairs of the main run.

**On pretrained weights (RTX 5000 Ada Generation, 2026-12-15):** the three optional scripts ran
for all four sizes at commit `a105900`: `dense.py` with and without registers, and `reads.py`
and `normalized.py` with registers. All 16 runs passed `extras.py check` and are stored in
`runs/screened` (`dense_*`, `reads_*`, `normalized_*`). Every dense run with registers used the
pairs and unrelated images of the stored pilot run and repeats its class-token fractions to
within 1e-5. `normalized.py` repeats the stored constant share of every register on the stream
to four decimals. See "Optional runs" below for what the runs showed.

**Offline only, with random weights or stand-in images:** the test suites (`test_*.py`). They
check the machinery, not the results.

**Not run:** half precision (`--amp`). Do not use `--amp` for results until it has been
compared with full precision.

## Run it (Colab with a T4)

```bash
git clone https://github.com/elai410/mechanistic-vit-registers
cd mechanistic-vit-registers
pip install -r requirements.txt
python test_sanity.py --pretrained          # invariants on the real weights, a few minutes on CPU
python test_baseline.py
python test_probes.py
python test_shortcut.py
python test_mechanism.py
python test_unread.py
python test_tokens.py
python test_gate.py
python test_dream.py
```

These should end with `52 of 52`, `35 of 35`, `24 of 24`, `32 of 32`, `26 of 26`, `21 of 21`,
`16 of 16`, `15 of 15` and `12 of 12 checks passed`. If a check
fails, stop: a hook, a mask or a solver is wrong and no number downstream can be trusted.

**1. Screen the images before any run that counts.** The next command downloads Oxford-IIIT
Pet (about 0.8 GB) and the Places365 validation set at 256 px (about 0.5 GB), then writes
`plates.jpg` (40 plates) and `animals.jpg` (74 cutouts) without loading a model. Every
plate and every cutout is shown once, with a number:

```bash
python pilot.py --sheets-only --out runs/screen
```

Leave out any plate that shows an animal or a person, and any cutout with a hole or a bad
outline, by passing their numbers to every later run. The numbers stay valid as long as
`--seed`, `--fg-per-breed` and `--bg-per-scene` are left at their defaults (2 cutouts per
breed, 4 plates per scene). Use the same lists for every script and every model, so they all
see the same images:

```bash
SET="--drop-bg 3 11 --drop-fg 5"      # example numbers
```

**2. ViT-S/14, with and without registers.**

```bash
python pilot.py    $SET --pairs 1000 --out runs/pilot_S_reg
python pilot.py    $SET --pairs 1000 --model vit_small_patch14_dinov2.lvd142m --out runs/pilot_S_noreg
python baseline.py $SET --out runs/baseline_S_reg
python probes.py   $SET --out runs/probes_S_reg
python probes.py   $SET --model vit_small_patch14_dinov2.lvd142m --out runs/probes_S_noreg
```

**3. ViT-B/14.** The same five commands with `vit_base_patch14_reg4_dinov2.lvd142m` and
`vit_base_patch14_dinov2.lvd142m`, and `B` in the folder names.

**4. ViT-L/14.** Every second site, fewer pairs and smaller batches:

```bash
python pilot.py    $SET --pairs 500 --site-step 2 --batch 50 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/pilot_L_reg
python pilot.py    $SET --pairs 500 --site-step 2 --batch 50 --model vit_large_patch14_dinov2.lvd142m      --out runs/pilot_L_noreg
python baseline.py $SET --batch 32 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/baseline_L_reg
python probes.py   $SET --site-step 2 --batch 64 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/probes_L_reg
python probes.py   $SET --site-step 2 --batch 64 --model vit_large_patch14_dinov2.lvd142m      --out runs/probes_L_noreg
```

**5. The shortcut route** (optional, after the runs above). One run per model, with `S`, `B`
or `L` in the folder name. For ViT-L add `--site-step 2 --pairs 300 --batch 50`:

```bash
python shortcut.py $SET --out runs/shortcut_S_reg
python shortcut.py $SET --model vit_small_patch14_dinov2.lvd142m --out runs/shortcut_S_noreg
```

**6. Remove versus replace, and unread or redundant** (optional). One run each per model with
registers. For ViT-L add `--batch 50`:

```bash
python mechanism.py $SET --out runs/mechanism_S_reg
python unread.py    $SET --out runs/unread_S_reg
```

**7. Single tokens** (optional). One run per model, with and without registers. For ViT-L add
`--batch 50`:

```bash
python tokens.py $SET --out runs/tokens_S_reg
python tokens.py $SET --model vit_small_patch14_dinov2.lvd142m --out runs/tokens_S_noreg
```

**8. Learned read gates** (optional). One run per model with registers. This is the only
script that trains anything through the model, so it is the slowest. For ViT-L use
`--batch 16 --epochs 2 --multiples 0.1 1 --random-sets 2`:

```bash
python gate.py $SET --out runs/gate_S_reg
```

**9. Steering the registers through the pixels** (optional). One run per model with
registers. For ViT-L use `--pairs 48 --batch 16`:

```bash
python dream.py $SET --out runs/dream_S_reg
```

**10. Figures and tables.**

```bash
python figures.py runs --skip screen --out figures           # the runs you just made, on the machine that made them
python figures.py runs/screened --out figures                # the committed results, from a fresh clone
```

Add `--format pdf` for vector files and `--width 6.75` for another text width. Example
stimuli for the paper come from `examples.py` (or `cluster/examples_cell.py`); they show
dataset photos and stay out of the repository.

**How long it takes.** These are estimates, scaled from the one timed run (ViT-S/14, 400
pairs, 15 minutes on the slow route). The fast route does about a quarter of the work, and
its speed on a GPU has not been measured yet. The pilot prints a line after every batch of
pairs, so the first minutes of a run tell you how long it will take.

| Model | `pilot.py` with registers | without | `baseline.py` | `probes.py` |
| --- | --- | --- | --- | --- |
| ViT-S/14, 1,000 pairs | about 15 min | about 10 min | about 10 min | a few minutes |
| ViT-B/14, 1,000 pairs | about 40 min | about 25 min | about 25 min | about 5 min |
| ViT-L/14, 500 pairs, every second site | about 75 min | about 45 min | about 70 min | about 10 min |

If GPU time is short, run in this order: everything for ViT-S, the two pilots for ViT-B, the
pilot for ViT-L with registers, then the rest.

`pilot_results.json` is rewritten after each part of a run (stored, then each kind of pair),
so a run that is cut off keeps what it finished, and `figures.py` draws what is there.

`contact_sheet.jpg` shows a corner of the final grid, and each results file records the
file names that were used. The sheets are made of dataset photos and are not kept in the
repository.

If the Places server is slow, pass your own plates with `--bg-dir plates/`, where `plates/`
holds one sub-folder per scene category (for example `plates/kitchen/*.jpg`). The scene head
and the probes need about 10 more plates per category than the test grid uses.

`python pilot.py --synthetic` and `python probes.py --synthetic` are smoke tests with random
weights. Their numbers mean nothing.

## On the Yale cluster

The runs from Dec 13 on use the course partition of the Yale research computing cluster,
through the Jupyter app of the course portal. Launch form: partition `education_gpu`, 1 GPU
per node, 4 cores, 8 GiB per core, up to 6 hours. A session whose hours reach past a
maintenance window does not start.

`cluster/` holds two notebook cells. Paste each into a cell of one notebook.

- `cluster/setup_cell.py` clones or updates this repository in the home folder, builds a
  Python environment in `~/registers_env` if the notebook's own lacks the packages, checks
  the GPU, runs the three core test suites on the real weights and writes the screening
  sheets. It can be run again at any time and takes about two minutes once everything is
  installed. It defines `run`, which the second cell uses.
- `cluster/run_cell.py` runs every script for one model size, the most important first.
  Set `SIZE` to `"S"`, `"B"` or `"L"` and `SET` to the screening result. Use one copy of
  the cell per size: cells started while another is running wait their turn, so the three
  can be queued. A run that already finished is skipped, so after a session ends the same
  cell continues where it stopped. At the end it packs that size's results into
  `~/runs_results_S.zip` (numbers, logs, quick figures) and `~/runs_arrays_S.zip`
  (per-pair arrays), with the size's letter in the name. The list of runs and their
  settings is in `cluster/run_size.py`, which the cell executes.
- `cluster/route_check_cell.py` answers one question for a model without registers: does the
  fast route (continuing from recorded clean streams) give the same transmitted fractions as
  running the whole model again? It runs the pilot twice on the same 200 pairs, once per
  route, and compares every transmitted fraction. The rule fixed in advance: the routes
  agree if none differs by more than 0.002, a tenth of the bound for "negligible". Use it
  when a run prints `sanity: FAIL` or `fast route against the full run: ... (FAIL)`.
  It checks ViT-B/14 unless `ROUTE_CHECK_SIZE` is set to `"S"`, `"L"` or `"G"` first; for
  ViT-g/14 it uses the sites and the batch of `giant_cell.py`. A route that already finished
  is skipped when the cell runs again. For ViT-g/14 the two routes took 23 and 55 minutes on
  an RTX A5000.
- `cluster/shortcut_route_check_cell.py` does the same for the shortcut script. For ViT-B/14
  and ViT-L/14 without registers it runs `shortcut.py` twice with the settings of the original
  run, once with the fast route and once with `--full-run` (the whole model again for every
  swap), and compares every transmitted fraction of the route trace under the same rule. It
  also compares the original run of each model with the full run.
- `cluster/giant_cell.py` is optional. It runs four scripts for ViT-g/14, the one model of the
  family that is trained from scratch (ViT-S, ViT-B and ViT-L are distilled from it): the pilot
  with registers, remove against replace, the baseline, and the pilot without registers, with
  300 pairs and every fourth site. On an RTX A5000 the four took 48, 24, 70 and 29 minutes. The
  first run downloads about 4.5 GB of weights, and so does the last. Results are packed into
  `~/runs_G_results.zip` and `~/runs_G_arrays.zip`.
- `cluster/extra_cell.py` is optional. It ran on Dec 15 on an RTX 5000 Ada Generation, 16 runs in about 12 minutes. It runs `dense.py` for all eight models and `normalized.py` and `reads.py` for the four models with registers, skips runs that have finished and can be run again. Its list of runs is the one of `run_extra.py`. `cluster/normalized_cell.py` runs `normalized.py` alone. See "Optional runs" below for what to do with the results.
- `cluster/giant_probes_cell.py` is optional too. It runs the linear probes for ViT-g/14 with and
  without registers at every third site, which includes the last two, and packs them into
  `~/runs_G_probes.zip`. It ran on Dec 14 in 9 and 7 minutes.

The printed output of every step is also kept in `runs/logs/`.

## Optional runs: the patch read-out, single reads, and the constant share after LayerNorm

Every other stored result reads a swap on the class token. Three scripts go further. They ran
for all four sizes on 2026-12-15 and every run passed the check described below. What they
showed is at the end of this section.

| Script | Question | Per size |
| --- | --- | --- |
| `dense.py` | Do the final patch tokens take content from the registers, or do they only need the registers to be there? | with and without registers |
| `reads.py` | What does the class token read from each register, after LayerNorm and the projections? | with registers |
| `normalized.py` | Is a register that is nearly constant on the residual stream still nearly constant after the LayerNorm of the block that reads it? | with registers |

**What `dense.py` measures.** The four registers are held from the first site on at the values of
the paired image, of an unrelated image, at their mean over a calibration set, or at zero. Each
run is read on the class token (which repeats `pilot.py`), on the patch tokens whose pixels are
identical in the two images, on the patch tokens whose pixels differ, and on all patch tokens.
For each it reports the transmitted fraction with its interval and verdict, the paired value
minus the unrelated value, the squared movement over the squared distance of the pair, the
movement over the squared norm of the clean output, and the cosine to the clean output.

A dense task is read too. Every patch of a composite has a label: background, cat or dog, and
none on the edge of the animal. A linear head on the final patch tokens is fitted on 800 clean
training composites (16 animal patches and 16 background patches from each) and then frozen.
For the clean run and for each of the four sources the script counts how many animal patches
and background patches the head names correctly, how many patches keep the answer of the clean
run, and the mean intersection over union. This is the patch-level counterpart of the label
accuracies of `baseline.py` and `mechanism.py`. If the head cannot be fitted the run goes on
without it and says so.

For models without registers there is nothing to swap. The script then describes the clean patch
outputs and gives the clean accuracy of the head, on the same images as for the model with
registers.

**Run them.** On the cluster, after the setup cell:

```python
exec(open(os.path.join(REPO, "cluster", "extra_cell.py")).read())
```

Set `EXTRA_SIZES = ["S", "B"]` or `EXTRA_ONLY = ["dense"]` before that line to run a part. The
cell writes `~/runs_extra.zip`. On any other machine, from the repository folder:

```bash
pip install -r requirements.txt
python run_extra.py --sizes S B        # or no argument for all four sizes
```

which writes `runs_extra.zip` in the folder it is started from. `python run_extra.py --smoke`
runs the same command lines with random weights and synthetic images and needs no download.
The dense runs take as many pairs as the stored run of `pilot.py` for the same model (1,000,
1,000, 500 and 300), because the pairs are drawn from that number and a seed.

Measured on an RTX 5000 Ada Generation, in seconds for ViT-S, ViT-B, ViT-L and ViT-g: `dense.py`
with registers 27, 54, 89 and 193, without registers 12, 19, 33 and 76, `reads.py` 9, 12, 26
and 73, `normalized.py` 7, 10, 25 and 70. Measured on two CPU cores with random weights: about 15 images per second
for ViT-S and about 5 for ViT-B. A dense run at 1,000 pairs is about 17,000 images, so about
20 minutes for ViT-S and about an hour for ViT-B on such a machine. ViT-L and ViT-g need a GPU.

**Check and store what comes back.** Unpack the zip, then:

```bash
python extras.py check FOLDER      # FOLDER holds runs/dense_S_reg and so on
python extras.py store FOLDER      # copies every accepted run to runs/screened/
python extras.py show              # prints the tables and writes runs/screened/analysis/extra_*.csv
```

A dense run of a model with registers is accepted only if it repeats the stored run of
`pilot.py`: the same image set, the same pairs and unrelated images, and class-token fractions
within 0.001 of the stored ones. On a random model the two scripts agree pair by pair to the
last digit. The check also recomputes every fraction from the per-pair values and tests that the
two kinds of patches add up to all patches. A run whose patch head failed is still accepted.

**Numbers for the report.** Once the runs are stored, `paper/make_numbers.py` writes their
numbers under keys that begin with `dense.`, `reads.` and `norm.`, for example
`dense.same.scene.L` (patches with identical pixels on scene pairs, with `.ci` and `.v`),
`dense.same.scene.spec.L` (twice the paired value minus the unrelated value),
`dense.all.scene.mean.cos.L`, `dense.head.animal.zero.diff.reg.L` (accuracy on animal patches
with the registers at zero, minus clean, in points) and `norm.after.L.0`. It stops if a dense
run does not repeat the stored class-token fractions, or if `normalized.py` and the stored run
disagree on the constant share of a register on the stream. Without the optional runs it writes
the same numbers as before.

**How to read the result.** The question for the patch outputs is the one Section 4.1 of the
report asks for labels. If the mean leaves the patch outputs and the answers of the head in
place while zeros do not, the patch tokens need the registers to be there and not what they
hold. If the paired image moves the patch outputs clearly more than an unrelated image does,
the patch tokens read content from the registers. Read the patches with identical pixels
first: in a scene pair they lie inside the animal and in an animal pair on the background, so a
movement there is context that reached the patch and not its own pixels.

**What the runs showed (2026-12-15).** These analyses were not fixed in advance and are
exploratory. Every number below is printed by `python extras.py show` or stands in
`runs/screened/analysis/extra_*.csv`. Models are listed as ViT-S, ViT-B, ViT-L, ViT-g.

- *The patch tokens need the registers to be there.* On clean images the patch head names 0.987
  to 0.996 of the animal patches correctly. With the registers of the paired image, of an
  unrelated image or at their mean, that accuracy changes by less than 0.2 points and at least
  0.999 of the patches keep their answer. With the registers at zero it falls to 0.10, 0.80,
  0.00 and 0.03 on the images of the scene pairs (0.10, 0.80, 0.00 and 0.04 on those of the
  animal pairs), while the background patches are still named correctly. This is the
  pattern of `baseline.py` and `mechanism.py` on the class token, now on a patch-level task.
- *The patch outputs also take content from the registers.* On the patches with identical
  pixels, the registers of the paired image move the output 0.132, 0.124, 0.110 and 0.011 of the
  way on animal pairs and 0.142, 0.112, 0.117 and 0.032 on scene pairs. Twice the paired value
  minus the unrelated value is 0.127, 0.078, 0.037 and -0.015 on animal pairs and 0.137, 0.101,
  0.090 and 0.020 on scene pairs. Its 90% interval lies above zero in ViT-S and ViT-B for both
  kinds of pairs and in ViT-L for scene pairs. On the class token of the same runs, animal pairs
  give 0.005, 0.005, 0.008 and 0.003. The patch head, as said above, answers the same.
- *The constant share after LayerNorm.* At the pre-output site, 9 of the 16 registers are more
  than 85% constant on the stream and 8 of them stay so after the LayerNorm a block reads
  through. The one that does not is register 1 of ViT-L (0.898 on the stream, 0.821 after).
- *Single reads.* In the last block, what the class token reads from the four registers
  together is 0.91, 0.91, 0.90 and 0.54 constant.
- *Clean patch outputs.* The cosine similarity of an animal patch to the class token is higher
  with registers in ViT-S, ViT-B and ViT-g (0.54, 0.48 and 0.40 against 0.39, 0.25 and 0.09)
  and low either way in ViT-L (0.04 against 0.06). The count of norm outliers in `dense.py` is
  taken after the final LayerNorm, where it is near zero in every model. It says nothing about
  the high-norm tokens of the residual stream, which `tokens.py` measures.

## How to read the pilot's output

**Sites.** Site `l` is the residual stream entering block `l`. Site `L` is the output.
**Single** swaps a group once. **Clamp** holds it at the donor's values at the input of
every block from that site on, so later layers cannot rewrite it.

**Donor types.** `swap_object`: same scene, other species. `swap_scene`: same animal,
other scene category. So the first measures object information, the second scene information.

**Two background summaries in STORED.** `bg_patches` averages each image's own background
positions. Which positions those are depends on the animal's outline, so this summary knows a
little about the animal before any block has run. `bg_common` averages the positions that are
background for every cutout: at site 0 it is identical for two animals on the same plate, and
whatever it holds about the animal later was carried there by the blocks. Use `bg_common` for
any claim about object information in background positions.

**Groups in USED** (they partition the token sequence):

| Group | In `swap_object` pairs | In `swap_scene` pairs |
| --- | --- | --- |
| `cls` | the CLS token | the CLS token |
| `reg` | the four registers | the four registers |
| `pix_same` | background patches that are pixel-identical in both images | object-interior patches that are pixel-identical in both images |
| `pix_diff` | every other patch (the two animals) | every other patch (the two scenes) |
| `reg_sham` | registers from an unrelated third image; a control | same |

**Two kinds of read-out.** The main table measures the transmitted fraction on the CLS
embedding. The table `read through the heads` measures the same fraction on what three
linear heads read from that embedding: the cat-versus-dog log-odds, the breed logits and
the scene logits. An embedding can move without a head noticing, so a claim should name its
read-out.

- The cat-versus-dog and breed heads are the ones `baseline.py` uses, fitted once on clean
  Oxford-IIIT Pet trainval photos and then frozen.
- The scene head is fitted on training composites: trainval cutouts pasted on plates of the
  same ten scene categories that the test grid never shows. The run prints its accuracy on
  the clean test grid.
- Under the table, one line gives the accuracy after each swap and how often the answer
  equals the one given for the donor image: the breed answer when the animal differs, the
  scene answer when the scene differs.

**Extras under each table.**

- `each register alone`: one register at a time is held at the donor's values from the first
  site on, with its own sham. It shows whether one register carries what the four carry
  together.
- `four patches`: four patches drawn at random from the pixel-identical group, held the same
  way. It is a group of the same size as the four registers, for comparison.

**Built-in checks you should see.**

- The `sanity` line prints `PASS`. Its last entry compares the fast route with running the
  whole model again, for every group, mode and site of the run.
- `pix_diff/single` at site 0 is exactly 1.000 and `pix_same/single` at site 0 is exactly 0.000.
- `reg` at site 0 is exactly 0.000. Registers start as the same learned vectors in every image.
- `cls/single` at the last site is exactly 1.000.
- `reg_sham` shows what swapping in the registers of an unrelated image does. On scene
  swaps it is not zero: taking the recipient's own registers away already moves the output
  part of the way along the axis. The line `registers minus sham` under the table is the
  part that belongs to the donor's content, with its interval.
- The positive-control line under each table reads exactly 1.00 at the last site. It reports
  how far the final registers themselves moved toward the donor's after the `reg` swap.

**The questions the pilot answers.**

1. *Stored.* Is a register mostly constant (`const` near 1)? Of the part that varies, how
   much follows the animal (`fg`) and how much the scene (`bg`)?
2. *Used.* Is `reg` under 0.02 at every site, single and clamped, or beyond 0.05? Is
   `registers minus sham` above zero? Does the scene head follow a register swap when the
   scene differs, while the breed head ignores one when the animal differs?
3. *Lazy aggregation.* In `swap_object`, is `pix_same` above zero at middle sites? Those
   positions show the same pixels in both images, so anything they transmit is object
   information that leaked into background positions. Compare with and without registers,
   and S against L.
4. *Replication.* `zero` should hurt and `mean` and `other_image` should not
   (Sun et al. 2024, Parodi et al. 2026).
5. *Read-out.* `mass reg` is how much CLS attends to registers per block. `const reg`
   near 1 means CLS receives almost the same vector from registers in every image.

## Probes

`probes.py` measures the other half of "stored": whether a label can be read from a token
with a linear classifier. For every site and every token summary (CLS, each register, the
mean of the object's patches, the mean of the pure-background patches) it fits a probe for
cat or dog, for the breed and for the scene category. The background is summarized twice, as
in the pilot (`bg_patches` and `bg_common`), and the figures draw `bg_common`.

- **Training and test images share nothing.** Probes are fitted on the training composites
  (trainval cutouts on plates outside the test grid) and scored on the test grid. Every test
  image shows an animal and a plate the probe has not seen, so memorizing images cannot help.
- **Control.** Each probe is fitted again after its labels were shuffled between animals
  (between plates, for the scene), five times. The control shows what a probe scores when the
  token offers nothing, and it would expose a leak between training and test images.
- **What to look for.** At site 0 the CLS token and the registers are the same in every
  image, so their probes must sit at chance. So must the animal probes on `bg_common`. A token holds a label when its probe beats the
  control by a clear margin. The rule fixed in advance for registers: 10 points over the
  control, for the breed or for the scene, at some site past the first. The run prints the
  largest gap per register, with the lower end of its interval.

The classifier is multinomial logistic regression with the objective of scikit-learn's
`LogisticRegression(C=1)`, solved for all tokens of a site at once. `test_probes.py` checks
it against scikit-learn.

## The shortcut route

`shortcut.py` asks a robustness question: when a classifier on top of the frozen model has
learned to lean on the background, which tokens bring the background to it?

- **Plant.** A cat-versus-dog head is fitted on training composites in which cats sit
  indoors and dogs outdoors in 95% or 100% of the images (`--bias`). A balanced head, fitted
  on the training composites the scene head and the probes use, is the reference.
- **Confirm.** Every head is scored on the test grid, where each animal is on every plate.
  The table gives the accuracy of the four groups and of the worst one. It also gives the
  `pull`: how far the head's log-odds for "dog" move when the same animal goes from indoor
  plates to outdoor plates, in logits and as a share of the gap between dogs and cats.
  Accuracy can stay at 1.000 while the pull is well above zero, so read both. The line "did
  the shortcut take" applies two rules fixed in advance: the worst group lies more than 5
  points under the balanced head's, and the 90% interval of the pull lies above zero.
- **Trace.** Pairs show the same animal on an indoor and an outdoor plate. The `ROUTE` table
  is read like `USED` in the pilot, with the transmitted fraction measured on the logits of
  the most biased head. `pix_same` is the animal's interior and `pix_diff` every other patch.
  The results file holds the same table for every head, and for the CLS embedding.
- **Readers.** Each head is also fitted on CLS with the mean register (`cls+reg`) and on CLS
  with the mean patch token (`cls+patch`). The table shows whether a reader that looks at the
  registers leans on the scene more or less.
- **Fix.** The rows under "with the registers held at their mean" repeat the scoring with the
  registers replaced by their mean at the input of every block after the first. If the
  registers carried the shortcut, the pull would shrink.

Built-in checks: `pix_diff/single` at site 0 is exactly 1.000, `cls/single` at the last site
is exactly 1.000, `reg` at site 0 is exactly 0.000, and the line "fast route against the full
run" prints `PASS`. If no biased head has a pull above zero, the route table measures
nothing: the line above it gives the change of the head's log-odds between the two clean
images of a pair, which is then near the balanced head's.

Two limits. The heads standardize every feature, so how hard a head leans on the scene
depends on how many feature directions carry it, and one training draw is used per bias.
The intervals cover the choice of test animals and plates, not the draw of training images.

## Remove versus replace

`mechanism.py` looks at one quantity: the part of a block's attention update that flows from
the registers into CLS. It edits that part in the last 1, 2, 4 or all blocks and leaves the
rest of every block alone.

| Operation | What happens to the register term | Whose test it mirrors |
| --- | --- | --- |
| `zero` | dropped; attention to other tokens unchanged | Lappe and Giese 2025 |
| `renorm` | forbidden; attention renormalized over the other tokens | a stricter removal |
| `mean` | replaced by its mean over training composites | Sun et al. 2024, at the value level |
| `donor` | replaced by the paired donor image's term | this project |

Columns of the table:

- `moved`: how far the CLS embedding moved, as a share of the distance between the two clean
  images of the pair, with a 90% interval.
- `toward donor` and `off-axis`: the part of that movement along the line to the donor's
  embedding (the transmitted fraction) and the part across it.
- `cosine`: between the edited and the clean embedding.
- The accuracy of the three heads after the edit, and how often each answer changed.

How to read it against the three accounts of what CLS takes from the registers:

- **Constant.** `zero` and `renorm` move the embedding; `mean` and `donor` do not.
- **Redundant.** `mean` and `donor` barely move the embedding, and the swap results show the
  same content arriving through the patches.
- **Off the read-out.** `mean` and `donor` move the embedding, most on scene pairs, while the
  heads keep their answers.

Built-in check: the `check` line prints `PASS`. It verifies on the run's own weights that a
donor identical to the recipient, and each image's own term, change nothing.

## Unread or redundant

If the pilot finds that swapping the registers transmits nothing about the animal, `unread.py`
asks why. Either nothing reads them, or the same content also arrives through the animal's
own patches and that route masks the swap. All of it runs on object pairs (same plate, one
cat and one dog) with groups held at the donor's values from site 1 on.

- **Part 1** erases 0, 25, 50 or 75% of the recipient's object-interior patches by showing
  the plate there, and repeats the register swap. Read the column `registers minus sham`:
  the sham uses the registers of an unrelated image, and an erased image is unusual enough
  that the sham is needed at every level. The two accuracy columns show what the heads make
  of the clean erased recipients, that is, how much the patch route was really weakened.
- **Part 2** swaps the registers together with CLS, and together with the patches that
  differ. The interaction is the joint fraction minus the two single ones.
- **Part 3** swaps every token except the registers. One minus that fraction is what the
  recipient's own registers hold back.

The verdict line applies two rules fixed in advance. *Unread*: at 75% erased, registers
minus sham is negligible and both interactions lie within 0.02 of zero. *Redundant*:
registers minus sham rises at every level and exceeds 0.05 at 75%. Anything else is
*undecided*. The results are given for three read-outs: the CLS embedding, the cat-versus-dog
log-odds and the breed logits.

Built-in check: the `check` line prints `PASS`. Swapping the registers and everything else
together must give the donor's output exactly.

## Single tokens

`tokens.py` repeats the pilot's test for leaked object information one token at a time. The
pairs share the plate and differ in the animal. The positions are those that show pure
background for every cutout, so at site 0 they are identical in both images, and the `check`
line confirms that a swap there changes nothing.

- **Map.** `per_position` in the results file is the transmitted fraction of each position,
  at two thirds of the depth and at the input of the last block. The printed line gives the
  sum over positions, the largest and the median, and how much of the sum the top tenth of
  the positions holds. An even map has about 0.10 there.
- **Dose.** 1, 4, 16, 64 or all tokens are swapped together, chosen at random, by norm or by
  the attention CLS pays them. If special tokens carry the animal, the `norm` or `attention`
  column lies far above `random` at small doses.
- **Outliers.** Tokens whose norm lies more than 4 robust standard deviations above their
  image's median, with their mean fraction against the other tokens'.
- **Proxies.** Rank correlation between each proxy and the measured fraction: across
  positions within a pair (with an interval), and between the per-position means. The
  proxies are the attention from CLS in the block that first reads the swapped token and in
  the last block, the token's norm, how much the token differs between the two images, and
  its cosine similarity to CLS at the output. `difference` is a reference, not a proxy
  anyone uses: a token that differs more has more to transmit.

Compare the runs with and without registers. This script reads the CLS embedding only.

## Learned read gates

`gate.py` puts a gate on every read of a register: one number per block and register that
scales what the reader tokens take from that register through attention. The model is
frozen. The gates are trained on the training composites to keep the CLS embedding where
the clean model puts it, under a penalty that pushes every gate toward zero. The penalty
weights are multiples (0.03 to 3) of the error that closing every gate causes on training
images, so the sweep sits where open and closed reads cost about the same. One training per
weight and per set of readers:

- `cls`: only what CLS takes from the registers is gated.
- `cls+patches`: what CLS and every patch token take is gated.

After training, a gate above 0.5 counts as open, and the model with these binary gates is
scored on the test grid. Columns: how many of the gates are open, the error of the CLS
embedding against the clean model (squared distance as a share of the squared length, with
a 90% interval), its cosine, the error of the patch tokens (reported, never trained on) and
the accuracy of the three heads. Two references sit next to each learned set: every gate
closed, and random sets with as many open gates.

What to look for:

- How few reads can stay open before the error grows, and in which blocks they sit (the
  lines "open gates per block").
- Whether the learned sets beat random sets of the same size. If they do not, no read is
  special.
- Whether `cls` closes for free while `cls+patches` does not. That would mean the registers
  act on the patch tokens and reach CLS only through them.

Built-in check: with every gate open the model is unchanged (`check ... PASS`). The gates
are a measuring device. Nothing about the model is improved or retrained, which is what
separates this from the selective aggregation of LaSt-ViT.

## Steering the registers through the pixels

`dream.py` is the DeepDream idea of the proposal as a bounded test. Only the input image is
edited. For each pair, a perturbation of the recipient is optimized by projected gradient
descent so that the recipient's registers at the output of the last block move to the
donor's. Every pixel may change by at most `eps` (4/255 and 8/255), and only in one region:
the pure background, or the animal's solid interior.

Rows of the table, per region and eps:

- `free`: only the registers are pulled toward the donor's.
- `pinned`: the CLS embedding is also held where the clean image puts it.
- `noise`: a random perturbation of the same size and region, as a reference.

Columns: how far the registers moved toward the donor's (1 = matched), how far the CLS
embedding moved as a share of the distance between the two clean images, how much of that
points at the donor, how often each head's answer changed, and how often the scene answer
became the donor's.

What to look for: registers near 1 with CLS and the heads unmoved is the input-space version
of "stored but not used". If CLS follows in the `free` rows, compare `pinned`: can the
registers still be matched once CLS is held?

Built-in check: the `check` line prints `PASS` (the forward pass that carries gradients
equals the model's own). An optimized image shows what can drive the registers, not what
the model uses on natural images, so this supplements the swap experiments and cannot
replace them. `dream_examples.png` shows clean and perturbed images side by side.

## Controls for the register result

Two controls, both run by `cluster/controls_cell.py`, which runs the pilot for the models with registers.

**Matched source.** Every pilot run now adds one condition to the extras: the registers are held from the
first site on at the values of a matched image. On scene pairs (one animal, two plates) the matched image
shows another animal, of the other species, on the donor's plate. On object pairs (two animals, one plate)
it shows the donor's animal on a plate from another scene category. The results file gives the row
`used_extras/<pairs>/reg_matched` with its interval and its differences from the donor swap and from the
sham on the same pairs. If register content follows the scene and not the animal, the first equals the
donor swap and the second is negligible. `--matched-self-test` uses the donor image itself as the matched
image, and the row must then equal the donor swap exactly.

**Size of the animal.** `--box-frac` sets the longer side of the animal's box as a share of the canvas
(standard 0.62). The choice of cutouts never depends on it, so the same animals with the same sheet numbers
are used at every size and the same `--drop-fg` list applies. The scene head's training composites are
drawn at the same size. Up to 0.875 the outer ring of patches is background for every animal.

`interpret.py` reads the standard runs in `runs/screened` for ViT-S, ViT-B, ViT-L and, where
its folders exist (`pilot_G_reg` and so on), ViT-g. A table leaves out a model that lacks the
run it needs. The control runs are written to `runs/control_box<size>_<model>_reg`.

## Figures

`figures.py` reads the results files and draws everything again from the saved numbers.
Folders named `routecheck...` are left out, and folders named `control_...` are read as the
control runs. One figure, `main_depth`, draws a table that `interpret.py` writes; it is looked
for in `<folder>/analysis`, then in `analysis_out`.

Figures for the main text are 5.5 in wide (the text block of a one-column paper; `--width`
changes it) and use no type smaller than 7 pt.

| Output | Shows |
| --- | --- |
| `main_baseline.png`, `table_baseline.md` | the baseline: change in accuracy from clean under each replacement of the registers, against the preset margin |
| `main_registers.png` | what the registers pass on when they are held at the values of the paired image, of an unrelated image (sham), and of a matched image (from the control run at the standard size, or from the run itself where it holds that measurement) |
| `main_design.png` | a drawing of the design, with no data: the two kinds of image pair, the swap of one token group, and the transmitted fraction |
| `main_two_kinds.png` | each register: its constant share and the breed read from it, both one recorded site of the pilot before the last (the stream after the last block is read by no block; the probe is taken at that same site, which for ViT-g/14 is site 36), and the scene it passes on alone (a model without a probe run is drawn on the first two) |
| `main_depth.png` | by block: the attention of CLS on the registers, the image-specific part of what it reads, and the scene transfer owed to that read, for the models whose registers pass on at least 0.05 of the scene in total |
| `main_patches.png` | patches with identical pixels: the breed stored in background patches, and what such patches pass on, with and without registers |
| `main_remove_replace.png` | breed accuracy when the register part of CLS's attention update is removed or replaced |
| `main_controls.png` | the register result at three sizes of the animal (drawn once the control runs exist) |
| `main_summary.png` | one row for a short report: each register alone against its constant share and against a breed probe on it, and the register swap read on the class token and on the patch outputs (needs the probe runs and the runs of `dense.py`) |

Where ViT-g is drawn beside the smaller models, `main_registers`, `main_two_kinds` and
`main_remove_replace` carry one line of small print on training: ViT-g is trained from
scratch and the others are distilled models (model card of DINOv2).

Figures with every depth and every model fill a page each (7.2 to 7.9 in wide). In a 5.5 in
text block their type shrinks to between 5 and 6 pt.

| Output | Shows |
| --- | --- |
| `detail_stored.png` | constant share of each token, and how the rest splits between animal and scene, by depth |
| `detail_probes.png` | probe accuracy by depth for each token, with the controls |
| `detail_used.png` | transmitted fraction by depth for every token group |
| `detail_registers.png` | registers against the sham, their difference, and the final-register control |
| `detail_lazy.png` | patches with identical pixels, in the models with and without registers |
| `detail_heads.png` | the same swaps read through the three heads |
| `table_used.md` | each token group held at the donor's values from the first site on |

Each figure has a `.csv` next to it with the values it shows. Colors mean the same thing in
every figure: CLS blue, registers orange, object patches green, background patches yellow,
and the sham and other references gray. Model size is one blue from light to dark. Every
color comes with a mark of its own shape.

Where a quantity has an interval printed by the run that measured it, the figures draw that
interval. `interpret.py` resamples the sham image's identities as well for every quantity
that involves the sham (differences and ratios), so those intervals are its own.

Three tables are also written as LaTeX by `tex.py`: `table_registers.tex` (the register
result in numbers), `table_preset_tests.tex` (the tests fixed in advance, from the results files) and, once the control runs exist, `table_matched.tex`. Each is a booktabs
tabular without a caption, for `\input` in the paper. For a paper in the NeurIPS template,
whose text block is 5.5 in wide, draw the figures with `--format pdf`: they then go in at
`\linewidth` without scaling.

`examples.py` draws example stimuli: for a pair of each kind, the image that is run, the
paired image, the sham image and the matched image that the runs used for that pair.

## Numbers for the report

`paper/make_numbers.py` reads the stored results and the tables of `interpret.py` and writes
`numbers.tex`: every number the report quotes, each under a key such as `reg.scene.L`, with
its interval under `reg.scene.L.ci` and, where a preset rule applies, its verdict under
`reg.scene.L.v`. The report prints a number with `\V{key}`, so no number is typed by hand and
a key that does not exist shows up as `??key??` in the PDF. It needs no GPU:

```bash
python paper/make_numbers.py runs/screened paper/
```

The two files it writes, `numbers.tex` and `numbers.json`, are stored in `paper/` as a
reference: running the command again must leave them unchanged. Keys for the optional runs
appear once those runs are stored (see "Optional runs" above).

Some sentences of the report name a count or an exception, for example which of the eight
checkpoints is the one whose background patches are not called negligible, or which runs
failed the built-in comparison of the fast route. The script checks each such sentence against
the stored results and stops with a message if one no longer holds.

## Go or no-go after a run

- Any failed invariant or a `sanity: FAIL` line: stop and fix. Nothing downstream is meaningful.
- `pix_diff` and `cls` do not show the exact values above: the masks or sites are wrong.
- The scene head's accuracy on the clean test grid is low (under about 0.8): its swap
  results say little, so report the embedding-level numbers instead.

## Design choices worth knowing

- The transmitted fraction is computed on the final CLS embedding and pooled as
  `sum(numerators) / sum(denominators)`, which is stabler than averaging per-pair ratios.
- Intervals come from a pigeonhole bootstrap over animal and background identities.
  The same cutout appears in many pairs, so pairs are not independent.
- Clamping stops at the input of the last block. Clamping the output site would overwrite
  the answer itself.
- The fast route. A swap that starts at site `s` leaves everything before `s` clean, and
  donors are never edited. So each batch records its clean streams once, and every swap
  continues from the recipients' stream at `s` and copies from the donors' recorded streams.
  The result is the same as running the whole model again; `--full-run` does exactly that,
  for cross-checking.
- Object-interior patches require every pixel to have alpha exactly 1, and pure-background
  patches require alpha exactly 0. That is what makes "pixel-identical" literally true.
- Only trimap value 1 counts as animal. The undecided border (value 3) is treated as background.
