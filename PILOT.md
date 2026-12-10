# Pilot harness

Five small files that run the core of the study on a frozen DINOv2 ViT.
Inference only: nothing is trained except one logistic-regression probe.

| File | What it is |
| --- | --- |
| `regpatch.py` | The intervention engine. Swaps a token group (CLS, registers, any set of patches) for a donor image's, at one depth or clamped across depths. Also splits a block's attention update by source group, and computes the transmitted fraction. |
| `fbx.py` | The stimuli. Cuts animals out of Oxford-IIIT Pet with the trimaps, pastes them at a fixed place and scale onto Places365 scenes, and labels each 14 px patch as object interior, pure background or boundary. |
| `stats.py` | Variance partition for the crossed design, a bootstrap that resamples animals and backgrounds (not pairs), and a three-way "negligible / present / inconclusive" verdict. |
| `test_sanity.py` | 41 invariants that must hold for any weights. Run it before trusting any number. |
| `pilot.py` | The whole study in miniature: stored, used, replication, read-out. Writes `pilot_results.json` and three figures. |

## Status: what was and was not verified

Verified in a CPU sandbox with **random weights** and **synthetic images**:
all 41 invariants pass on the timm DINOv2 architectures with and without registers
(timm 1.0.31, torch 2.15), and `pilot.py --synthetic` runs end to end.

**Also verified offline:** the Pet cutout loader, run against torchvision's real
`OxfordIIITPet` class on a stand-in folder in the official layout, and the full `pilot.py`
real-image path with random weights (`--random-weights --bg-dir`).

**Not verified:** anything that needs the real DINOv2 weights, the real pet photos, the
Places365 download, or a GPU. `load_places_backgrounds` is written against the torchvision
source but has never been executed. The first two commands below close that gap.

## Run it (Colab with a T4 is enough)

```bash
git clone https://github.com/elai410/mechanistic-vit-registers
cd mechanistic-vit-registers
pip install -r requirements.txt
python test_sanity.py --pretrained          # 1. invariants on the real weights
python pilot.py --data ./data --out runs/pilot_S_reg                                   # 2. ViT-S/14 with registers
python pilot.py --model vit_small_patch14_dinov2.lvd142m --out runs/pilot_S_noreg      # 3. ViT-S/14 without
python pilot.py --model vit_large_patch14_reg4_dinov2.lvd142m --amp --pairs 200 --site-step 2 --out runs/pilot_L_reg
python pilot.py --model vit_large_patch14_dinov2.lvd142m      --amp --pairs 200 --site-step 2 --out runs/pilot_L_noreg
```

The first command should end with `41 of 41 checks passed`. If a check fails, stop:
a hook or a mask is wrong and no number downstream can be trusted.

The first run downloads Oxford-IIIT Pet (about 0.8 GB) and the Places365 validation set at
256 px (about 0.5 GB). Then **open `plates.jpg` and `animals.jpg`** in the output folder.
Every background plate and every animal cutout is shown once, with a number. Leave out any
plate that shows an animal or a person, and any cutout with a bad outline, by rerunning
with their numbers:

```bash
python pilot.py --out runs/pilot_S_reg --drop-bg 3 11 --drop-fg 5
```

Use the same `--drop-bg` and `--drop-fg` lists for every model, so all models see the same
images. `contact_sheet.jpg` shows a corner of the final grid, and `pilot_results.json`
records the file names that were used.

If the Places server is slow, pass your own plates with `--bg-dir plates/`, where `plates/`
holds one sub-folder per scene category (for example `plates/kitchen/*.jpg`).

`python pilot.py --synthetic` is a smoke test with random weights. Its numbers mean nothing.

## How to read the output

**Sites.** Site `l` is the residual stream entering block `l`. Site `L` is the output.
**Single** swaps a group once. **Clamp** holds it at the donor's values at the input of
every block from that site on, so later layers cannot rewrite it.

**Donor types.** `swap_object`: same scene, other species. `swap_scene`: same animal,
other scene category. So the first measures object information, the second scene information.

**Groups** (they partition the token sequence):

| Group | In `swap_object` pairs | In `swap_scene` pairs |
| --- | --- | --- |
| `cls` | the CLS token | the CLS token |
| `reg` | the four registers | the four registers |
| `pix_same` | background patches that are pixel-identical in both images | object-interior patches that are pixel-identical in both images |
| `pix_diff` | every other patch (the two animals) | every other patch (the two scenes) |
| `reg_sham` | registers from an unrelated third image; a control | same |

**Built-in checks you should see in the table.**

- `pix_diff/single` at site 0 is exactly 1.000 and `pix_same/single` at site 0 is exactly 0.000.
- `reg` at site 0 is exactly 0.000. Registers start as the same learned vectors in every image.
- `cls/single` at the last site is exactly 1.000.
- `reg_sham` hovers around 0. Its spread is the detection floor.
- The positive-control line under each table reads exactly 1.00 at the last site. It reports
  how far the final registers themselves moved toward the donor's after the `reg` swap.

**The questions the pilot answers.**

1. *Stored.* Is a register mostly constant (`const` near 1)? Of the part that varies, how
   much follows the animal (`fg`) and how much the scene (`bg`)?
2. *Used.* Is `reg` under 0.02 at every site, single and clamped? Does the positive-control
   line show large numbers for the same swaps? Registers that moved most of the way to the
   donor's while the output stayed put is what "stored but not used" looks like.
3. *Lazy aggregation.* In `swap_object`, is `pix_same` above zero at middle sites? Those
   positions show the same pixels in both images, so anything they transmit is object
   information that leaked into background positions. Compare with and without registers,
   and S against L.
4. *Replication.* `zero` should hurt and `mean` and `other_image` should not
   (Sun et al. 2024, Parodi et al. 2026).
5. *Read-out.* `mass reg` is how much CLS attends to registers per block. `const reg`
   near 1 means CLS receives almost the same vector from registers in every image.

## Go or no-go after the pilot

- Any failed invariant: stop and fix. Nothing downstream is meaningful.
- `pix_diff` and `cls` do not show the exact values above: the masks or sites are wrong.
- All of the above hold: scale up to the full design.

## Design choices worth knowing

- The transmitted fraction is computed on the final CLS embedding and pooled as
  `sum(numerators) / sum(denominators)`, which is stabler than averaging per-pair ratios.
- Intervals come from a pigeonhole bootstrap over animal and background identities.
  The same cutout appears in many pairs, so pairs are not independent.
- Clamping stops at the input of the last block. Clamping the output site would overwrite
  the answer itself.
- Object-interior patches require every pixel to have alpha exactly 1, and pure-background
  patches require alpha exactly 0. That is what makes "pixel-identical" literally true.
- Only trimap value 1 counts as animal. The undecided border (value 3) is treated as background.

## Provenance

The pilot harness was drafted with AI assistance (Claude) on 2026-11-25 and checked as
described under Status.
