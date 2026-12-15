"""Checks for dense.py: the register swap read out on the patch tokens and by a patch head, on planted tokens and a small random model.

Run:   python test_dense.py        (random weights, no downloads, under a minute on CPU)
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from dense import PatchHead, head_counts, mean_iou, patch_labels, patch_score_summary, region_terms, register_mean_plan, summarize_head
from fbx import synthetic_fbx
from regpatch import Interchange, clamp, token_mask
from test_sanity import build, maxdiff

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(0)

    # ------------------------------------------------------------------ the sums over a region
    n, P, D = 5, 12, 7
    z_r, z_d = torch.randn(n, P, D, generator=g), torch.randn(n, P, D, generator=g)
    mask = torch.rand(n, P, generator=g) > 0.4
    t = region_terms(z_r, z_r, z_d, mask)
    check("an output that did not move has fraction 0, movement 0 and cosine 1", float(t["num"].abs().max()) == 0 and float(t["sq"].abs().max()) == 0 and float((t["cos"] - 1).abs().max()) < 1e-6)
    t = region_terms(z_d, z_r, z_d, mask)
    check("an output that became the paired image's has fraction 1 and movement 1", float((t["num"] / t["den"] - 1).abs().max()) < 1e-6 and float((t["sq"] / t["den"] - 1).abs().max()) < 1e-6)
    half = z_r + 0.5 * (z_d - z_r)
    t = region_terms(half, z_r, z_d, mask)
    check("an output half way has fraction 0.5 and squared movement 0.25", float((t["num"] / t["den"] - 0.5).abs().max()) < 1e-6 and float((t["sq"] / t["den"] - 0.25).abs().max()) < 1e-6)
    moved_outside = z_r.clone(); moved_outside[~mask] = z_d[~mask]
    t = region_terms(moved_outside, z_r, z_d, mask)
    check("positions outside the region do not count", float(t["num"].abs().max()) == 0 and float(t["sq"].abs().max()) == 0)
    a, b = region_terms(half, z_r, z_d, mask), region_terms(half, z_r, z_d, ~mask)
    whole = region_terms(half, z_r, z_d, torch.ones_like(mask))
    check("the sums over a region and over the rest add up to the sums over all positions", maxdiff(a["num"] + b["num"], whole["num"]) < 1e-5 and maxdiff(a["den"] + b["den"], whole["den"]) < 1e-5)

    t = region_terms(half, z_r, z_d, mask)
    check("the squared norm of the clean output is summed over the region", maxdiff(t["norm"], ((z_r * z_r).sum(-1) * mask).sum(1)) < 1e-4)

    # ------------------------------------------------------------------ the patch head: background, cat or dog for every patch
    species = torch.tensor([0, 1])                                          # image 0 shows a cat, image 1 a dog
    interior = torch.zeros(2, 10, dtype=torch.bool); interior[:, :3] = True
    background = torch.zeros(2, 10, dtype=torch.bool); background[:, 5:] = True   # positions 3 and 4 lie on the edge of the animal
    lab, valid = patch_labels(species, interior, background)
    check("animal patches are labelled cat or dog, background patches background, and edge patches carry no label",
          bool(lab[0, :3].eq(1).all()) and bool(lab[1, :3].eq(2).all()) and bool(lab[:, 5:].eq(0).all()) and int(valid.sum()) == 16 and not bool(valid[:, 3:5].any()))
    right = lab.clone()
    best = head_counts(right, right, lab, interior, background)
    check("a head that names every labelled patch correctly has every count at its maximum",
          bool((best["ok_animal"] == best["n_animal"]).all()) and bool((best["ok_background"] == best["n_background"]).all()) and bool((best["same"] == best["n"]).all())
          and int(best["confusion"].sum()) == 16 and mean_iou(best["confusion"].sum(0).numpy()) == 1.0)
    wrong = right.clone(); wrong[0, 0] = 0; wrong[1, 9] = 1                 # one cat patch called background, one background patch called cat
    c = head_counts(wrong, right, lab, interior, background)
    check("two wrong answers are counted where they belong", c["ok_animal"].tolist() == [2, 3] and c["ok_background"].tolist() == [5, 4] and c["same"].tolist() == [7, 7]
          and int(c["confusion"][0, 1, 0]) == 1 and int(c["confusion"][1, 0, 1]) == 1)
    edge = right.clone(); edge[:, 3:5] = 2
    c2 = head_counts(edge, right, lab, interior, background)
    check("answers on edge patches do not count", all(bool((c2[k] == best[k]).all()) for k in c2))
    check("the mean intersection over union of a known table leaves out a class that never occurs", abs(mean_iou([[8, 2, 0], [0, 5, 0], [0, 0, 0]]) - (8 / 10 + 5 / 7) / 2) < 1e-12)
    centers = 4 * torch.randn(3, 24, generator=g)
    y = torch.arange(300) % 3
    X = centers[y] + 0.3 * torch.randn(300, 24, generator=g)
    head = PatchHead(X[:240], y[:240])
    check("a patch head fitted on three separated classes names held-out tokens correctly", head.train_acc == 1.0 and bool((head.predict(X[240:]) == y[240:]).all()))
    check("it names the tokens of an array of images, one answer per patch", tuple(head.predict(X[:12].reshape(2, 6, 24)).shape) == (2, 6))
    counts, clean_counts = {k: v.numpy() for k, v in c.items()}, {k: v.numpy() for k, v in best.items()}
    row = summarize_head(counts, [("fg", np.array([0, 1])), ("bg", np.array([0, 1]))], 200, 0, clean=clean_counts)
    check("the summary gives the pooled accuracies and their differences from the clean run",
          abs(row["animal"] - 5 / 6) < 1e-12 and abs(row["background"] - 9 / 10) < 1e-12 and abs(row["animal_minus_clean"] + 1 / 6) < 1e-12 and abs(row["same_as_clean"] - 14 / 16) < 1e-12)

    # ------------------------------------------------------------------ a small model with registers
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    lay, L = ic.layout, ic.L
    data = synthetic_fbx(F=4, B=3, seed=0)
    xr, xd = data.images([0, 1, 2], [0, 1, 2]), data.images([1, 2, 3], [0, 1, 2])
    clean = ic.run(xr, xd)
    mask = token_mask(lay, 3, reg=True)
    own = ic.run(xr, xr, clamp(range(0, L), mask))["rec"]
    check("holding the registers at the image's own values changes no patch output", maxdiff(ic.patch_tokens(own), ic.patch_tokens(clean["rec"])) < 1e-5)
    swapped = ic.run(xr, xd, clamp(range(0, L), mask))["rec"]
    check("holding them at another image's values changes the patch outputs", maxdiff(ic.patch_tokens(swapped), ic.patch_tokens(clean["rec"])) > 1e-5)
    streams = ic.collect(xr[:1], list(range(L)), select=lambda h: h[:, list(lay.reg_indices)])
    means = torch.stack([streams[s][0] for s in range(L)])               # the 'mean' of one image is that image's own registers
    one = ic.run(xr[:1], None, register_mean_plan(ic, means, token_mask(lay, 1, reg=True)))["rec"]
    check("holding the registers at the mean of one image reproduces that image", maxdiff(one, clean["rec"][:1]) < 1e-5)
    other = torch.stack([-streams[s][0] for s in range(L)])              # (adding one number to every dimension would be undone by LayerNorm)
    two = ic.run(xr[:1], None, register_mean_plan(ic, other, token_mask(lay, 1, reg=True)))["rec"]
    check("holding them at other values does not", maxdiff(two, clean["rec"][:1]) > 1e-4)

    # ------------------------------------------------------------------ the description of clean patch outputs
    g2 = torch.Generator().manual_seed(1)                                   # its own draws, so that checks added above cannot change this part
    tok = torch.randn(2, lay.n_tokens, 16, generator=g2)
    tok = tok / tok.norm(dim=-1, keepdim=True) * (0.9 + 0.2 * torch.rand(2, lay.n_tokens, 1, generator=g2))   # norms spread between 0.9 and 1.1
    inside = torch.zeros(2, lay.n_patches, dtype=torch.bool); inside[:, :40] = True
    outside = ~inside
    planted = tok[:, [lay.cls_index]] + 0.01 * tok[:, lay.patch_start: lay.patch_start + 40]
    tok[:, lay.patch_start: lay.patch_start + 40] = planted / planted.norm(dim=-1, keepdim=True)   # animal patches resemble the class token, with an ordinary norm
    tok[0, lay.patch_start + 100] *= 50                                                             # one huge background token
    s = patch_score_summary(tok, lay, inside, outside, 4.0)
    check("patches that resemble the class token score higher than the rest", bool((s["score_animal"] > s["score_background"] + 0.5).all()))
    check("the highest-score patch is found inside the animal", bool((s["top_inside"] == 1).all()) and bool((s["top_k_inside"] == 1).all()))
    check("a single huge background token is counted as one norm outlier", abs(float(s["outlier_background"][0]) - 1 / int(outside[0].sum())) < 1e-6 and float(s["outlier_animal"][0]) == 0)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
