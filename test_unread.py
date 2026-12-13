"""Checks for unread.py: erasing part of the animal, the joint swaps and the preset verdict.

Run:   python test_unread.py        (random weights, no downloads, under a minute on CPU)
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from fbx import synthetic_fbx
from regpatch import Interchange, clamp, merge_plans, token_mask
from stats import pigeonhole_bootstrap
from test_sanity import build, maxdiff
from unread import erase_masks, verdict

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def point(v, lo, hi):
    return {"minus_sham": v, "minus_sham_lo90": lo, "minus_sham_hi90": hi}


def main():
    torch.set_grad_enabled(False)
    data = synthetic_fbx(F=8, B=6, seed=0)
    f, b = np.array([0, 1, 2, 3, 4, 5]), np.array([0, 1, 2, 3, 4, 5])
    interior = data.fg_interior[f]

    # ------------------------------------------------------------------ which patches are erased
    shares = [0.0, 0.25, 0.5, 0.75]
    m = erase_masks(interior, shares, seed=3)
    counts = interior.sum(1)
    check("nothing is erased at share 0", not m[0.0].any())
    check("only object-interior patches are erased", all(not (m[s] & ~interior).any() for s in shares))
    check("the number erased is the share of each animal's interior patches, rounded",
          all(torch.equal(m[s].sum(1), torch.round(s * counts).long()) for s in shares), f"interior patches {counts.tolist()}")
    check("a larger share erases a superset of a smaller one", all(not (m[a] & ~m[b]).any() for a, b in zip(shares, shares[1:])))
    m2 = erase_masks(interior, shares, seed=3)
    m3 = erase_masks(interior, shares, seed=4)
    check("the choice is reproducible for a seed and changes with it", all(torch.equal(m[s], m2[s]) for s in shares) and not torch.equal(m[0.5], m3[0.5]))

    # ------------------------------------------------------------------ erased images
    x0 = data.images(f, b, normalize=False)
    check("erasing nothing gives the same image", torch.equal(x0, data.images(f, b, normalize=False, erase=m[0.0])))
    x1 = data.images(f, b, normalize=False, erase=m[0.5])
    big = m[0.5].view(6, 1, 16, 16).float().repeat_interleave(14, 2).repeat_interleave(14, 3).bool().expand(-1, 3, -1, -1)
    check("an erased patch shows the plate, pixel for pixel", torch.allclose(x1[big], data.bg_rgb[b][big]))
    check("every other pixel is unchanged", torch.equal(x1[~big], x0[~big]))
    check("the erased image differs from the intact one", bool((x1 != x0).any()))
    xn = data.images(f, b, erase=m[0.5])
    check("normalization is applied after erasing", torch.allclose(xn, (x1 - data._mean) / data._std))

    # ------------------------------------------------------------------ the swaps
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    lay, L = ic.layout, ic.L
    p = data.pairs_delta_fg(4, seed=1)
    er = erase_masks(data.fg_interior[p["f_rec"]], [0.0, 0.5], seed=2)[0.5]
    xr = data.images(p["f_rec"], p["b_rec"], erase=er)
    xd = data.images(p["f_don"], p["b_don"])
    st_r = ic.collect(xr, [1])
    st_d, tok_d = ic.collect(xd, range(L + 1), return_tokens=True)
    reg_m = token_mask(lay, 4, reg=True)
    hold = list(range(1, L))
    both = ic.run_from(1, st_r[1], merge_plans(clamp(hold, reg_m), clamp(hold, ~reg_m)), st_d)
    check("registers and everything else swapped together give the donor's output", maxdiff(ic.cls(both), ic.cls(tok_d)) < 2e-5, f"max diff {maxdiff(ic.cls(both), ic.cls(tok_d)):.1e}")
    rest = ic.run_from(1, st_r[1], clamp(hold, ~reg_m), st_d)
    check("everything but the registers is not the donor's output in a random model", maxdiff(ic.cls(rest), ic.cls(tok_d)) > 1e-5)
    only = ic.run_from(1, st_r[1], clamp(hold, reg_m), st_d)
    clean_r = ic.cls(model.forward_features(xr))
    check("the register swap changes the erased recipient's output", maxdiff(ic.cls(only), clean_r) > 1e-6)
    check("a mask and its complement cover every token once", bool((reg_m ^ ~reg_m).all()) and int(reg_m.sum()) == 4 * lay.n_reg)

    # ------------------------------------------------------------------ interaction arithmetic
    rng = np.random.default_rng(0)
    den = rng.uniform(1, 2, 200)
    na, nb_, nj = 0.02 * den + rng.normal(0, 0.01, 200), 0.30 * den + rng.normal(0, 0.01, 200), 0.40 * den + rng.normal(0, 0.01, 200)
    ids = [("fg", rng.integers(0, 20, 200)), ("bg", rng.integers(0, 10, 200))]
    inter = pigeonhole_bootstrap(nj - na - nb_, den, ids, n_boot=300, level=0.90, seed=0)
    direct = nj.sum() / den.sum() - na.sum() / den.sum() - nb_.sum() / den.sum()
    check("the interaction is the joint fraction minus the two single fractions", abs(inter["estimate"] - direct) < 1e-12 and abs(direct - 0.08) < 0.01, f"{direct:+.3f}")
    held = pigeonhole_bootstrap(den - nj, den, ids, n_boot=50, seed=0)["estimate"]
    check("what is held back is one minus the transmitted fraction", abs(held - (1 - nj.sum() / den.sum())) < 1e-12)

    # ------------------------------------------------------------------ the preset verdict
    none = {"reg x cls": {"value": 0.0, "lo90": -0.01, "hi90": 0.01}, "reg x diff": {"value": 0.0, "lo90": -0.005, "hi90": 0.004}}
    some = {"reg x cls": {"value": 0.06, "lo90": 0.03, "hi90": 0.09}, "reg x diff": {"value": 0.0, "lo90": -0.005, "hi90": 0.004}}
    flat = [point(0.001, -0.004, 0.006), point(0.002, -0.003, 0.007), point(0.001, -0.005, 0.008), point(0.003, -0.006, 0.012)]
    rising = [point(0.00, -0.01, 0.01), point(0.03, 0.01, 0.05), point(0.07, 0.05, 0.09), point(0.15, 0.11, 0.19)]
    small = [point(0.00, -0.01, 0.01), point(0.01, 0.00, 0.02), point(0.02, 0.01, 0.03), point(0.04, 0.025, 0.055)]
    bumpy = [point(0.00, -0.01, 0.01), point(0.08, 0.06, 0.10), point(0.07, 0.05, 0.09), point(0.15, 0.11, 0.19)]
    check("flat at 75% and no interaction: unread", verdict(flat, none) == "unread")
    check("rising and beyond 0.05 at 75%: redundant", verdict(rising, none) == "redundant")
    check("flat at 75% but a real interaction: undecided", verdict(flat, some) == "undecided")
    check("rising but not beyond 0.05: undecided", verdict(small, none) == "undecided")
    check("beyond 0.05 at 75% but not rising at every level: undecided", verdict(bumpy, none) == "undecided")

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
