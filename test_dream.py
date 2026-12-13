"""Checks for dream.py: the gradient-keeping forward pass, the bounds of a perturbation, and that the attack works.

Run:   python test_dream.py        (random weights, no downloads, about two minutes on CPU)
"""

from __future__ import annotations

import sys

import torch

from dream import attack, forward_site, noise, project, region_masks
from fbx import synthetic_fbx
from regpatch import Interchange
from test_sanity import build, maxdiff

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    for p in model.parameters():
        p.requires_grad_(False)
    ic = Interchange(model)
    L, idx = ic.L, ic.layout.reg_indices
    data = synthetic_fbx(F=8, B=6, seed=0)
    pr = data.pairs_delta_bg(4, seed=2)
    x01 = data.images(pr["f_rec"], pr["b_rec"], normalize=False)
    x, xd = (x01 - data._mean) / data._std, data.images(pr["f_don"], pr["b_don"])

    # ------------------------------------------------------------------ the forward pass
    streams, tokens = ic.collect(x, [0, 6, L], return_tokens=True)
    for s in (0, 6, L):
        at, tok = forward_site(model, x, s)
        check(f"site {s}: the gradient-keeping forward gives the model's own stream and output", maxdiff(at, streams[s]) < 2e-5 and maxdiff(tok, tokens) < 2e-5)

    # ------------------------------------------------------------------ regions and bounds
    masks = region_masks(data, pr["f_rec"])
    bg, ob = masks["background"], masks["object"]
    check("background and object pixels do not overlap, and the soft edge belongs to neither", float((bg * ob).max()) == 0.0 and float((bg + ob).min()) == 0.0
          and bg.shape == (4, 1, 224, 224))
    alpha = data.fg_alpha[torch.as_tensor(pr["f_rec"])]
    check("background pixels show the plate and object pixels show the animal",
          torch.allclose((x01 * bg), (data.bg_rgb[torch.as_tensor(pr["b_rec"])] * bg)) and bool((alpha[ob.bool()] >= 1 - 1e-6).all()))
    eps = 8 / 255
    wild = torch.randn(x01.shape, generator=torch.Generator().manual_seed(0))
    d = project(wild, x01, eps, bg)
    check("a projected perturbation stays inside eps, inside the region and keeps the image in range",
          float(d.abs().max()) <= eps + 1e-7 and float((d.abs() * (1 - bg)).max()) == 0.0 and float((x01 + d).min()) >= 0.0 and float((x01 + d).max()) <= 1.0)
    n1, n2 = noise(x01, bg, eps, 3), noise(x01, bg, eps, 3)
    check("the noise reference respects the same bounds and repeats for a seed",
          float(n1.abs().max()) <= eps + 1e-7 and float((n1.abs() * (1 - bg)).max()) == 0.0 and torch.equal(n1, n2) and float(n1.abs().max()) > 0)

    # ------------------------------------------------------------------ the attack
    at_r, tok_r = forward_site(model, x, L)
    at_d, tok_d = forward_site(model, xd, L)
    reg_r, reg_d, z_r, z_d = at_r[:, idx], at_d[:, idx], tok_r[:, 0], tok_d[:, 0]
    dist2 = (z_d - z_r).pow(2).sum(-1)

    def after(delta):
        at_i, tok_i = forward_site(model, (x01 + delta - data._mean) / data._std, L)
        left = float(((at_i[:, idx] - reg_d).pow(2).sum((1, 2)) / (reg_r - reg_d).pow(2).sum((1, 2))).mean())
        return left, float(((tok_i[:, 0] - z_r).pow(2).sum(-1) / dist2).mean().sqrt())

    left_noise, moved_noise = after(n1)
    free = attack(ic, data, x01, bg, eps, 20, L, reg_d, reg_r, None, dist2, 10.0, 0)
    pinned = attack(ic, data, x01, bg, eps, 20, L, reg_d, reg_r, z_r, dist2, 10.0, 0)
    left_free, moved_free = after(free)
    left_pin, moved_pin = after(pinned)
    check("the attack respects its bounds", float(free.abs().max()) <= eps + 1e-7 and float((free.abs() * (1 - bg)).max()) == 0.0
          and float((x01 + free).min()) >= 0.0 and float((x01 + free).max()) <= 1.0)
    check("the free attack brings the registers much closer to the donor's than noise does", left_free < 0.5 < left_noise, f"distance left: attack {left_free:.3f}, noise {left_noise:.3f}")
    check("pinning CLS keeps it closer to the clean embedding than the free attack does", moved_pin < 0.5 * moved_free, f"CLS moved: pinned {moved_pin:.3f}, free {moved_free:.3f}")
    check("the attack is reproducible for a seed", torch.equal(free, attack(ic, data, x01, bg, eps, 20, L, reg_d, reg_r, None, dist2, 10.0, 0)))
    own = attack(ic, data, x01, bg, eps, 3, L, reg_d, reg_r, None, dist2, 10.0, 1)
    check("the model's weights carry no gradients after an attack", all(p.grad is None for p in model.parameters()) and not own.requires_grad)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
