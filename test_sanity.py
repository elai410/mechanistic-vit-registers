"""Sanity invariants for the interchange harness.

Run:   python test_sanity.py                 (random weights, no downloads, about a minute on CPU)
       python test_sanity.py --pretrained    (real DINOv2 weights; run this once on your machine)

Every check is an invariant that must hold for ANY weights. If one fails, a hook is
attached at the wrong place or a mask is wrong, and no experiment result can be trusted.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import timm
import torch

from fbx import synthetic_fbx
from regpatch import (
    Interchange, ValuePathOverride, attention_readout, clamp, merge_plans, single_site, token_mask, transmitted_fraction,
)
from stats import equivalence, pigeonhole_bootstrap, variance_components

ATOL = 2e-5      # relative tolerance, see maxdiff. Loosened to 1e-4 for --pretrained (see the end of the file)
BATCH_TOL = 1e-3 # relative tolerance when the same pair is run in batches of different size
RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Largest absolute difference, relative to the size of the reference values.

    Real DINOv2 activations are much larger than those of a random model, so a fixed
    absolute tolerance would raise false alarms on the pretrained weights.
    """
    return float((a - b).abs().max() / (1.0 + b.abs().max()))


def build(name: str, pretrained: bool, seed: int = 0):
    torch.manual_seed(seed)
    model = timm.create_model(name, pretrained=pretrained, img_size=224, num_classes=0).eval()
    if not pretrained:
        # timm initializes LayerScale near zero and special tokens near zero. With that init
        # every block is almost an identity map and the tests would pass trivially, so give
        # the random model real mixing.
        with torch.no_grad():
            for blk in model.blocks:
                blk.ls1.gamma.fill_(1.0)
                blk.ls2.gamma.fill_(1.0)
            model.cls_token.normal_(std=1.0)
            if getattr(model, "reg_token", None) is not None:
                model.reg_token.normal_(std=1.0)
            model.pos_embed.normal_(std=0.5)
    return model


def run_model_checks(name: str, pretrained: bool) -> None:
    print(f"\n=== {name}  ({'pretrained' if pretrained else 'random weights'}) ===")
    model = build(name, pretrained)
    ic = Interchange(model)
    lay, L = ic.layout, ic.L
    data = synthetic_fbx(F=6, B=4, seed=1)
    n = 6
    p_fg = data.pairs_delta_fg(n, seed=2)          # same background, different animal
    p_bg = data.pairs_delta_bg(n, seed=3)          # same animal, different background
    xr, xd = data.images(p_fg["f_rec"], p_fg["b_rec"]), data.images(p_fg["f_don"], p_fg["b_don"])
    all_mask = torch.ones(n, lay.n_tokens, dtype=torch.bool)
    reg_mask = token_mask(lay, n, reg=True)
    cls_mask = token_mask(lay, n, cls=True)
    mid = L // 2

    with torch.no_grad():
        plain_r = model.forward_features(xr)
        plain_d = model.forward_features(xd)

    # 1. No plan reproduces the plain forward pass, and stacking donors changes nothing.
    out = ic.run(xr, xd, plan=None)
    check("no plan equals plain forward", maxdiff(out["rec"], plain_r) < ATOL and maxdiff(out["don"], plain_d) < ATOL)

    # 2. A donor identical to the recipient is a no-op at every site, for every group.
    worst = 0.0
    for site in (0, mid, L):
        for m in (all_mask, cls_mask, reg_mask):
            worst = max(worst, maxdiff(ic.run(xr, xr, single_site(site, m))["rec"], plain_r))
    check("identical donor is a no-op", worst < ATOL, f"max diff {worst:.2e}")

    # 3. Swapping every token at any site turns the recipient into the donor.
    worst = max(maxdiff(ic.run(xr, xd, single_site(s, all_mask))["rec"], plain_d) for s in (0, mid, L))
    check("full swap reproduces the donor", worst < ATOL, f"max diff {worst:.2e}")

    # 4. The swap must actually do something in the middle of the network.
    moved = maxdiff(ic.cls(ic.run(xr, xd, single_site(mid, token_mask(lay, n, patches=torch.ones(lay.n_patches, dtype=torch.bool))))["rec"]), ic.cls(plain_r))
    check("patch swap at mid depth changes the output", moved > 1e-4, f"relative diff {moved:.2e}")

    if lay.n_reg > 0:
        # 5. Registers are image-independent learned vectors when they enter block 0.
        d0 = maxdiff(ic.run(xr, xd, single_site(0, reg_mask))["rec"], plain_r)
        check("register swap at site 0 is a no-op", d0 < ATOL, f"max diff {d0:.2e}")

        # 6. Registers are discarded after the last block, so editing them there cannot reach CLS.
        dL = maxdiff(ic.cls(ic.run(xr, xd, single_site(L, reg_mask))["rec"]), ic.cls(plain_r))
        check("register swap at site L leaves CLS untouched", dL < ATOL, f"max diff {dL:.2e}")

        # 7. Clamping from site 0 equals clamping from site 1 (follows from check 5).
        a = ic.run(xr, xd, clamp(range(0, L + 1), reg_mask))["rec"]
        b = ic.run(xr, xd, clamp(range(1, L + 1), reg_mask))["rec"]
        check("clamp from 0 equals clamp from 1 for registers", maxdiff(a, b) < ATOL)

        # 8. Clamping registers to the recipient's own recorded trajectory is a no-op.
        traj = ic.collect(xr)
        vals = {s: traj[s] for s in range(L + 1)}
        own = ic.run(xr, None, clamp(range(L + 1), reg_mask, source="value", values=vals))["rec"]
        check("clamp to own trajectory is a no-op", maxdiff(own, plain_r) < ATOL, f"max diff {maxdiff(own, plain_r):.2e}")

        # 8b. Register subsets add up to the whole group: swapping registers 0 and 1, then 2 and 3,
        #     at one site is the same edit as swapping all four.
        halves = merge_plans(single_site(mid, token_mask(lay, n, reg=[0, 1])), single_site(mid, token_mask(lay, n, reg=[2, 3])))
        d_sub = maxdiff(ic.run(xr, xd, halves)["rec"], ic.run(xr, xd, single_site(mid, reg_mask))["rec"])
        one = token_mask(lay, n, reg=[2])
        check("register subsets add up to the whole group", d_sub < ATOL and int(one.sum()) == n and bool(one[:, lay.reg_indices[2]].all()),
              f"max diff {d_sub:.2e}")

        # 9. A mid-depth register swap must show up somewhere at the output.
        swapped = ic.run(xr, xd, single_site(mid, reg_mask))["rec"]
        if not pretrained:
            # In a random model with real mixing, CLS itself moves.
            dm = maxdiff(ic.cls(swapped), ic.cls(plain_r))
            check("register swap at mid depth changes the output (random model)", dm > 1e-5, f"relative diff {dm:.2e}")
        else:
            # With trained weights CLS may ignore what the registers hold. That is the
            # hypothesis under test, so it cannot be a check. The final registers themselves
            # must have changed, which shows the swap was really applied.
            dr = maxdiff(ic.reg_tokens(swapped), ic.reg_tokens(plain_r))
            check("register swap at mid depth changes the final registers", dr > 1e-3, f"relative diff {dr:.2e}")

    # 10. CLS swapped after the last block gives exactly the donor's CLS.
    dc = maxdiff(ic.cls(ic.run(xr, xd, single_site(L, cls_mask))["rec"]), ic.cls(plain_d))
    check("CLS swap at site L reproduces donor CLS", dc < ATOL, f"max diff {dc:.2e}")

    # 11. Pixel-identical positions carry identical tokens at site 0.
    common = data.common_bg(p_fg["f_rec"], p_fg["f_don"])
    check("pairs share enough pure-background patches", bool((common.sum(1) >= 8).all()), f"min {int(common.sum(1).min())} patches")
    d_bg = maxdiff(ic.run(xr, xd, single_site(0, token_mask(lay, n, patches=common)))["rec"], plain_r)
    check("shared-background swap at site 0 is a no-op", d_bg < ATOL, f"max diff {d_bg:.2e}")
    xr2, xd2 = data.images(p_bg["f_rec"], p_bg["b_rec"]), data.images(p_bg["f_don"], p_bg["b_don"])
    interior = data.shared_fg(p_bg["f_rec"])
    with torch.no_grad():
        plain_r2 = model.forward_features(xr2)
    d_fg = maxdiff(ic.run(xr2, xd2, single_site(0, token_mask(lay, n, patches=interior)))["rec"], plain_r2)
    check("shared-foreground swap at site 0 is a no-op", d_fg < ATOL, f"max diff {d_fg:.2e}  ({int(interior.sum(1).min())}+ patches)")

    # 12. A pair's result does not depend on what else is in the batch.
    plan_one = lambda k: single_site(mid, cls_mask[:k])
    batched = ic.run(xr, xd, plan_one(n))["rec"]
    solo = torch.cat([ic.run(xr[i:i + 1], xd[i:i + 1], plan_one(1))["rec"] for i in range(n)])
    check("results are independent of batch composition", maxdiff(batched, solo) < BATCH_TOL, f"max diff {maxdiff(batched, solo):.2e}")

    # 13. Zero and noise sources run, and noise is reproducible.
    z = ic.run(xr, None, single_site(mid, cls_mask, source="zero"))["rec"]
    mu, sd = torch.zeros(1, lay.n_tokens, model.embed_dim), torch.ones(1, lay.n_tokens, model.embed_dim)
    n1 = ic.run(xr, None, single_site(mid, cls_mask, source="noise", mean=mu, std=sd, seed=7))["rec"]
    n2 = ic.run(xr, None, single_site(mid, cls_mask, source="noise", mean=mu, std=sd, seed=7))["rec"]
    check("zero and noise sources run; noise is seeded", torch.isfinite(z).all().item() and maxdiff(n1, n2) == 0.0)

    # 16. The fast route used by the sweeps: record the clean streams once, then continue
    #     from the recipients' stream at a site instead of running the whole model again.
    #     It must give what the full run gives, for every kind of plan. The tolerance is the
    #     strict one: starting the clamp one site late moves a random model by about 7e-5.
    streams_r, tokens_r = ic.collect(xr, return_tokens=True)
    streams_d = ic.collect(xd)
    check("collect returns the final tokens of a plain forward", maxdiff(tokens_r, plain_r) < ATOL, f"max diff {maxdiff(tokens_r, plain_r):.2e}")
    masks = [cls_mask, token_mask(lay, n, patches=common), token_mask(lay, n, patches=~common)] + ([reg_mask] if lay.n_reg else [])
    worst_single = worst_clamp = 0.0
    for s in sorted({0, 1, mid, L - 1, L}):
        for m in masks:
            plan = single_site(s, m)
            worst_single = max(worst_single, maxdiff(ic.run_from(s, streams_r[s], plan, streams_d), ic.run(xr, xd, plan)["rec"]))
            if s < L:
                plan = clamp(range(s, L), m)
                worst_clamp = max(worst_clamp, maxdiff(ic.run_from(s, streams_r[s], plan, streams_d), ic.run(xr, xd, plan)["rec"]))
    check("continuing from a recorded stream equals the full run (single site)", worst_single < ATOL, f"max diff {worst_single:.2e}")
    check("continuing from a recorded stream equals the full run (clamped)", worst_clamp < ATOL, f"max diff {worst_clamp:.2e}")
    other = [single_site(mid, cls_mask, source="zero"),
             clamp(range(mid, L), cls_mask, source="value", values=streams_d),
             single_site(mid, cls_mask, source="noise", mean=mu, std=sd, seed=7)]
    worst = max(maxdiff(ic.run_from(mid, streams_r[mid], p), ic.run(xr, None, p)["rec"]) for p in other)
    check("continuing from a recorded stream equals the full run (zero, value, noise)", worst < ATOL, f"max diff {worst:.2e}")
    refused = 0
    for bad in (lambda: ic.run_from(mid, streams_r[mid], single_site(mid - 1, cls_mask), streams_d),     # touches an earlier site
                lambda: ic.run_from(mid, streams_r[mid], single_site(mid, cls_mask))):                   # donor stream missing
        try:
            bad()
        except ValueError:
            refused += 1
    check("the fast route refuses a plan it cannot honor", refused == 2)

    # 14. Attention read-out: group contributions plus bias equal the true attention update.
    streams = ic.collect(xr, sites=[mid])
    h = streams[mid]
    blk = ic.blocks[mid]
    groups = {
        "cls": token_mask(lay, 1, cls=True)[0],
        "patch": token_mask(lay, 1, patches=torch.ones(lay.n_patches, dtype=torch.bool))[0],
    }
    if lay.n_reg > 0:
        groups["reg"] = token_mask(lay, 1, reg=True)[0]
    parts = attention_readout(blk, h, groups)
    with torch.no_grad():
        true_update = blk.ls1(blk.attn(blk.norm1(h)))
    recon = sum(parts[k]["contrib"] for k in groups) + parts["_bias"]["contrib"]
    check("attention read-out sums to the true update", maxdiff(recon, true_update) < 1e-4, f"max diff {maxdiff(recon, true_update):.2e}")
    mass = sum(parts[k]["mass"] for k in groups)
    check("attention mass over groups sums to 1", maxdiff(mass, torch.ones_like(mass)) < 1e-5)

    # 15. Value-path override: replacing a contribution with itself is a no-op, in all three forms.
    if lay.n_reg > 0:
        src, rd = groups["reg"], groups["cls"]
        own_contrib = attention_readout(blk, h, {"reg": src}, readers=rd)["reg"]["contrib"]
        with ValuePathOverride(blk, src, rd, mode="replace", value=own_contrib):
            with torch.no_grad():
                o1 = model.forward_features(xr)
        check("value-path replace with own contribution is a no-op", maxdiff(o1, plain_r) < 1e-4, f"max diff {maxdiff(o1, plain_r):.2e}")
        with ValuePathOverride(blk, src, rd, mode="donor", n_rec=n):
            with torch.no_grad():
                o2 = model.forward_features(torch.cat([xr, xr]))
        check("value-path donor mode with identical donor is a no-op", maxdiff(o2[:n], plain_r) < 1e-4)
        with ValuePathOverride(blk, src, rd, mode="donor", n_rec=n):
            with torch.no_grad():
                o3 = model.forward_features(torch.cat([xr, xd]))
        check("value-path donor mode leaves donor rows clean", maxdiff(o3[n:], plain_d) < 1e-4)
        with ValuePathOverride(blk, src, rd, mode="zero"):
            with torch.no_grad():
                o4 = model.forward_features(xr)
        with ValuePathOverride(blk, src, rd, mode="renorm"):
            with torch.no_grad():
                o5 = model.forward_features(xr)
        changed = maxdiff(ic.cls(o4), ic.cls(plain_r)) > 0 and maxdiff(ic.cls(o5), ic.cls(plain_r)) > 0
        check("value-path zero and renorm modes run and change CLS", changed and torch.isfinite(o5).all().item())
        check("override restores the original block", blk.forward.__func__ is type(blk).forward)


def run_metric_checks() -> None:
    print("\n=== metrics and statistics ===")
    g = torch.Generator().manual_seed(0)
    zr, zd = torch.randn(32, 64, generator=g), torch.randn(32, 64, generator=g)
    full = transmitted_fraction(zd, zr, zd)
    none = transmitted_fraction(zr, zr, zd)
    half = transmitted_fraction(0.5 * (zr + zd), zr, zd)
    check("TF is 1 at the donor, 0 at the recipient, 0.5 halfway",
          abs(float(full["tf"].mean()) - 1) < 1e-5 and float(none["tf"].abs().max()) < 1e-6 and abs(float(half["tf"].mean()) - 0.5) < 1e-5)
    check("off-axis is 0 on the recipient-donor line", float(half["off"].max()) < 1e-4)
    ortho = torch.randn(32, 64, generator=g)
    d = zd - zr
    ortho = ortho - (ortho * d).sum(-1, keepdim=True) / (d * d).sum(-1, keepdim=True) * d
    moved = transmitted_fraction(zr + ortho, zr, zd)
    check("a purely off-axis move has TF 0 and positive off-axis", float(moved["tf"].abs().max()) < 1e-4 and float(moved["off"].min()) > 0)

    # Variance components recover planted values.
    rng = np.random.default_rng(0)
    F_, B_, D = 60, 40, 32
    s_fg, s_bg, s_int, mu_norm2 = 2.0, 0.5, 1.0, 50.0
    mu = rng.normal(size=D); mu *= np.sqrt(mu_norm2) / np.linalg.norm(mu)
    V = (mu + rng.normal(size=(F_, 1, D)) * np.sqrt(s_fg / D) + rng.normal(size=(1, B_, D)) * np.sqrt(s_bg / D)
         + rng.normal(size=(F_, B_, D)) * np.sqrt(s_int / D))
    vc = variance_components(V)
    ok = abs(vc["var_fg"] - s_fg) < 0.25 and abs(vc["var_bg"] - s_bg) < 0.12 and abs(vc["var_int"] - s_int) < 0.05
    truth = mu_norm2 / (mu_norm2 + s_fg + s_bg + s_int)
    check("variance components recover planted values", ok and abs(vc["const_frac"] - truth) < 0.02,
          f"fg {vc['var_fg']:.2f}/2.00  bg {vc['var_bg']:.2f}/0.50  int {vc['var_int']:.2f}/1.00  const {vc['const_frac']:.3f}/{truth:.3f}")
    V0 = mu + rng.normal(size=(F_, B_, D)) * np.sqrt(s_int / D)
    vc0 = variance_components(V0)
    check("pure-noise grid gives near-zero fg and bg shares", vc0["fg"] < 0.02 and vc0["bg"] < 0.02, f"fg {vc0['fg']:.3f} bg {vc0['bg']:.3f}")

    # Bootstrap interval behaves: covers a planted mean, and widens when clusters matter.
    n = 800
    fg = rng.integers(0, 40, n); bg = rng.integers(0, 12, n)
    eff_f, eff_b = rng.normal(0, 0.05, 40), rng.normal(0, 0.05, 12)
    y = 0.10 + eff_f[fg] + eff_b[bg] + rng.normal(0, 0.05, n)
    ci = pigeonhole_bootstrap(y, np.ones(n), [("fg", fg), ("bg", bg)], n_boot=500, seed=1)
    naive_se = y.std(ddof=1) / np.sqrt(n)
    check("pigeonhole bootstrap covers the planted mean and is wider than the naive SE",
          ci["lo"] < 0.10 < ci["hi"] and ci["se"] > 2 * naive_se, f"CI [{ci['lo']:.3f}, {ci['hi']:.3f}]  se {ci['se']:.4f} vs naive {naive_se:.4f}")
    check("equivalence verdicts", equivalence(-0.01, 0.01, 0.02) == "negligible" and equivalence(0.06, 0.09, 0.05) == "present"
          and equivalence(0.01, 0.04, 0.02) == "inconclusive"
          and equivalence(0.06, 0.09, 0.02, used=0.05) == "used" and equivalence(0.03, 0.04, 0.02, used=0.05) == "present"
          and equivalence(0.03, 0.07, 0.02, used=0.05) == "present" and equivalence(-0.01, 0.01, 0.02, used=0.05) == "negligible")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", action="store_true", help="use real DINOv2 weights (needs a download)")
    ap.add_argument("--models", nargs="*", default=["vit_small_patch14_reg4_dinov2", "vit_small_patch14_dinov2"])
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.pretrained:
        # Trained activations are larger and less uniform than random ones, so allow a little
        # more float32 round-off. A misplaced hook or mask gives errors near 1e-2 or above.
        ATOL = 1e-4
    for name in args.models:
        run_model_checks(name, args.pretrained)
    run_metric_checks()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
