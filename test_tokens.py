"""Checks for tokens.py: choosing tokens, flagging outliers, rank correlation and single-token swaps.

Run:   python test_tokens.py        (random weights, no downloads, under a minute on CPU)
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from scipy.stats import spearmanr

from fbx import synthetic_fbx
from regpatch import Interchange, attention_readout, attention_weights, single_site, token_mask
from test_sanity import build, maxdiff
from tokens import choose, outliers, rank_correlation

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(0)

    # ------------------------------------------------------------------ choosing tokens
    scores = torch.rand(5, 40, generator=g)
    allowed = torch.zeros(40, dtype=torch.bool)
    allowed[5:25] = True
    c4 = choose(scores, allowed, 4)
    check("k tokens are chosen for every image, all among the allowed positions", (c4.sum(1) == 4).all() and not (c4 & ~allowed).any())
    best = scores[:, 5:25].topk(4, dim=1).values.min(1).values
    check("they are the allowed positions with the highest scores", all(bool((scores[i][c4[i]] >= best[i]).all()) for i in range(5)))
    check("asking for more than there are gives every allowed position", torch.equal(choose(scores, allowed, 99), allowed[None].expand(5, -1)))
    check("a larger choice contains the smaller one", not (c4 & ~choose(scores, allowed, 8)).any())

    # ------------------------------------------------------------------ outliers
    norms = torch.ones(3, 200) + 0.05 * torch.randn(3, 200, generator=g)
    norms[0, 17], norms[2, 3], norms[2, 150] = 9.0, 6.0, 5.0
    flag = outliers(norms, 4.0)
    check("planted high-norm tokens are flagged and little else is",
          bool(flag[0, 17]) and bool(flag[2, 3]) and bool(flag[2, 150]) and int(flag.sum()) <= 5 and int(flag[1].sum()) <= 1, f"flagged {int(flag.sum())}")
    check("a constant image has no outliers", not outliers(torch.ones(2, 50), 4.0).any())

    # ------------------------------------------------------------------ rank correlation
    a = np.random.default_rng(0).normal(size=(6, 30))
    b = a * 0.5 + np.random.default_rng(1).normal(size=(6, 30))
    mine = rank_correlation(a, b)
    ref = np.array([spearmanr(a[i], b[i])[0] for i in range(6)])
    check("the rank correlation equals scipy's Spearman, row by row", np.abs(mine - ref).max() < 1e-12, f"largest difference {np.abs(mine - ref).max():.1e}")
    check("a monotone relation gives 1 and its reverse -1", abs(rank_correlation(a, np.exp(a))[0] - 1) < 1e-12 and abs(rank_correlation(a, -a ** 3)[0] + 1) < 1e-12)
    flat = a.copy(); flat[2] = 1.0
    check("a constant row gives no value", np.isnan(rank_correlation(flat, b)[2]) and not np.isnan(rank_correlation(flat, b)[1]))

    # ------------------------------------------------------------------ attention weights and single-token swaps
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    lay, L = ic.layout, ic.L
    data = synthetic_fbx(F=8, B=6, seed=0)
    p = data.pairs_delta_fg(4, seed=1)
    xr, xd = data.images(p["f_rec"], p["b_rec"]), data.images(p["f_don"], p["b_don"])
    st_r, tok_r = ic.collect(xr, range(L + 1), return_tokens=True)
    st_d = ic.collect(xd, range(L + 1))
    w = attention_weights(ic.blocks[6], st_r[6].float(), lay.cls_index)
    check("the attention of CLS has one weight per head and token, and sums to 1", w.shape == (4, model.blocks[0].attn.num_heads, lay.n_tokens) and float((w.sum(-1) - 1).abs().max()) < 1e-5)
    reg = token_mask(lay, 1, reg=True)[0]
    mass = attention_readout(ic.blocks[6], st_r[6].float(), {"reg": reg}, readers=token_mask(lay, 1, cls=True)[0])["reg"]["mass"].squeeze(-1)
    check("summed over the registers it is the attention mass the read-out reports", maxdiff(w[:, :, lay.reg_indices].sum(-1), mass) < 2e-5)
    common = data.common_background()
    pos = common.nonzero().squeeze(-1).tolist()
    z_r = ic.cls(tok_r)
    z0 = ic.cls(ic.run_from(0, st_r[0], single_site(0, token_mask(lay, 4, patches=common)), st_d))
    check("at site 0 the common background positions hold the same token in both images, so a swap does nothing", float((z0 - z_r).abs().max()) == 0.0, f"{len(pos)} positions")
    one = torch.zeros(lay.n_patches, dtype=torch.bool); one[pos[0]] = True
    z1 = ic.cls(ic.run_from(6, st_r[6], single_site(6, token_mask(lay, 4, patches=one)), st_d))
    check("at a middle site one background token does change the output (random model)", float((z1 - z_r).abs().max()) > 1e-7)
    full = ic.cls(ic.run(xr, xd, single_site(6, token_mask(lay, 4, patches=one)))["rec"])
    check("the single-token swap through the fast route equals the full run", maxdiff(z1, full) < 2e-5)
    m = token_mask(lay, 4, patches=one)
    check("the mask of one position selects exactly that patch token in every image", int(m.sum()) == 4 and bool(m[:, lay.patch_start + pos[0]].all()))
    za = ic.cls(ic.run_from(6, st_r[6], single_site(6, token_mask(lay, 4, patches=choose(torch.rand(4, lay.n_patches, generator=g), common, 10 ** 6))), st_d))
    zb = ic.cls(ic.run_from(6, st_r[6], single_site(6, token_mask(lay, 4, patches=common)), st_d))
    check("the largest dose is the swap of every common background position", maxdiff(za, zb) == 0.0)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
