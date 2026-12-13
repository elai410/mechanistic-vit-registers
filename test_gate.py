"""Checks for gate.py and for the gated register reads in regpatch.py.

Run:   python test_gate.py        (random weights, no downloads, about a minute on CPU)
"""

from __future__ import annotations

import sys
from contextlib import ExitStack

import torch

from gate import random_sets, reader_mask, relative_error, train_gates
from regpatch import GatedReads, Interchange, ValuePathOverride, token_mask
from test_sanity import build, maxdiff

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    L, lay = ic.L, ic.layout
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 3, 224, 224, generator=g)
    clean = model.forward_features(x)
    cls_m, reg_m = token_mask(lay, 1, cls=True)[0], token_mask(lay, 1, reg=True)[0]

    # ------------------------------------------------------------------ readers
    both = reader_mask(ic, "cls+patches")
    check("readers: CLS alone, or CLS and every patch token; never a register",
          torch.equal(reader_mask(ic, "cls"), cls_m) and int(both.sum()) == 1 + lay.n_patches and not (both & reg_m).any())

    # ------------------------------------------------------------------ gated reads against known operations
    with GatedReads(ic, torch.ones(L, lay.n_reg), cls_m):
        opened = model.forward_features(x)
    check("every gate open: the model is unchanged", maxdiff(opened, clean) < 2e-5, f"max diff {maxdiff(opened, clean):.1e}")
    with GatedReads(ic, torch.zeros(L, lay.n_reg), cls_m):
        closed = model.forward_features(x)
    with ExitStack() as stack:
        for l in range(L):
            stack.enter_context(ValuePathOverride(ic.blocks[l], reg_m, cls_m, mode="zero"))
        zeroed = model.forward_features(x)
    check("every gate closed, CLS reading: the same as dropping the register term in every block", maxdiff(closed, zeroed) < 2e-5 and maxdiff(closed, clean) > 1e-5,
          f"max diff {maxdiff(closed, zeroed):.1e}")
    one = torch.ones(L, lay.n_reg); one[L - 1] = 0.0
    with GatedReads(ic, one, cls_m):
        last = model.forward_features(x)
    with ValuePathOverride(ic.blocks[L - 1], reg_m, cls_m, mode="zero"):
        last_ref = model.forward_features(x)
    check("closing the last block's gates only: the same as dropping the term in the last block", maxdiff(last, last_ref) < 2e-5)
    d_other = float((last[:, 1:] - clean[:, 1:]).abs().max())
    check("that edit changes CLS and no other token", float((last[:, 0] - clean[:, 0]).abs().max()) > 1e-5 and d_other < 1e-5)
    single = torch.ones(L, lay.n_reg); single[4, 2] = 0.0
    with GatedReads(ic, single, cls_m):
        s1 = model.forward_features(x)
    src = torch.zeros(lay.n_tokens, dtype=torch.bool); src[lay.reg_indices[2]] = True
    with ValuePathOverride(ic.blocks[4], src, cls_m, mode="zero"):
        s1_ref = model.forward_features(x)
    check("one closed gate removes the read of exactly that register in exactly that block", maxdiff(s1, s1_ref) < 2e-5 and maxdiff(s1, clean) > 1e-7)
    with GatedReads(ic, torch.zeros(L, lay.n_reg), both):
        wide = model.forward_features(x)
    check("gating the patch tokens' reads as well changes the patch tokens much more",
          float((wide[:, lay.patch_start:] - clean[:, lay.patch_start:]).abs().max()) > 20 * float((closed[:, lay.patch_start:] - clean[:, lay.patch_start:]).abs().max()))
    check("after the gates the model is itself again", maxdiff(model.forward_features(x), clean) == 0.0)

    # ------------------------------------------------------------------ gradients (double precision, against finite differences)
    m64 = build("vit_small_patch14_reg4_dinov2", pretrained=False).double()
    ic64 = Interchange(m64)
    x64 = x[:2].double()
    target = m64.forward_features(x64)[:, 0]

    def loss_at(gates):
        with GatedReads(ic64, gates, cls_m):
            return relative_error(m64.forward_features(x64)[:, 0], target).sum()

    base = torch.full((L, lay.n_reg), 0.6, dtype=torch.float64)
    with torch.enable_grad():
        gg = base.clone().requires_grad_(True)
        loss_at(gg).backward()
    worst = 0.0
    for (l, r) in ((0, 0), (5, 2), (L - 1, 3)):
        up, dn = base.clone(), base.clone()
        up[l, r] += 1e-5; dn[l, r] -= 1e-5
        fd = float((loss_at(up) - loss_at(dn)) / 2e-5)
        worst = max(worst, abs(fd - float(gg.grad[l, r])) / max(abs(fd), 1e-12))
    check("the gradient with respect to a gate matches a finite difference", worst < 1e-4 and bool((gg.grad.abs() > 0).all()), f"largest relative gap {worst:.1e}")

    # ------------------------------------------------------------------ small pieces
    z = torch.randn(4, 8, generator=g)
    check("relative error: zero for the clean vector, 1 for the zero vector, 0.25 at half the distance to zero",
          float(relative_error(z, z).max()) == 0.0 and float((relative_error(torch.zeros_like(z), z) - 1).abs().max()) < 1e-6
          and float((relative_error(0.5 * z, z) - 0.25).abs().max()) < 1e-6)
    sets = random_sets((L, lay.n_reg), 7, 4, seed=1)
    again = random_sets((L, lay.n_reg), 7, 4, seed=1)
    check("random gate sets have the requested number of open gates, differ from each other, and repeat for a seed",
          all(int(m.sum()) == 7 and m.shape == (L, lay.n_reg) for m in sets) and not torch.equal(sets[0], sets[1]) and all(torch.equal(a, b) for a, b in zip(sets, again)))

    # ------------------------------------------------------------------ training moves the gates the right way
    xs = [torch.randn(2, 3, 224, 224, generator=g) for _ in range(3)]
    before = [p.detach().clone() for p in model.parameters()]
    free = train_gates(ic, lambda: iter(xs), cls_m, lam=0.0, epochs=1, lr=0.1, init=1.0, device="cpu")
    taxed = train_gates(ic, lambda: iter(xs), cls_m, lam=10.0, epochs=1, lr=0.1, init=1.0, device="cpu")
    start = float(torch.sigmoid(torch.tensor(1.0)))
    check("without a penalty the gates open further; with a heavy penalty they close", float(free["gates"].mean()) > start > float(taxed["gates"].mean()),
          f"start {start:.3f}, no penalty {float(free['gates'].mean()):.3f}, heavy penalty {float(taxed['gates'].mean()):.3f}")
    check("without a penalty the error to keep falls", free["history"][-1]["keep"] < free["history"][0]["keep"] and len(free["history"]) == 3)
    check("training leaves the model's weights untouched", all(torch.equal(a, b) for a, b in zip(before, model.parameters())))
    torch.set_grad_enabled(False)
    check("after training the model is itself again", maxdiff(model.forward_features(x), clean) == 0.0)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
