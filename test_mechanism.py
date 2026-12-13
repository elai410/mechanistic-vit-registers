"""Checks for mechanism.py: edits of the register term that CLS receives through attention.

Run:   python test_mechanism.py        (random weights, no downloads, under a minute on CPU)

Each check is an equality that must hold for any weights. A wrong mask, a wrong block or an
edit that leaks into other tokens breaks at least one of them.
"""

from __future__ import annotations

import sys

import torch

from mechanism import OPERATIONS, group_masks, last_blocks, mean_register_terms, movement, register_terms, run_edited
from regpatch import Interchange, attention_readout
from test_sanity import build, maxdiff

RESULTS = []
TOL = 2e-5


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    L, lay = ic.L, ic.layout
    g = torch.Generator().manual_seed(0)
    xr, xd = torch.randn(3, 3, 224, 224, generator=g), torch.randn(3, 3, 224, 224, generator=g)
    x = torch.cat([xr, xd])
    clean = model.forward_features(x)
    src, rd = group_masks(ic)

    check("the last k blocks: 1, 2, 4, all, and more than there are", last_blocks(12, 1) == [11] and last_blocks(12, 2) == [10, 11]
          and last_blocks(12, 4) == [8, 9, 10, 11] and last_blocks(12, 0) == list(range(12)) and last_blocks(12, 40) == list(range(12)))
    check("the source is the four registers and the reader is CLS", src.nonzero().squeeze(-1).tolist() == lay.reg_indices and rd.nonzero().squeeze(-1).tolist() == [lay.cls_index])

    # ------------------------------------------------------------------ the register term
    terms = register_terms(ic, x)
    streams = ic.collect(x, range(L))
    direct = attention_readout(ic.blocks[5], streams[5].float(), {"reg": src, "rest": ~src}, readers=rd)
    check("the register term is the registers' part of the attention update to CLS", maxdiff(terms[5], direct["reg"]["contrib"]) < TOL and terms[5].shape == (6, 1, model.embed_dim))
    blk = ic.blocks[5]
    true_update = blk.ls1(blk.attn(blk.norm1(streams[5])))[:, [lay.cls_index]]
    total = direct["reg"]["contrib"] + direct["rest"]["contrib"] + direct["_bias"]["contrib"]
    check("register term plus the rest plus the bias is the block's whole attention update to CLS", maxdiff(total, true_update) < 1e-4, f"max diff {maxdiff(total, true_update):.1e}")
    means = mean_register_terms(ic, [xr, xd])
    worst = max(maxdiff(means[l], terms[l].mean(0, keepdim=True)) for l in range(L))
    check("the mean term over batches equals the mean over all images", worst < TOL and means[0].shape == (1, 1, model.embed_dim), f"max diff {worst:.1e}")

    # ------------------------------------------------------------------ edits that must change nothing
    own = run_edited(ic, x, "value", range(L), n_rec=6, values=terms)
    check("replacing the term by the image's own term, in every block, changes nothing", maxdiff(own, clean) < 1e-4, f"max diff {maxdiff(own, clean):.1e}")
    twin = run_edited(ic, torch.cat([xr, xr]), "donor", range(L), n_rec=3)
    check("a donor identical to the recipient changes nothing", maxdiff(twin[:3], clean[:3]) < 1e-4, f"max diff {maxdiff(twin[:3], clean[:3]):.1e}")
    same_img = xr[:1].expand(4, -1, -1, -1)
    m1 = mean_register_terms(ic, [same_img])
    flat = run_edited(ic, same_img, "mean", range(L), n_rec=4, means=m1)
    check("the mean of identical images is each image's own term, so the edit changes nothing", maxdiff(flat, model.forward_features(same_img)) < 1e-4)

    # ------------------------------------------------------------------ edits that must change something, and only where they should
    for op in OPERATIONS:
        out = run_edited(ic, x, op, last_blocks(L, 1), n_rec=3, means=means)
        d_cls = float((out[:3, lay.cls_index] - clean[:3, lay.cls_index]).abs().max())
        d_rest = float((out[:3, 1:] - clean[:3, 1:]).abs().max())
        check(f"{op}, last block: CLS changes and no other token does", d_cls > 1e-4 and d_rest < 1e-5, f"CLS {d_cls:.1e}, others {d_rest:.1e}")
        check(f"{op}, last block: the donors stay clean", maxdiff(out[3:], clean[3:]) < TOL)
        out_all = run_edited(ic, x, op, range(L), n_rec=3, means=means)
        d_all = float((out_all[:3, lay.cls_index] - clean[:3, lay.cls_index]).abs().max())
        check(f"{op}, all blocks: a larger edit than the last block alone, donors clean", d_all > d_cls and maxdiff(out_all[3:], clean[3:]) < TOL, f"CLS {d_all:.1e}")
    again = model.forward_features(x)
    check("after the edits the model is itself again", maxdiff(again, clean) == 0.0)
    z2 = run_edited(ic, x, "zero", [L - 2, L - 1], n_rec=3)
    z1 = run_edited(ic, x, "zero", [L - 1], n_rec=3)
    check("editing two blocks differs from editing one", maxdiff(z2[:3], z1[:3]) > 1e-4)
    zr = run_edited(ic, x, "zero", [L - 1], n_rec=3)[:3, lay.cls_index]
    rn = run_edited(ic, x, "renorm", [L - 1], n_rec=3)[:3, lay.cls_index]
    check("dropping the term and forbidding the attention are different edits", float((zr - rn).abs().max()) > 1e-5)

    # ------------------------------------------------------------------ the movement read-out
    a, b = torch.randn(5, 16, generator=g), torch.randn(5, 16, generator=g)
    m = movement(a + 0.3 * (b - a), a, b)
    rel = float((m["moved2"].sum() / m["dist2"].sum()).sqrt())
    check("a move of 0.3 toward the donor: moved 0.3, toward donor 0.3, off-axis 0",
          abs(rel - 0.3) < 1e-5 and abs(float(m["num"].sum() / m["den"].sum()) - 0.3) < 1e-5 and float(m["off"].max()) < 1e-5)
    d = b - a
    side = torch.randn(5, 16, generator=g)
    side = side - (side * d).sum(-1, keepdim=True) / (d * d).sum(-1, keepdim=True) * d       # orthogonal to the pair axis
    side = side / side.norm(dim=-1, keepdim=True) * d.norm(dim=-1, keepdim=True) * 0.5
    m = movement(a + side, a, b)
    check("a move of half the pair distance across the axis: moved 0.5, toward donor 0, off-axis 0.5",
          abs(float((m["moved2"].sum() / m["dist2"].sum()).sqrt()) - 0.5) < 1e-5 and abs(float(m["num"].sum() / m["den"].sum())) < 1e-5 and float((m["off"] - 0.5).abs().max()) < 1e-5)
    check("no move: cosine 1 and nothing else", float((movement(a, a, b)["cosine"] - 1).abs().max()) < 1e-6 and float(movement(a, a, b)["moved2"].max()) == 0.0)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
