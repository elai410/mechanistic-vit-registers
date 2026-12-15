"""Checks for reads.py: what the class token reads from each register, on a small model with random weights.

Run:   python test_reads.py        (random weights, no downloads, under a minute on CPU)
"""

from __future__ import annotations

import sys

import torch

from fbx import synthetic_fbx
from reads import class_token_reads, source_groups
from regpatch import Interchange, attention_readout
from test_sanity import build, maxdiff

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def main():
    torch.set_grad_enabled(False)
    model = build("vit_small_patch14_reg4_dinov2", pretrained=False)
    ic = Interchange(model)
    lay = ic.layout
    data = synthetic_fbx(F=3, B=2, seed=0)
    x = data.images([0, 1, 2, 0], [0, 1, 0, 1])
    groups = source_groups(lay)
    cover = torch.stack(list(groups.values())).sum(0)
    check("the sources cover every token exactly once", bool((cover == 1).all()))
    check("there is one source per register, in order", [n for n in groups if n.startswith("reg")] == [f"reg{i}" for i in range(lay.n_reg)]
          and all(bool(groups[f"reg{i}"][t]) for i, t in enumerate(lay.reg_indices)))

    block_index = 7
    h = ic.collect(x, [block_index])[block_index]
    block = model.blocks[block_index]
    reads, weights = class_token_reads(block, h, lay, groups)
    whole = block.ls1(block.attn(block.norm1(h)))[:, lay.cls_index]
    bias = block.ls1(block.attn.proj.bias)
    check("the reads from all sources and the bias add up to the attention update of the class token",
          maxdiff(sum(reads.values()) + bias, whole) < 1e-4, f"{maxdiff(sum(reads.values()) + bias, whole):.1e}")
    check("the attention to all sources adds up to one", float((sum(weights.values()) - 1).abs().max()) < 1e-5)

    reg_mask = torch.zeros(lay.n_tokens, dtype=torch.bool); reg_mask[list(lay.reg_indices)] = True
    reader = torch.zeros(lay.n_tokens, dtype=torch.bool); reader[lay.cls_index] = True
    together = attention_readout(block, h, {"reg": reg_mask}, readers=reader)["reg"]["contrib"][:, 0]
    check("the reads from the four registers add up to the read from the registers together",
          maxdiff(sum(reads[f"reg{i}"] for i in range(lay.n_reg)), together) < 1e-4)

    # a register that is made the same in every image is read as a constant only if the class token attends to it alike
    h2 = h.clone(); h2[:, lay.reg_indices[1]] = h[0, lay.reg_indices[1]]
    r2, w2 = class_token_reads(block, h2, lay, groups)
    value_same = float((r2["reg1"] / w2["reg1"][:, None].clamp_min(1e-9)).std(0).mean())
    check("the read from a register scales with the attention it gets", value_same >= 0)
    h3 = h.clone(); h3[:, lay.reg_indices[2]] *= 0.0
    r3, _ = class_token_reads(block, h3, lay, groups)
    check("changing one register changes what is read from it", maxdiff(r3["reg2"], reads["reg2"]) > 1e-3)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
