"""What the class token reads from each register: how constant it is and how large its image-specific part is.

pilot.py splits the attention update of the class token into what comes from the four registers
together and what comes from the patches. This script splits it further, one register at a time.
What the class token reads from a register is the attention it pays to that register times the
register's value, after LayerNorm, the value and output projections and LayerScale. It is what
actually arrives, so it does not depend on the scale of the register in the residual stream.

For every chosen block, over the full grid of animals and plates, and for each source (every
register, the four registers together, the patches, the class token itself):
    const         the share of the mean squared norm of the read that is the same in every image
    animal, scene, inter   what the image-specific part of the read follows
    rms_norm      the root mean square norm of the read
    rms_specific  the root mean square norm of its image-specific part
    mass          the attention the class token pays to that source, averaged over heads and images
Nothing is intervened on.

Typical use
    python reads.py --out runs/reads_S_reg
    python reads.py --model vit_large_patch14_reg4_dinov2.lvd142m --site-step 2 --out runs/reads_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg, --drop-fg and --site-step as for pilot.py.

Outputs: reads_results.json.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python reads.py --synthetic --out ./reads_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import timm
import torch

from baseline import batched
from fbx import load_test_set, synthetic_fbx
from normalized import describe
from regpatch import Interchange, attention_readout
from runinfo import run_info


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/reads")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--site-step", type=int, default=1, help="the step between start sites in pilot.py (1 for ViT-S and ViT-B, 2 for ViT-L, 4 for ViT-g)")
    ap.add_argument("--blocks", type=int, nargs="*", default=None, help="blocks to measure (default: every --site-step th block and the last four)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


def source_groups(lay) -> Dict[str, torch.Tensor]:
    """One mask of source tokens per register, one for the patches and one for the class token. Together they cover every token once."""
    groups: Dict[str, torch.Tensor] = {}
    for i, t in enumerate(lay.reg_indices):
        m = torch.zeros(lay.n_tokens, dtype=torch.bool); m[t] = True
        groups[f"reg{i}"] = m
    m = torch.zeros(lay.n_tokens, dtype=torch.bool); m[lay.patch_start:] = True
    groups["patches"] = m
    m = torch.zeros(lay.n_tokens, dtype=torch.bool); m[lay.cls_index] = True
    groups["cls"] = m
    return groups


def class_token_reads(block: torch.nn.Module, h: torch.Tensor, lay, groups: Dict[str, torch.Tensor]):
    """What the class token reads from each source in one block: ({name: (B, D)}, {name: (B,)} attention mass)."""
    reader = torch.zeros(lay.n_tokens, dtype=torch.bool); reader[lay.cls_index] = True
    parts = attention_readout(block, h, groups, readers=reader)
    return ({n: parts[n]["contrib"][:, 0].float() for n in groups}, {n: parts[n]["mass"][:, :, 0].float().mean(1) for n in groups})


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}
    t_start = time.time()

    # ------------------------------------------------------------------ data and model
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        args.batch = min(args.batch, 8)
    else:
        data, _ = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid)}
    untrained = args.synthetic or args.random_weights
    name = args.model.split(".")[0] if untrained else args.model
    model = timm.create_model(name, pretrained=not untrained, img_size=224, num_classes=0).eval().to(device)
    if untrained:
        for blk in model.blocks:
            blk.ls1.gamma.fill_(1.0); blk.ls2.gamma.fill_(1.0)
        if getattr(model, "reg_token", None) is not None:
            model.reg_token.normal_(std=1.0)
    ic = Interchange(model)
    lay, L, D = ic.layout, ic.L, model.embed_dim
    assert lay.n_reg > 0, "this script is for a model with registers"
    blocks = sorted(set(args.blocks)) if args.blocks else sorted(set(range(0, L, args.site_step)) | set(range(max(0, L - 4), L)))
    assert all(0 <= b < L for b in blocks)
    groups = source_groups(lay)
    names = list(groups) + ["registers"]                              # 'registers' = the four together, as in pilot.py
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; device {device}")
    print(f"reads of the class token from {names} in blocks {blocks}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "measured_blocks": blocks}

    # ------------------------------------------------------------------ one clean pass over the grid
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)                             # image i shows animal i // B on plate i % B
    kept = {b: {n: torch.zeros(len(ff), D) for n in names} for b in blocks}
    mass = {b: {n: torch.zeros(len(ff)) for n in names} for b in blocks}
    for sl in batched(len(ff), args.batch):
        streams = ic.collect(data.images(ff[sl], bb[sl]), blocks)
        for b in blocks:
            reads, weights = class_token_reads(model.blocks[b], streams[b], lay, groups)
            reads["registers"] = sum(reads[f"reg{i}"] for i in range(lay.n_reg))
            weights["registers"] = sum(weights[f"reg{i}"] for i in range(lay.n_reg))
            for n in names:
                kept[b][n][sl] = reads[n].cpu(); mass[b][n][sl] = weights[n].cpu()
        streams = None

    # ------------------------------------------------------------------ the measures
    out: Dict[str, List[Dict]] = {n: [] for n in names}
    for b in blocks:
        for n in names:
            V = kept[b][n].double().numpy().reshape(data.F, data.B, D)
            out[n].append({"block": b, "mass": float(mass[b][n].mean()), **describe(V)})
    R["reads"] = out
    R["finished"], R["minutes"] = "all", (time.time() - t_start) / 60
    with open(os.path.join(args.out, "reads_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)

    print("\nWHAT THE CLASS TOKEN READS, last four blocks:  constant share / size of the image-specific part / attention")
    for b in blocks[-4:]:
        row = "   ".join(f"{n} {m['const']:.3f} / {m['rms_specific']:.2f} / {m['mass']:.2f}" for n in names for m in out[n] if m["block"] == b)
        print(f"  block {b}: {row}")
    print(f"\nwrote {os.path.join(args.out, 'reads_results.json')}  ({R['minutes']:.1f} minutes)")


if __name__ == "__main__":
    main()
