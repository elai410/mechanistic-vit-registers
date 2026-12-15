"""What a block reads from a token: the constant share before and after LayerNorm.

pilot.py takes the constant share of a token on the residual stream as it is. A block does
not read the stream as it is. It first applies its LayerNorm, whose learned scale can shrink
the few dimensions that hold most of the norm of a high-norm token. A token that is nearly
constant in the stream could therefore vary much more in what a block reads. This script
measures that, without intervening on anything.

For the class token, every register and a few single patch tokens, over the full grid of
animals and plates, at a few sites:
    stream      the two-way decomposition of the token as it is (the numbers of pilot.py)
    normalized  the same after norm1 of the block at that site, which is what its attention reads
    trimmed     the same on the stream with its K largest dimensions (by mean square) set to zero
    top_share   the share of the mean squared norm that those K dimensions hold
    ln_weight   the mean absolute LayerNorm weight on those K dimensions, and on all dimensions
Each decomposition gives the constant share, the split of the image-specific part into animal,
scene and interaction, the root mean square norm of the token and of its image-specific part.

Typical use
    python normalized.py --out runs/normalized_S_reg
    python normalized.py --model vit_large_patch14_reg4_dinov2.lvd142m --site-step 2 --out runs/normalized_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg, --drop-fg and --site-step as for pilot.py.

Outputs: normalized_results.json.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python normalized.py --synthetic --out ./normalized_smoke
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
from regpatch import Interchange
from runinfo import run_info
from stats import variance_components


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/normalized")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--site-step", type=int, default=1, help="the step between start sites in pilot.py (1 for ViT-S and ViT-B, 2 for ViT-L, 4 for ViT-g)")
    ap.add_argument("--sites", type=int, nargs="*", default=None,
                    help="sites to measure (default: the last start site of pilot.py, the input of the last block, and the sites at one half and three quarters of the depth)")
    ap.add_argument("--top", type=int, default=10, help="K: how many of the largest dimensions count as the outlier dimensions")
    ap.add_argument("--patches", type=int, default=4, help="single background positions and single animal positions to include for comparison")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


def describe(V: np.ndarray) -> Dict[str, float]:
    """The two-way decomposition of one token over the grid, V of shape (F, B, D), with its sizes."""
    vc = variance_components(V)
    return {"const": vc["const_frac"], "animal": vc["fg"], "scene": vc["bg"], "inter": vc["inter"],
            "rms_norm": float(np.sqrt(vc["mean_energy"] + vc["var_total"])), "rms_specific": float(np.sqrt(vc["var_total"]))}


def measure(tokens: torch.Tensor, norm: torch.nn.Module, F: int, B: int, top: int, device: str) -> Dict[str, object]:
    """Everything this script reports for one token at one site. tokens is (F * B, D), animal-major."""
    x = tokens.double()
    energy = x.pow(2).mean(0)                                           # mean square per dimension
    k = min(top, x.shape[1] - 1)
    big = energy.topk(k).indices
    trimmed = x.clone(); trimmed[:, big] = 0.0
    normalized = torch.cat([norm(tokens[sl].to(device).float()).double().cpu() for sl in batched(len(tokens), 4096)])
    weight = norm.weight.detach().abs().double().cpu() if getattr(norm, "weight", None) is not None else torch.ones(x.shape[1], dtype=torch.double)
    shape = (F, B, x.shape[1])
    return {"stream": describe(x.numpy().reshape(shape)), "normalized": describe(normalized.numpy().reshape(shape)),
            "trimmed": describe(trimmed.numpy().reshape(shape)), "k": k,
            "top_share": float(energy[big].sum() / energy.sum()), "top1_share": float(energy.max() / energy.sum()),
            "ln_weight_top": float(weight[big].mean()), "ln_weight_all": float(weight.mean())}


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
    starts = list(range(0, L, args.site_step))                         # the start sites of pilot.py that a block reads
    sites = sorted(set(args.sites)) if args.sites else sorted({starts[-1], L - 1, starts[len(starts) // 2], starts[(3 * len(starts)) // 4]})
    assert all(0 <= s <= L - 1 for s in sites), "a site must be the input of a block"

    # single patch positions for comparison: background for every cutout, and the positions most often inside the animal
    common = data.common_background().nonzero().squeeze(-1).tolist()
    bg_pos = [common[i] for i in np.linspace(0, len(common) - 1, min(args.patches, len(common))).round().astype(int)] if common else []
    cover = data.fg_interior.float().mean(0)
    fg_pos = cover.topk(min(args.patches, cover.numel())).indices.tolist()
    names = ["cls"] + [f"reg{i}" for i in range(lay.n_reg)] + [f"bg{p}" for p in bg_pos] + [f"fg{p}" for p in fg_pos]
    index = [lay.cls_index] + list(lay.reg_indices) + [lay.patch_start + p for p in bg_pos] + [lay.patch_start + p for p in fg_pos]
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; device {device}")
    print(f"tokens {names} at sites {sites}; the {args.top} largest dimensions count as outlier dimensions")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "sites": sites}
    R["tokens"] = {"names": names, "background_positions": bg_pos, "animal_positions": fg_pos,
                   "animal_coverage": [float(cover[p]) for p in fg_pos], "grid": [lay.grid_h, lay.grid_w]}

    # ------------------------------------------------------------------ one clean pass over the grid
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)                             # image i shows animal i // B on plate i % B
    kept = {s: torch.zeros(len(ff), len(index), D) for s in sites}
    for sl in batched(len(ff), args.batch):
        streams = ic.collect(data.images(ff[sl], bb[sl]), sites, select=lambda h: h[:, index])
        for s in sites:
            kept[s][sl] = streams[s].float().cpu()

    # ------------------------------------------------------------------ the measures
    out: Dict[str, List[Dict]] = {n: [] for n in names}
    for s in sites:
        norm = model.blocks[s].norm1
        for t, n in enumerate(names):
            out[n].append({"site": s, **measure(kept[s][:, t], norm, data.F, data.B, args.top, device)})
    R["tokens"]["measures"] = out
    R["finished"], R["minutes"] = "all", (time.time() - t_start) / 60
    with open(os.path.join(args.out, "normalized_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)

    print(f"\nCONSTANT SHARE  in the stream | after LayerNorm | in the stream without its {args.top} largest dimensions"
          f"     (top = share of the squared norm in those dimensions; w = LayerNorm weight on them against all)")
    for s in sites:
        print(f"  site {s}")
        for n in names:
            m = next(e for e in out[n] if e["site"] == s)
            print(f"    {n:7s} {m['stream']['const']:.3f} | {m['normalized']['const']:.3f} | {m['trimmed']['const']:.3f}     top {m['top_share']:.3f}   w {m['ln_weight_top']:.2f} / {m['ln_weight_all']:.2f}"
                  f"   image-specific size after LayerNorm {m['normalized']['rms_specific']:.2f} of {m['normalized']['rms_norm']:.2f}")
    print(f"\nwrote {os.path.join(args.out, 'normalized_results.json')}  ({R['minutes']:.1f} minutes)")


if __name__ == "__main__":
    main()
