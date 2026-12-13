"""Steering the registers through the pixels: can an image be changed so its registers match another image's?

This is the DeepDream idea of the proposal, turned into a bounded test. The swap experiments
edit activations directly. Here only the input image is edited, by a small perturbation, and
the registers are the target.

For a pair of images, a perturbation of the recipient is optimized so that the recipient's
registers at one site move to the donor's registers at that site. The perturbation is

    bounded    every pixel changes by at most eps (4/255 and 8/255 of the full range)
    local      only background pixels, or only pixels of the animal, may change

and it is found by projected gradient descent with signed steps. Two versions are run:

    free       only the registers are pulled toward the donor's
    pinned     in addition, the CLS embedding is held where the clean image puts it

What is reported, per kind of pair, region and eps:

    registers  how far the registers moved toward the donor's (transmitted fraction; 1 = matched)
    CLS        how far the CLS embedding moved, as a share of the distance between the two
               clean images, and how much of that points at the donor
    heads      how often the cat-versus-dog, breed and scene answers changed, and how often the
               scene answer became the donor's
    noise      the same read-outs for a random perturbation of the same size and region

If the registers can be driven to the donor's while CLS and the heads stay where they were,
that shows in input space what the swaps show in activation space: registers hold content
that the output does not use. If CLS follows the registers even when it is not targeted, the
two are tied through the image, which the pinned version then tests directly.

A limit to keep in mind: an optimized image shows what can drive the registers, not what
the model uses on natural images. This experiment supplements the swaps and cannot replace them.

Typical use
    python dream.py --out runs/dream_S_reg
    python dream.py --model vit_large_patch14_reg4_dinov2.lvd142m --pairs 48 --batch 16 --out runs/dream_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py. The
script needs a model with registers.

Outputs: dream_results.json, dream_arrays.npz, dream.png and dream_examples.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python dream.py --synthetic --out ./dream_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import timm
import torch

from baseline import Heads, LinearHead, PetPhotos, batched
from fbx import FBX, load_test_set, load_training_set, sample_cells, synthetic_fbx
from regpatch import Interchange, transmitted_fraction
from runinfo import run_info
from stats import pigeonhole_bootstrap

REGIONS = ("background", "object")
VERSIONS = ("free", "pinned", "noise")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/dream")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--train-per-breed", type=int, default=6, help="training composites for the scene head: trainval cutouts per breed")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="training composites: plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="training composites: plates each training cutout is pasted on")
    ap.add_argument("--head-train-per-breed", type=int, default=0, help="trainval photos per breed for the cat/dog and breed heads (0 = all)")
    ap.add_argument("--site", type=int, default=-1, help="site whose registers are the target (-1 = the output of the last block)")
    ap.add_argument("--eps", type=float, nargs="*", default=[4.0, 8.0], help="largest change of a pixel, in units of 1/255")
    ap.add_argument("--steps", type=int, default=40, help="gradient steps per perturbation")
    ap.add_argument("--pin", type=float, default=10.0, help="weight of the term that holds CLS in place in the pinned version")
    ap.add_argument("--pairs", type=int, default=100, help="image pairs per kind of pair")
    ap.add_argument("--batch", type=int, default=50, help="pairs per batch")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
def forward_site(model, x: torch.Tensor, site: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """A forward pass that keeps gradients. Returns (the stream that enters ``site``, the final tokens).

    The same steps as timm's forward_features. Site L is the stream that leaves the last block.
    """
    h = model.patch_embed(x)
    h = model._pos_embed(h)
    h = model.patch_drop(h)
    h = model.norm_pre(h)
    at = None
    for l, blk in enumerate(model.blocks):
        if l == site:
            at = h
        h = blk(h)
    if site == len(model.blocks):
        at = h
    return at, model.norm(h)


def region_masks(data: FBX, f: np.ndarray) -> Dict[str, torch.Tensor]:
    """Pixel masks (n, 1, S, S) for the images with cutouts f: pure background, and the animal's solid interior."""
    a = data.fg_alpha[torch.as_tensor(np.asarray(f), device=data.device, dtype=torch.long)]
    return {"background": (a == 0).float(), "object": (a >= 1.0 - 1e-6).float()}


def project(delta: torch.Tensor, x01: torch.Tensor, eps: float, mask: torch.Tensor) -> torch.Tensor:
    """Keep the perturbation inside the region, inside +-eps, and the image inside [0, 1]."""
    delta = delta.clamp(-eps, eps) * mask
    return (x01 + delta).clamp(0.0, 1.0) - x01


def attack(ic: Interchange, data: FBX, x01: torch.Tensor, mask: torch.Tensor, eps: float, steps: int, site: int,
           reg_target: torch.Tensor, reg_clean: torch.Tensor, z_clean: Optional[torch.Tensor], z_scale: Optional[torch.Tensor],
           pin: float, seed: int) -> torch.Tensor:
    """Projected gradient descent on the pixels. Returns the perturbation, (n, 3, S, S) in [0, 1] units.

    x01         clean images in [0, 1]            mask  (n, 1, S, S) pixels that may change
    reg_target  the donor's registers at the site, (n, R, D)
    reg_clean   the recipient's own registers there; the loss is the squared distance to the
                target as a share of the squared distance at the start, so it starts at 1
    z_clean     if given, the clean CLS embedding to hold in place (the pinned version), with
                z_scale = squared distance between the two clean embeddings of each pair
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    delta = project((torch.rand(x01.shape, generator=g).to(x01) * 2 - 1) * eps, x01, eps, mask)
    step = 2.5 * eps / steps
    start = (reg_clean - reg_target).pow(2).sum((1, 2)).clamp_min(1e-12)
    idx = ic.layout.reg_indices
    for _ in range(steps):
        with torch.enable_grad():
            d = delta.clone().requires_grad_(True)
            at, tok = forward_site(ic.model, (x01 + d - data._mean) / data._std, site)
            loss = ((at[:, idx].float() - reg_target).pow(2).sum((1, 2)) / start)
            if z_clean is not None:
                loss = loss + pin * (ic.cls(tok).float() - z_clean).pow(2).sum(-1) / z_scale
            grad, = torch.autograd.grad(loss.sum(), d)
        delta = project(delta - step * grad.sign(), x01, eps, mask)
    return delta.detach()


def noise(x01: torch.Tensor, mask: torch.Tensor, eps: float, seed: int) -> torch.Tensor:
    """A random perturbation of the same size and region: every allowed pixel moves by +eps or -eps."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    sign = (torch.rand(x01.shape, generator=g) < 0.5).to(x01) * 2 - 1
    return project(sign * eps, x01, eps, mask)


# --------------------------------------------------------------------------------------
def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}
    arrays: Dict[str, np.ndarray] = {}
    t_start = time.time()

    def checkpoint(finished: str):
        R["finished"], R["minutes"] = finished, (time.time() - t_start) / 60
        with open(os.path.join(args.out, "dream_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "dream_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data and model
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        train = synthetic_fbx(F=16, B=9, seed=args.seed + 1, device=device)
        tr_f, tr_b = sample_cells(train.F, train.B, 2, seed=args.seed + 2)
        args.pairs, args.batch, args.steps, args.eps = min(args.pairs, 4), min(args.batch, 4), min(args.steps, 3), args.eps[:1]
    else:
        data, info = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                   drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        train, tr_f, tr_b = load_training_set(args.data, info["candidate_plates"], per_breed=args.train_per_breed,
                                              per_scene=args.train_bg_per_scene, plates_per_animal=args.train_plates_per_animal,
                                              bg_dir=args.bg_dir, seed=args.seed, device=device)
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid)}
    untrained = args.synthetic or args.random_weights
    name = args.model.split(".")[0] if untrained else args.model
    model = timm.create_model(name, pretrained=not untrained, img_size=224, num_classes=0).eval().to(device)
    if untrained:
        for blk in model.blocks:
            blk.ls1.gamma.fill_(1.0); blk.ls2.gamma.fill_(1.0)
        if getattr(model, "reg_token", None) is not None:
            model.reg_token.normal_(std=1.0)
    for p in model.parameters():
        p.requires_grad_(False)
    ic = Interchange(model)
    lay, L, D = ic.layout, ic.L, model.embed_dim
    if not lay.n_reg:
        raise SystemExit("this model has no registers, so there is nothing to steer")
    site = L if args.site < 0 else args.site
    eps_list = [e / 255.0 for e in args.eps]
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; target: the registers at site {site}; "
          f"{args.steps} steps; device {device}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "site": site}

    # ------------------------------------------------------------------ check: the gradient-keeping forward is the model's own
    x0 = data.images(np.arange(min(4, data.F)), np.zeros(min(4, data.F), dtype=int))
    gap = float((forward_site(model, x0, site)[1] - model.forward_features(x0)).abs().max())
    R["check_forward_max_abs_diff"], R["check_pass"] = gap, bool(gap < 1e-4)
    print(f"check: the forward pass used for the gradients equals the model's own, largest difference {gap:.1e} ({'PASS' if R['check_pass'] else 'FAIL'})")

    # ------------------------------------------------------------------ heads (as in pilot.py)
    def embed(dset, f, b):
        return torch.cat([ic.cls(model.forward_features(dset.images(f[sl], b[sl]))).float().cpu() for sl in batched(len(f), 64)])

    if args.synthetic:
        ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
        zg = embed(data, ff.reshape(-1), bb.reshape(-1))
        heads = Heads(zg.numpy(), data.species[ff.reshape(-1)], data.breed[ff.reshape(-1)], 1.0, device)
        scene_head = LinearHead(zg.numpy(), data.scene[bb.reshape(-1)], 1.0, device)
        R["heads"] = {"fitted_on": "the synthetic grid itself (smoke test)"}
    else:
        photos = PetPhotos(args.data, "trainval", per_breed=args.head_train_per_breed, seed=args.seed)
        z_ph = torch.zeros(len(photos), D)
        for x, idx in torch.utils.data.DataLoader(photos, batch_size=64, num_workers=2):
            z_ph[idx] = ic.cls(model.forward_features(x.to(device))).float().cpu()
        heads = Heads(z_ph.numpy(), photos.species, photos.breed, 1.0, device)
        scene_head = LinearHead(embed(train, tr_f, tr_b).numpy(), train.scene[tr_b], 1.0, device)
        R["heads"] = {"fitted_on": "cat/dog and breed: clean Oxford-IIIT Pet trainval photos; scene: training composites",
                      "train_accuracy": dict(heads.train_acc, scene=scene_head.train_acc)}

    def answers(z) -> Dict[str, torch.Tensor]:
        sp, br = heads.predict(z)
        return {"species": sp.cpu(), "breed": br.cpu(), "scene": scene_head.predict(z).cpu()}

    # ------------------------------------------------------------------ the attacks
    kinds = {"swap_object": data.pairs_delta_fg(args.pairs, seed=args.seed + 1), "swap_scene": data.pairs_delta_bg(args.pairs, seed=args.seed + 2)}
    R["results"] = {}
    examples = []
    idx = lay.reg_indices
    checkpoint("setup")
    for kind, pr in kinds.items():
        ids = ([("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])] if kind == "swap_object"
               else [("fg", pr["f_rec"]), ("bg", pr["b_rec"]), ("bg", pr["b_don"])])
        conds = [(region, eps, v) for region in REGIONS for eps in eps_list for v in VERSIONS]
        acc = {c: {k: [] for k in ("reg_num", "reg_den", "num", "den", "moved2", "species", "breed", "scene", "linf", "pixels")} for c in conds}
        clean_ans = {k: [] for k in ("species", "breed", "scene")}
        don_scene = []
        for sl in batched(args.pairs, args.batch):
            x01 = data.images(pr["f_rec"][sl], pr["b_rec"][sl], normalize=False)
            xd = data.images(pr["f_don"][sl], pr["b_don"][sl])
            at_r, tok_r = forward_site(model, (x01 - data._mean) / data._std, site)
            at_d, tok_d = forward_site(model, xd, site)
            reg_r, reg_d = at_r[:, idx].float(), at_d[:, idx].float()
            z_r, z_d = ic.cls(tok_r).float(), ic.cls(tok_d).float()
            dist2 = (z_d - z_r).pow(2).sum(-1).clamp_min(1e-12)
            for k, v in answers(z_r).items():
                clean_ans[k].append(v)
            don_scene.append(answers(z_d)["scene"])
            masks = region_masks(data, pr["f_rec"][sl])
            for region in REGIONS:
                for eps in eps_list:
                    for v in VERSIONS:
                        seed = args.seed + 31 * sl.start + int(eps * 2550)
                        if v == "noise":
                            delta = noise(x01, masks[region], eps, seed)
                        else:
                            delta = attack(ic, data, x01, masks[region], eps, args.steps, site, reg_d, reg_r,
                                           z_r if v == "pinned" else None, dist2, args.pin, seed)
                        at_i, tok_i = forward_site(model, (x01 + delta - data._mean) / data._std, site)
                        z_i = ic.cls(tok_i).float()
                        mr = transmitted_fraction(at_i[:, idx].float().flatten(1), reg_r.flatten(1), reg_d.flatten(1))
                        mz = transmitted_fraction(z_i, z_r, z_d)
                        a = acc[(region, eps, v)]
                        a["reg_num"].append(mr["num"].cpu()); a["reg_den"].append(mr["den"].cpu())
                        a["num"].append(mz["num"].cpu()); a["den"].append(mz["den"].cpu()); a["moved2"].append((z_i - z_r).pow(2).sum(-1).cpu())
                        a["linf"].append(delta.abs().flatten(1).max(1).values.cpu()); a["pixels"].append(masks[region].flatten(1).mean(1).cpu())
                        for k, val in answers(z_i).items():
                            a[k].append(val)
                        if sl.start == 0 and kind == "swap_scene" and v == "free" and eps == eps_list[-1] and len(examples) < 2:
                            examples.append((region, x01[:4].cpu(), (x01 + delta)[:4].cpu()))
            print(f"  {kind}: {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
        cat = lambda a, k: torch.cat(a[k]).numpy()
        clean = {k: torch.cat(v).numpy() for k, v in clean_ans.items()}
        d_scene = torch.cat(don_scene).numpy()

        def ratio(n, d):
            ci = pigeonhole_bootstrap(n, d, ids, n_boot=args.boot, level=0.90, seed=args.seed)
            return {"value": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"]}

        rows = []
        for (region, eps, v), a in acc.items():
            reg, cls_tf, mv = ratio(cat(a, "reg_num"), cat(a, "reg_den")), ratio(cat(a, "num"), cat(a, "den")), ratio(cat(a, "moved2"), cat(a, "den"))
            row = {"region": region, "eps_255": eps * 255, "version": v, "registers_toward_donor": reg, "cls_toward_donor": cls_tf,
                   "cls_moved": float(np.sqrt(mv["value"])), "cls_moved_lo90": float(np.sqrt(max(mv["lo90"], 0))), "cls_moved_hi90": float(np.sqrt(max(mv["hi90"], 0))),
                   "largest_pixel_change_255": float(cat(a, "linf").max() * 255), "share_of_pixels_allowed": float(cat(a, "pixels").mean())}
            for k in clean:
                row[f"{k}_changed"] = float((cat(a, k) != clean[k]).mean())
            row["scene_became_donors"] = float(((cat(a, "scene") == d_scene) & (clean["scene"] != d_scene)).mean())
            rows.append(row)
            tag = f"{kind}/{region}/eps{eps * 255:g}/{v}"
            arrays[f"{tag}/reg_num"], arrays[f"{tag}/num"], arrays[f"{tag}/moved2"] = cat(a, "reg_num"), cat(a, "num"), cat(a, "moved2")
        first = acc[conds[0]]
        arrays[f"{kind}/reg_den"], arrays[f"{kind}/den"] = cat(first, "reg_den"), cat(first, "den")
        for k in ("f_rec", "b_rec", "f_don", "b_don"):
            arrays[f"{kind}/{k}"] = np.asarray(pr[k])
        R["results"][kind] = {"rows": rows}
        print(f"\nSTEERING the registers at site {site} through the pixels, {kind} pairs")
        print(f"  {'region':11s} {'eps':>4s} {'version':8s} {'registers toward donor [90%]':>32s} {'CLS moved':>10s} {'CLS toward donor':>17s} {'answers changed (c/d, breed, scene)':>36s} {'scene = donor':>14s}")
        for r in rows:
            g = r["registers_toward_donor"]
            print(f"  {r['region']:11s} {r['eps_255']:4.0f} {r['version']:8s} {g['value']:12.3f} [{g['lo90']:+.3f}, {g['hi90']:+.3f}] {r['cls_moved']:10.3f} {r['cls_toward_donor']['value']:17.3f} "
                  f"{r['species_changed']:14.3f} {r['breed_changed']:8.3f} {r['scene_changed']:8.3f} {r['scene_became_donors']:14.3f}")
        print("  CLS moved = movement of the CLS embedding as a share of the distance between the two clean images of the pair")
        checkpoint(kind)
    checkpoint("all")

    # ------------------------------------------------------------------ quick figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(kinds), figsize=(6.5 * len(kinds), 4.2), squeeze=False)
        colors = {"free": "#f47230", "pinned": "#257de0", "noise": "#666666"}
        for ax, (kind, res) in zip(axes[0], R["results"].items()):
            for r in res["rows"]:
                ax.scatter(r["registers_toward_donor"]["value"], r["cls_moved"], s=30 + 10 * r["eps_255"], color=colors[r["version"]],
                           marker="o" if r["region"] == "background" else "s", label=f"{r['version']}, {r['region']}" if r["eps_255"] == args.eps[0] else None)
            ax.set_xlabel("registers moved toward the donor's (fraction)"); ax.set_ylabel("CLS moved / distance between the pair")
            ax.set_title(f"{kind}: steering the registers through the pixels"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "dream.png"), dpi=130); plt.close(fig)
        if examples:
            fig, axes = plt.subplots(2 * len(examples), 4, figsize=(10, 5 * len(examples)), squeeze=False)
            for e, (region, before, after) in enumerate(examples):
                for i in range(min(4, before.shape[0])):
                    axes[2 * e, i].imshow(before[i].permute(1, 2, 0).clamp(0, 1).numpy()); axes[2 * e + 1, i].imshow(after[i].permute(1, 2, 0).clamp(0, 1).numpy())
                    axes[2 * e, i].set_title(f"clean ({region} may change)", fontsize=8); axes[2 * e + 1, i].set_title("after the perturbation", fontsize=8)
            for ax in axes.reshape(-1):
                ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "dream_examples.png"), dpi=110); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote dream_results.json, dream_arrays.npz, dream.png and dream_examples.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
