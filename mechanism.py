"""Remove versus replace: what does CLS take from the registers through attention?

Two published results look contradictory. Removing the attention that CLS pays to the
registers changes the output of large models (Lappe and Giese 2025). Fixing the registers to
their mean does not change accuracy (Sun et al. 2024). Both can be true, in three ways:

    constant     CLS takes the same vector from the registers for every image. Removing it
                 shifts the embedding; replacing it by its mean changes nothing.
    redundant    CLS takes image-specific content that it also holds from the patches.
    off-readout  CLS takes image-specific content that classifiers do not read. Replacing it
                 by the mean, or by another image's, moves the embedding while the heads stay put.

This script edits one thing only: the part of a block's attention update that flows from
the registers into CLS (the "register term"). Everything else in the block is left as it is.
In the last 1, 2, 4 or all blocks, the register term is

    zero     dropped, attention to other tokens unchanged       (the test of Lappe and Giese)
    renorm   forbidden, attention renormalized over the rest    (a stricter removal)
    mean     replaced by its mean over training composites      (the test of Sun et al., at the value level)
    donor    replaced by the paired donor image's term          (this project)

Each edit is read in the same ways: how far the CLS embedding moved (as a share of the
distance between the two images of the pair), how much of that movement points at the donor
(transmitted fraction) and how much points elsewhere (off-axis), the cosine to the clean
embedding, and the answers of the cat-versus-dog, breed and scene heads.

Pairs come from the test grid, as in pilot.py: object pairs share the plate and differ in the
animal, scene pairs share the animal and differ in the plate.

Typical use
    python mechanism.py --out runs/mechanism_S_reg
    python mechanism.py --model vit_large_patch14_reg4_dinov2.lvd142m --batch 50 --out runs/mechanism_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py. The
script needs a model with registers.

Outputs: mechanism_results.json, mechanism_arrays.npz and mechanism.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python mechanism.py --synthetic --out ./mechanism_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import timm
import torch

from baseline import Heads, LinearHead, PetPhotos, batched
from fbx import load_test_set, load_training_set, sample_cells, synthetic_fbx
from regpatch import Interchange, ValuePathOverride, attention_readout, token_mask, transmitted_fraction
from runinfo import run_info
from stats import pigeonhole_bootstrap

OPERATIONS = ("zero", "renorm", "mean", "donor")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/mechanism")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--train-per-breed", type=int, default=6, help="training composites: trainval cutouts per breed")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="training composites: plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="training composites: plates each training cutout is pasted on")
    ap.add_argument("--head-train-per-breed", type=int, default=0, help="trainval photos per breed for the cat/dog and breed heads (0 = all)")
    ap.add_argument("--calib", type=int, default=1000, help="training composites used for the mean of the register term")
    ap.add_argument("--last", type=int, nargs="*", default=[1, 2, 4, 0], help="edit the last k blocks, for each k given (0 = all blocks)")
    ap.add_argument("--pairs", type=int, default=300, help="image pairs per kind of pair")
    ap.add_argument("--batch", type=int, default=100, help="pairs per batch")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--amp", action="store_true", help="half precision on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
# The register term
# --------------------------------------------------------------------------------------
def group_masks(ic: Interchange):
    """(source mask of the registers, reader mask of CLS), each (N,) bool."""
    lay = ic.layout
    return token_mask(lay, 1, reg=True)[0], token_mask(lay, 1, cls=True)[0]


@torch.no_grad()
def register_terms(ic: Interchange, x: torch.Tensor, blocks: Optional[Iterable[int]] = None) -> Dict[int, torch.Tensor]:
    """What CLS receives from the registers through attention in each block, for clean images x.

    Returns {block: (B, 1, D)}: the registers' share of the block's attention update to CLS.
    """
    src, rd = group_masks(ic)
    blocks = list(range(ic.L)) if blocks is None else list(blocks)
    streams = ic.collect(x, blocks)
    return {l: attention_readout(ic.blocks[l], streams[l].float(), {"reg": src}, readers=rd)["reg"]["contrib"] for l in blocks}


def mean_register_terms(ic: Interchange, batches: Iterable[torch.Tensor]) -> Dict[int, torch.Tensor]:
    """The mean of the register term over the given images, {block: (1, 1, D)}."""
    total: Dict[int, torch.Tensor] = {}
    n = 0
    for x in batches:
        for l, c in register_terms(ic, x).items():
            total[l] = total.get(l, 0) + c.double().sum(0, keepdim=True)
        n += x.shape[0]
    return {l: (t / n).float() for l, t in total.items()}


def last_blocks(L: int, k: int) -> List[int]:
    """The last k blocks of an L-block model; k = 0 means all of them."""
    return list(range(L)) if k <= 0 or k >= L else list(range(L - k, L))


@torch.no_grad()
def run_edited(ic: Interchange, x: torch.Tensor, operation: str, blocks: Sequence[int], n_rec: int,
               means: Optional[Dict[int, torch.Tensor]] = None, values: Optional[Dict[int, torch.Tensor]] = None) -> torch.Tensor:
    """Final tokens of the batch x with the register term to CLS edited in ``blocks``.

    Rows [0, n_rec) are edited and the rest stay clean. For 'donor' the batch must be
    [recipients; donors], so the rest are the donors.

    operation  'zero', 'renorm', 'mean' (uses ``means``), 'donor', or 'value' (uses ``values``,
               {block: (B, 1, D)}, any tensors; used by the tests)
    """
    src, rd = group_masks(ic)
    with ExitStack() as stack:
        for l in blocks:
            if operation in ("mean", "value"):
                v = means[l] if operation == "mean" else values[l]
                stack.enter_context(ValuePathOverride(ic.blocks[l], src, rd, mode="replace", value=v, n_rec=n_rec))
            else:
                stack.enter_context(ValuePathOverride(ic.blocks[l], src, rd, mode=operation, n_rec=n_rec))
        return ic.model.forward_features(x)


def movement(z_int: torch.Tensor, z_rec: torch.Tensor, z_don: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per pair: how far the embedding moved, by itself and against the distance between the two clean images.

    moved2, dist2  squared length of the movement and of the recipient-to-donor distance, so
                   that sqrt(sum(moved2) / sum(dist2)) is the pooled relative movement
    cosine         cosine between the edited and the clean embedding
    plus the transmitted fraction's numerator and denominator and the off-axis share.
    """
    m = transmitted_fraction(z_int, z_rec, z_don)
    return {"moved2": (z_int - z_rec).pow(2).sum(-1), "dist2": m["den"], "num": m["num"], "den": m["den"], "off": m["off"],
            "cosine": torch.nn.functional.cosine_similarity(z_int, z_rec, dim=-1)}


# --------------------------------------------------------------------------------------
def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}
    arrays: Dict[str, np.ndarray] = {}
    t_start = time.time()

    def checkpoint(finished: str):
        R["finished"], R["minutes"] = finished, (time.time() - t_start) / 60
        with open(os.path.join(args.out, "mechanism_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "mechanism_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        train = synthetic_fbx(F=16, B=9, seed=args.seed + 1, device=device)
        tr_f, tr_b = sample_cells(train.F, train.B, 6, seed=args.seed + 2)
        args.pairs, args.batch = min(args.pairs, 8), min(args.batch, 8)
    else:
        data, info = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                   drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        train, tr_f, tr_b = load_training_set(args.data, info["candidate_plates"], per_breed=args.train_per_breed,
                                              per_scene=args.train_bg_per_scene, plates_per_animal=args.train_plates_per_animal,
                                              bg_dir=args.bg_dir, seed=args.seed, device=device)
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid)}
    print(f"test grid: {data.F} cutouts x {data.B} plates; training composites: {len(tr_f)} images")

    # ------------------------------------------------------------------ model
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
    if not lay.n_reg:
        raise SystemExit("this model has no registers, so there is no register term to edit")
    spans = {("all" if len(last_blocks(L, k)) == L else f"last {k}"): last_blocks(L, k) for k in args.last}
    print(f"model {name}: {L} blocks, width {D}, {lay.n_reg} registers; device {device}; edited spans: {', '.join(spans)}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "spans": spans}

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    # ------------------------------------------------------------------ the mean register term, from training composites
    cal = np.random.default_rng(args.seed + 7).permutation(len(tr_f))[: args.calib]
    means = mean_register_terms(ic, (train.images(tr_f[cal[sl]], tr_b[cal[sl]]) for sl in batched(len(cal), 64)))
    R["calibration_images"] = int(len(cal))

    # ------------------------------------------------------------------ heads (as in pilot.py)
    def embed(dset, f, b):
        z = torch.zeros(len(f), D)
        for sl in batched(len(f), 2 * args.batch):
            z[sl] = ic.cls(fwd(model.forward_features, dset.images(f[sl], b[sl]))).float().cpu()
        return z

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
            z_ph[idx] = ic.cls(fwd(ic.run, x.to(device))["rec"]).float().cpu()
        heads = Heads(z_ph.numpy(), photos.species, photos.breed, 1.0, device)
        scene_head = LinearHead(embed(train, tr_f, tr_b).numpy(), train.scene[tr_b], 1.0, device)
        R["heads"] = {"fitted_on": "cat/dog and breed: clean Oxford-IIIT Pet trainval photos; scene: training composites",
                      "train_accuracy": dict(heads.train_acc, scene=scene_head.train_acc)}

    def answers(z) -> Dict[str, torch.Tensor]:
        sp, br = heads.predict(z)
        return {"species": sp.cpu(), "breed": br.cpu(), "scene": scene_head.predict(z).cpu()}

    # ------------------------------------------------------------------ check on these weights
    p0 = data.pairs_delta_fg(min(8, args.batch), seed=args.seed + 11)
    x0 = data.images(p0["f_rec"], p0["b_rec"])
    clean0 = model.forward_features(x0)
    same = run_edited(ic, torch.cat([x0, x0]), "donor", range(L), n_rec=len(x0))[: len(x0)]
    own = run_edited(ic, x0, "value", range(L), n_rec=len(x0), values=register_terms(ic, x0))
    R["check_max_abs_diff"] = {"identical_donor_is_no_edit": float((same - clean0).abs().max()), "own_term_is_no_edit": float((own - clean0).abs().max())}
    ok = all(v < 1e-3 * max(float(clean0.abs().mean()), 1.0) for v in R["check_max_abs_diff"].values())
    R["check_pass"] = bool(ok)
    print("check:", "PASS" if ok else "FAIL", {k: f"{v:.1e}" for k, v in R["check_max_abs_diff"].items()})

    # ------------------------------------------------------------------ the edits
    kinds = {"swap_object": data.pairs_delta_fg(args.pairs, seed=args.seed + 1), "swap_scene": data.pairs_delta_bg(args.pairs, seed=args.seed + 2)}
    conditions = [(op, span) for op in OPERATIONS for span in spans]
    R["results"] = {}
    checkpoint("setup")
    for kind, pr in kinds.items():
        ids = ([("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])] if kind == "swap_object"
               else [("fg", pr["f_rec"]), ("bg", pr["b_rec"]), ("bg", pr["b_don"])])
        truth = {"species": data.species[pr["f_rec"]], "breed": data.breed[pr["f_rec"]], "scene": data.scene[pr["b_rec"]]}
        acc = {c: {k: [] for k in ("moved2", "dist2", "num", "den", "off", "cosine", "species", "breed", "scene")} for c in conditions}
        clean_ans = {k: [] for k in ("species", "breed", "scene")}
        for sl in batched(args.pairs, args.batch):
            nb = sl.stop - sl.start
            x = torch.cat([data.images(pr["f_rec"][sl], pr["b_rec"][sl]), data.images(pr["f_don"][sl], pr["b_don"][sl])])
            tok = fwd(model.forward_features, x)
            z_r, z_d = ic.cls(tok[:nb]).float(), ic.cls(tok[nb:]).float()
            for k, v in answers(z_r).items():
                clean_ans[k].append(v)
            for op, span in conditions:
                z_i = ic.cls(fwd(run_edited, ic, x, op, spans[span], nb, means)[:nb]).float()
                a = acc[(op, span)]
                for k, v in movement(z_i, z_r, z_d).items():
                    a[k].append(v.cpu())
                for k, v in answers(z_i).items():
                    a[k].append(v)
            print(f"  {kind}: {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
        cat = lambda a, k: torch.cat(a[k]).numpy()
        clean = {k: torch.cat(v).numpy() for k, v in clean_ans.items()}
        res = {"clean": {f"{k}_acc": float((clean[k] == truth[k]).mean()) for k in clean}, "rows": []}
        for (op, span), a in acc.items():
            moved2, dist2, num, den = cat(a, "moved2"), cat(a, "dist2"), cat(a, "num"), cat(a, "den")
            mv = pigeonhole_bootstrap(moved2, dist2, ids, n_boot=args.boot, level=0.90, seed=args.seed)
            tf = pigeonhole_bootstrap(num, den, ids, n_boot=args.boot, level=0.90, seed=args.seed)
            row = {"operation": op, "span": span, "blocks": len(spans[span]),
                   # relative movement: sqrt of the pooled squared ratio, with the interval carried through the root
                   "moved": float(np.sqrt(mv["estimate"])), "moved_lo90": float(np.sqrt(max(mv["lo"], 0))), "moved_hi90": float(np.sqrt(max(mv["hi"], 0))),
                   "tf": tf["estimate"], "tf_lo90": tf["lo"], "tf_hi90": tf["hi"], "off": float(cat(a, "off").mean()),
                   "cosine": float(cat(a, "cosine").mean())}
            for k in clean:
                pred = cat(a, k)
                row[f"{k}_acc"] = float((pred == truth[k]).mean())
                row[f"{k}_changed"] = float((pred != clean[k]).mean())
                arrays[f"{kind}/{op}/{span}/{k}"] = pred.astype(np.int16)
            for k in ("moved2", "num", "off", "cosine"):
                arrays[f"{kind}/{op}/{span}/{k}"] = cat(a, k)
            res["rows"].append(row)
        arrays[f"{kind}/dist2"] = cat(acc[conditions[0]], "dist2")
        for k in ("f_rec", "b_rec", "f_don", "b_don"):
            arrays[f"{kind}/{k}"] = np.asarray(pr[k])
        for k in clean:
            arrays[f"{kind}/clean_{k}"], arrays[f"{kind}/label_{k}"] = clean[k].astype(np.int16), np.asarray(truth[k])
        R["results"][kind] = res
        c = res["clean"]
        print(f"\nEDITS on the register term to CLS, {kind} pairs  (clean accuracy: cat/dog {c['species_acc']:.3f}, breed {c['breed_acc']:.3f}, scene {c['scene_acc']:.3f})")
        print(f"  {'operation':9s} {'blocks':8s} {'moved [90%]':>22s} {'toward donor':>13s} {'off-axis':>9s} {'cosine':>8s} {'cat/dog':>8s} {'breed':>7s} {'scene':>7s} {'answers changed (c/d, breed, scene)':>36s}")
        for r in res["rows"]:
            print(f"  {r['operation']:9s} {r['span']:8s} {r['moved']:8.3f} [{r['moved_lo90']:.3f}, {r['moved_hi90']:.3f}] {r['tf']:13.3f} {r['off']:9.3f} {r['cosine']:8.4f} "
                  f"{r['species_acc']:8.3f} {r['breed_acc']:7.3f} {r['scene_acc']:7.3f} {r['species_changed']:14.3f} {r['breed_changed']:8.3f} {r['scene_changed']:8.3f}")
        print("  moved = movement of the CLS embedding as a share of the distance between the two clean images of the pair")
        checkpoint(kind)
    checkpoint("all")

    # ------------------------------------------------------------------ quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        colors = {"zero": "#191919", "renorm": "#666666", "mean": "#257de0", "donor": "#f47230"}
        for ax, (kind, res) in zip(axes, R["results"].items()):
            for op in OPERATIONS:
                rows = sorted((r for r in res["rows"] if r["operation"] == op), key=lambda r: r["blocks"])
                ax.plot([r["blocks"] for r in rows], [r["moved"] for r in rows], marker="o", lw=2, color=colors[op], label=op)
            ax.set_xscale("log", base=2); ax.set_xlabel("last k blocks edited"); ax.set_title(f"{kind}: movement of the CLS embedding")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("movement / distance between the pair")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "mechanism.png"), dpi=130); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote mechanism_results.json, mechanism_arrays.npz and mechanism.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
