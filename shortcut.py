"""Shortcut route: when a classifier leans on the scene, through which tokens does the scene reach it?

A classifier on top of a frozen backbone can learn to use the background where it should use
the object. This script plants such a shortcut on purpose and then follows it.

1. Plant.   A cat-versus-dog head is fitted on training composites in which cats mostly sit
            on indoor plates and dogs mostly on outdoor plates (the Waterbirds recipe). The
            share of animals on "their" side is the bias: 0.95 and 1.0 by default. A balanced
            head, fitted on training composites with plates drawn at random, is the reference.
2. Confirm. Every head is scored on the test grid, where each animal appears on every plate.
            Accuracy is reported for the four groups (cat or dog, indoor or outdoor) and for
            the worst of them. Frozen DINOv2 features separate cats from dogs almost
            perfectly, so accuracy may not move even when the head leans on the scene. The
            script therefore also reports the pull: how far the head's log-odds for "dog" move
            when the same animal goes from an indoor plate to an outdoor one, in logits and as
            a share of the gap between dogs and cats.
3. Trace.   Pairs of images show the same animal on an indoor and an outdoor plate. One token
            group at a time is swapped from the donor image (CLS, the registers, the animal's
            interior patches, all other patches), at one site or held from a site onward, and
            the transmitted fraction is measured on each head's logits. This shows which
            tokens carry the scene evidence the biased head uses, and at which depth.
4. Readers. The same heads are fitted on two wider read-outs, CLS with the mean register and
            CLS with the mean patch token, to see whether a reader that looks at the
            registers leans on the scene more or less.
5. Fix.     The registers are held at their mean at the input of every block after the first,
            and step 2 is repeated. If registers carried the shortcut, the pull would shrink.

Typical use
    python shortcut.py --out runs/shortcut_S_reg
    python shortcut.py --model vit_large_patch14_reg4_dinov2.lvd142m --site-step 2 --pairs 300 --batch 50 --out runs/shortcut_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py, so the
test grid is the same set of images.

Outputs: shortcut_results.json, shortcut_arrays.npz and shortcut.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python shortcut.py --synthetic --out ./shortcut_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch

from baseline import LinearHead, Moments, batched
from fbx import FBX, indoor_scenes, load_test_set, load_training_set, sample_cells, synthetic_fbx
from regpatch import Interchange, clamp, single_site, token_mask, transmitted_fraction
from runinfo import run_info
from stats import equivalence, pigeonhole_bootstrap

READERS = ("cls", "cls+reg", "cls+patch")
GROUPS4 = ("cat_indoor", "cat_outdoor", "dog_indoor", "dog_outdoor")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/shortcut")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--train-per-breed", type=int, default=6, help="training composites: trainval cutouts per breed")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="training composites: plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="training composites: plates each training cutout is pasted on")
    ap.add_argument("--bias", type=float, nargs="*", default=[0.95, 1.0],
                    help="share of training images in which the animal sits on its own side (cats indoors, dogs outdoors)")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularization of the logistic-regression heads")
    ap.add_argument("--from-site", type=int, default=1, help="the fix: first block input at which registers are held at their mean")
    ap.add_argument("--pairs", type=int, default=500, help="image pairs for the route trace")
    ap.add_argument("--batch", type=int, default=100, help="pairs per batch")
    ap.add_argument("--site-step", type=int, default=1, help="evaluate every k-th site (use 2 for ViT-L)")
    ap.add_argument("--full-run", action="store_true",
                    help="trace the route by running the whole model again for every swap, instead of continuing "
                         "from the recorded clean streams. Slow; it exists to check the fast route.")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--amp", action="store_true", help="half precision on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
# Planting the shortcut
# --------------------------------------------------------------------------------------
def biased_cells(species: np.ndarray, indoor: np.ndarray, per_fg: int, bias: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Index lists (f, b) that put every cutout on ``per_fg`` plates, most of them on its own side.

    Cats (species 0) are tied to indoor plates and dogs (species 1) to outdoor plates. Each
    plate of a cutout is drawn from its own side with probability ``bias`` and from the other
    side otherwise, without repeating a plate. bias = 0.5 ties nothing, bias = 1 ties everything.
    If a side has fewer plates than planned for it, the cutout gets what there is.

    species  (F,) 0 or 1 for every cutout
    indoor   (B,) bool for every plate
    """
    rng = np.random.default_rng(seed)
    ins, outs = np.nonzero(indoor)[0], np.nonzero(~np.asarray(indoor))[0]
    fs, bs = [], []
    for f, sp in enumerate(species):
        own, other = (ins, outs) if sp == 0 else (outs, ins)
        planned = int(rng.binomial(per_fg, bias))                    # plates planned on the cutout's own side
        n_own, n_other = min(planned, len(own)), min(per_fg - planned, len(other))
        b = np.concatenate([rng.choice(own, size=n_own, replace=False), rng.choice(other, size=n_other, replace=False)])
        fs.append(np.full(len(b), f, dtype=np.int64))
        bs.append(b.astype(np.int64))
    return np.concatenate(fs), np.concatenate(bs)


def own_side(species: np.ndarray, indoor: np.ndarray, f: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For every image (f, b): True if the animal sits on its own side (cat indoors, dog outdoors)."""
    return (species[f] == 0) == indoor[b]


def reader_features(feats: Dict[str, torch.Tensor], reader: str) -> torch.Tensor:
    """What a reader sees: 'cls', 'cls+reg' (CLS and the mean register) or 'cls+patch' (CLS and the mean patch token)."""
    if reader == "cls":
        return feats["cls"]
    return torch.cat([feats["cls"], feats[reader.split("+")[1]]], dim=-1)


def final_features(ic: Interchange, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The three read-outs of a final token sequence: CLS, the mean register, the mean patch token."""
    out = {"cls": ic.cls(tokens).float(), "patch": ic.patch_tokens(tokens).float().mean(1)}
    if ic.layout.n_reg:
        out["reg"] = ic.reg_tokens(tokens).float().mean(1)
    return out


def dog_logodds(head: LinearHead, x: torch.Tensor) -> torch.Tensor:
    """Log-odds for 'dog' (species 1) against 'cat' (species 0)."""
    lg = head.logits(x)
    return lg[:, 1] - lg[:, 0]


# --------------------------------------------------------------------------------------
# Scoring on the crossed test grid
# --------------------------------------------------------------------------------------
def grid_stats(lo: np.ndarray, species: np.ndarray, indoor: np.ndarray, wf: np.ndarray, wb: np.ndarray) -> Dict[str, float]:
    """Group accuracies and the pull of the scene, from one head's log-odds on the F x B grid.

    lo       (F, B) log-odds for 'dog' of the image with cutout f on plate b
    species  (F,) 0 cat, 1 dog          indoor  (B,) bool
    wf, wb   weights of the cutouts and of the plates (all ones, or bootstrap counts)

    Accuracies: the four groups, their worst, their mean, and the mean of the two groups where
    the animal is on the other side ('conflict': cats outdoors, dogs indoors) and on its own side.
    pull     mean log-odds on outdoor plates minus mean log-odds on indoor plates. Every animal
             is on every plate, so the two means cover the same animals. Zero for a head that
             ignores the scene, positive for a head that took the planted shortcut.
    gap      mean log-odds of dogs minus mean log-odds of cats, the size of the real signal.
    """
    W = wf[:, None] * wb[None, :]
    correct = (lo > 0) == (species[:, None] == 1)
    dog, ind = (species == 1)[:, None], indoor[None, :]

    def wmean(v, m):
        w = W * m
        t = w.sum()
        return float((w * v).sum() / t) if t > 0 else float("nan")

    out = {"cat_indoor": wmean(correct, ~dog & ind), "cat_outdoor": wmean(correct, ~dog & ~ind),
           "dog_indoor": wmean(correct, dog & ind), "dog_outdoor": wmean(correct, dog & ~ind)}
    four = [out[g] for g in GROUPS4]
    out["worst"], out["mean"] = float(np.min(four)), float(np.mean(four))
    out["conflict"] = (out["cat_outdoor"] + out["dog_indoor"]) / 2
    out["own_side"] = (out["cat_indoor"] + out["dog_outdoor"]) / 2
    everyone = np.ones_like(dog)
    out["pull"] = wmean(lo, everyone & ~ind) - wmean(lo, everyone & ind)
    out["gap"] = wmean(lo, dog & np.ones_like(ind)) - wmean(lo, ~dog & np.ones_like(ind))
    out["pull_over_gap"] = out["pull"] / out["gap"] if out["gap"] > 0 else float("nan")     # no meaning for a head that cannot tell dogs from cats
    return out


def grid_bootstrap(los: Dict[str, np.ndarray], species: np.ndarray, indoor: np.ndarray, n_boot: int, seed: int) -> Tuple[Dict, Dict]:
    """grid_stats of every head, with draws that resample cutouts and plates together.

    los  {head name: (F, B) log-odds}
    Returns (estimates, draws): estimates[name][stat] is the value on the grid as it is, and
    draws[name][stat] is an array with one value per resample. Every head sees the same
    resamples, so the difference between two heads can be bootstrapped by subtracting draws.
    """
    F, B = len(species), len(indoor)
    rng = np.random.default_rng(seed)
    est = {k: grid_stats(v, species, indoor, np.ones(F), np.ones(B)) for k, v in los.items()}
    draws = {k: {s: np.empty(n_boot) for s in est[k]} for k in los}
    for i in range(n_boot):
        wf = rng.multinomial(F, np.full(F, 1.0 / F)).astype(np.float64)
        wb = rng.multinomial(B, np.full(B, 1.0 / B)).astype(np.float64)
        for k, v in los.items():
            for s, val in grid_stats(v, species, indoor, wf, wb).items():
                draws[k][s][i] = val
    return est, draws


def interval(draws: np.ndarray, level: float = 0.90) -> Tuple[float, float]:
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def pairs_across_sides(data: FBX, indoor: np.ndarray, n: int, seed: int = 0) -> Dict[str, np.ndarray]:
    """Pairs that share the animal and put it on plates of opposite sides (one indoor, one outdoor)."""
    assert indoor.any() and (~indoor).any(), "the test grid needs indoor and outdoor plates"
    rng = np.random.default_rng(seed)
    f = rng.integers(0, data.F, size=n)
    b_rec = rng.integers(0, data.B, size=n)
    b_don = np.array([rng.choice(np.nonzero(indoor != indoor[br])[0]) for br in b_rec], dtype=np.int64)
    return {"f_rec": f, "b_rec": b_rec, "f_don": f.copy(), "b_don": b_don}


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
        with open(os.path.join(args.out, "shortcut_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "shortcut_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        train = synthetic_fbx(F=16, B=9, seed=args.seed + 1, device=device)
        bal_f, bal_b = sample_cells(train.F, train.B, 6, seed=args.seed + 2)
        side = indoor_scenes(n_synthetic=3)
        args.pairs, args.batch, per_fg = min(args.pairs, 8), min(args.batch, 8), 6
        R["sets"] = {"test": "synthetic", "train": "synthetic"}
    else:
        data, info = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                   drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        train, bal_f, bal_b = load_training_set(args.data, info["candidate_plates"], per_breed=args.train_per_breed,
                                                per_scene=args.train_bg_per_scene, plates_per_animal=args.train_plates_per_animal,
                                                bg_dir=args.bg_dir, seed=args.seed, device=device)
        shared_plates = sorted(set(train.bg_uid) & set(info["candidate_plates"]))
        shared_animals = sorted({f.uid for f in train.fgs} & {f.uid for f in data.fgs})
        assert not shared_plates and not shared_animals, f"training and test sets overlap: {shared_plates[:3]} {shared_animals[:3]}"
        side = indoor_scenes(args.bg_dir)
        per_fg = args.train_plates_per_animal
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid),
                     "train_cutouts": [f.uid for f in train.fgs], "train_plates": list(train.bg_uid)}
    in_te, in_tr = side[data.scene], side[train.scene]              # indoor or not, for every test and training plate
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)
    # The training sets: the balanced one (plates drawn at random, the same images the scene head
    # and the probes use) and one per bias.
    cells = {"balanced": (bal_f, bal_b)}
    for k, rho in enumerate(args.bias):
        cells[f"bias_{rho:g}"] = biased_cells(train.species, in_tr, per_fg, rho, seed=args.seed + 50 + k)
    sets = list(cells)
    R["training_sets"] = {name: {"images": int(len(f)), "share_on_own_side": float(own_side(train.species, in_tr, f, b).mean()),
                                 "cats": int((train.species[f] == 0).sum()), "dogs": int((train.species[f] == 1).sum())}
                          for name, (f, b) in cells.items()}
    print(f"test grid: {data.F} cutouts x {data.B} plates ({int(in_te.sum())} indoor, {int((~in_te).sum())} outdoor) = {len(ff)} images")
    print("training sets: " + "; ".join(f"{n}: {v['images']} images, {v['share_on_own_side']:.3f} on their own side" for n, v in R["training_sets"].items()))
    R["n"] = {"test_images": int(len(ff)), "test_cutouts": data.F, "test_plates": data.B, "indoor_test_plates": int(in_te.sum()),
              "train_cutouts": train.F, "train_plates": train.B, "indoor_train_plates": int(in_tr.sum())}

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
    sites = sorted(set(list(range(0, L + 1, args.site_step)) + [L]))
    all_sites = list(range(L + 1))
    fix_sites = list(range(args.from_site, L))
    readers = [r for r in READERS if lay.n_reg or r != "cls+reg"]
    print(f"model {name}: {L} blocks, width {D}, {lay.n_reg} registers; device {device}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "sites": sites, "fix_sites": fix_sites}

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    def features(dset: FBX, f: np.ndarray, b: np.ndarray, plan_for=None) -> Dict[str, torch.Tensor]:
        """CLS, mean register and mean patch token of the final tokens of the images (f, b), on the CPU."""
        parts: Dict[str, List[torch.Tensor]] = {}
        for sl in batched(len(f), 2 * args.batch):
            x = dset.images(f[sl], b[sl])
            tok = fwd(ic.run, x, None, plan_for(x.shape[0]) if plan_for else None)["rec"]
            for k, v in final_features(ic, tok).items():
                parts.setdefault(k, []).append(v.cpu())
        return {k: torch.cat(v) for k, v in parts.items()}

    # ------------------------------------------------------------------ 1. plant: fit the heads
    # Features are computed once for every training image that any of the sets uses.
    code = np.unique(np.concatenate([f * train.B + b for f, b in cells.values()]))
    u_f, u_b = code // train.B, code % train.B
    feats_tr = features(train, u_f, u_b)
    # Register means for the fix, from the balanced training images (never from test images).
    mean_vals = None
    if lay.n_reg:
        moments = Moments(fix_sites, lay.n_prefix, D)
        for sl in batched(len(bal_f), 2 * args.batch):
            moments.add(ic, train.images(bal_f[sl], bal_b[sl]), fwd)
        mean_vals, _ = moments.finish(lay.n_tokens)
    heads: Dict[Tuple[str, str], LinearHead] = {}
    R["heads"] = {}
    for sname, (f, b) in cells.items():
        rows = np.searchsorted(code, f * train.B + b)
        for reader in readers:
            X = reader_features(feats_tr, reader)[rows].numpy()
            h = LinearHead(X, train.species[f], args.C, device)
            assert h._classes.tolist() == [0, 1], "the head must know both species"
            heads[(sname, reader)] = h
            R["heads"][f"{sname}/{reader}"] = {"train_images": int(len(f)), "train_accuracy": h.train_acc}
    print(f"heads fitted: {len(sets)} training sets x {len(readers)} readers, on {len(code)} distinct training images")

    # ------------------------------------------------------------------ 2. confirm: score on the test grid
    feats_te = features(data, ff, bb)
    conditions = {"clean": feats_te}
    if lay.n_reg:
        reg_plan = lambda n: clamp(fix_sites, token_mask(lay, n, reg=True), source="value", values=mean_vals)
        conditions["mean_registers"] = features(data, ff, bb, plan_for=reg_plan)
    los: Dict[str, np.ndarray] = {}
    for cname, feats in conditions.items():
        for (sname, reader), h in heads.items():
            if cname != "clean" and reader != "cls":
                continue                                             # the fix is judged on the model's own output
            lo = dog_logodds(h, reader_features(feats, reader).to(device)).cpu().numpy().reshape(data.F, data.B)
            los[f"{cname}/{sname}/{reader}"] = lo
            arrays[f"grid/{cname}/{sname}/{reader}/logodds"] = lo.astype(np.float32)
    arrays["grid/species"], arrays["grid/indoor"] = data.species, in_te
    est, draws = grid_bootstrap(los, data.species, in_te, args.boot, args.seed)
    grid = {}
    for key in los:
        grid[key] = {}
        for s, v in est[key].items():
            lo90, hi90 = interval(draws[key][s])
            grid[key][s] = {"value": v, "lo90": lo90, "hi90": hi90}

    def contrast(a: str, b: str) -> Dict[str, Dict[str, float]]:
        """a minus b for the worst group, the conflict groups, the pull and the pull as a share of the gap."""
        out = {}
        for s in ("worst", "conflict", "mean", "pull", "pull_over_gap"):
            lo90, hi90 = interval(draws[a][s] - draws[b][s])
            out[s] = {"value": est[a][s] - est[b][s], "lo90": lo90, "hi90": hi90}
        return out

    contrasts = {}
    for sname in sets[1:]:
        contrasts[f"{sname} minus balanced (reader cls)"] = contrast(f"clean/{sname}/cls", "clean/balanced/cls")
    for sname in sets:
        for reader in readers[1:]:
            contrasts[f"{reader} minus cls ({sname})"] = contrast(f"clean/{sname}/{reader}", f"clean/{sname}/cls")
        if lay.n_reg:
            contrasts[f"mean registers minus clean ({sname})"] = contrast(f"mean_registers/{sname}/cls", f"clean/{sname}/cls")
    R["grid"], R["contrasts"] = grid, contrasts
    # Did the shortcut take? By accuracy: the worst group falls more than 5 points below the balanced
    # head's. By the pull: its 90% interval lies above zero.
    R["took"] = {}
    for sname in sets[1:]:
        c = contrasts[f"{sname} minus balanced (reader cls)"]
        R["took"][sname] = {"by_accuracy": bool(c["worst"]["value"] < -0.05), "by_pull": bool(grid[f"clean/{sname}/cls"]["pull"]["lo90"] > 0)}

    def show(key: str, label: str):
        g = grid[key]
        print(f"  {label:34s}" + "".join(f"{g[s]['value']:9.3f}" for s in GROUPS4) + f"{g['worst']['value']:9.3f}"
              f"   {g['pull']['value']:+7.2f} [{g['pull']['lo90']:+.2f}, {g['pull']['hi90']:+.2f}]   {g['pull_over_gap']['value']:+7.3f}")

    print("\nTEST GRID  accuracy by group, and the pull of the scene on the log-odds for 'dog' (outdoor minus indoor)")
    print(f"  {'head (training set / reader)':34s}" + "".join(f"{g.replace('_', ' ')[:8]:>9s}" for g in GROUPS4) + f"{'worst':>9s}   {'pull (logits) [90%]':>24s}   {'pull/gap':>8s}")
    for sname in sets:
        for reader in readers:
            show(f"clean/{sname}/{reader}", f"{sname} / {reader}")
    if lay.n_reg:
        print(f"  with the registers held at their mean from block {args.from_site} on:")
        for sname in sets:
            show(f"mean_registers/{sname}/cls", f"{sname} / cls")
    for sname, t in R["took"].items():
        print(f"  did the shortcut take in {sname}?  by accuracy (worst group over 5 points below the balanced head's): {'yes' if t['by_accuracy'] else 'no'};  "
              f"by the pull (its 90% interval lies above zero): {'yes' if t['by_pull'] else 'no'}")
    checkpoint("heads and test grid")

    # ------------------------------------------------------------------ 3. trace the route
    pr = pairs_across_sides(data, in_te, args.pairs, seed=args.seed + 5)
    sham = data.pairs_delta_both(args.pairs, seed=args.seed + 6)
    same = data.shared_fg(pr["f_rec"])                               # the animal's interior: identical pixels in both images
    groups = {"cls": dict(cls=True), "pix_same": dict(patches=same), "pix_diff": dict(patches=~same)}
    if lay.n_reg:
        groups["reg"], groups["reg_sham"] = dict(reg=True), dict(reg=True)      # sham: registers of an unrelated image
    ids = [("fg", pr["f_rec"]), ("bg", pr["b_rec"]), ("bg", pr["b_don"])]
    ids_sham = ids + [("fg", sham["f_don"]), ("bg", sham["b_don"])]
    hkeys = [f"{s}/{r}" for s in sets for r in readers]
    keys = ["num", "den"] + [f"{q}:{k}" for k in hkeys for q in ("num", "den")]
    acc = {(g, mode, s): {k: [] for k in keys} for g in groups for mode in ("single", "clamp") for s in sites}
    route_gap = 0.0

    def read(tokens) -> Dict[str, torch.Tensor]:
        """Every head's two logits for a final token sequence, {head: (n, 2)}."""
        feats = final_features(ic, tokens)
        return {f"{s}/{r}": heads[(s, r)].logits(reader_features(feats, r)) for s in sets for r in readers}

    for sl in batched(args.pairs, args.batch):
        nb = sl.stop - sl.start
        xr = data.images(pr["f_rec"][sl], pr["b_rec"][sl])
        xd = data.images(pr["f_don"][sl], pr["b_don"][sl])
        st_r = st_d = st_s = None
        st_r, tok_r = fwd(ic.collect, xr, sites, return_tokens=True)
        st_d, tok_d = fwd(ic.collect, xd, all_sites, return_tokens=True)
        xs = data.images(sham["f_don"][sl], sham["b_don"][sl]) if lay.n_reg else None   # the unrelated image of the sham
        if lay.n_reg:
            st_s = fwd(ic.collect, xs, all_sites)
        z_r, z_d = ic.cls(tok_r).float(), ic.cls(tok_d).float()
        h_r, h_d = read(tok_r), read(tok_d)
        for g, spec in groups.items():
            kw = {k: (v[sl] if torch.is_tensor(v) else v) for k, v in spec.items()}
            mask = token_mask(lay, nb, **kw)
            for s in sites:
                for mode in ("single", "clamp"):
                    plan = single_site(s, mask) if (mode == "single" or s == L) else clamp(range(s, L), mask)
                    if args.full_run:
                        tok_i = fwd(ic.run, xr, xs if g == "reg_sham" else xd, plan)["rec"]
                    else:
                        tok_i = fwd(ic.run_from, s, st_r[s], plan, st_s if g == "reg_sham" else st_d)
                    if not args.full_run and sl.start == 0 and g == "cls" and s in (sites[0], sites[len(sites) // 2]):
                        # the fast route against running the whole model again, on this run's weights
                        full = fwd(ic.run, xr, xd, plan)["rec"]
                        route_gap = max(route_gap, float((tok_i.float() - full.float()).abs().max()))
                    a = acc[(g, mode, s)]
                    m = transmitted_fraction(ic.cls(tok_i).float(), z_r, z_d)
                    a["num"].append(m["num"].cpu()); a["den"].append(m["den"].cpu())
                    for k, lg in read(tok_i).items():
                        mk = transmitted_fraction(lg, h_r[k], h_d[k])
                        a[f"num:{k}"].append(mk["num"].cpu()); a[f"den:{k}"].append(mk["den"].cpu())
        print(f"  route: {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
    st_r = st_d = st_s = None
    scale = float(z_r.abs().mean())
    if args.full_run:
        R["route_mode"] = "full run for every swap"
        print("route traced by running the whole model for every swap; there is no fast route to check")
    else:
        R["route_mode"] = "fast (continue from recorded clean streams)"
        R["fast_route_max_abs_diff"], R["fast_route_ok"] = route_gap, bool(route_gap < (2e-2 if amp else 1e-3) * max(scale, 1.0))
        print(f"fast route against the full run: largest difference {route_gap:.1e} ({'PASS' if R['fast_route_ok'] else 'FAIL'})")

    cat = lambda a, k: torch.cat(a[k]).numpy()
    route: Dict = {}
    for (g, mode, s), a in acc.items():
        row = {"site": s}
        ids_row = ids_sham if g == "reg_sham" else ids
        for label, nk, dk in [("embedding", "num", "den")] + [(k, f"num:{k}", f"den:{k}") for k in hkeys]:
            num, den = cat(a, nk), cat(a, dk)
            if float(den.sum()) <= 0:
                continue
            row[label] = {"tf": float(num.sum() / den.sum())}
            if label == "embedding" or label.endswith("/cls"):       # intervals for the model's own output
                ci = pigeonhole_bootstrap(num, den, ids_row, n_boot=args.boot, level=0.90, seed=args.seed)
                row[label].update({"lo90": ci["lo"], "hi90": ci["hi"], "verdict": equivalence(ci["lo"], ci["hi"], 0.02, used=0.05)})
                if g == "reg":                                       # registers of the donor against registers of an unrelated image
                    d = pigeonhole_bootstrap(num - cat(acc[("reg_sham", mode, s)], nk), den, ids_sham, n_boot=args.boot, level=0.90, seed=args.seed)
                    row[label].update({"tf_minus_sham": d["estimate"], "minus_sham_lo90": d["lo"], "minus_sham_hi90": d["hi"]})
        route.setdefault(g, {}).setdefault(mode, []).append(row)
    R["route"] = route
    # How much the two clean images of a pair differ in what each head reads (the denominator of
    # the fraction). A head that ignores the scene has almost nothing to transmit.
    first = acc[("cls", "single", sites[0])]
    # The two logits are plus and minus half the log-odds, so the squared difference is (change of log-odds)^2 / 2.
    R["route_clean_difference"] = {k: float(np.sqrt(2 * cat(first, f"den:{k}")).mean()) for k in hkeys}
    arrays["route/sites"] = np.asarray(sites)
    for k in ("f_rec", "b_rec", "f_don", "b_don"):
        arrays[f"route/{k}"] = np.asarray(pr[k])
    arrays["route/f_sham"], arrays["route/b_sham"] = np.asarray(sham["f_don"]), np.asarray(sham["b_don"])
    arrays["route/den"] = cat(first, "den")
    for k in hkeys:
        arrays[f"route/den:{k}"] = cat(first, f"den:{k}")
    for g in groups:
        for mode in ("single", "clamp"):
            arrays[f"route/{g}/{mode}/num"] = np.stack([cat(acc[(g, mode, s)], "num") for s in sites])
            for k in hkeys:
                arrays[f"route/{g}/{mode}/num:{k}"] = np.stack([cat(acc[(g, mode, s)], f"num:{k}") for s in sites])

    traced = f"{sets[-1]}/cls"                                       # the most biased head, read from CLS
    print(f"\nROUTE  transmitted fraction of the scene's effect on the head '{traced}', pooled over {args.pairs} pairs (0 none, 1 all)")
    print(f"  mean change of this head's log-odds between the two clean images of a pair: {R['route_clean_difference'][traced]:.2f} logits "
          f"(balanced head: {R['route_clean_difference']['balanced/cls']:.2f})")
    print("  site  " + "".join(f"{g + '/' + m:>18s}" for g in groups for m in ("single", "clamp")))
    for si, s in enumerate(sites):
        print(f"  {s:4d}  " + "".join(f"{route[g][m][si].get(traced, {}).get('tf', float('nan')):18.3f}" for g in groups for m in ("single", "clamp")))
    checkpoint("all")

    # ------------------------------------------------------------------ quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        colors = {"cls": "#257de0", "reg": "#f47230", "pix_same": "#00b894", "pix_diff": "#f2a600", "reg_sham": "#666666"}
        for j, mode in enumerate(("single", "clamp")):
            for g in groups:
                ax[j].plot(sites, [r.get(traced, {}).get("tf", np.nan) for r in route[g][mode]], marker="o", ms=3, lw=2, color=colors[g], label=g)
            ax[j].axhline(0, color="#c2c2c2", lw=1); ax[j].set_xlabel("site"); ax[j].set_ylabel("transmitted fraction")
            ax[j].set_title(f"route of the scene into '{traced}' ({mode})"); ax[j].legend(fontsize=8)
        labels = [f"{s}\n{r}" for s in sets for r in readers]
        vals = [grid[f"clean/{s}/{r}"]["pull_over_gap"]["value"] for s in sets for r in readers]
        ax[2].bar(range(len(vals)), vals, color="#257de0"); ax[2].set_xticks(range(len(vals))); ax[2].set_xticklabels(labels, fontsize=7)
        ax[2].axhline(0, color="#c2c2c2", lw=1); ax[2].set_ylabel("pull of the scene / gap between dogs and cats"); ax[2].set_title("how much each head leans on the scene")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "shortcut.png"), dpi=130); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote shortcut_results.json, shortcut_arrays.npz and shortcut.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
