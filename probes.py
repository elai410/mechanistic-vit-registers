"""Probes: what can be read out of each token, at each depth (the second half of "stored").

The pilot's STORED section splits each token's variation into a part that follows the animal
and a part that follows the scene. That says how much of the token is about each. A probe
asks the other question: can the label be read from the token with a linear classifier?

For every site and every token summary (CLS, each register, the mean of the object's patches,
the mean of the image's background patches, and the mean of the positions that are background
for every cutout) a linear classifier is fitted to read three labels:

    species   cat or dog
    breed     one of the Oxford-IIIT Pet breeds
    scene     the scene category of the plate

Training and test images share nothing. The probes are fitted on training composites
(trainval cutouts on plates the test grid never shows) and scored on the test grid, so every
test image shows an animal and a plate the probe has not seen. Memorizing images cannot help.

Each probe has a control: the same classifier fitted after the labels were shuffled between
animals (between plates, for the scene). The control shows what a probe scores when the token
offers nothing, and it would expose a leak between training and test images. A token "holds"
a label when its probe beats the control by a clear margin.

Typical use
    python probes.py --fg-per-breed 2 --bg-per-scene 4 --out runs/probes_S_reg
    python probes.py --model vit_large_patch14_reg4_dinov2.lvd142m --site-step 2 --out runs/probes_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py, so the
probes are scored on the images the swaps use.

Outputs: probes_results.json, probes_arrays.npz (per-image hits of every probe) and probes.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python probes.py --synthetic --out ./probes_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn.functional as F

from fbx import FBX, load_test_set, load_training_set, sample_cells, synthetic_fbx
from regpatch import Interchange, group_names, group_summaries
from runinfo import run_info
from stats import pigeonhole_bootstrap

TASKS = ("species", "breed", "scene")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/probes")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--train-per-breed", type=int, default=6, help="training composites: trainval cutouts per breed")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="training composites: plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="training composites: plates each training cutout is pasted on")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularization, as in scikit-learn's LogisticRegression")
    ap.add_argument("--controls", type=int, default=5, help="shuffled-label control probes per probe")
    ap.add_argument("--site-step", type=int, default=1, help="probe every k-th site (use 2 for ViT-L)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--amp", action="store_true", help="half precision on GPU when extracting the tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
# The probe itself
# --------------------------------------------------------------------------------------
def fit_linear_probes(X: torch.Tensor, Y: torch.Tensor, n_classes: int, C: float = 1.0, max_iter: int = 500) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multinomial logistic regression for many independent problems at once.

    X  (G, n, D) features, one block per token group
    Y  (G, R, n) integer labels in [0, n_classes): R label sets per group (the real labels
       and the shuffled ones), all fitted on the same features

    Each problem minimizes  mean cross-entropy + |W|^2 / (2 C n),  which is the objective of
    scikit-learn's LogisticRegression(C=C) divided by C n, so the two give the same classifier.
    (With two classes scikit-learn fits a single weight vector; the penalty is doubled here so
    that this case matches as well.) The intercept is not penalized.

    Returns W (G, R, D, K) and b (G, R, 1, K).
    """
    G, n, D = X.shape
    R = Y.shape[1]
    W = torch.zeros(G, R, D, n_classes, device=X.device, dtype=X.dtype, requires_grad=True)
    b = torch.zeros(G, R, 1, n_classes, device=X.device, dtype=X.dtype, requires_grad=True)
    lam = (2.0 if n_classes == 2 else 1.0) / (2.0 * C * n)
    Xe, target = X[:, None], Y.reshape(-1)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, max_eval=2 * max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xe @ W + b                                          # (G, R, n, K)
        loss = F.cross_entropy(logits.reshape(-1, n_classes), target, reduction="sum") / n + lam * (W * W).sum()
        loss.backward()
        return loss

    with torch.enable_grad():                                        # the scripts switch gradients off globally
        opt.step(closure)
    return W.detach(), b.detach()


def standardize(Xtr: torch.Tensor, Xte: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Center and scale every feature with the training set's mean and spread. X is (G, n, D).

    A feature that does not vary (a register entering the first block is the same vector in
    every image) would be divided by nearly zero, so the spread has a floor tied to the size
    of the token. Such a feature then stays near zero, and the probe has nothing to read.
    """
    mu, sd = Xtr.mean(1, keepdim=True), Xtr.std(1, keepdim=True)
    floor = 1e-4 * Xtr.abs().mean(dim=(1, 2), keepdim=True) + 1e-12
    sd = torch.maximum(sd, floor)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def shuffled_labels(labels: np.ndarray, ids: np.ndarray, n_sets: int, seed: int) -> np.ndarray:
    """Control labels: the labels are shuffled between identities. Returns (n_sets, n).

    labels  (n,) the true label of each training image
    ids     (n,) which animal (or which plate) each image shows; images of one identity
            share a label, and they still do after the shuffle
    """
    ids = np.asarray(ids)
    uniq, first = np.unique(ids, return_index=True)
    label_of = np.asarray(labels)[first]                             # one label per identity
    pos = np.searchsorted(uniq, ids)
    rng = np.random.default_rng(seed)
    return np.stack([label_of[rng.permutation(len(uniq))][pos] for _ in range(n_sets)])


def probe_site(Xtr: torch.Tensor, Xte: torch.Tensor, y_tr: np.ndarray, y_te: np.ndarray, ids_tr: np.ndarray,
               n_classes: int, C: float, n_controls: int, seed: int) -> Dict[str, np.ndarray]:
    """Fit the real probe and its controls for every token group at one site.

    Xtr (G, n_tr, D), Xte (G, n_te, D); y_* are class indices in [0, n_classes), with -1 for a
    test label that never occurs in training (always counted as a miss).
    Returns hits (G, n_te) of the real probe, control hits (G, n_controls, n_te), and the
    real probe's training accuracy (G,).
    """
    Xs_tr, Xs_te = standardize(Xtr, Xte)
    G = Xtr.shape[0]
    sets = np.concatenate([y_tr[None], shuffled_labels(y_tr, ids_tr, n_controls, seed)]) if n_controls else y_tr[None]
    Y = torch.as_tensor(sets, device=Xtr.device, dtype=torch.long)[None].expand(G, -1, -1).contiguous()
    W, b = fit_linear_probes(Xs_tr, Y, n_classes, C)
    pred_te = (Xs_te[:, None] @ W + b).argmax(-1).cpu().numpy()          # (G, R, n_te)
    pred_tr = (Xs_tr @ W[:, 0] + b[:, 0]).argmax(-1).cpu().numpy()       # (G, n_tr), real labels only
    hits = pred_te == y_te[None, None]
    return {"hits": hits[:, 0], "control_hits": hits[:, 1:], "train_acc": (pred_tr == y_tr[None]).mean(1)}


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def token_summaries(ic: Interchange, data: FBX, f: np.ndarray, b: np.ndarray, sites: Sequence[int], fwd, batch: int,
                    common: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Summary vectors of every image at every site, (n, sites, groups, D), on the CPU.

    common  (P,) bool, the positions that are pure background in every image; adds 'bg_common'
    """
    lay, device = ic.layout, data.device
    common_w = None if common is None else common.float().to(device)
    out = None
    for i in range(0, len(f), batch):
        sl = slice(i, min(i + batch, len(f)))
        x = data.images(f[sl], b[sl])
        fg_w = data.fg_interior[f[sl]].float().to(device)
        bg_w = data.bg_pure[f[sl]].float().to(device)
        streams = fwd(ic.collect, x, sites, lambda h: group_summaries(lay, h, fg_w, bg_w, common_w))
        block = torch.stack([streams[s] for s in sites], 1).cpu()       # (n, sites, groups, D)
        if out is None:
            out = torch.zeros(len(f), *block.shape[1:])
        out[sl] = block
    return out


def class_index(train_labels: np.ndarray, test_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Map labels to 0..K-1 using the classes seen in training. Unseen test labels become -1."""
    classes = np.unique(train_labels)
    lut = {int(c): i for i, c in enumerate(classes)}
    return (np.array([lut[int(v)] for v in train_labels]), np.array([lut.get(int(v), -1) for v in test_labels]), len(classes))


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}
    t_start = time.time()

    # ------------------------------------------------------------------ data
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        train = synthetic_fbx(F=16, B=9, seed=args.seed + 1, device=device)
        tr_f, tr_b = sample_cells(train.F, train.B, 6, seed=args.seed + 2)
        R["sets"] = {"test": "synthetic", "train": "synthetic"}
    else:
        data, info = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                   drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        train, tr_f, tr_b = load_training_set(args.data, info["candidate_plates"], per_breed=args.train_per_breed,
                                              per_scene=args.train_bg_per_scene, plates_per_animal=args.train_plates_per_animal,
                                              bg_dir=args.bg_dir, seed=args.seed, device=device)
        shared_plates = sorted(set(train.bg_uid) & set(info["candidate_plates"]))
        shared_animals = sorted({f.uid for f in train.fgs} & {f.uid for f in data.fgs})
        assert not shared_plates and not shared_animals, f"training and test sets overlap: {shared_plates[:3]} {shared_animals[:3]}"
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid),
                     "train_cutouts": [f.uid for f in train.fgs], "train_plates": list(train.bg_uid)}
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)
    print(f"test grid: {data.F} cutouts x {data.B} plates = {len(ff)} images; "
          f"training composites: {train.F} cutouts on {train.B} other plates, {len(tr_f)} images")
    R["n"] = {"test_images": int(len(ff)), "test_cutouts": data.F, "test_plates": data.B,
              "train_images": int(len(tr_f)), "train_cutouts": train.F, "train_plates": train.B}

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
    lay, L = ic.layout, ic.L
    sites = sorted(set(list(range(0, L + 1, args.site_step)) + [L]))
    groups = group_names(lay, common=True)
    # The positions that are pure background for every cutout of both sets. Their summary cannot know
    # the animal before the first block, so anything a probe reads there about the animal arrived later.
    common = data.common_background(train)
    R["n"]["bg_common_patches"] = int(common.sum())
    print(f"model {name}: {L} blocks, {lay.n_reg} registers; {len(groups)} token summaries at {len(sites)} sites; "
          f"{int(common.sum())} positions are background in every image; device {device}")

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    # ------------------------------------------------------------------ features
    X_tr = token_summaries(ic, train, tr_f, tr_b, sites, fwd, args.batch, common)
    X_te = token_summaries(ic, data, ff, bb, sites, fwd, args.batch, common)
    del model, ic
    print(f"tokens extracted in {(time.time() - t_start) / 60:.1f} min")

    # ------------------------------------------------------------------ labels
    # For each task: class indices of the training and test images, the identity whose labels are
    # shuffled for the control (the animal, or the plate for the scene), and the weights that turn
    # a sum of hits into the reported accuracy (balanced over cat and dog for the species).
    labels = {}
    for task, y_tr_raw, y_te_raw, ids_tr in (("species", train.species[tr_f], data.species[ff], tr_f),
                                              ("breed", train.breed[tr_f], data.breed[ff], tr_f),
                                              ("scene", train.scene[tr_b], data.scene[bb], tr_b)):
        y_tr, y_te, k = class_index(y_tr_raw, y_te_raw)
        w = np.ones(len(y_te))
        if task == "species":
            counts = np.maximum(np.bincount(np.maximum(y_te, 0), minlength=k), 1)
            w = 1.0 / (k * counts[np.maximum(y_te, 0)])
        labels[task] = {"y_tr": y_tr, "y_te": y_te, "ids_tr": ids_tr, "k": k, "w": w / w.sum()}
    R["classes"] = {t: labels[t]["k"] for t in TASKS}
    R["chance"] = {t: 1.0 / labels[t]["k"] for t in TASKS}
    unseen = {t: int((labels[t]["y_te"] < 0).sum()) for t in TASKS}
    R["test_images_with_a_label_absent_from_training"] = unseen
    if any(unseen.values()):
        print(f"note: test images whose label never occurs in the training composites (always counted as a miss): {unseen}")

    # ------------------------------------------------------------------ fit, site by site
    hits = {t: np.zeros((len(sites), len(groups), len(ff)), dtype=bool) for t in TASKS}
    ctrl = {t: np.zeros((len(sites), len(groups), args.controls)) for t in TASKS}
    train_acc = {t: np.zeros((len(sites), len(groups))) for t in TASKS}
    for si, s in enumerate(sites):
        Xtr = X_tr[:, si].permute(1, 0, 2).contiguous().to(device)      # (groups, n, D)
        Xte = X_te[:, si].permute(1, 0, 2).contiguous().to(device)
        for ti, task in enumerate(TASKS):
            lb = labels[task]
            out = probe_site(Xtr, Xte, lb["y_tr"], lb["y_te"], lb["ids_tr"], lb["k"], args.C, args.controls,
                             seed=args.seed + 7919 * si + 104729 * ti)
            hits[task][si] = out["hits"]
            ctrl[task][si] = (out["control_hits"] * lb["w"]).sum(-1)
            train_acc[task][si] = out["train_acc"]
        print(f"  site {s:2d} fitted ({(time.time() - t_start) / 60:.1f} min)")

    # ------------------------------------------------------------------ summarize
    ids = [("fg", ff), ("bg", bb)]
    res: Dict[str, Dict[str, List[Dict]]] = {t: {g: [] for g in groups} for t in TASKS}
    for task in TASKS:
        w = labels[task]["w"]
        for gi, g in enumerate(groups):
            for si, s in enumerate(sites):
                ci = pigeonhole_bootstrap(w * hits[task][si, gi], w, ids, n_boot=args.boot, level=0.90, seed=args.seed)
                c = ctrl[task][si, gi]
                row = {"site": s, "acc": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"], "train_acc": float(train_acc[task][si, gi])}
                if args.controls:
                    row.update({"control": float(c.mean()), "control_min": float(c.min()), "control_max": float(c.max()),
                                "gap": ci["estimate"] - float(c.mean()), "gap_lo90": ci["lo"] - float(c.mean())})
                res[task][g].append(row)
    R["probes"] = res
    R["sites"] = sites
    R["groups"] = groups

    shown = sorted({0, len(sites) * 2 // 3, len(sites) - 2, len(sites) - 1})
    for task in TASKS:
        what = "balanced accuracy" if task == "species" else "accuracy"
        print(f"\nPROBE  {task}  ({what} on the test grid | control; chance {R['chance'][task]:.3f})")
        print(f"  {'':11s}" + "".join(f"{'site ' + str(sites[i]):>16s}" for i in shown))
        for g in groups:
            cells = []
            for i in shown:
                r = res[task][g][i]
                cells.append(f"{r['acc']:8.3f} |{r['control']:6.3f}" if "control" in r else f"{r['acc']:16.3f}")
            print(f"  {g:11s}" + "".join(cells))
    if lay.n_reg and args.controls:
        # The rule fixed in advance for "registers store it": at some site past the first, a register's
        # probe beats its control by at least 10 points for the breed or for the scene.
        print("\nregisters, largest gap over the control at any site past 0 (10 points is the preset bar):")
        best = {}
        for g in groups:
            if not g.startswith("reg"):
                continue
            best[g] = {}
            for task in ("breed", "scene"):
                rows = [r for r in res[task][g] if r["site"] > 0]
                top = max(rows, key=lambda r: r["gap"])
                best[g][task] = {"gap": top["gap"], "gap_lo90": top["gap_lo90"], "site": top["site"], "acc": top["acc"], "control": top["control"]}
            print(f"  {g}: " + ", ".join(f"{t} {best[g][t]['gap']:+.3f} at site {best[g][t]['site']} (lower end of the interval {best[g][t]['gap_lo90']:+.3f})"
                                         for t in ("breed", "scene")))
        R["registers_best_gap"] = best

    # ------------------------------------------------------------------ save + plot
    R["minutes"] = (time.time() - t_start) / 60
    with open(os.path.join(args.out, "probes_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    arrays = {"sites": np.asarray(sites), "animal": ff, "plate": bb}
    for task in TASKS:
        arrays[f"{task}/hits"] = hits[task]                              # (sites, groups, test images)
        arrays[f"{task}/control_acc"] = ctrl[task]                       # (sites, groups, controls)
        arrays[f"{task}/weight"] = labels[task]["w"]
    np.savez_compressed(os.path.join(args.out, "probes_arrays.npz"), **arrays)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(TASKS), figsize=(4.6 * len(TASKS), 3.6))
        for ax, task in zip(axes, TASKS):
            for g in groups:
                rows = res[task][g]
                xs = [r["site"] for r in rows]
                line, = ax.plot(xs, [r["acc"] for r in rows], marker="o", ms=3, label=g)
                ax.fill_between(xs, [r["lo90"] for r in rows], [r["hi90"] for r in rows], color=line.get_color(), alpha=0.15)
                if args.controls:
                    ax.plot(xs, [r["control"] for r in rows], color=line.get_color(), ls=":", lw=1)
            ax.axhline(R["chance"][task], color="k", lw=0.5)
            ax.set_ylim(0, 1.02); ax.set_title(f"{task} (dotted: control)"); ax.set_xlabel("site (depth)")
        axes[0].set_ylabel("probe accuracy on the test grid")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(args.out, "probes.png"), dpi=150); plt.close(fig)
    except Exception as e:                                               # plotting must never lose the numbers
        print("plotting skipped:", repr(e))
    print(f"\ndone in {R['minutes']:.1f} min. Results in {args.out}/probes_results.json")


if __name__ == "__main__":
    main()
