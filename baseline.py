"""Baseline: does replacing what the registers hold change the model's answers?

This is the test the project started from, run on the project's own data. A frozen DINOv2
model looks at pet photos. At the input of every block after the first, the register tokens
are overwritten, and two linear heads trained on clean features (cat versus dog, and 37
breeds) are read from the final CLS token.

Conditions
  clean       nothing is changed
  own_reg     registers overwritten with their own values; must equal clean exactly
  zero_reg    registers set to zero
  mean_reg    each register set to its mean over a calibration set, per site
  noise_reg   Gaussian noise with that mean and the matching per-dimension spread
  other_reg   registers taken from a photo of the other species, the same donor at every site
  mean_cls    reference: the CLS token held at its calibration mean; its content should matter

The design follows Parodi et al. (2026, arXiv:2604.14433) in spirit: the same family of
replacements, applied at every block, read from frozen features. It is not a reproduction.
The data, the two heads, the cross-species donor and the statistics are this project's own.
BASELINE.md lists the differences.

Two evaluation sets
  natural     Oxford-IIIT Pet test photos (heads and calibration use the trainval split)
  composites  test-split animal cutouts pasted on scene plates, the images the main
              experiments use (same heads)

Typical use
    python baseline.py --out runs/baseline_S_reg
    python baseline.py --model vit_large_patch14_reg4_dinov2.lvd142m --amp --out runs/baseline_L_reg
Quick look on a small machine
    python baseline.py --train-per-breed 20 --test-per-breed 20 --sets natural --out runs/baseline_quick
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch

from fbx import (
    FBX, DEFAULT_SCENES, IMAGENET_MEAN, IMAGENET_STD, load_folder_backgrounds, load_pet_foregrounds,
    load_places_backgrounds,
)
from regpatch import Interchange, clamp, merge_plans, single_site, token_mask, transmitted_fraction
from runinfo import run_info
from stats import equivalence, pigeonhole_bootstrap

REGISTER_CONDITIONS = ["own_reg", "zero_reg", "mean_reg", "noise_reg", "other_reg"]
PER_IMAGE_KEYS = ["correct_sp", "correct_br", "pred_sp", "pred_br", "margin", "cos", "shift"]
VERDICT = {"negligible": "flat", "present": "changed", "inconclusive": "inconclusive"}


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/baseline")
    ap.add_argument("--sets", nargs="+", default=["natural", "composites"], choices=["natural", "composites"])
    ap.add_argument("--train-per-breed", type=int, default=0, help="trainval photos per breed for the heads (0 = all)")
    ap.add_argument("--test-per-breed", type=int, default=0, help="test photos per breed (0 = all)")
    ap.add_argument("--calib", type=int, default=2000, help="trainval photos used for the mean and noise statistics")
    ap.add_argument("--from-site", type=int, default=1, help="first block input at which tokens are replaced")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularization of the two logistic-regression heads")
    ap.add_argument("--margin", type=float, default=0.01, help="'flat' means within this many accuracy units of clean")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="composites: animal cutouts per breed")
    ap.add_argument("--bg-per-scene", type=int, default=2, help="composites: plates per scene category")
    ap.add_argument("--bg-dir", default=None, help="composites: your own plates, one sub-folder per scene")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="composites: plate numbers to leave out")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="composites: cutout numbers to leave out")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="half precision on GPU (use for ViT-L and larger)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-weights", action="store_true", help="random weights, to test the code path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
class PetPhotos(torch.utils.data.Dataset):
    """Oxford-IIIT Pet photos prepared the usual way: resize to 256, center crop 224, normalize.

    With ``donors=True`` every photo is paired once, with a fixed seed, with a photo of the
    other species. That second photo is the source of the 'other_reg' registers.
    """

    def __init__(self, root: str, split: str, per_breed: int = 0, seed: int = 0, donors: bool = False, download: bool = True):
        from torchvision import transforms as T
        from torchvision.datasets import OxfordIIITPet

        self.ds = OxfordIIITPet(root, split=split, target_types=["category", "binary-category"], download=download)
        breed = np.asarray(self.ds._labels)
        rng = np.random.default_rng(seed)
        if per_breed > 0:
            keep = [rng.choice(np.nonzero(breed == b)[0], size=min(per_breed, int((breed == b).sum())), replace=False)
                    for b in np.unique(breed)]
            self.index = np.sort(np.concatenate(keep))
        else:
            self.index = np.arange(len(self.ds))
        self.breed = breed[self.index]
        self.species = np.asarray(self.ds._bin_labels)[self.index]       # 0 cat, 1 dog
        self.uid = [self.ds._images[int(i)].stem for i in self.index]
        self.donor: Optional[np.ndarray] = None
        if donors:
            self.donor = np.array([rng.choice(np.nonzero(self.species != s)[0]) for s in self.species])
        self.tf = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
            T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.index)

    def _image(self, i: int) -> torch.Tensor:
        image, _ = self.ds[int(self.index[i])]
        return self.tf(image.convert("RGB"))

    def __getitem__(self, i: int):
        if self.donor is None:
            return self._image(i), i
        return self._image(i), self._image(int(self.donor[i])), i


def batched(n: int, size: int) -> Iterator[slice]:
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


# --------------------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------------------
class Heads:
    """Two linear heads on standardized clean CLS features: cat versus dog, and breed.

    Fitted once on clean features and never changed, so any change in their output under an
    intervention comes from the backbone.
    """

    def __init__(self, Z: np.ndarray, species: np.ndarray, breed: np.ndarray, C: float, device: str):
        from sklearn.linear_model import LogisticRegression

        self.mu = Z.mean(0)
        self.sd = np.maximum(Z.std(0), 1e-6)
        X = (Z - self.mu) / self.sd
        sp = LogisticRegression(C=C, max_iter=5000).fit(X, species)
        br = LogisticRegression(C=C, max_iter=5000).fit(X, breed)
        self.train_acc = {"species": float(sp.score(X, species)), "breed": float(br.score(X, breed))}
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self._mu, self._sd = t(self.mu), t(self.sd)
        self._w_sp, self._b_sp = t(sp.coef_[0]), float(sp.intercept_[0])
        self._W_br, self._b_br = t(br.coef_), t(br.intercept_)
        self._sp_classes = torch.as_tensor(sp.classes_, device=device)       # the log-odds are for classes_[1]
        self._br_classes = torch.as_tensor(br.classes_, device=device)
        self.device = device

    def metrics(self, z: torch.Tensor, species: np.ndarray, breed: np.ndarray) -> Dict[str, torch.Tensor]:
        x = (z - self._mu) / self._sd
        d = x @ self._w_sp + self._b_sp                                       # log-odds of classes_[1]
        pred_sp = self._sp_classes[(d > 0).long()]
        pred_br = self._br_classes[(x @ self._W_br.T + self._b_br).argmax(-1)]
        y_sp = torch.as_tensor(species, device=self.device)
        y_br = torch.as_tensor(breed, device=self.device)
        margin = torch.where(y_sp == self._sp_classes[1], d, -d)              # logit of the true species minus the other
        return {"correct_sp": pred_sp == y_sp, "correct_br": pred_br == y_br, "pred_sp": pred_sp, "pred_br": pred_br, "margin": margin}


# --------------------------------------------------------------------------------------
# One batch, all conditions
# --------------------------------------------------------------------------------------
def condition_plans(lay, x, xd, sites, mean_vals, std_vals, seed: int) -> Dict[str, Tuple[dict, Optional[torch.Tensor]]]:
    """The intervention behind each condition, {condition: (plan, donor images or None)}.

    Every plan replaces a token group at the input of each block in ``sites``.
    mean_vals and std_vals map a site to an (n_tokens, D) tensor of calibration statistics.
    """
    n = x.shape[0]
    plans: Dict[str, Tuple[dict, Optional[torch.Tensor]]] = {}
    if lay.n_reg and xd is not None:
        reg_m = token_mask(lay, n, reg=True)
        plans["own_reg"] = (clamp(sites, reg_m), x)                                   # donor = the image itself
        plans["zero_reg"] = (clamp(sites, reg_m, source="zero"), None)
        plans["mean_reg"] = (clamp(sites, reg_m, source="value", values=mean_vals), None)
        plans["noise_reg"] = (merge_plans(*[
            single_site(s, reg_m, source="noise", mean=mean_vals[s], std=std_vals[s], seed=seed + 7919 * s) for s in sites
        ]), None)
        plans["other_reg"] = (clamp(sites, reg_m), xd)                                # donor = a photo of the other species
    plans["mean_cls"] = (clamp(sites, token_mask(lay, n, cls=True), source="value", values=mean_vals), None)
    return plans


def run_conditions(ic: Interchange, x, xd, sites, mean_vals, std_vals, seed: int, fwd) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    """Final CLS embedding of every image in x under every condition, {condition: (n, D)}.

    xd holds one donor image per image in x (or None for a model without registers).
    Also returns the donors' clean CLS embeddings.
    """
    out: Dict[str, torch.Tensor] = {}
    z_don = None
    if ic.layout.n_reg and xd is not None:
        pair = fwd(ic.run, x, xd)                       # clean recipients and clean donors in one pass
        out["clean"], z_don = ic.cls(pair["rec"]).float(), ic.cls(pair["don"]).float()
    else:
        out["clean"] = ic.cls(fwd(ic.run, x)["rec"]).float()
    for name, (plan, don) in condition_plans(ic.layout, x, xd, sites, mean_vals, std_vals, seed).items():
        out[name] = ic.cls(fwd(ic.run, x, don, plan)["rec"]).float()
    return out, z_don


def evaluate(batches, ic, heads: Heads, sites, mean_vals, std_vals, seed: int, fwd) -> Tuple[Dict[str, Dict[str, np.ndarray]], float]:
    """Run every condition over an evaluation set. Returns per-image arrays and the own_reg gap."""
    store: Dict[str, Dict[str, List[torch.Tensor]]] = {}
    own_gap = 0.0
    for bi, (x, xd, species, breed) in enumerate(batches):
        zs, z_don = run_conditions(ic, x, xd, sites, mean_vals, std_vals, seed + 1000003 * bi, fwd)
        z0 = zs["clean"]
        if "own_reg" in zs:
            own_gap = max(own_gap, float((zs["own_reg"] - z0).abs().max() / (1.0 + z0.abs().max())))
        for c, z in zs.items():
            m = heads.metrics(z, species, breed)
            m["cos"] = torch.nn.functional.cosine_similarity(z, z0, dim=-1)
            m["shift"] = (z - z0).norm(dim=-1) / z0.norm(dim=-1).clamp_min(1e-12)
            if c == "other_reg":
                t = transmitted_fraction(z, z0, z_don)
                m["tf_num"], m["tf_den"], m["off"] = t["num"], t["den"], t["off"]
            dst = store.setdefault(c, {})
            for k, v in m.items():
                dst.setdefault(k, []).append(v.cpu())
    return {c: {k: torch.cat(v).numpy() for k, v in d.items()} for c, d in store.items()}, own_gap


def summarize(arr, species: np.ndarray, ids, margin: float, n_boot: int, seed: int) -> Dict[str, Dict[str, float]]:
    """Accuracies per condition and their differences from clean, with 90% intervals.

    Cat versus dog uses balanced accuracy, because the dataset has about twice as many dog
    photos as cat photos. The verdict compares the interval with a margin fixed in advance:
    'flat' if it lies inside (-margin, +margin), 'changed' if it lies outside, else
    'inconclusive'.
    """
    counts = np.maximum(np.bincount(species, minlength=2), 1)
    w = 0.5 / counts[species]                                    # weights that turn a sum into balanced accuracy
    base = arr["clean"]
    rows: Dict[str, Dict[str, float]] = {}
    for c, a in arr.items():
        row = {
            "species_bal_acc": float((w * a["correct_sp"]).sum()),
            "breed_acc": float(a["correct_br"].mean()),
            "species_margin": float(a["margin"].mean()),
            "species_flip_rate": float((a["pred_sp"] != base["pred_sp"]).mean()),
            "breed_flip_rate": float((a["pred_br"] != base["pred_br"]).mean()),
            "cos_to_clean": float(a["cos"].mean()),
            "rel_shift": float(a["shift"].mean()),
        }
        if c != "clean":
            row["species_margin_change"] = float((a["margin"] - base["margin"]).mean())
            pairs = (("species", w * (a["correct_sp"].astype(float) - base["correct_sp"]), w),
                     ("breed", a["correct_br"].astype(float) - base["correct_br"], np.ones(len(w))))
            for key, num, den in pairs:
                ci = pigeonhole_bootstrap(num, den, ids, n_boot=n_boot, level=0.90, seed=seed)
                row[f"{key}_diff"], row[f"{key}_lo90"], row[f"{key}_hi90"] = ci["estimate"], ci["lo"], ci["hi"]
                row[f"{key}_verdict"] = VERDICT[equivalence(ci["lo"], ci["hi"], margin)]
        if "tf_num" in a:
            row["tf_toward_donor"] = float(a["tf_num"].sum() / max(float(a["tf_den"].sum()), 1e-12))
            row["off_axis"] = float(a["off"].mean())
        rows[c] = row
    return rows


def print_table(title: str, rows: Dict[str, Dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"  {'condition':10s} {'cat/dog':>8s} {'diff [90% interval]':>26s} {'':12s} {'breed':>7s} {'diff [90% interval]':>26s} {'':12s} {'margin':>7s} {'cosine':>7s}")
    for c, r in rows.items():
        if c == "clean":
            print(f"  {c:10s} {r['species_bal_acc']:8.3f} {'':26s} {'':12s} {r['breed_acc']:7.3f} {'':26s} {'':12s} {r['species_margin']:7.2f} {r['cos_to_clean']:7.3f}")
            continue
        sp = f"{r['species_diff']:+.3f} [{r['species_lo90']:+.3f}, {r['species_hi90']:+.3f}]"
        br = f"{r['breed_diff']:+.3f} [{r['breed_lo90']:+.3f}, {r['breed_hi90']:+.3f}]"
        print(f"  {c:10s} {r['species_bal_acc']:8.3f} {sp:>26s} {r['species_verdict']:12s} {r['breed_acc']:7.3f} {br:>26s} {r['breed_verdict']:12s} {r['species_margin']:7.2f} {r['cos_to_clean']:7.3f}")
    if "other_reg" in rows and "tf_toward_donor" in rows["other_reg"]:
        r = rows["other_reg"]
        print(f"  other_reg moved the embedding {r['tf_toward_donor']:+.3f} of the way toward the donor photo's (off-axis {r['off_axis']:.3f}).")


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
    R: Dict = {"args": vars(args), "run": run_info()}
    t_start = time.time()

    name = args.model.split(".")[0] if args.random_weights else args.model
    model = timm.create_model(name, pretrained=not args.random_weights, img_size=224, num_classes=0).eval().to(device)
    if args.random_weights:
        for blk in model.blocks:
            blk.ls1.gamma.fill_(1.0); blk.ls2.gamma.fill_(1.0)
        if getattr(model, "reg_token", None) is not None:
            model.reg_token.normal_(std=1.0)
    ic = Interchange(model)
    lay, L, D = ic.layout, ic.L, model.embed_dim
    sites = list(range(args.from_site, L))
    print(f"model {name}: {L} blocks, width {D}, {lay.n_reg} registers; tokens replaced at the input of blocks {sites[0]} to {sites[-1]}; device {device}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "sites": sites}

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    # ------------------------------------------------------------------ 1. clean training features and calibration
    train = PetPhotos(args.data, "trainval", per_breed=args.train_per_breed, seed=args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch, shuffle=True, generator=gen, num_workers=args.workers)
    Z = torch.zeros(len(train), D)
    s1 = {s: torch.zeros(lay.n_prefix, D, dtype=torch.float64) for s in sites}
    s2 = {s: torch.zeros(lay.n_prefix, D, dtype=torch.float64) for s in sites}
    n_cal = 0
    for x, idx in loader:
        x = x.to(device)
        Z[idx] = ic.cls(fwd(ic.run, x)["rec"]).float().cpu()
        if n_cal < args.calib:                                     # shuffled loader, so this is a random sample
            streams = fwd(ic.collect, x, sites, lambda h: h[:, :lay.n_prefix].float())
            for s in sites:
                h = streams[s].double().cpu()
                s1[s] += h.sum(0); s2[s] += (h * h).sum(0)
            n_cal += x.shape[0]
    mean_vals, std_vals = {}, {}
    for s in sites:
        mu = s1[s] / n_cal
        sd = (s2[s] / n_cal - mu * mu).clamp_min(0).sqrt()
        mean_vals[s], std_vals[s] = torch.zeros(lay.n_tokens, D), torch.zeros(lay.n_tokens, D)
        mean_vals[s][: lay.n_prefix], std_vals[s][: lay.n_prefix] = mu.float(), sd.float()
    heads = Heads(Z.numpy(), train.species, train.breed, args.C, device)
    R["train"] = {"photos": len(train), "calibration_photos": n_cal, "head_train_accuracy": heads.train_acc}
    print(f"heads fitted on {len(train)} clean trainval photos (train accuracy: cat/dog {heads.train_acc['species']:.3f}, breed {heads.train_acc['breed']:.3f}); "
          f"mean and noise statistics from {n_cal} photos")

    results: Dict[str, Dict] = {}
    arrays: Dict[str, np.ndarray] = {}
    tol = 2e-2 if amp else 1e-3

    def finish(setname: str, title: str, arr, species, ids, own_gap: float, extra: Dict):
        rows = summarize(arr, species, ids, args.margin, args.boot, args.seed)
        results[setname] = {"n_images": int(len(species)), "own_reg_max_rel_diff": own_gap,
                            "own_reg_equals_clean": bool(own_gap < tol) if lay.n_reg else None, **extra, "conditions": rows}
        for c, d in arr.items():
            for k, v in d.items():
                arrays[f"{setname}/{c}/{k}"] = v
        print_table(title, rows)
        if lay.n_reg:
            print(f"  built-in check, own_reg equals clean: {'PASS' if own_gap < tol else 'FAIL'} (largest relative difference {own_gap:.1e})")

    # ------------------------------------------------------------------ 2. natural photos
    if "natural" in args.sets:
        test = PetPhotos(args.data, "test", per_breed=args.test_per_breed, seed=args.seed + 1, donors=bool(lay.n_reg))

        def natural_batches():
            for batch in torch.utils.data.DataLoader(test, batch_size=args.batch, num_workers=args.workers):
                x, xd, idx = (batch[0], batch[1], batch[2]) if lay.n_reg else (batch[0], None, batch[1])
                idx = idx.numpy()
                yield x.to(device), (xd.to(device) if xd is not None else None), test.species[idx], test.breed[idx]

        arr, gap = evaluate(natural_batches(), ic, heads, sites, mean_vals, std_vals, args.seed, fwd)
        arrays["natural/uid"] = np.array(test.uid)
        finish("natural", f"NATURAL  Oxford-IIIT Pet test photos, n = {len(test)}", arr, test.species, [("img", np.arange(len(test)))], gap, {})

    # ------------------------------------------------------------------ 3. composites
    if "composites" in args.sets:
        try:
            fgs = load_pet_foregrounds(args.data, split="test", per_breed=args.fg_per_breed, seed=args.seed)
            if args.bg_dir:
                bg_rgb, bg_scene, bg_uid = load_folder_backgrounds(args.bg_dir, per_scene=args.bg_per_scene, seed=args.seed)
            else:
                bg_rgb, bg_scene, bg_uid = load_places_backgrounds(args.data, DEFAULT_SCENES, per_scene=args.bg_per_scene, seed=args.seed)
        except Exception as e:                                       # a slow or missing download must not lose the natural results
            print(f"\ncomposites skipped: {e!r}")
            results["composites"] = {"skipped": repr(e)}
        else:
            kb = [i for i in range(len(bg_uid)) if i not in set(args.drop_bg)]
            kf = [i for i in range(len(fgs)) if i not in set(args.drop_fg)]
            data = FBX([fgs[i] for i in kf], bg_rgb[kb], [bg_scene[i] for i in kb], [bg_uid[i] for i in kb], device=device)
            ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
            ff, bb = ff.reshape(-1), bb.reshape(-1)
            rng = np.random.default_rng(args.seed + 2)
            # donor for 'other_reg': an animal of the other species on a plate from another scene
            fd = np.array([rng.choice(np.nonzero(data.species != data.species[f])[0]) for f in ff])
            many_scenes = len(set(data.scene.tolist())) > 1
            bd = np.array([rng.choice(np.nonzero((data.scene != data.scene[b]) if many_scenes else (np.arange(data.B) != b))[0]) for b in bb])

            def composite_batches():
                for sl in batched(len(ff), args.batch):
                    xd = data.images(fd[sl], bd[sl]) if lay.n_reg else None
                    yield data.images(ff[sl], bb[sl]), xd, data.species[ff[sl]], data.breed[ff[sl]]

            arr, gap = evaluate(composite_batches(), ic, heads, sites, mean_vals, std_vals, args.seed + 17, fwd)
            arrays["composites/animal"], arrays["composites/plate"] = ff, bb
            finish("composites", f"COMPOSITES  {data.F} test-split cutouts x {data.B} plates = {len(ff)} images (heads from natural photos)",
                   arr, data.species[ff], [("fg", ff), ("bg", bb)], gap,
                   {"animals": [f.uid for f in data.fgs], "plates": list(data.bg_uid)})

    # ------------------------------------------------------------------ save
    R["results"] = results
    R["minutes"] = (time.time() - t_start) / 60
    with open(os.path.join(args.out, "baseline_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    np.savez_compressed(os.path.join(args.out, "baseline_arrays.npz"), **arrays)   # per-image values, so intervals can be recomputed
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        done = {k: v for k, v in results.items() if "conditions" in v}
        if done:
            fig, axes = plt.subplots(1, len(done), figsize=(5.6 * len(done), 3.8), squeeze=False, sharey=True)
            for ax, (setname, res) in zip(axes[0], done.items()):
                rows = res["conditions"]
                xs = np.arange(len(rows))
                ax.bar(xs - 0.2, [r["species_bal_acc"] for r in rows.values()], 0.4, label="cat vs dog (balanced)")
                ax.bar(xs + 0.2, [r["breed_acc"] for r in rows.values()], 0.4, label="breed")
                ax.set_xticks(xs); ax.set_xticklabels(list(rows), rotation=30, ha="right")
                ax.set_ylim(0, 1.02); ax.set_title(f"{setname} (n = {res['n_images']})")
            axes[0][0].set_ylabel("accuracy")
            handles, labels = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
            fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(args.out, "baseline.png"), dpi=150); plt.close(fig)
    except Exception as e:                                           # plotting must never lose the numbers
        print("plotting skipped:", repr(e))
    print(f"\ndone in {R['minutes']:.1f} min. Results in {args.out}/baseline_results.json")


if __name__ == "__main__":
    main()
