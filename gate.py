"""Learned read gates: which reads of the registers does the model need to keep its output?

mechanism.py removes what CLS takes from the registers in the last few blocks, a choice made
by hand. This script lets an optimizer make the choice. Every read of a register gets a gate:
one number per block and register that scales what the reader tokens take from that register
through attention (1 = as trained, 0 = removed). The model stays frozen. The gates are
trained to keep the CLS embedding where the clean model puts it, while a penalty pushes
every gate toward 0:

    loss = relative squared error of the CLS embedding  +  lambda x mean gate

A gate that ends closed marks a read the output did not need. A gate that stays open marks
a read whose removal would cost more than the penalty saves. Sweeping lambda trades the
number of open reads against how well the output is kept. With every gate open the loss is
about lambda, and with every gate closed it is the error that closing everything causes. So
the sweep is set around that error, measured on training images: lambda = 0.03, 0.1, 0.3, 1
and 3 times it. Below 1 the optimizer has reason to keep reads open, above 1 to close them.

Two sets of readers are trained separately:

    cls           only what CLS takes from the registers is gated
    cls+patches   what CLS and every patch token take from the registers is gated

If the registers serve the patch tokens and reach CLS only through them, the first set can
close for free while the second cannot.

Afterwards the gates are made binary (open above 0.5) and the gated model is scored on the
test grid: error and cosine of the CLS embedding against the clean model, the three heads,
and the error of the patch tokens (reported, never trained on). Two references are scored
the same way: all gates closed, and random gate sets with as many open gates as the learned one.

This experiment is this project's own. It differs from the selective aggregation of
LaSt-ViT (Shi et al. 2026): nothing about the model's aggregation is changed or improved.
The gates are a measuring device for which register reads matter.

Typical use
    python gate.py --out runs/gate_S_reg
    python gate.py --model vit_large_patch14_reg4_dinov2.lvd142m --batch 16 --out runs/gate_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py. The
script needs a model with registers.

Outputs: gate_results.json, gate_arrays.npz and gate.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python gate.py --synthetic --out ./gate_smoke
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

from baseline import Heads, LinearHead, PetPhotos, batched
from fbx import load_test_set, load_training_set, sample_cells, synthetic_fbx
from regpatch import GatedReads, Interchange, token_mask
from runinfo import run_info
from stats import pigeonhole_bootstrap

READERS = ("cls", "cls+patches")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/gate")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--train-per-breed", type=int, default=6, help="training composites: trainval cutouts per breed")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="training composites: plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="training composites: plates each training cutout is pasted on")
    ap.add_argument("--head-train-per-breed", type=int, default=0, help="trainval photos per breed for the cat/dog and breed heads (0 = all)")
    ap.add_argument("--multiples", type=float, nargs="*", default=[0.03, 0.1, 0.3, 1.0, 3.0],
                    help="penalty weights as multiples of the error with every gate closed, one training per value")
    ap.add_argument("--lambdas", type=float, nargs="*", default=None, help="penalty weights given directly (overrides --multiples)")
    ap.add_argument("--epochs", type=int, default=3, help="passes over the training composites per training")
    ap.add_argument("--lr", type=float, default=0.1, help="Adam step size on the gates' logits")
    ap.add_argument("--init", type=float, default=3.0, help="starting logit of every gate (3 is a gate of 0.95)")
    ap.add_argument("--random-sets", type=int, default=5, help="random gate sets scored against each learned set")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
def reader_mask(ic: Interchange, readers: str) -> torch.Tensor:
    """(N,) bool: CLS, or CLS and every patch token. Registers are never readers here."""
    lay = ic.layout
    patches = torch.ones(lay.n_patches, dtype=torch.bool) if readers == "cls+patches" else None
    return token_mask(lay, 1, cls=True, patches=patches)[0]


def relative_error(z: torch.Tensor, z_clean: torch.Tensor) -> torch.Tensor:
    """Squared distance to the clean vector, as a share of the clean vector's squared length. One value per row."""
    return (z - z_clean).pow(2).sum(-1) / z_clean.pow(2).sum(-1).clamp_min(1e-12)


def train_gates(ic: Interchange, batches, readers: torch.Tensor, lam: float, epochs: int, lr: float, init: float, device: str) -> Dict:
    """Learn one gate per block and register. Returns the gates and the loss at every step.

    batches  a function that returns an iterator over image batches (called once per epoch)
    The model's weights are not changed: only the (L, R) logits of the gates are trained.
    """
    for p in ic.model.parameters():
        p.requires_grad_(False)
    theta = torch.full((ic.L, ic.layout.n_reg), float(init), device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    history: List[Dict[str, float]] = []
    for _ in range(epochs):
        for x in batches():
            with torch.no_grad():
                z_clean = ic.cls(ic.model.forward_features(x)).float()
            with torch.enable_grad():
                g = torch.sigmoid(theta)
                with GatedReads(ic, g, readers):
                    z = ic.cls(ic.model.forward_features(x)).float()
                keep = relative_error(z, z_clean).mean()
                loss = keep + lam * g.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            history.append({"keep": float(keep), "mean_gate": float(g.mean())})
    return {"gates": torch.sigmoid(theta).detach().cpu(), "history": history}


def random_sets(shape, n_open: int, n_sets: int, seed: int) -> List[torch.Tensor]:
    """Binary gate sets with exactly n_open open gates, drawn at random."""
    g = torch.Generator().manual_seed(seed)
    total = shape[0] * shape[1]
    out = []
    for _ in range(n_sets):
        m = torch.zeros(total)
        m[torch.randperm(total, generator=g)[:n_open]] = 1.0
        out.append(m.view(shape))
    return out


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
        with open(os.path.join(args.out, "gate_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "gate_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data and model
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        train = synthetic_fbx(F=16, B=9, seed=args.seed + 1, device=device)
        tr_f, tr_b = sample_cells(train.F, train.B, 2, seed=args.seed + 2)
        args.batch, args.epochs, args.multiples, args.random_sets = min(args.batch, 8), 1, args.multiples[:2], 2
    else:
        data, info = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
                                   drop_fg=args.drop_fg, drop_bg=args.drop_bg, seed=args.seed, device=device)
        train, tr_f, tr_b = load_training_set(args.data, info["candidate_plates"], per_breed=args.train_per_breed,
                                              per_scene=args.train_bg_per_scene, plates_per_animal=args.train_plates_per_animal,
                                              bg_dir=args.bg_dir, seed=args.seed, device=device)
        R["sets"] = {"test_cutouts": [f.uid for f in data.fgs], "test_plates": list(data.bg_uid)}
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)
    ids = [("fg", ff), ("bg", bb)]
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
        raise SystemExit("this model has no registers, so there are no reads to gate")
    n_gates = L * lay.n_reg
    print(f"test grid: {len(ff)} images; training composites: {len(tr_f)} images; model {name}: {L} blocks, {lay.n_reg} registers, {n_gates} gates; device {device}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "gates": n_gates}

    # ------------------------------------------------------------------ heads (as in pilot.py), on clean features
    def clean_tokens(dset, f, b):
        return torch.cat([model.forward_features(dset.images(f[sl], b[sl])).float().cpu() for sl in batched(len(f), 2 * args.batch)])

    tok_clean = clean_tokens(data, ff, bb)
    z_clean, p_clean = tok_clean[:, lay.cls_index], tok_clean[:, lay.patch_start:]
    if args.synthetic:
        heads = Heads(z_clean.numpy(), data.species[ff], data.breed[ff], 1.0, device)
        scene_head = LinearHead(z_clean.numpy(), data.scene[bb], 1.0, device)
        R["heads"] = {"fitted_on": "the synthetic grid itself (smoke test)"}
    else:
        photos = PetPhotos(args.data, "trainval", per_breed=args.head_train_per_breed, seed=args.seed)
        z_ph = torch.zeros(len(photos), D)
        for x, idx in torch.utils.data.DataLoader(photos, batch_size=64, num_workers=2):
            z_ph[idx] = ic.cls(model.forward_features(x.to(device))).float().cpu()
        heads = Heads(z_ph.numpy(), photos.species, photos.breed, 1.0, device)
        z_tr = clean_tokens(train, tr_f, tr_b)[:, lay.cls_index]
        scene_head = LinearHead(z_tr.numpy(), train.scene[tr_b], 1.0, device)
        R["heads"] = {"fitted_on": "cat/dog and breed: clean Oxford-IIIT Pet trainval photos; scene: training composites",
                      "train_accuracy": dict(heads.train_acc, scene=scene_head.train_acc)}
    truth = {"species": data.species[ff], "breed": data.breed[ff], "scene": data.scene[bb]}

    def score(gates: torch.Tensor, readers: torch.Tensor, intervals: bool = False) -> Dict:
        """The gated model on the test grid, against the clean model."""
        err, cos, perr, ans = [], [], [], {k: [] for k in truth}
        for sl in batched(len(ff), 2 * args.batch):
            with GatedReads(ic, gates.to(device), readers):
                tok = model.forward_features(data.images(ff[sl], bb[sl])).float()
            z, zc = tok[:, lay.cls_index], z_clean[sl].to(device)
            err.append(relative_error(z, zc).cpu()); cos.append(torch.nn.functional.cosine_similarity(z, zc, dim=-1).cpu())
            perr.append(relative_error(tok[:, lay.patch_start:], p_clean[sl].to(device)).mean(1).cpu())
            sp, br = heads.predict(z)
            ans["species"].append(sp.cpu()); ans["breed"].append(br.cpu()); ans["scene"].append(scene_head.predict(z).cpu())
        err, cos, perr = torch.cat(err).numpy(), torch.cat(cos).numpy(), torch.cat(perr).numpy()
        out = {"open": int((gates > 0.5).sum()), "cls_error": float(err.mean()), "cls_cosine": float(cos.mean()), "patch_error": float(perr.mean())}
        for k in truth:
            out[f"{k}_acc"] = float((torch.cat(ans[k]).numpy() == truth[k]).mean())
        if intervals:
            ci = pigeonhole_bootstrap(err, np.ones(len(err)), ids, n_boot=args.boot, level=0.90, seed=args.seed)
            out["cls_error_lo90"], out["cls_error_hi90"] = ci["lo"], ci["hi"]
        return out

    # ------------------------------------------------------------------ check on these weights
    all_open = score(torch.ones(L, lay.n_reg), reader_mask(ic, "cls"))
    R["check_all_open_cls_error"] = all_open["cls_error"]
    R["check_pass"] = bool(all_open["cls_error"] < 1e-6)
    print(f"check: with every gate open the model is unchanged, relative error {all_open['cls_error']:.1e} ({'PASS' if R['check_pass'] else 'FAIL'})")
    R["clean"] = {f"{k}_acc": all_open[f"{k}_acc"] for k in truth}

    # ------------------------------------------------------------------ train and score
    order = np.random.default_rng(args.seed + 3)

    def batches():
        perm = order.permutation(len(tr_f))
        for sl in batched(len(perm), args.batch):
            yield train.images(tr_f[perm[sl]], tr_b[perm[sl]])

    def closed_error_on_training_images(rd: torch.Tensor, n: int = 256) -> float:
        """The CLS error with every gate closed, on training composites. It sets the scale of the penalty."""
        errs = []
        for sl in batched(min(n, len(tr_f)), args.batch):
            x = train.images(tr_f[sl], tr_b[sl])
            zc = ic.cls(model.forward_features(x)).float()
            with GatedReads(ic, torch.zeros(L, lay.n_reg, device=device), rd):
                errs.append(relative_error(ic.cls(model.forward_features(x)).float(), zc).cpu())
        return float(torch.cat(errs).mean())

    R["readers"] = {}
    checkpoint("setup")
    for readers in READERS:
        rd = reader_mask(ic, readers)
        closed = score(torch.zeros(L, lay.n_reg), rd, intervals=True)
        scale = closed_error_on_training_images(rd)
        lambdas = list(args.lambdas) if args.lambdas else [m * scale for m in args.multiples]
        print(f"  {readers}: with every gate closed the CLS error on training images is {scale:.2e}; penalty weights {', '.join(f'{v:.2e}' for v in lambdas)}")
        rows = []
        for lam in lambdas:
            fit = train_gates(ic, batches, rd, lam, args.epochs, args.lr, args.init, device)
            g = fit["gates"]
            binary = (g > 0.5).float()
            row = {"lambda": lam, "gates": g.tolist(), "open_by_block": binary.sum(1).int().tolist(),
                   "final_keep_loss": float(np.mean([h["keep"] for h in fit["history"][-5:]])),
                   "learned_soft": score(g, rd), "learned_binary": score(binary, rd, intervals=True)}
            rnd = [score(m, rd) for m in random_sets((L, lay.n_reg), int(binary.sum()), args.random_sets, args.seed + 17)]
            row["random_same_size"] = {k: float(np.mean([r[k] for r in rnd])) for k in rnd[0]}
            rows.append(row)
            arrays[f"{readers}/lambda_{lam:.3e}/gates"] = g.numpy()
            arrays[f"{readers}/lambda_{lam:.3e}/keep_loss"] = np.asarray([h["keep"] for h in fit["history"]], dtype=np.float32)
            print(f"  {readers}, lambda {lam:.2e}: {row['learned_binary']['open']} of {n_gates} gates open ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
        R["readers"][readers] = {"all_closed": closed, "closed_error_on_training_images": scale, "rows": rows}
        c = R["clean"]
        who = {"cls": "CLS takes", "cls+patches": "CLS and the patch tokens take"}[readers]
        print(f"\nGATES on what {who} from the registers  (clean accuracy: cat/dog {c['species_acc']:.3f}, breed {c['breed_acc']:.3f}, scene {c['scene_acc']:.3f})")
        print(f"  {'':22s} {'open':>5s} {'CLS error [90%]':>34s} {'cosine':>8s} {'patch error':>12s} {'cat/dog':>8s} {'breed':>7s} {'scene':>7s}")

        def line(label, r):
            ci = f"[{r['cls_error_lo90']:.2e}, {r['cls_error_hi90']:.2e}]" if "cls_error_lo90" in r else ""
            print(f"  {label:22s} {r['open']:5d} {r['cls_error']:11.2e} {ci:>22s} {r['cls_cosine']:8.4f} {r['patch_error']:12.2e} {r['species_acc']:8.3f} {r['breed_acc']:7.3f} {r['scene_acc']:7.3f}")

        line("all gates closed", closed)
        for row in rows:
            line(f"lambda {row['lambda']:.1e}: learned", row["learned_binary"])
            line(f"lambda {row['lambda']:.1e}: random", row["random_same_size"] | {"open": row["learned_binary"]["open"]})
        print("  CLS error = squared distance of the CLS embedding to the clean one, as a share of its squared length; learned = binary gates (open above 0.5)")
        print("  open gates per block, for each lambda:")
        for row in rows:
            print(f"    lambda {row['lambda']:.1e}: " + " ".join(str(v) for v in row["open_by_block"]))
        checkpoint(readers)
    checkpoint("all")

    # ------------------------------------------------------------------ quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2 * len(READERS), figsize=(5 * 2 * len(READERS), 4))
        for j, readers in enumerate(READERS):
            rows = R["readers"][readers]["rows"]
            mid = rows[len(rows) // 2]
            im = axes[2 * j].imshow(np.asarray(mid["gates"]).T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
            axes[2 * j].set_xlabel("block"); axes[2 * j].set_ylabel("register"); axes[2 * j].set_title(f"{readers}: gates at lambda {mid['lambda']:.1e}")
            fig.colorbar(im, ax=axes[2 * j], fraction=0.046)
            ax = axes[2 * j + 1]
            ax.plot([r["learned_binary"]["open"] for r in rows], [r["learned_binary"]["cls_error"] for r in rows], marker="o", lw=2, color="#257de0", label="learned")
            ax.plot([r["learned_binary"]["open"] for r in rows], [r["random_same_size"]["cls_error"] for r in rows], marker="o", lw=2, color="#666666", label="random, same number open")
            ax.set_xlabel("open gates"); ax.set_ylabel("CLS error against the clean model"); ax.set_title(f"{readers}: what closing reads costs"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "gate.png"), dpi=130); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote gate_results.json, gate_arrays.npz and gate.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
