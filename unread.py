"""Unread or redundant: if swapping the registers does nothing, why not?

The swap experiments in pilot.py can find that the registers transmit almost none of the
difference between two animals. That has two explanations with different consequences:

    unread     nothing downstream reads the registers' object content
    redundant  the same content also arrives through the object's own patches, and that route
               masks the swap; the registers would matter if the patch route were weakened

Three tests tell them apart, all on pairs that share the plate and differ in the animal (one
cat, one dog), with the registers held at the donor's values from site 1 on.

1. Weaken the other route. A share of the recipient's object-interior patches (0, 25, 50 or
   75%) is erased by showing the plate there. The donor stays intact. If the registers are a
   backup copy, what they transmit should rise as the animal disappears. A sham (registers of
   an unrelated image) is run at every level, because erasing makes any image unusual.
2. Joint swaps. The registers are swapped together with CLS, and together with the patches
   that differ. The interaction is the joint transmitted fraction minus the two single ones.
   A positive interaction means the registers help once another route is already swapped.
3. Everything but the registers. Every token except the registers is swapped. One minus that
   fraction is what the recipient's own registers hold back.

Rules fixed before any run
    unread     at 75% erased, registers minus sham is negligible (90% interval inside 0.02),
               and both interactions are within 0.02 of zero
    redundant  registers minus sham rises with every erasure level and exceeds 0.05 at 75%
Anything else is reported as undecided.

Typical use
    python unread.py --out runs/unread_S_reg
    python unread.py --model vit_large_patch14_reg4_dinov2.lvd142m --batch 50 --out runs/unread_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py. The
script needs a model with registers.

Outputs: unread_results.json, unread_arrays.npz and unread.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python unread.py --synthetic --out ./unread_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Sequence

import numpy as np
import timm
import torch

from baseline import Heads, PetPhotos, batched
from fbx import load_test_set, synthetic_fbx
from regpatch import Interchange, clamp, merge_plans, token_mask, transmitted_fraction
from runinfo import run_info
from stats import equivalence, pigeonhole_bootstrap


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/unread")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--erase", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75], help="shares of the recipient's object-interior patches to erase")
    ap.add_argument("--from-site", type=int, default=1, help="first site at which token groups are held at the donor's values")
    ap.add_argument("--head-train-per-breed", type=int, default=0, help="trainval photos per breed for the cat/dog and breed heads (0 = all)")
    ap.add_argument("--pairs", type=int, default=500)
    ap.add_argument("--batch", type=int, default=100, help="pairs per batch")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--amp", action="store_true", help="half precision on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


def erase_masks(interior: torch.Tensor, shares: Sequence[float], seed: int = 0) -> Dict[float, torch.Tensor]:
    """For every image, which object-interior patches to erase at each share. {share: (n, P) bool}.

    interior  (n, P) bool, the interior patches of each image's animal
    Each image's patches are put in one random order and the first k are erased, so a larger
    share always erases a superset of a smaller one. k = round(share x number of interior patches).
    """
    g = torch.Generator().manual_seed(seed)
    interior = interior.cpu()                                        # the masks are made and kept on the CPU
    n, P = interior.shape
    order = torch.rand(n, P, generator=g)
    order[~interior] = 2.0                                           # non-interior patches sort last and are never chosen
    rank = order.argsort(dim=1).argsort(dim=1)                       # rank of each patch within its image
    count = interior.sum(1, keepdim=True)
    return {float(s): (rank < torch.round(float(s) * count)) & interior for s in shares}


def verdict(points: List[Dict], interactions: Dict[str, Dict]) -> str:
    """Apply the two rules fixed in advance. See the module docstring.

    points        one dict per erasure level, in rising order, with 'minus_sham', 'minus_sham_lo90', 'minus_sham_hi90'
    interactions  {name: {'value', 'lo90', 'hi90'}} for the joint swaps
    """
    last = points[-1]
    flat_last = equivalence(last["minus_sham_lo90"], last["minus_sham_hi90"], 0.02) == "negligible"
    no_inter = all(-0.02 < v["lo90"] and v["hi90"] < 0.02 for v in interactions.values())
    vals = [p["minus_sham"] for p in points]
    rising = all(b > a for a, b in zip(vals, vals[1:]))
    if flat_last and no_inter:
        return "unread"
    if rising and last["minus_sham_lo90"] > 0.05:
        return "redundant"
    return "undecided"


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
    shares = sorted(float(s) for s in args.erase)
    assert shares[0] == 0.0, "the erasure levels must include 0 (the intact recipient)"

    def checkpoint(finished: str):
        R["finished"], R["minutes"] = finished, (time.time() - t_start) / 60
        with open(os.path.join(args.out, "unread_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "unread_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data and model
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        args.pairs, args.batch = min(args.pairs, 8), min(args.batch, 8)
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
    if not lay.n_reg:
        raise SystemExit("this model has no registers, so there is nothing to test")
    s0 = args.from_site
    hold = list(range(s0, L))                                        # the sites at which a group is held
    all_sites = list(range(L + 1))
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; "
          f"groups are held at the donor's values from site {s0} on; device {device}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "held_from_site": s0}

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    # ------------------------------------------------------------------ heads (as in pilot.py)
    if args.synthetic:
        ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
        zg = ic.cls(model.forward_features(data.images(ff.reshape(-1), bb.reshape(-1)))).float().cpu()
        heads = Heads(zg.numpy(), data.species[ff.reshape(-1)], data.breed[ff.reshape(-1)], 1.0, device)
        R["heads"] = {"fitted_on": "the synthetic grid itself (smoke test)"}
    else:
        photos = PetPhotos(args.data, "trainval", per_breed=args.head_train_per_breed, seed=args.seed)
        z_ph = torch.zeros(len(photos), D)
        for x, idx in torch.utils.data.DataLoader(photos, batch_size=64, num_workers=2):
            z_ph[idx] = ic.cls(fwd(ic.run, x.to(device))["rec"]).float().cpu()
        heads = Heads(z_ph.numpy(), photos.species, photos.breed, 1.0, device)
        R["heads"] = {"fitted_on": "clean Oxford-IIIT Pet trainval photos", "train_accuracy": heads.train_acc}

    def read(z) -> Dict[str, torch.Tensor]:
        sp, br = heads.logits(z)
        return {"species": sp[:, None], "breed": br}

    # ------------------------------------------------------------------ pairs
    pr = data.pairs_delta_fg(args.pairs, seed=args.seed + 1)         # same plate, one cat and one dog
    sham = data.pairs_delta_both(args.pairs, seed=args.seed + 3)     # an unrelated image for the sham registers
    ids = [("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])]
    ids_sham = ids + [("fg", sham["f_don"]), ("bg", sham["b_don"])]
    masks_e = erase_masks(data.fg_interior[pr["f_rec"]], shares, seed=args.seed + 4)
    same = data.common_bg(pr["f_rec"], pr["f_don"])                  # background positions with identical pixels in both images
    READS = ("embedding", "species", "breed")
    new = lambda: {f"{q}:{r}": [] for r in READS for q in ("num", "den")}
    acc_e = {(e, g): new() for e in shares for g in ("reg", "reg_sham")}
    joint_groups = ("reg", "cls", "diff", "reg+cls", "reg+diff", "all_but_reg", "everything")
    acc_j = {g: new() for g in joint_groups}
    preds = {e: {"species": [], "breed": []} for e in shares}        # the heads' answers for the clean erased recipients
    gap_all = 0.0

    def record(a, z_i, z_r, z_d, h_r, h_d):
        m = transmitted_fraction(z_i, z_r, z_d)
        a["num:embedding"].append(m["num"].cpu()); a["den:embedding"].append(m["den"].cpu())
        h_i = read(z_i)
        for r in ("species", "breed"):
            mk = transmitted_fraction(h_i[r], h_r[r], h_d[r])
            a[f"num:{r}"].append(mk["num"].cpu()); a[f"den:{r}"].append(mk["den"].cpu())

    for sl in batched(args.pairs, args.batch):
        nb = sl.stop - sl.start
        xd = data.images(pr["f_don"][sl], pr["b_don"][sl])
        st_d, tok_d = fwd(ic.collect, xd, all_sites, return_tokens=True)
        st_s = fwd(ic.collect, data.images(sham["f_don"][sl], sham["b_don"][sl]), all_sites)
        z_d = ic.cls(tok_d).float()
        h_d = read(z_d)
        reg_m, cls_m = token_mask(lay, nb, reg=True), token_mask(lay, nb, cls=True)
        diff_m = token_mask(lay, nb, patches=~same[sl])
        rest_m = ~reg_m                                              # every token that is not a register
        for e in shares:
            xr = data.images(pr["f_rec"][sl], pr["b_rec"][sl], erase=masks_e[e][sl])
            st_r, tok_r = fwd(ic.collect, xr, [s0], return_tokens=True)
            z_r = ic.cls(tok_r).float()
            h_r = read(z_r)
            sp, br = heads.predict(z_r)
            preds[e]["species"].append(sp.cpu()); preds[e]["breed"].append(br.cpu())
            go = lambda mask, donor=st_d: ic.cls(fwd(ic.run_from, s0, st_r[s0], clamp(hold, mask), donor)).float()
            record(acc_e[(e, "reg")], go(reg_m), z_r, z_d, h_r, h_d)
            record(acc_e[(e, "reg_sham")], go(reg_m, st_s), z_r, z_d, h_r, h_d)
            if e == 0.0:                                             # the joint swaps use the intact recipient
                for g, mask in (("reg", reg_m), ("cls", cls_m), ("diff", diff_m), ("reg+cls", reg_m | cls_m),
                                ("reg+diff", reg_m | diff_m), ("all_but_reg", rest_m)):
                    record(acc_j[g], go(mask), z_r, z_d, h_r, h_d)
                # Check: swapping the registers and everything else together must give the donor's output.
                both = merge_plans(clamp(hold, reg_m), clamp(hold, rest_m))
                z_all = ic.cls(fwd(ic.run_from, s0, st_r[s0], both, st_d)).float()
                record(acc_j["everything"], z_all, z_r, z_d, h_r, h_d)
                gap_all = max(gap_all, float((z_all - z_d).abs().max()))
        print(f"  {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
    scale = float(z_d.abs().mean())
    R["check_everything_is_donor_max_abs_diff"] = gap_all
    R["check_pass"] = bool(gap_all < (2e-2 if amp else 1e-3) * max(scale, 1.0))
    print(f"check: registers and everything else swapped together give the donor's output, largest difference {gap_all:.1e} ({'PASS' if R['check_pass'] else 'FAIL'})")

    cat = lambda a, k: torch.cat(a[k]).numpy()
    truth = {"species": data.species[pr["f_rec"]], "breed": data.breed[pr["f_rec"]]}

    def ratio(num, den, id_list):
        ci = pigeonhole_bootstrap(num, den, id_list, n_boot=args.boot, level=0.90, seed=args.seed)
        return {"value": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"]}

    # ------------------------------------------------------------------ 1. weaken the other route
    erasure: Dict[str, List[Dict]] = {r: [] for r in READS}
    for e in shares:
        a, s = acc_e[(e, "reg")], acc_e[(e, "reg_sham")]
        erased = float(masks_e[e].sum(1).float().mean())
        accs = {k: float((torch.cat(preds[e][k]).numpy() == truth[k]).mean()) for k in truth}
        for r in READS:
            num, den, num_s = cat(a, f"num:{r}"), cat(a, f"den:{r}"), cat(s, f"num:{r}")
            t, ts, d = ratio(num, den, ids), ratio(num_s, den, ids_sham), ratio(num - num_s, den, ids_sham)
            erasure[r].append({"erased_share": e, "erased_patches_mean": erased, "tf": t["value"], "lo90": t["lo90"], "hi90": t["hi90"],
                               "sham": ts["value"], "minus_sham": d["value"], "minus_sham_lo90": d["lo90"], "minus_sham_hi90": d["hi90"],
                               "clean_species_acc": accs["species"], "clean_breed_acc": accs["breed"]})
            arrays[f"erase/{e:g}/reg/num:{r}"], arrays[f"erase/{e:g}/reg_sham/num:{r}"], arrays[f"erase/{e:g}/den:{r}"] = num, num_s, den
    R["erasure"] = erasure

    # ------------------------------------------------------------------ 2 and 3. joint swaps, and everything but the registers
    joint: Dict[str, Dict] = {r: {} for r in READS}
    inter: Dict[str, Dict] = {r: {} for r in READS}
    for r in READS:
        den = cat(acc_j["reg"], f"den:{r}")
        nums = {g: cat(acc_j[g], f"num:{r}") for g in joint_groups}
        for g in joint_groups:
            joint[r][g] = ratio(nums[g], den, ids)
            arrays[f"joint/{g}/num:{r}"] = nums[g]
        arrays[f"joint/den:{r}"] = den
        for other in ("cls", "diff"):
            inter[r][f"reg x {other}"] = ratio(nums[f"reg+{other}"] - nums["reg"] - nums[other], den, ids)
        w = ratio(den - nums["all_but_reg"], den, ids)               # one minus the fraction
        joint[r]["withheld_by_own_registers"] = w
    R["joint"], R["interaction"] = joint, inter
    for k in ("f_rec", "b_rec", "f_don", "b_don"):
        arrays[f"pairs/{k}"] = np.asarray(pr[k])
    arrays["pairs/f_sham"], arrays["pairs/b_sham"] = np.asarray(sham["f_don"]), np.asarray(sham["b_don"])
    R["verdict"] = {r: verdict(erasure[r], inter[r]) for r in READS}

    for r in READS:
        print(f"\nREAD-OUT: {r}")
        print("  1. registers held at the donor's values while the recipient's animal is erased")
        print(f"     {'erased':>7s} {'patches':>8s} {'registers [90%]':>26s} {'sham':>8s} {'registers minus sham [90%]':>30s} {'cat/dog acc':>12s} {'breed acc':>10s}")
        for p in erasure[r]:
            print(f"     {p['erased_share']:7.2f} {p['erased_patches_mean']:8.1f} {p['tf']:9.3f} [{p['lo90']:+.3f}, {p['hi90']:+.3f}] {p['sham']:8.3f} "
                  f"{p['minus_sham']:12.3f} [{p['minus_sham_lo90']:+.3f}, {p['minus_sham_hi90']:+.3f}] {p['clean_species_acc']:12.3f} {p['clean_breed_acc']:10.3f}")
        j = joint[r]
        print("  2. joint swaps on the intact recipient (transmitted fraction)")
        print("     " + "   ".join(f"{g} {j[g]['value']:.3f}" for g in ("reg", "cls", "diff", "reg+cls", "reg+diff")))
        print("     interaction (joint minus the two singles): " + ";  ".join(
            f"{k} {v['value']:+.3f} [{v['lo90']:+.3f}, {v['hi90']:+.3f}]" for k, v in inter[r].items()))
        w = j["withheld_by_own_registers"]
        print(f"  3. everything but the registers: {j['all_but_reg']['value']:.3f}, so the recipient's own registers hold back "
              f"{w['value']:.3f} [{w['lo90']:+.3f}, {w['hi90']:+.3f}]")
        print(f"  verdict by the rules fixed in advance: {R['verdict'][r]}")
    print("\n  the accuracy columns are the heads' accuracy on the clean recipients at each erasure level: they show how much the patch route was weakened")
    checkpoint("all")

    # ------------------------------------------------------------------ quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(READS), figsize=(5 * len(READS), 3.8))
        for ax, r in zip(axes, READS):
            x = [p["erased_share"] for p in erasure[r]]
            y = [p["minus_sham"] for p in erasure[r]]
            ax.fill_between(x, [p["minus_sham_lo90"] for p in erasure[r]], [p["minus_sham_hi90"] for p in erasure[r]], color="#f47230", alpha=0.2, lw=0)
            ax.plot(x, y, marker="o", lw=2, color="#f47230")
            for b in (0.02, 0.05):
                ax.axhline(b, color="#c2c2c2", lw=1, ls="--")
            ax.axhline(0, color="#c2c2c2", lw=1)
            ax.set_xlabel("share of the animal's interior erased"); ax.set_title(f"registers minus sham, read on the {r}")
        axes[0].set_ylabel("transmitted fraction")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "unread.png"), dpi=130); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote unread_results.json, unread_arrays.npz and unread.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
