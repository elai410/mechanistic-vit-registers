"""Pilot: the swap experiments, in one run per model.

What it does, in order
  1. builds the foreground x background crossed image set (FBX)
  2. re-runs the key sanity invariants on the real weights, and checks the fast route
     used below against running the whole model again
  3. STORED  : variance partition of CLS, each register, object patches and background
               patches at every depth (how much is constant, object-driven, scene-driven)
  4. USED    : transmitted fraction when a token group is swapped for a donor's, for
               object-swap pairs and scene-swap pairs, single-site and clamped, every depth.
               Read on the CLS embedding and through three linear heads: cat versus dog and
               breed (fitted on clean pet photos) and scene category (fitted on training
               composites that share no animal and no plate with the test grid).
               Extras: each register on its own, and four patches as a same-size comparison
  5. REPLICATION : registers replaced at every depth by zeros, by their mean, or by another
               image's (the Sun et al. / Parodi et al. protocol), with a cat-vs-dog probe
  6. READ-OUT: how much attention CLS pays to registers at each depth, and how constant
               the vector it receives from them is

Typical use (Colab T4; the run prints its progress):
    python pilot.py --pairs 1000 --out runs/pilot_S_reg
    python pilot.py --pairs 1000 --model vit_small_patch14_dinov2.lvd142m --out runs/pilot_S_noreg
    python pilot.py --pairs 500 --site-step 2 --batch 50 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/pilot_L_reg

Screen the images first, without running a model:
    python pilot.py --sheets-only --out runs/screen
writes plates.jpg and animals.jpg, every plate and cutout numbered, for --drop-bg and --drop-fg.

Outputs: pilot_results.json (every number printed), pilot_arrays.npz (per-pair values, so
any interval or comparison can be recomputed) and three figures. The results file is
rewritten after each part, so a run that is cut off keeps what it finished.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python pilot.py --synthetic --out ./pilot_smoke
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

from baseline import Heads, LinearHead, PetPhotos
from fbx import (
    FBX, DEFAULT_SCENES, STANDARD_BOX_FRAC, load_folder_backgrounds, load_pet_foregrounds, load_places_backgrounds,
    load_training_set, save_labeled_sheet, synthetic_fbx,
)
from regpatch import (
    Interchange, attention_readout, clamp, group_names as token_group_names, group_summaries, pooled_tf,
    single_site, token_mask, transmitted_fraction,
)
from runinfo import run_info
from stats import equivalence, pigeonhole_bootstrap, variance_components


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="./pilot_out")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="animal cutouts per breed (37 breeds)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="background plates per scene category (10 scenes)")
    ap.add_argument("--bg-dir", default=None, help="use your own plates: a folder with one sub-folder per scene (skips Places365)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="plate numbers to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="cutout numbers to leave out, as printed on animals.jpg")
    ap.add_argument("--pairs", type=int, default=400, help="image pairs per donor type")
    ap.add_argument("--batch", type=int, default=100, help="pairs per batch (2x this many images)")
    ap.add_argument("--site-step", type=int, default=1, help="evaluate every k-th site (use 2 for ViT-L)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--amp", action="store_true", help="half precision on GPU (use for ViT-L and larger)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    ap.add_argument("--sheets-only", action="store_true", help="build the image set, write the screening sheets and stop; no model is run")
    ap.add_argument("--no-heads", action="store_true", help="skip the linear heads and read the CLS embedding only")
    ap.add_argument("--head-train-per-breed", type=int, default=0, help="trainval photos per breed used to fit the cat/dog and breed heads (0 = all)")
    ap.add_argument("--train-per-breed", type=int, default=6, help="scene head: trainval cutouts per breed in its training composites")
    ap.add_argument("--train-bg-per-scene", type=int, default=10, help="scene head: training plates per scene category (never the test plates)")
    ap.add_argument("--train-plates-per-animal", type=int, default=12, help="scene head: training plates each training cutout is pasted on")
    ap.add_argument("--full-run", action="store_true", help="run the whole model again for every swap (slow; for cross-checking the fast route)")
    ap.add_argument("--box-frac", type=float, default=STANDARD_BOX_FRAC, help="size of the animal: longer side of its box as a share of the canvas. The same animals are used at every size")
    ap.add_argument("--matched-self-test", action="store_true", help="test only: use the donor image itself as the matched source; its row must then equal the donor swap")
    return ap.parse_args()


def batched(n: int, size: int):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and device == "cuda"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}     # versions, hardware, git commit
    t_start = time.time()
    arrays: Dict[str, np.ndarray] = {}                                # per-pair values, saved so intervals can be recomputed

    def checkpoint(finished: str):
        """Write everything that exists so far. A long run that is cut off keeps its finished parts."""
        R["finished"], R["minutes"] = finished, (time.time() - t_start) / 60
        with open(os.path.join(args.out, "pilot_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "pilot_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ data
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        args.pairs, args.batch = min(args.pairs, 8), min(args.batch, 8)
    else:
        fgs = load_pet_foregrounds(args.data, split="test", per_breed=args.fg_per_breed, seed=args.seed, box_frac=args.box_frac)
        if args.bg_dir:
            bg_rgb, bg_scene, bg_uid = load_folder_backgrounds(args.bg_dir, per_scene=args.bg_per_scene, seed=args.seed)
        else:
            bg_rgb, bg_scene, bg_uid = load_places_backgrounds(args.data, DEFAULT_SCENES, per_scene=args.bg_per_scene, seed=args.seed)
        data = FBX(fgs, bg_rgb, bg_scene, bg_uid, device=device)
        # Screening sheets: every plate on its own, and every cutout on plate 0, each numbered.
        # The numbers stay the same from run to run as long as --seed, --fg-per-breed and
        # --bg-per-scene do, so they can be passed back through --drop-bg and --drop-fg.
        save_labeled_sheet(os.path.join(args.out, "plates.jpg"), data.bg_rgb,
                           [f"b{i} {str(u).rsplit('.', 1)[0]}" for i, u in enumerate(bg_uid)], tile=224)
        save_labeled_sheet(os.path.join(args.out, "animals.jpg"),
                           data.images(np.arange(data.F), np.zeros(data.F, dtype=int), normalize=False),
                           [f"f{i} {f.uid}" for i, f in enumerate(fgs)], tile=224)
        if args.drop_bg or args.drop_fg:
            kb = [i for i in range(len(bg_uid)) if i not in set(args.drop_bg)]
            kf = [i for i in range(len(fgs)) if i not in set(args.drop_fg)]
            print(f"left out {len(fgs) - len(kf)} cutouts and {len(bg_uid) - len(kb)} plates on request")
            data = FBX([fgs[i] for i in kf], bg_rgb[kb], [bg_scene[i] for i in kb], [bg_uid[i] for i in kb], device=device)
    data.contact_sheet(os.path.join(args.out, "contact_sheet.jpg"))
    n_cat, n_dog = int((data.species == 0).sum()), int((data.species == 1).sum())
    print(f"FBX: {data.F} foregrounds ({n_cat} cats, {n_dog} dogs) x {data.B} backgrounds = {data.F * data.B} images")
    R["fbx"] = {"F": data.F, "B": data.B, "cats": n_cat, "dogs": n_dog,
                "fg_uid": [f.uid for f in data.fgs], "bg_uid": list(data.bg_uid),     # exactly which images were used
                "fg_interior_patches_mean": float(data.fg_interior.sum(1).float().mean()),
                "bg_pure_patches_mean": float(data.bg_pure.sum(1).float().mean())}

    if args.sheets_only:
        made = "contact_sheet.jpg" if args.synthetic else "plates.jpg, animals.jpg and contact_sheet.jpg"
        print(f"sheets only: wrote {made} to {args.out}. No model was run.")
        return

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
    print(f"model {name}: {L} blocks, width {D}, {lay.n_reg} registers, {lay.n_patches} patches, device {device}")

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    # ------------------------------------------------------------------ throughput
    xb = data.images(np.zeros(32, dtype=int), np.zeros(32, dtype=int))
    fwd(model.forward_features, xb)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        fwd(model.forward_features, xb)
    if device == "cuda":
        torch.cuda.synchronize()
    R["images_per_second"] = 96 / (time.time() - t0)
    print(f"throughput: {R['images_per_second']:.0f} images/s")

    # ------------------------------------------------------------------ 2. sanity on these weights
    n = min(8, args.batch)
    p = data.pairs_delta_fg(n, seed=args.seed + 11)
    xr, xd = data.images(p["f_rec"], p["b_rec"]), data.images(p["f_don"], p["b_don"])
    plain_r, plain_d = model.forward_features(xr), model.forward_features(xd)
    reg_m, cls_m = token_mask(lay, n, reg=True), token_mask(lay, n, cls=True)
    all_m = torch.ones(n, lay.n_tokens, dtype=torch.bool)
    md = lambda a, b: float((a - b).abs().max())
    sanity = {
        "identical_donor_noop": md(ic.run(xr, xr, single_site(L // 2, all_m))["rec"], plain_r),
        "full_swap_is_donor": md(ic.run(xr, xd, single_site(L // 2, all_m))["rec"], plain_d),
        "cls_swap_site_L_is_donor_cls": md(ic.cls(ic.run(xr, xd, single_site(L, cls_m))["rec"]), ic.cls(plain_d)),
        "shared_bg_swap_site0_noop": md(ic.run(xr, xd, single_site(0, token_mask(lay, n, patches=data.common_bg(p["f_rec"], p["f_don"]))))["rec"], plain_r),
    }
    if lay.n_reg:
        sanity["reg_swap_site0_noop"] = md(ic.run(xr, xd, single_site(0, reg_m))["rec"], plain_r)
        sanity["reg_swap_site_L_cls_unchanged"] = md(ic.cls(ic.run(xr, xd, single_site(L, reg_m))["rec"]), ic.cls(plain_r))
    R["sanity_max_abs_diff"] = sanity
    scale = float(plain_r.abs().mean())
    ok = all(v < 1e-3 * max(scale, 1.0) for v in sanity.values())
    # The sweep below records the clean streams once and continues from them (the fast route).
    # Here it is compared with running the whole model again, for every group, mode and site
    # that will be used, at the precision of this run.
    fast = not args.full_run
    R["route"] = "fast (continue from recorded clean streams)" if fast else "full run for every swap"
    if fast:
        st_r, st_d = fwd(ic.collect, xr, sites), fwd(ic.collect, xd, all_sites)
        common = data.common_bg(p["f_rec"], p["f_don"])
        check_masks = [cls_m, token_mask(lay, n, patches=common), token_mask(lay, n, patches=~common)] + ([reg_m] if lay.n_reg else [])
        gap = 0.0
        for m in check_masks:
            for s in sites:
                for plan in [single_site(s, m)] + ([clamp(range(s, L), m)] if s < L else []):
                    a = fwd(ic.run_from, s, st_r[s], plan, st_d).float()
                    b = fwd(ic.run, xr, xd, plan)["rec"].float()
                    gap = max(gap, md(a, b))
        del st_r, st_d
        tol_fast = (2e-2 if amp else 1e-3) * max(scale, 1.0)
        R["fast_route_max_abs_diff"] = gap
        ok = ok and gap < tol_fast
        sanity["fast_route_equals_full_run"] = gap
    print("sanity:", "PASS" if ok else "FAIL", {k: f"{v:.1e}" for k, v in sanity.items()})
    R["sanity_pass"] = bool(ok)

    # ------------------------------------------------------------------ 3. STORED
    ff, bb = np.meshgrid(np.arange(data.F), np.arange(data.B), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)
    group_names = token_group_names(lay, common=True)
    # 'bg_common' averages the positions that are pure background for every cutout. 'bg_patches' uses
    # each image's own background positions, which depend on the animal's outline.
    common_w = data.common_background().float().to(device)
    R["fbx"]["bg_common_patches"] = int(common_w.sum())
    summ = torch.zeros(len(ff), L + 1, len(group_names), D)      # one summary vector per image, site, group
    z_clean = torch.zeros(len(ff), D)
    for sl in batched(len(ff), 2 * args.batch):
        x = data.images(ff[sl], bb[sl])
        fg_w = data.fg_interior[ff[sl]].float().to(device)        # (n, P) weights for object patches
        bg_w = data.bg_pure[ff[sl]].float().to(device)            # (n, P) weights for background patches
        # (n, N, D) -> (n, groups, D) inside the hook, which keeps memory small
        streams = fwd(ic.collect, x, all_sites, lambda h: group_summaries(lay, h, fg_w, bg_w, common_w))
        for s in all_sites:
            summ[sl, s] = streams[s].cpu()
        z_clean[sl] = ic.cls(fwd(model.forward_features, x)).float().cpu()
    stored: Dict[str, List[Dict]] = {g: [] for g in group_names}
    for gi, g in enumerate(group_names):
        for s in sites:
            vc = variance_components(summ[:, s, gi].reshape(data.F, data.B, D).numpy())
            stored[g].append({"site": s, "const_frac": vc["const_frac"], "fg": vc["fg"], "bg": vc["bg"], "inter": vc["inter"],
                              "var_fg": vc["var_fg"], "var_bg": vc["var_bg"], "var_int": vc["var_int"], "mean_energy": vc["mean_energy"]})
    # per-site dataset mean of every register, used by the mean-replacement control below
    reg_mean = summ[:, :, 1:1 + lay.n_reg].mean(0) if lay.n_reg else None       # (L + 1, n_reg, D)
    R["stored"] = stored
    print("\nSTORED  (const = share of the token that is identical in every image; fg/bg/inter = split of the rest)")
    shown = sorted({len(sites) * 2 // 3, len(sites) - 2, len(sites) - 1})      # two thirds of the way in, the last block's input, the output
    for g in group_names:
        print(f"  {g:11s}" + "".join(
            f"   site {stored[g][i]['site']:2d}: const {stored[g][i]['const_frac']:.3f}  fg {stored[g][i]['fg']:.2f} bg {stored[g][i]['bg']:.2f} inter {stored[g][i]['inter']:.2f}"
            for i in shown))

    # ------------------------------------------------------------------ heads for the logit-level read-out
    # The same two heads as in baseline.py: fitted once on clean pet photos, then frozen. They turn
    # "the embedding moved" into "the cat-versus-dog answer moved" and "the breed answer moved".
    heads = None
    if not args.no_heads:
        if args.synthetic:                                           # smoke test only: fitted on the test grid itself
            heads = Heads(z_clean.numpy(), data.species[ff], data.breed[ff], 1.0, device)
            R["heads"] = {"fitted_on": "the synthetic grid itself (smoke test)"}
        else:
            train = PetPhotos(args.data, "trainval", per_breed=args.head_train_per_breed, seed=args.seed)
            z_train = torch.zeros(len(train), D)
            for x, idx in torch.utils.data.DataLoader(train, batch_size=64, num_workers=2):
                z_train[idx] = ic.cls(fwd(ic.run, x.to(device))["rec"]).float().cpu()
            heads = Heads(z_train.numpy(), train.species, train.breed, 1.0, device)
            R["heads"] = {"fitted_on": "clean Oxford-IIIT Pet trainval photos", "photos": len(train), "train_accuracy": heads.train_acc}
        grid = heads.metrics(z_clean.to(device), data.species[ff], data.breed[ff])
        ok_sp, ok_br = grid["correct_sp"].cpu().numpy(), grid["correct_br"].cpu().numpy()
        by_plate = [{"plate": data.bg_uid[b], "species_acc": float(ok_sp[bb == b].mean()), "breed_acc": float(ok_br[bb == b].mean())}
                    for b in range(data.B)]
        low = min(by_plate, key=lambda r: r["breed_acc"])
        R["heads"].update({"grid_species_acc": float(ok_sp.mean()), "grid_breed_acc": float(ok_br.mean()), "by_plate": by_plate})
        print(f"\nHEADS  {R['heads']['fitted_on']}; on the clean composites: cat/dog {ok_sp.mean():.3f}, breed {ok_br.mean():.3f}; "
              f"lowest breed accuracy on one plate {low['breed_acc']:.3f} ({low['plate']})")

    # The scene head answers "which kind of place is this?". It needs images that carry a scene
    # label and show an animal in front, so it is fitted on training composites: trainval cutouts
    # on plates of the same categories that the test grid never shows.
    scene_head = None
    if not args.no_heads:
        try:
            if args.synthetic:                                       # smoke test only: fitted on the test grid itself
                scene_head = LinearHead(z_clean.numpy(), data.scene[bb], 1.0, device)
                R["scene_head"] = {"fitted_on": "the synthetic grid itself (smoke test)"}
            else:
                tr, tr_f, tr_b = load_training_set(args.data, bg_uid, per_breed=args.train_per_breed, per_scene=args.train_bg_per_scene,
                                                   plates_per_animal=args.train_plates_per_animal, bg_dir=args.bg_dir, seed=args.seed, device=device,
                                                   box_frac=args.box_frac)
                z_tr = torch.zeros(len(tr_f), D)
                for sl in batched(len(tr_f), 2 * args.batch):
                    z_tr[sl] = ic.cls(fwd(model.forward_features, tr.images(tr_f[sl], tr_b[sl]))).float().cpu()
                scene_head = LinearHead(z_tr.numpy(), tr.scene[tr_b], 1.0, device)
                R["scene_head"] = {"fitted_on": "composites of trainval cutouts on plates outside the test grid", "images": len(tr_f),
                                   "cutouts": tr.F, "plates": tr.B, "plate_files": list(tr.bg_uid), "train_accuracy": scene_head.train_acc}
                del tr
            ok_sc = scene_head.predict(z_clean.to(device)).cpu().numpy() == data.scene[bb]
            R["scene_head"].update({"grid_scene_acc": float(ok_sc.mean()),
                                    "by_plate": [{"plate": data.bg_uid[b], "scene": int(data.scene[b]), "scene_acc": float(ok_sc[bb == b].mean())}
                                                 for b in range(data.B)]})
            print(f"SCENE HEAD  {R['scene_head']['fitted_on']}; on the clean composites: scene {ok_sc.mean():.3f} "
                  f"({len(np.unique(data.scene))} categories)")
        except Exception as e:                                       # the scene head must never cost the run
            scene_head = None
            R["scene_head"] = {"skipped": repr(e)}
            print(f"SCENE HEAD  skipped: {e!r}")

    NAMES = {"sp": "species", "br": "breed", "sc": "scene"}

    def read(z):
        """What each head makes of the embeddings z: {key: (logits (n, k), answers (n,))}."""
        out = {}
        if heads is not None:
            (sp, br), (a_sp, a_br) = heads.logits(z), heads.predict(z)
            out["sp"], out["br"] = (sp[:, None], a_sp), (br, a_br)
        if scene_head is not None:
            out["sc"] = (scene_head.logits(z), scene_head.predict(z))
        return out

    hk = list(read(z_clean[:2].to(device)))                          # which heads exist in this run

    # ------------------------------------------------------------------ 4. USED
    donor_types = {
        "swap_object": data.pairs_delta_fg(args.pairs, seed=args.seed + 1),     # same scene, other animal
        "swap_scene": data.pairs_delta_bg(args.pairs, seed=args.seed + 2),      # same animal, other scene
    }
    used: Dict = {}
    R["used"] = used
    arrays["sites"] = np.asarray(sites)
    checkpoint("stored and heads")
    for dname, pr in donor_types.items():
        if dname == "swap_object":
            same = data.common_bg(pr["f_rec"], pr["f_don"])          # pixel-identical background positions
            ids = [("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])]
        else:
            same = data.shared_fg(pr["f_rec"])                       # pixel-identical object positions
            ids = [("fg", pr["f_rec"]), ("bg", pr["b_rec"]), ("bg", pr["b_don"])]
        groups = {"cls": dict(cls=True), "pix_same": dict(patches=same), "pix_diff": dict(patches=~same)}
        if lay.n_reg:
            groups["reg"] = dict(reg=True)
            # Sham control: registers come from an unrelated third image, but movement is still
            # measured along the axis toward the nominal donor. Any value here is not information
            # transfer from the donor; its spread tells you how small a real effect you can detect.
            groups["reg_sham"] = dict(reg=True)
        sham = data.pairs_delta_both(args.pairs, seed=args.seed + 3)
        # The sham image brings its own animal and plate, so its rows resample those too.
        ids_sham = ids + [("fg", sham["f_don"]), ("bg", sham["b_don"])]
        # Matched source: an image that shares with the donor the one thing the pair differs in, and
        # differs from both images of the pair in the thing they share. On scene pairs that is another
        # animal on the donor's plate, on object pairs the donor's animal on another plate. If register
        # content follows the scene and not the animal, registers from the first transmit as much as the
        # donor's own, and registers from the second transmit nothing.
        matched = data.matched_sources(pr, "fg" if dname == "swap_object" else "bg", seed=args.seed + 5)
        if args.matched_self_test:
            matched = {"f": np.asarray(pr["f_don"]).copy(), "b": np.asarray(pr["b_don"]).copy()}
        elif dname == "swap_scene":
            assert (matched["b"] == pr["b_don"]).all() and (data.species[matched["f"]] != data.species[pr["f_rec"]]).all()
        else:
            assert (matched["f"] == pr["f_don"]).all() and (matched["b"] != pr["b_rec"]).all()
        # The matched image adds one identity that the pair does not already have: its animal on scene pairs, its plate on object pairs.
        ids_matched = ids if args.matched_self_test else ids + ([("fg", matched["f"])] if dname == "swap_scene" else [("bg", matched["b"])])
        keys = ["num", "den", "off", "num_reg", "den_reg", "num_ext", "den_ext"] + [f"{q}_{k}" for k in hk for q in ("num", "den", "pred")]
        acc = {(g, mode, s): {k: [] for k in keys} for g in groups for mode in ("single", "clamp") for s in sites}
        ref = {f"{w}_{k}": [] for w in ("rec", "don") for k in hk}     # what the heads say about the clean images
        # Extras, each held from the first site on:
        #   every register on its own, from the donor and from the sham image: is one register unlike the others?
        #   four patches drawn at random from the pixel-identical group: a group of the same size as the four registers
        extras = {}
        for i in range(lay.n_reg):
            extras[f"reg{i}"], extras[f"reg{i}_sham"] = (dict(reg=[i]), "donor"), (dict(reg=[i]), "sham")
        four = torch.zeros_like(same)
        g4 = torch.Generator().manual_seed(args.seed + 4)
        for r in range(same.shape[0]):
            idx = same[r].nonzero().squeeze(-1)
            four[r, idx[torch.randperm(len(idx), generator=g4)[:4]]] = True
        assert not (four & ~same).any() and int(four.sum(1).max()) <= 4      # a subset of the pixel-identical group, four at most
        extras["four_same_patches"] = (dict(patches=four), "donor")
        if lay.n_reg:
            extras["reg_matched"] = (dict(reg=True), "matched")
        acc_x = {name: {k: [] for k in keys} for name in extras}

        def reg_out(tokens):
            # The final register tokens themselves (mean of the four). The model's own output
            # never reads them, so their movement is the positive control: it shows a register
            # swap really changed what the registers hold, whether or not CLS noticed.
            return ic.reg_tokens(tokens).mean(1).float()

        def ext(tokens):
            # An outside reader that looks at CLS and the registers together: [CLS ; mean register].
            return torch.cat([ic.cls(tokens).float(), reg_out(tokens)], dim=-1)
        for sl in batched(args.pairs, args.batch):
            nb = sl.stop - sl.start
            xr = data.images(pr["f_rec"][sl], pr["b_rec"][sl])
            xd = data.images(pr["f_don"][sl], pr["b_don"][sl])
            xs = data.images(sham["f_don"][sl], sham["b_don"][sl])
            xm = data.images(matched["f"][sl], matched["b"][sl])
            st_r = st_d = st_s = st_m = None                         # release the previous batch before recording this one
            if fast:
                # One clean pass per image records everything the swaps below need: the recipients'
                # stream at each site that is tested, and the donors' at every site (a clamp copies
                # from the donor at every block from its start to the end).
                st_r, tok_r = fwd(ic.collect, xr, sites, return_tokens=True)
                st_d, tok_d = fwd(ic.collect, xd, all_sites, return_tokens=True)
                if lay.n_reg:
                    st_s = fwd(ic.collect, xs, all_sites)
                    st_m = fwd(ic.collect, xm, all_sites)
            else:
                clean = fwd(ic.run, xr, xd)
                tok_r, tok_d = clean["rec"], clean["don"]
            z_r, z_d = ic.cls(tok_r).float(), ic.cls(tok_d).float()
            if lay.n_reg:
                g_r, g_d = reg_out(tok_r), reg_out(tok_d)
                e_r, e_d = ext(tok_r), ext(tok_d)
            h_r, h_d = read(z_r), read(z_d)
            for k in hk:
                ref[f"rec_{k}"].append(h_r[k][1].cpu()); ref[f"don_{k}"].append(h_d[k][1].cpu())

            def swap(s, plan, source="donor"):
                """Final tokens of the recipients after the plan, which touches no site before s.
                source names the image the swapped-in tokens come from: the donor, the sham or the matched image."""
                if fast:
                    return fwd(ic.run_from, s, st_r[s], plan, {"donor": st_d, "sham": st_s, "matched": st_m}[source])
                return fwd(ic.run, xr, {"donor": xd, "sham": xs, "matched": xm}[source], plan)["rec"]

            def record(a, tok_i):
                """Append every read-out of one edited run to the lists in a."""
                z_i = ic.cls(tok_i).float()
                m = transmitted_fraction(z_i, z_r, z_d)
                a["num"].append(m["num"].cpu()); a["den"].append(m["den"].cpu()); a["off"].append(m["off"].cpu())
                # The same fraction, measured on what each head reads: the cat-versus-dog
                # log-odds (one number), the breed logits and the scene logits.
                h_i = read(z_i)
                for k in hk:
                    mk = transmitted_fraction(h_i[k][0], h_r[k][0], h_d[k][0])
                    a[f"num_{k}"].append(mk["num"].cpu()); a[f"den_{k}"].append(mk["den"].cpu())
                    a[f"pred_{k}"].append(h_i[k][1].cpu())
                if lay.n_reg:
                    mr = transmitted_fraction(reg_out(tok_i), g_r, g_d)
                    me = transmitted_fraction(ext(tok_i), e_r, e_d)
                    a["num_reg"].append(mr["num"].cpu()); a["den_reg"].append(mr["den"].cpu())
                    a["num_ext"].append(me["num"].cpu()); a["den_ext"].append(me["den"].cpu())

            for g, spec in groups.items():
                kw = {k: (v[sl] if torch.is_tensor(v) else v) for k, v in spec.items()}
                mask = token_mask(lay, nb, **kw)
                for s in sites:
                    for mode in ("single", "clamp"):
                        # clamped = hold the group at the donor's values at the input of every block
                        # from s onward. Site L (the output) is left alone, otherwise clamping CLS
                        # would overwrite the answer itself. At s = L both modes coincide.
                        plan = single_site(s, mask) if (mode == "single" or s == L) else clamp(range(s, L), mask)
                        record(acc[(g, mode, s)], swap(s, plan, source="sham" if g == "reg_sham" else "donor"))
            for name, (spec, source) in extras.items():
                kw = {k: (v[sl] if torch.is_tensor(v) else v) for k, v in spec.items()}
                plan = clamp(range(sites[0], L), token_mask(lay, nb, **kw))
                record(acc_x[name], swap(sites[0], plan, source=source))
            print(f"  {dname}: {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
        st_r = st_d = st_s = st_m = None
        used[dname] = {}
        cat = lambda a, k: torch.cat(a[k]).numpy()
        if hk:
            truth = {"sp": data.species[pr["f_rec"]], "br": data.breed[pr["f_rec"]], "sc": data.scene[pr["b_rec"]]}   # the recipient's own labels
            clean_rec, clean_don = {k: cat(ref, f"rec_{k}") for k in hk}, {k: cat(ref, f"don_{k}") for k in hk}
            cl = R.setdefault("used_clean", {}).setdefault(dname, {})
            for k in hk:
                cl[f"{NAMES[k]}_acc"] = float((clean_rec[k] == truth[k]).mean())
                cl[f"{NAMES[k]}_as_donor"] = float((clean_rec[k] == clean_don[k]).mean())

        def make_row(a, s, a_sham=None, from_sham=False, ids_row=None):
            """One line of results from the per-pair lists in a. a_sham holds the same swap with the sham image."""
            num, den, off = cat(a, "num"), cat(a, "den"), cat(a, "off")
            ids_row = ids_row if ids_row is not None else (ids_sham if from_sham else ids)
            ci = pigeonhole_bootstrap(num, den, ids_row, n_boot=args.boot, level=0.90, seed=args.seed)
            row = {"site": s, "tf": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"], "off": float(off.mean()),
                   "verdict": equivalence(ci["lo"], ci["hi"], 0.02, used=0.05)}
            if lay.n_reg:
                row["tf_final_registers"] = pooled_tf(torch.cat(a["num_reg"]), torch.cat(a["den_reg"]))
                row["tf_external_reader"] = pooled_tf(torch.cat(a["num_ext"]), torch.cat(a["den_ext"]))
            if a_sham is not None:
                # Registers from the real donor against registers from an unrelated image, on the
                # same pairs. Above zero means the donor's own content was carried over.
                d = pigeonhole_bootstrap(num - cat(a_sham, "num"), den, ids_sham, n_boot=args.boot, level=0.90, seed=args.seed)
                row["tf_minus_sham"], row["minus_sham_lo90"], row["minus_sham_hi90"] = d["estimate"], d["lo"], d["hi"]
            for k in hk:
                name = NAMES[k]
                hn, hd = cat(a, f"num_{k}"), cat(a, f"den_{k}")
                if float(hd.sum()) > 0:                              # the two clean images differ in what this head reads
                    c = pigeonhole_bootstrap(hn, hd, ids_row, n_boot=args.boot, level=0.90, seed=args.seed)
                    row[f"tf_{name}"], row[f"tf_{name}_lo90"], row[f"tf_{name}_hi90"] = c["estimate"], c["lo"], c["hi"]
                pred = cat(a, f"pred_{k}")
                row[f"{name}_acc"] = float((pred == truth[k]).mean())                 # against the recipient's own label
                row[f"{name}_as_donor"] = float((pred == clean_don[k]).mean())        # same answer as for the clean donor
                row[f"{name}_changed"] = float((pred != clean_rec[k]).mean())         # answer differs from the clean recipient's
            return row

        for (g, mode, s), a in acc.items():
            row = make_row(a, s, a_sham=acc[("reg_sham", mode, s)] if g == "reg" else None, from_sham=g == "reg_sham")
            used[dname].setdefault(g, {}).setdefault(mode, []).append(row)
        ex = R.setdefault("used_extras", {}).setdefault(dname, {})
        for name, (_, source) in extras.items():
            partner = acc_x.get(f"{name}_sham") if source == "donor" else None
            ex[name] = make_row(acc_x[name], sites[0], a_sham=partner, from_sham=source == "sham", ids_row=ids_matched if source == "matched" else None)
            arrays[f"{dname}/extras/{name}/num"] = cat(acc_x[name], "num")
            for k in hk:
                arrays[f"{dname}/extras/{name}/num_{NAMES[k]}"] = cat(acc_x[name], f"num_{k}")
        for k in ("f_rec", "b_rec", "f_don", "b_don"):
            arrays[f"{dname}/{k}"] = np.asarray(pr[k])
        arrays[f"{dname}/f_sham"], arrays[f"{dname}/b_sham"] = np.asarray(sham["f_don"]), np.asarray(sham["b_don"])
        arrays[f"{dname}/f_matched"], arrays[f"{dname}/b_matched"] = np.asarray(matched["f"]), np.asarray(matched["b"])
        if lay.n_reg:
            # The matched source beside the donor swap and the sham, all with the registers held from the
            # first site on and on the same pairs, with intervals for the two differences.
            mrow, den_all = ex["reg_matched"], cat(acc_x["reg_matched"], "den")
            n_m, n_d, n_s = cat(acc_x["reg_matched"], "num"), cat(acc[("reg", "clamp", sites[0])], "num"), cat(acc[("reg_sham", "clamp", sites[0])], "num")
            d1 = pigeonhole_bootstrap(n_m - n_d, den_all, ids_matched, n_boot=args.boot, level=0.90, seed=args.seed)
            d2 = pigeonhole_bootstrap(n_m - n_s, den_all, ids_matched + [("fg", sham["f_don"]), ("bg", sham["b_don"])], n_boot=args.boot, level=0.90, seed=args.seed)
            mrow["source"] = ("another animal, of the other species, on the donor's plate" if dname == "swap_scene" else "the donor's animal on a plate from another scene category")
            mrow["tf_minus_donor_swap"], mrow["minus_donor_swap_lo90"], mrow["minus_donor_swap_hi90"] = d1["estimate"], d1["lo"], d1["hi"]
            mrow["tf_minus_sham"], mrow["minus_sham_lo90"], mrow["minus_sham_hi90"] = d2["estimate"], d2["lo"], d2["hi"]
        arrays[f"{dname}/den"] = cat(acc[("cls", "single", sites[0])], "den")           # the same for every group, mode and site
        if lay.n_reg:
            arrays[f"{dname}/den_final_registers"] = cat(acc[("reg", "single", sites[0])], "den_reg")
        first = acc[("cls", "single", sites[0])]
        for k in hk:
            arrays[f"{dname}/den_{NAMES[k]}"] = cat(first, f"den_{k}")
            arrays[f"{dname}/label_{k}"], arrays[f"{dname}/clean_rec_{k}"], arrays[f"{dname}/clean_don_{k}"] = truth[k], clean_rec[k], clean_don[k]
        for g in groups:
            for mode in ("single", "clamp"):
                stack = lambda k: np.stack([cat(acc[(g, mode, s)], k) for s in sites])                            # (sites, pairs)
                arrays[f"{dname}/{g}/{mode}/num"], arrays[f"{dname}/{g}/{mode}/off"] = stack("num"), stack("off")
                if lay.n_reg:
                    arrays[f"{dname}/{g}/{mode}/num_final_registers"] = stack("num_reg")
                for k in hk:
                    arrays[f"{dname}/{g}/{mode}/num_{NAMES[k]}"] = stack(f"num_{k}")
                    arrays[f"{dname}/{g}/{mode}/pred_{k}"] = stack(f"pred_{k}").astype(np.int16)
        print(f"\nUSED  donor = {dname}  (transmitted fraction, pooled over {args.pairs} pairs; 0 none, 1 all)")
        print("  site  " + "".join(f"{g + '/' + m:>18s}" for g in groups for m in ("single", "clamp")) + f"{'sum(single)':>14s}")
        real = [g for g in groups if g != "reg_sham"]                 # these partition the token sequence
        for si, s in enumerate(sites):
            total = sum(used[dname][g]["single"][si]["tf"] for g in real)
            print(f"  {s:4d}  " + "".join(f"{used[dname][g][m][si]['tf']:18.3f}" for g in groups for m in ("single", "clamp")) + f"{total:14.3f}")
        print("  sum(single) adds the single-site fractions of the groups that partition the sequence: 1 means the groups")
        print("  act additively, below 1 means information only moves when several groups switch together.")
        if lay.n_reg:
            print("  positive control: how far the final registers themselves moved toward the donor's after the reg swap")
            print("  (single / clamp). The last site must read 1.00. Large values here next to a reg column near 0 mean the")
            print("  swap changed what the registers hold and the output did not follow.")
            print("   " + "  ".join(f"s{r1['site']}: {r1['tf_final_registers']:.2f}/{r2['tf_final_registers']:.2f}"
                                    for r1, r2 in zip(used[dname]["reg"]["single"], used[dname]["reg"]["clamp"])))
            print("  registers minus sham, clamped, with 90% interval. Above zero means the donor's own register content")
            print("  reached the output, beyond what swapping in any other image's registers does.")
            print("   " + "  ".join(f"s{r['site']}: {r['tf_minus_sham']:+.3f} [{r['minus_sham_lo90']:+.3f}, {r['minus_sham_hi90']:+.3f}]"
                                    for r in used[dname]["reg"]["clamp"]))
        if lay.n_reg:
            print(f"  each register alone, held from site {sites[0]} on: transmitted fraction, and minus its sham with 90% interval")
            print("   " + "  ".join(f"reg{i}: {ex[f'reg{i}']['tf']:.3f} ({ex[f'reg{i}']['tf_minus_sham']:+.3f} [{ex[f'reg{i}']['minus_sham_lo90']:+.3f}, "
                                    f"{ex[f'reg{i}']['minus_sham_hi90']:+.3f}])" for i in range(lay.n_reg)))
        if lay.n_reg:
            m, d0, s0 = ex["reg_matched"], used[dname]["reg"]["clamp"][0], used[dname]["reg_sham"]["clamp"][0]
            print(f"  registers from a matched source ({m['source']}), held from site {sites[0]} on: {m['tf']:.3f} [{m['lo90']:.3f}, {m['hi90']:.3f}]")
            print(f"   beside the donor swap {d0['tf']:.3f} and the sham {s0['tf']:.3f}. Matched minus donor swap {m['tf_minus_donor_swap']:+.3f} "
                  f"[{m['minus_donor_swap_lo90']:+.3f}, {m['minus_donor_swap_hi90']:+.3f}], matched minus sham {m['tf_minus_sham']:+.3f} [{m['minus_sham_lo90']:+.3f}, {m['minus_sham_hi90']:+.3f}]")
        four_row = ex["four_same_patches"]
        print(f"  four patches drawn from the pixel-identical group, held from site {sites[0]} on: {four_row['tf']:.3f} "
              f"[{four_row['lo90']:.3f}, {four_row['hi90']:.3f}]" + ("  (the four registers: "
              f"{used[dname]['reg']['clamp'][0]['tf']:.3f})" if lay.n_reg else ""))
        if hk:
            cl = R["used_clean"][dname]
            fmt = lambda r, k: f"{r[k]:6.3f}" if k in r else "   n/a"
            what = {"sp": "the cat/dog log-odds", "br": "the breed logits", "sc": "the scene logits"}
            print("  read through the heads, clamped: transmitted fraction of " + " | of ".join(what[k] for k in hk))
            print("  site  " + "".join(f"{g:>{7 * len(hk) + 2}s}" for g in groups))
            for si, s in enumerate(sites):
                print(f"  {s:4d}  " + "".join("  " + "|".join(fmt(used[dname][g]["clamp"][si], f"tf_{NAMES[k]}") for k in hk) + " " for g in groups))
            # The answer that this kind of pair is about: the breed when the animal differs, the scene when the plate does.
            focus = "scene" if (dname == "swap_scene" and "sc" in hk) else ("breed" if "br" in hk else NAMES[hk[0]])
            print(f"  answers after a clamped swap from site {sites[0]} on. Clean: {focus} accuracy {cl[f'{focus}_acc']:.3f}, "
                  f"same {focus} answer as the donor {cl[f'{focus}_as_donor']:.3f}.")
            print("   " + "  ".join(f"{g}: accuracy {used[dname][g]['clamp'][0][f'{focus}_acc']:.3f}, as donor {used[dname][g]['clamp'][0][f'{focus}_as_donor']:.3f}"
                                    for g in groups))
        checkpoint(f"stored, heads and {dname}")

    # ------------------------------------------------------------------ 5. REPLICATION (every-depth register replacement)
    if lay.n_reg:
        from sklearn.linear_model import LogisticRegression
        tr_f = np.zeros(data.F, dtype=bool)                 # half of the animals of each species train the probe
        for sp in np.unique(data.species):
            tr_f[np.nonzero(data.species == sp)[0][::2]] = True
        tr_b = np.arange(data.B) % 2 == 0                    # half of the backgrounds
        tr = tr_f[ff] & tr_b[bb]
        te = (~tr_f[ff]) & (~tr_b[bb])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(z_clean[tr].numpy(), data.species[ff[tr]])
        te_idx = np.nonzero(te)[0]
        rng = np.random.default_rng(args.seed + 5)
        values = {}
        for s in all_sites:
            v = torch.zeros(lay.n_tokens, D)
            v[lay.reg_indices] = reg_mean[s]
            values[s] = v
        rep = {}
        for cond in ("clean", "zero", "mean", "other_image"):
            zs, cos = [], []
            for sl in batched(len(te_idx), args.batch):
                idx = te_idx[sl]
                x = data.images(ff[idx], bb[idx])
                m = token_mask(lay, len(idx), reg=True)
                if cond == "clean":
                    out = fwd(ic.run, x)
                elif cond == "zero":
                    out = fwd(ic.run, x, None, clamp(range(L), m, source="zero"))
                elif cond == "mean":
                    out = fwd(ic.run, x, None, clamp(range(L), m, source="value", values=values))
                else:
                    other = rng.permutation(len(ff))[: len(idx)]
                    out = fwd(ic.run, x, data.images(ff[other], bb[other]), clamp(range(L), m))
                z = ic.cls(out["rec"]).float().cpu()
                zs.append(z)
                cos.append(torch.nn.functional.cosine_similarity(z, z_clean[idx], dim=-1))
            z = torch.cat(zs).numpy()
            rep[cond] = {"species_acc": float((clf.predict(z) == data.species[ff[te_idx]]).mean()),
                         "cls_cosine_to_clean": float(torch.cat(cos).mean())}
        R["replication"] = rep
        print("\nREPLICATION  registers replaced at every depth (held-out animals and scenes)")
        for cond, v in rep.items():
            print(f"  {cond:12s} cat/dog acc {v['species_acc']:.3f}   CLS cosine to clean {v['cls_cosine_to_clean']:.3f}")

    # ------------------------------------------------------------------ 6. READ-OUT (what CLS receives from registers)
    if lay.n_reg:
        sub = np.random.default_rng(args.seed + 9).permutation(len(ff))[: min(256, len(ff))]
        rd = token_mask(lay, 1, cls=True)[0]
        gmasks = {"reg": token_mask(lay, 1, reg=True)[0],
                  "patch": token_mask(lay, 1, patches=torch.ones(lay.n_patches, dtype=torch.bool))[0],
                  "cls": rd}
        acc = {l: {g: {"mass": [], "contrib": []} for g in gmasks} for l in range(L)}
        for sl in batched(len(sub), 32):
            x = data.images(ff[sub[sl]], bb[sub[sl]])
            streams = ic.collect(x, range(L))
            for l in range(L):
                parts = attention_readout(ic.blocks[l], streams[l].float(), gmasks, readers=rd)
                for g in gmasks:
                    acc[l][g]["mass"].append(parts[g]["mass"].mean(1).squeeze(-1).cpu())      # mean over heads
                    acc[l][g]["contrib"].append(parts[g]["contrib"].squeeze(1).cpu())
        readout = []
        for l in range(L):
            row = {"block": l}
            for g in gmasks:
                c = torch.cat(acc[l][g]["contrib"])
                mean_vec = c.mean(0)
                row[f"mass_{g}"] = float(torch.cat(acc[l][g]["mass"]).mean())
                row[f"const_{g}"] = float(mean_vec.pow(2).sum() / c.pow(2).sum(-1).mean().clamp_min(1e-12))
                row[f"norm_{g}"] = float(c.norm(dim=-1).mean())
            readout.append(row)
        R["readout"] = readout
        print("\nREAD-OUT  what CLS receives through attention (mass = share of attention; const = share of that vector identical across images)")
        for row in readout:
            print(f"  block {row['block']:2d}:  mass reg {row['mass_reg']:.2f} patch {row['mass_patch']:.2f}   "
                  f"const reg {row['const_reg']:.2f} patch {row['const_patch']:.2f}   norm reg {row['norm_reg']:.2f} patch {row['norm_patch']:.2f}")

    # ------------------------------------------------------------------ save + plots
    checkpoint("all")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for dname, res in used.items():
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
            for ax, mode in zip(axes, ("single", "clamp")):
                for g, series in res.items():
                    xs = [r["site"] for r in series[mode]]
                    ax.plot(xs, [r["tf"] for r in series[mode]], marker="o", ms=3, label=g)
                    ax.fill_between(xs, [r["lo90"] for r in series[mode]], [r["hi90"] for r in series[mode]], alpha=0.15)
                if "reg" in res:                                         # positive control for the register swap
                    ax.plot([r["site"] for r in res["reg"][mode]], [r["tf_final_registers"] for r in res["reg"][mode]],
                            "k--", lw=1, label="final registers (control)")
                ax.axhline(0, color="k", lw=0.5); ax.axhline(1, color="k", lw=0.5, ls=":")
                ax.set_title(f"{dname}: {mode}"); ax.set_xlabel("site (depth)")
            axes[0].set_ylabel("transmitted fraction")
            handles, labels = axes[1].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
            fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(args.out, f"used_{dname}.png"), dpi=150); plt.close(fig)
        fig, axes = plt.subplots(1, len(group_names), figsize=(2.6 * len(group_names), 3.2), sharey=True)
        for ax, g in zip(np.atleast_1d(axes), group_names):
            xs = [r["site"] for r in stored[g]]
            ax.stackplot(xs, [r["fg"] for r in stored[g]], [r["bg"] for r in stored[g]], [r["inter"] for r in stored[g]],
                         labels=["object", "scene", "interaction"])
            ax.plot(xs, [r["const_frac"] for r in stored[g]], "k--", lw=1, label="constant share")
            ax.set_title(g); ax.set_xlabel("site")
        handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(args.out, "stored.png"), dpi=150); plt.close(fig)
    except Exception as e:                                               # plotting must never lose the numbers
        print("plotting skipped:", repr(e))
    print(f"\ndone in {(time.time() - t_start) / 60:.1f} min. Results in {args.out}/pilot_results.json")


if __name__ == "__main__":
    main()
