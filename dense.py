"""What the patch outputs take from the registers: the register swap of pilot.py, read out on the patch tokens.

pilot.py reads every swap on the class token after the last block. Registers were introduced to
clean up the patch features, so this script reads the same swap on the final patch tokens, the
features a dense head works on. The four registers are held from the first site on at
    paired     the values of the paired image (the swap of pilot.py)
    unrelated  the values of an unrelated third image
    mean       their mean over a calibration set of composites
    zero       zeros
and each run is read on four outputs: the class token (which repeats pilot.py and checks this
script against it), the patch tokens whose pixels are identical in the two images of the pair,
the patch tokens whose pixels differ, and all patch tokens.

For every output and source, pooled over pairs and patch positions:
    tf     the transmitted fraction of Eq. 1: movement along the line to the paired image's output,
           over the squared distance between the two clean outputs
    moved  the squared movement in any direction, over the same squared distance
    cos    the mean cosine similarity between the output after the swap and the clean output
    rel    the squared movement over the squared norm of the clean output
with the same bootstrap over animals and plates as pilot.py. The pairs are drawn with the seeds
of pilot.py, so with the same --pairs they are the pairs of the stored run, and the class-token
fractions must then equal the stored ones (--reference prints the comparison).

A dense task. The stimuli carry a label for every patch: background, cat or dog (patches on the
edge of the animal carry none). A linear head on the final patch tokens is fitted once on clean
training composites and then frozen, like the heads of baseline.py on the class token. For the
clean run and for every source the script reports how many animal patches and how many
background patches the head names correctly, how many patches keep the answer of the clean run,
and the mean intersection over union of the three classes. This is the patch-level counterpart
of the label accuracies of baseline.py and mechanism.py. --head-images 0 leaves it out.

For any model, with or without registers, the script also describes the clean patch outputs of
the first image of every pair: the cosine similarity of each patch token to the class token
(the Patch Score of Shi et al. 2026) inside the animal and on the background, how often the
patch with the highest score lies inside the animal, and the share of patch tokens whose norm is
an outlier. Without registers there is nothing to swap and only this part runs.

Typical use
    python dense.py --pairs 300 --out runs/dense_S_reg
    python dense.py --pairs 200 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/dense_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg, --drop-fg and --pairs as for pilot.py.

Outputs: dense_results.json, dense_arrays.npz (per-pair and per-image values).

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python dense.py --synthetic --pairs 12 --boot 50 --out ./dense_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn.functional as F

from baseline import batched
from fbx import load_test_set, load_training_set, synthetic_fbx
from probes import fit_linear_probes
from regpatch import Interchange, clamp, token_mask
from runinfo import run_info
from stats import equivalence, pigeonhole_bootstrap

SOURCES = ("paired", "unrelated", "mean", "zero")
OUTPUTS = ("cls", "patch_same", "patch_diff", "patch_all")
TERMS = ("num", "den", "sq", "cos", "norm")
PATCH_CLASSES = ("background", "cat", "dog")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/dense")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--pairs", type=int, default=300, help="image pairs of each kind (as for pilot.py)")
    ap.add_argument("--calibration", type=int, default=512, help="composites over which the mean of the registers is taken")
    ap.add_argument("--outlier-z", type=float, default=4.0, help="a patch token is a norm outlier this many robust standard deviations above the median of its image")
    ap.add_argument("--head-images", type=int, default=800, help="training composites behind the patch head (0: no patch head)")
    ap.add_argument("--head-tokens", type=int, default=16, help="patches taken from each training composite for the patch head, per kind (animal, background)")
    ap.add_argument("--reference", default=None, help="pilot_results.json of the stored run of this model, to compare the class-token fractions with")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


def region_terms(z_int: torch.Tensor, z_rec: torch.Tensor, z_don: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-pair sums over the token positions in mask. Tokens are (n, P, D), mask is (n, P) bool.

    num  movement along the line to the paired image, summed over the positions
    den  squared distance between the two clean outputs, summed over the positions
    sq   squared movement in any direction, summed over the positions
    cos  mean cosine similarity between the output after the swap and the clean output
    norm squared norm of the clean output, summed over the positions
    """
    w = mask.to(z_int.device).float()
    d, move = z_don - z_rec, z_int - z_rec
    return {"num": ((move * d).sum(-1) * w).sum(1), "den": ((d * d).sum(-1) * w).sum(1), "sq": ((move * move).sum(-1) * w).sum(1),
            "cos": (F.cosine_similarity(z_int, z_rec, dim=-1) * w).sum(1) / w.sum(1).clamp_min(1.0),
            "norm": ((z_rec * z_rec).sum(-1) * w).sum(1)}


def register_mean_plan(ic: Interchange, means: torch.Tensor, mask: torch.Tensor):
    """A plan that holds the registers at means[s] (n_reg, D) at the input of every block s."""
    lay, L = ic.layout, ic.L
    values = {}
    for s in range(L):
        v = torch.zeros(lay.n_tokens, means.shape[-1], device=means.device)
        v[list(lay.reg_indices)] = means[s]
        values[s] = v
    return clamp(range(0, L), mask, source="value", values=values)


class PatchHead:
    """A linear head on the final patch tokens that names every patch: background, cat or dog.

    Fitted once on standardized clean patch tokens, then frozen, like the heads of baseline.py.
    """

    def __init__(self, X: torch.Tensor, y: torch.Tensor, C: float = 1.0):
        X = X.float()
        self.mu, self.sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6)
        W, b = fit_linear_probes(((X - self.mu) / self.sd)[None], y.long()[None, None].to(X.device), len(PATCH_CLASSES), C=C)
        self.W, self.b = W[0, 0], b[0, 0]                                # (D, classes), (1, classes)
        self.train_acc = float((self.predict(X).cpu() == y.cpu()).float().mean())

    def predict(self, tokens: torch.Tensor) -> torch.Tensor:
        """The class number of every token, for tokens of shape (..., D)."""
        return (((tokens.float() - self.mu) / self.sd) @ self.W + self.b).argmax(-1)


def patch_labels(species: torch.Tensor, interior: torch.Tensor, background: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The label of every patch, (n, P): 0 background, 1 cat, 2 dog, and the patches that carry a label.

    species (n,) is 0 for a cat and 1 for a dog. A patch on the edge of the animal is neither
    fully animal nor free of it and carries no label.
    """
    lab = torch.where(interior, 1 + species.long()[:, None], torch.zeros_like(species.long())[:, None])
    return lab, interior | background


def head_counts(pred: torch.Tensor, pred_clean: torch.Tensor, lab: torch.Tensor, interior: torch.Tensor, background: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-image counts of what the patch head answers. All inputs are (n, P) on the CPU."""
    valid = interior | background
    cells = F.one_hot(lab * len(PATCH_CLASSES) + pred, len(PATCH_CLASSES) ** 2) * valid[..., None]
    return {"ok_animal": ((pred == lab) & interior).sum(1), "n_animal": interior.sum(1),
            "ok_background": ((pred == 0) & background).sum(1), "n_background": background.sum(1),
            "same": ((pred == pred_clean) & valid).sum(1), "n": valid.sum(1),
            "confusion": cells.sum(1).reshape(-1, len(PATCH_CLASSES), len(PATCH_CLASSES))}      # rows: the label, columns: the answer


def mean_iou(confusion: np.ndarray) -> float:
    """Mean intersection over union of the classes that occur, from a pooled table (rows: label, columns: answer)."""
    C = np.asarray(confusion, dtype=np.float64)
    iou = [C[k, k] / (C[k].sum() + C[:, k].sum() - C[k, k]) for k in range(len(C)) if C[k].sum() > 0]
    return float(np.mean(iou)) if iou else float("nan")


def summarize_head(counts: Dict[str, np.ndarray], ids, n_boot: int, seed: int, clean: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """Accuracies of the patch head with 90% intervals; with ``clean``, also the differences from the clean run."""
    row: Dict[str, float] = {}
    for name, ok, n in (("animal", "ok_animal", "n_animal"), ("background", "ok_background", "n_background"), ("same_as_clean", "same", "n")):
        ci = pigeonhole_bootstrap(counts[ok], counts[n], ids, n_boot=n_boot, level=0.90, seed=seed)
        row[name], row[name + "_lo90"], row[name + "_hi90"] = ci["estimate"], ci["lo"], ci["hi"]
        if clean is not None and name != "same_as_clean":
            dd = pigeonhole_bootstrap(counts[ok] - clean[ok], counts[n], ids, n_boot=n_boot, level=0.90, seed=seed)
            row[name + "_minus_clean"], row[name + "_minus_clean_lo90"], row[name + "_minus_clean_hi90"] = dd["estimate"], dd["lo"], dd["hi"]
    row["miou"] = mean_iou(counts["confusion"].sum(0))
    return row


def patch_score_summary(tokens: torch.Tensor, lay, interior: torch.Tensor, background: torch.Tensor, z: float) -> Dict[str, torch.Tensor]:
    """Per-image statistics of the clean patch outputs. tokens (n, N, D); interior and background (n, P) bool."""
    cls, patches = tokens[:, lay.cls_index].float(), tokens[:, lay.patch_start:].float()
    score = F.cosine_similarity(patches, cls[:, None], dim=-1)                         # (n, P), the Patch Score
    inside, outside = interior.to(score.device), background.to(score.device)
    mean_in = (score * inside).sum(1) / inside.sum(1).clamp_min(1)
    mean_out = (score * outside).sum(1) / outside.sum(1).clamp_min(1)
    top_inside = inside.gather(1, score.argmax(1, keepdim=True)).squeeze(1).float()      # is the highest-score patch inside the animal?
    k = int(inside.sum(1).float().mean().round().clamp_min(1))
    top_k = score.topk(k, dim=1).indices
    share_top_k_inside = inside.gather(1, top_k).float().mean(1)                         # of the k highest scores, the share inside the animal
    norms = patches.norm(dim=-1)
    med = norms.median(dim=1, keepdim=True).values
    mad = (norms - med).abs().median(dim=1, keepdim=True).values
    out = norms > med + z * 1.4826 * mad
    return {"score_animal": mean_in, "score_background": mean_out, "top_inside": top_inside, "top_k_inside": share_top_k_inside,
            "outlier_background": (out & outside).sum(1) / outside.sum(1).clamp_min(1), "outlier_animal": (out & inside).sum(1) / inside.sum(1).clamp_min(1),
            "share_animal": inside.float().mean(1)}


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R: Dict = {"args": vars(args), "device": device, "run": run_info()}
    arrays: Dict[str, np.ndarray] = {}
    t_start = time.time()

    # ------------------------------------------------------------------ data and model
    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed, device=device)
        args.batch, args.calibration = min(args.batch, 6), min(args.calibration, 24)
    else:
        data, rec = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir,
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
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; device {device}; {args.pairs} pairs of each kind")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg}

    # ------------------------------------------------------------------ the mean of the registers at every site
    means: Optional[torch.Tensor] = None
    if lay.n_reg:
        rng = np.random.default_rng(args.seed + 11)
        cells = rng.choice(data.F * data.B, size=min(args.calibration, data.F * data.B), replace=False)
        total = torch.zeros(L, lay.n_reg, D, dtype=torch.double, device=device)
        for sl in batched(len(cells), 2 * args.batch):
            st = ic.collect(data.images(cells[sl] // data.B, cells[sl] % data.B), list(range(L)), select=lambda h: h[:, list(lay.reg_indices)])
            for s in range(L):
                total[s] += st[s].double().sum(0)
        means = (total / len(cells)).float()
        R["calibration"] = {"images": int(len(cells)), "what": "composites of the test grid, drawn at random"}

    # ------------------------------------------------------------------ a dense head: every patch named background, cat or dog
    # A failure here never stops the run: the swaps below are then read without the head.
    head: Optional[PatchHead] = None
    species = torch.as_tensor(np.asarray(data.species)).long()
    if args.head_images > 0:
        try:
            if args.synthetic:                                       # smoke test only: fitted on the test grid itself
                tr, tr_f, tr_b = data, np.repeat(np.arange(data.F), data.B), np.tile(np.arange(data.B), data.F)
                fitted_on = "the synthetic grid itself (smoke test)"
            else:
                tr, tr_f, tr_b = load_training_set(args.data, rec["candidate_plates"], bg_dir=args.bg_dir, seed=args.seed, device=device)
                fitted_on = "training composites: trainval cutouts on plates that the test grid never shows"
            rng = np.random.default_rng(args.seed + 21)
            pick = rng.permutation(len(tr_f))[: args.head_images]
            tr_species = torch.as_tensor(np.asarray(tr.species)).long()
            Xs, ys = [], []
            for sl in batched(len(pick), 2 * args.batch):
                f, b = tr_f[pick[sl]], tr_b[pick[sl]]
                patches = ic.patch_tokens(ic.run(tr.images(f, b))["rec"]).float()
                lab, _ = patch_labels(tr_species[f], tr.fg_interior[f], tr.bg_pure[f])
                for i in range(len(f)):
                    for where in (tr.fg_interior[f[i]], tr.bg_pure[f[i]]):
                        pos = torch.nonzero(where).squeeze(1)
                        pos = pos[torch.as_tensor(rng.permutation(len(pos))[: args.head_tokens], dtype=torch.long)]
                        Xs.append(patches[i, pos.to(patches.device)])
                        ys.append(lab[i, pos])
            X, y = torch.cat(Xs), torch.cat(ys)
            head = PatchHead(X, y)
            R["patch_head"] = {"fitted_on": fitted_on, "images": int(len(pick)), "tokens": int(len(y)), "classes": list(PATCH_CLASSES),
                               "tokens_per_class": [int((y == k).sum()) for k in range(len(PATCH_CLASSES))], "train_accuracy": head.train_acc}
            print(f"PATCH HEAD  {fitted_on}; {len(pick)} images, {len(y)} patch tokens; accuracy on its own training tokens {head.train_acc:.3f}")
            del tr, X, Xs
        except Exception as error:
            head = None
            R["patch_head"] = {"error": repr(error)}
            print("the patch head could not be fitted, so the swaps are read without it:", repr(error))

    # ------------------------------------------------------------------ the swaps, read on the class token and on the patch tokens
    kinds = {"swap_object": data.pairs_delta_fg(args.pairs, seed=args.seed + 1),      # same scene, other animal
             "swap_scene": data.pairs_delta_bg(args.pairs, seed=args.seed + 2)}       # same animal, other scene
    R["used"], R["clean"], R["head_readout"] = {}, {}, {}
    for kind, pr in kinds.items():
        if kind == "swap_object":
            same = data.common_bg(pr["f_rec"], pr["f_don"])                  # identical pixels: background in both images
            ids = [("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])]
        else:
            same = data.shared_fg(pr["f_rec"])                               # identical pixels: inside the animal
            ids = [("fg", pr["f_rec"]), ("bg", pr["b_rec"]), ("bg", pr["b_don"])]
        sham = data.pairs_delta_both(args.pairs, seed=args.seed + 3)
        ids_sham = ids + [("fg", sham["f_don"]), ("bg", sham["b_don"])]
        regions = {"patch_same": same, "patch_diff": ~same, "patch_all": torch.ones_like(same)}
        acc = {(src, out): {k: [] for k in TERMS} for src in SOURCES for out in OUTPUTS}
        clean_stats: Dict[str, List[torch.Tensor]] = {}
        answers: Dict[str, Dict[str, List[torch.Tensor]]] = {}      # what the patch head says: condition -> count -> per-image values
        interior, background = data.fg_interior[pr["f_rec"]], data.bg_pure[pr["f_rec"]]
        for sl in batched(args.pairs, args.batch):
            nb = sl.stop - sl.start
            xr = data.images(pr["f_rec"][sl], pr["b_rec"][sl])
            xd = data.images(pr["f_don"][sl], pr["b_don"][sl])
            clean = ic.run(xr, xd)
            tok_r, tok_d = clean["rec"].float(), clean["don"].float()
            for k, v in patch_score_summary(tok_r, lay, interior[sl], background[sl], args.outlier_z).items():
                clean_stats.setdefault(k, []).append(v.float().cpu())
            lab = pred_clean = None
            if head is not None:
                try:
                    lab, _ = patch_labels(species[pr["f_rec"][sl]], interior[sl], background[sl])
                    pred_clean = head.predict(ic.patch_tokens(tok_r)).cpu()
                    for k, v in head_counts(pred_clean, pred_clean, lab, interior[sl], background[sl]).items():
                        answers.setdefault("clean", {}).setdefault(k, []).append(v)
                except Exception as error:
                    head, R["patch_head"]["error"] = None, repr(error)
                    print("the patch head failed and is left out from here on:", repr(error))
            if not lay.n_reg:
                continue
            mask = token_mask(lay, nb, reg=True)
            hold = clamp(range(0, L), mask)
            edited = {"paired": ic.run(xr, xd, hold)["rec"],
                      "unrelated": ic.run(xr, data.images(sham["f_don"][sl], sham["b_don"][sl]), hold)["rec"],
                      "mean": ic.run(xr, None, register_mean_plan(ic, means, mask))["rec"],
                      "zero": ic.run(xr, None, clamp(range(0, L), mask, source="zero"))["rec"]}
            for src, tok_i in edited.items():
                tok_i = tok_i.float()
                one = torch.ones(nb, 1, dtype=torch.bool)
                terms = {"cls": region_terms(tok_i[:, [lay.cls_index]], tok_r[:, [lay.cls_index]], tok_d[:, [lay.cls_index]], one)}
                for out, m in regions.items():
                    terms[out] = region_terms(ic.patch_tokens(tok_i), ic.patch_tokens(tok_r), ic.patch_tokens(tok_d), m[sl])
                for out in OUTPUTS:
                    for k in TERMS:
                        acc[(src, out)][k].append(terms[out][k].double().cpu())
                if head is not None and pred_clean is not None:
                    try:
                        pred = head.predict(ic.patch_tokens(tok_i)).cpu()
                        for k, v in head_counts(pred, pred_clean, lab, interior[sl], background[sl]).items():
                            answers.setdefault(src, {}).setdefault(k, []).append(v)
                    except Exception as error:
                        head, R["patch_head"]["error"] = None, repr(error)
                        print("the patch head failed and is left out from here on:", repr(error))
            print(f"  {kind}: {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)

        cs = {k: torch.cat(v).numpy() for k, v in clean_stats.items()}
        R["clean"][kind] = {k: float(v.mean()) for k, v in cs.items()}
        R["clean"][kind]["images"] = int(len(cs["top_inside"]))
        for k, v in cs.items():
            arrays[f"{kind}/clean/{k}"] = v
        for k in ("f_rec", "b_rec", "f_don", "b_don"):
            arrays[f"{kind}/{k}"] = np.asarray(pr[k])
        arrays[f"{kind}/f_unrelated"], arrays[f"{kind}/b_unrelated"] = np.asarray(sham["f_don"]), np.asarray(sham["b_don"])
        if head is not None and "clean" in answers:
            try:
                counts = {c: {k: torch.cat(v).numpy() for k, v in d.items()} for c, d in answers.items() if len(d["n"]) == len(answers["clean"]["n"])}
                R["head_readout"][kind] = {}
                for c, d in counts.items():
                    R["head_readout"][kind][c] = summarize_head(d, ids_sham if c == "unrelated" else ids, args.boot, args.seed, clean=None if c == "clean" else counts["clean"])
                    for k, v in d.items():
                        arrays[f"{kind}/head/{c}/{k}"] = v
            except Exception as error:
                R["patch_head"]["error"] = repr(error)
                print("the answers of the patch head could not be summarized:", repr(error))
        if not lay.n_reg:
            continue

        cat = lambda src, out, k: torch.cat(acc[(src, out)][k]).numpy()
        R["used"][kind] = {}
        for out in OUTPUTS:
            R["used"][kind][out] = {}
            den = cat("paired", out, "den")
            for src in SOURCES:
                row_ids = ids_sham if src == "unrelated" else ids
                num, sq = cat(src, out, "num"), cat(src, out, "sq")
                ci = pigeonhole_bootstrap(num, den, row_ids, n_boot=args.boot, level=0.90, seed=args.seed)
                mv = pigeonhole_bootstrap(sq, den, row_ids, n_boot=args.boot, level=0.90, seed=args.seed)
                row = {"tf": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"], "verdict": equivalence(ci["lo"], ci["hi"], 0.02, used=0.05),
                       "moved": mv["estimate"], "moved_lo90": mv["lo"], "moved_hi90": mv["hi"], "cos": float(cat(src, out, "cos").mean()),
                       "rel": float(sq.sum() / cat(src, out, "norm").sum())}
                if src == "paired":
                    dd = pigeonhole_bootstrap(num - cat("unrelated", out, "num"), den, ids_sham, n_boot=args.boot, level=0.90, seed=args.seed)
                    row["tf_minus_unrelated"], row["minus_unrelated_lo90"], row["minus_unrelated_hi90"] = dd["estimate"], dd["lo"], dd["hi"]
                R["used"][kind][out][src] = row
                arrays[f"{kind}/{out}/{src}/num"], arrays[f"{kind}/{out}/{src}/sq"] = num, sq
            arrays[f"{kind}/{out}/den"], arrays[f"{kind}/{out}/norm"] = den, cat("paired", out, "norm")

    R["finished"], R["minutes"] = "all", (time.time() - t_start) / 60
    with open(os.path.join(args.out, "dense_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    np.savez_compressed(os.path.join(args.out, "dense_arrays.npz"), **arrays)

    # ------------------------------------------------------------------ what to read first
    for kind in kinds:
        c = R["clean"][kind]
        print(f"\nCLEAN PATCH OUTPUTS ({kind}, {c['images']} images): similarity to the class token inside the animal {c['score_animal']:.3f}, on the background {c['score_background']:.3f}; "
              f"the highest-score patch lies inside the animal in {100 * c['top_inside']:.0f}% of images (the animal covers {100 * c['share_animal']:.0f}% of the patches); "
              f"norm outliers: {100 * c['outlier_background']:.2f}% of background tokens, {100 * c['outlier_animal']:.2f}% of animal tokens")
    if R["head_readout"]:
        print("\nPATCH HEAD (background, cat or dog for every patch):  animal patches named correctly | background patches named correctly | same answer as the clean run | mean IoU")
        for kind in kinds:
            for c, r in R["head_readout"].get(kind, {}).items():
                print(f"  {kind:11s} {c:10s} {r['animal']:.3f} [{r['animal_lo90']:.3f}, {r['animal_hi90']:.3f}] | {r['background']:.3f} [{r['background_lo90']:.3f}, {r['background_hi90']:.3f}] | "
                      f"{r['same_as_clean']:.3f} | {r['miou']:.3f}")
    if lay.n_reg:
        print("\nREGISTERS HELD FROM THE FIRST SITE ON:  transmitted fraction [90% interval] | squared movement over squared distance | cosine to the clean output")
        for kind in kinds:
            print(f"  {kind}   (patch_same = patches with identical pixels: {'background' if kind == 'swap_object' else 'inside the animal'})")
            for out in OUTPUTS:
                cells = []
                for src in SOURCES:
                    r = R["used"][kind][out][src]
                    cells.append(f"{src} {r['tf']:+.3f} [{r['lo90']:+.3f}, {r['hi90']:+.3f}] | {r['moved']:.3f} | {r['cos']:.3f}")
                print(f"    {out:10s} " + ";  ".join(cells))
        if args.reference and os.path.exists(args.reference):
            try:
                with open(args.reference) as fh:
                    ref = json.load(fh)
                print("\nCHECK against the stored run (class token, registers held from the first site on):")
                worst = 0.0
                for kind in kinds:
                    for src, group in (("paired", "reg"), ("unrelated", "reg_sham")):
                        stored = ref["used"][kind][group]["clamp"][0]["tf"]
                        new = R["used"][kind]["cls"][src]["tf"]
                        worst = max(worst, abs(stored - new))
                        print(f"  {kind} {src}: stored {stored:+.4f}, this run {new:+.4f}")
                same_pairs = ref["args"].get("pairs") == args.pairs
                print(f"  largest difference {worst:.4f}" + ("" if same_pairs else "  (the stored run used another number of pairs, so the pairs differ)"))
                R["reference"] = {"largest_difference": worst, "same_number_of_pairs": bool(same_pairs)}
                with open(os.path.join(args.out, "dense_results.json"), "w") as fh:
                    json.dump(R, fh, indent=1, default=float)
            except Exception as error:
                print("the comparison with the stored run could not be made:", error)
    print(f"\nwrote {os.path.join(args.out, 'dense_results.json')}  ({R['minutes']:.1f} minutes)")


if __name__ == "__main__":
    main()
