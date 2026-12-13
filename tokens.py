"""Single tokens: which background positions carry the animal, and can you tell without intervening?

pilot.py swaps all background positions with identical pixels at once. This script goes
token by token, on pairs that share the plate and differ in the animal. The positions used
are the ones that show pure background for every cutout, so before the first block they hold
no trace of the animal. Whatever they transmit later was written there by the model.

1. Map.      One background token at a time is swapped from the donor, at a middle site and
             at the input of the last block. The transmitted fraction per position is the map
             of where object information sits outside the object.
2. Dose.     1, 4, 16, 64 or all of these tokens are swapped together, chosen at random, by
             the largest norm or by the most attention from CLS. If a few special tokens carry
             the information, the chosen few should transmit far more than random ones.
3. Outliers. Tokens whose norm stands far above the image's other patch tokens are compared
             with the rest (the high-norm tokens of Darcet et al. 2024).
4. Proxies.  For every token: the attention CLS pays to it, its norm, how much it differs
             between the two images, and its similarity to CLS at the output. Each proxy is
             rank-correlated with the measured fraction, within each pair. A proxy that
             explains use should rank the tokens the way the swap does.

Run it with and without registers. Registers are said to take over the role of the special
background tokens; if so, the map should flatten and the dose curve of the chosen few should
fall toward the random one.

Typical use
    python tokens.py --out runs/tokens_S_reg
    python tokens.py --model vit_small_patch14_dinov2.lvd142m --out runs/tokens_S_noreg
    python tokens.py --model vit_large_patch14_reg4_dinov2.lvd142m --batch 50 --out runs/tokens_L_reg
Pass the same --fg-per-breed, --bg-per-scene, --drop-bg and --drop-fg as for pilot.py.

Outputs: tokens_results.json, tokens_arrays.npz and tokens.png.

Smoke test without any download (random weights, synthetic blobs; numbers are meaningless):
    python tokens.py --synthetic --out ./tokens_smoke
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
from regpatch import Interchange, attention_weights, single_site, token_mask, transmitted_fraction
from runinfo import run_info
from stats import pigeonhole_bootstrap

PROXIES = ("attention", "attention_last", "norm", "difference", "similarity")
RULES = ("random", "norm", "attention")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="runs/tokens")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="test grid: animal cutouts per breed (as for pilot.py)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="test grid: plates per scene category (as for pilot.py)")
    ap.add_argument("--bg-dir", default=None, help="your own plates, one sub-folder per scene (as for pilot.py)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="test plates to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="test cutouts to leave out, as printed on animals.jpg")
    ap.add_argument("--sites", type=int, nargs="*", default=None, help="sites at which tokens are swapped (default: two thirds of the depth, and the last block's input)")
    ap.add_argument("--doses", type=int, nargs="*", default=[1, 4, 16, 64], help="how many tokens are swapped together ('all' is always added)")
    ap.add_argument("--outlier-z", type=float, default=4.0, help="a token is an outlier if its norm lies this many robust standard deviations above the image's median")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=100, help="pairs per batch")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples behind every interval")
    ap.add_argument("--amp", action="store_true", help="half precision on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="random weights + synthetic images, for a smoke test")
    ap.add_argument("--random-weights", action="store_true", help="real images but random weights, to test the data path offline")
    return ap.parse_args()


# --------------------------------------------------------------------------------------
def choose(scores: torch.Tensor, allowed: torch.Tensor, k: int) -> torch.Tensor:
    """For every image, the k allowed positions with the highest score. (n, P) bool.

    scores   (n, P), higher is chosen first        allowed  (P,) bool, the positions that may be chosen
    """
    s, allowed = scores.detach().cpu().clone().float(), allowed.cpu()   # chosen on the CPU, whatever device the inputs are on
    s[:, ~allowed] = float("-inf")
    k = min(k, int(allowed.sum()))
    out = torch.zeros_like(s, dtype=torch.bool)
    out.scatter_(1, s.topk(k, dim=1).indices, True)
    return out


def outliers(norms: torch.Tensor, z: float) -> torch.Tensor:
    """Tokens whose norm lies more than z robust standard deviations above their image's median. (n, P) bool.

    The robust standard deviation is 1.4826 times the median absolute deviation, taken over all
    patch tokens of the image.
    """
    med = norms.median(dim=1, keepdim=True).values
    mad = (norms - med).abs().median(dim=1, keepdim=True).values
    return norms > med + z * 1.4826 * mad.clamp_min(1e-12)


def rank_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation between the rows of a and b, one value per row. NaN where a row is constant."""
    def ranks(v):
        order = v.argsort(axis=1)
        r = np.empty_like(order, dtype=np.float64)
        np.put_along_axis(r, order, np.arange(v.shape[1], dtype=np.float64)[None, :].repeat(v.shape[0], 0), axis=1)
        return r
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    const = (a.max(1) == a.min(1)) | (b.max(1) == b.min(1))
    return np.where(const | (den == 0), np.nan, (ra * rb).sum(1) / np.where(den == 0, 1, den))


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
        with open(os.path.join(args.out, "tokens_results.json"), "w") as fh:
            json.dump(R, fh, indent=1, default=float)
        if arrays:
            np.savez_compressed(os.path.join(args.out, "tokens_arrays.npz"), **arrays)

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
    sites = sorted(set(args.sites)) if args.sites else sorted({round(2 * L / 3), L - 1})
    assert all(1 <= s <= L - 1 for s in sites), "sites must lie between 1 and the last block's input"
    common = data.common_background()                                # (P,) positions that are background for every cutout
    pos = common.nonzero().squeeze(-1).tolist()
    doses = sorted({k for k in args.doses if k < len(pos)}) + [len(pos)]
    print(f"test grid: {data.F} cutouts x {data.B} plates; model {name}: {L} blocks, {lay.n_reg} registers; device {device}")
    print(f"{len(pos)} background positions are swapped one at a time at sites {sites}; doses {doses}")
    R["model"] = {"name": name, "blocks": L, "width": D, "registers": lay.n_reg, "sites": sites}
    R["positions"] = {"count": len(pos), "index": pos, "grid": [lay.grid_h, lay.grid_w], "doses": doses}

    def fwd(fn, *a, **k):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return fn(*a, **k)

    pr = data.pairs_delta_fg(args.pairs, seed=args.seed + 1)         # same plate, one cat and one dog
    ids = [("fg", pr["f_rec"]), ("fg", pr["f_don"]), ("bg", pr["b_rec"])]
    num = {s: [] for s in sites}                                     # per site: list of (pairs in batch, positions)
    den: List[torch.Tensor] = []
    prox = {s: {k: [] for k in PROXIES + ("outlier",)} for s in sites}
    dose = {(s, rule, k): [] for s in sites for rule in RULES for k in doses}
    noop = 0.0
    gen = torch.Generator().manual_seed(args.seed + 8)
    P0 = lay.patch_start

    for sl in batched(args.pairs, args.batch):
        nb = sl.stop - sl.start
        xr, xd = data.images(pr["f_rec"][sl], pr["b_rec"][sl]), data.images(pr["f_don"][sl], pr["b_don"][sl])
        want = sorted(set(sites) | {0, L - 1})
        st_r, tok_r = fwd(ic.collect, xr, want, return_tokens=True)
        st_d, tok_d = fwd(ic.collect, xd, want, return_tokens=True)
        z_r, z_d = ic.cls(tok_r).float(), ic.cls(tok_d).float()
        den.append(transmitted_fraction(z_r, z_r, z_d)["den"].cpu())
        if sl.start == 0:
            # Check: at site 0 these positions hold the same token in both images, so a swap there does nothing.
            m0 = token_mask(lay, nb, patches=common)
            z0 = ic.cls(fwd(ic.run_from, 0, st_r[0], single_site(0, m0), st_d)).float()
            noop = float((z0 - z_r).abs().max())
        sim = torch.nn.functional.cosine_similarity(ic.patch_tokens(tok_r).float(), z_r[:, None], dim=-1)      # (nb, P)
        att_last = attention_weights(ic.blocks[L - 1], st_r[L - 1].float(), lay.cls_index).mean(1)[:, P0:]   # (nb, P)
        for s in sites:
            hr, hd = st_r[s].float(), st_d[s].float()
            norms = hr[:, P0:].norm(dim=-1)
            att = attention_weights(ic.blocks[s], hr, lay.cls_index).mean(1)[:, P0:]
            for k, v in (("attention", att), ("attention_last", att_last), ("norm", norms), ("difference", (hd - hr)[:, P0:].norm(dim=-1)),
                         ("similarity", sim), ("outlier", outliers(norms, args.outlier_z).float())):
                prox[s][k].append(v[:, pos].cpu())
            cols = []
            for p in pos:
                one = torch.zeros(lay.n_patches, dtype=torch.bool)
                one[p] = True
                z_i = ic.cls(fwd(ic.run_from, s, st_r[s], single_site(s, token_mask(lay, nb, patches=one)), st_d)).float()
                cols.append(transmitted_fraction(z_i, z_r, z_d)["num"].cpu())
            num[s].append(torch.stack(cols, 1))
            scores = {"random": torch.rand(nb, lay.n_patches, generator=gen), "norm": norms.cpu(), "attention": att.cpu()}
            for rule in RULES:
                for k in doses:
                    z_i = ic.cls(fwd(ic.run_from, s, st_r[s], single_site(s, token_mask(lay, nb, patches=choose(scores[rule], common, k))), st_d)).float()
                    dose[(s, rule, k)].append(transmitted_fraction(z_i, z_r, z_d)["num"].cpu())
        print(f"  {sl.stop} of {args.pairs} pairs done ({(time.time() - t_start) / 60:.1f} min since the start)", flush=True)
    scale = float(z_r.abs().mean())
    R["check_site0_swap_max_abs_diff"], R["check_pass"] = noop, bool(noop < (2e-2 if amp else 1e-3) * max(scale, 1.0))
    print(f"check: swapping these positions at site 0 changes nothing, largest difference {noop:.1e} ({'PASS' if R['check_pass'] else 'FAIL'})")

    den_np = torch.cat(den).numpy()
    arrays["den"], arrays["positions"] = den_np, np.asarray(pos)
    for k in ("f_rec", "b_rec", "f_don", "b_don"):
        arrays[f"pairs/{k}"] = np.asarray(pr[k])

    def ratio(n, id_list=ids):
        ci = pigeonhole_bootstrap(n, den_np, id_list, n_boot=args.boot, level=0.90, seed=args.seed)
        return {"value": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"]}

    def mean_ci(v):
        ok = ~np.isnan(v)
        ci = pigeonhole_bootstrap(v[ok], np.ones(int(ok.sum())), [(n, a[ok]) for n, a in ids], n_boot=args.boot, level=0.90, seed=args.seed)
        return {"value": ci["estimate"], "lo90": ci["lo"], "hi90": ci["hi"], "pairs": int(ok.sum())}

    R["sites"] = {}
    for s in sites:
        N = torch.cat(num[s]).numpy()                                # (pairs, positions) numerators
        arrays[f"site{s}/num"] = N.astype(np.float32)
        tf_pair = N / den_np[:, None]                                # per pair and position
        per_pos = N.sum(0) / den_np.sum()                            # pooled fraction of each position
        out: Dict = {"map": {"per_position": per_pos.tolist(), "largest": float(per_pos.max()), "median": float(np.median(per_pos)),
                             "sum_of_single_tokens": ratio(N.sum(1)),
                             "share_of_sum_in_top_10_percent": float(np.sort(per_pos)[::-1][: max(1, len(pos) // 10)].sum() / per_pos.sum()) if per_pos.sum() > 0 else float("nan")}}
        out["dose"] = {rule: {str(k): ratio(torch.cat(dose[(s, rule, k)]).numpy()) for k in doses} for rule in RULES}
        for rule in RULES:
            for k in doses:
                arrays[f"site{s}/dose/{rule}/{k}"] = torch.cat(dose[(s, rule, k)]).numpy()
        px = {k: torch.cat(v).numpy() for k, v in prox[s].items()}
        flag = px["outlier"] > 0.5
        out["outliers"] = {"share_of_tokens": float(flag.mean()), "pairs_with_any": int(flag.any(1).sum())}
        if flag.any() and (~flag).any():
            out["outliers"]["mean_tf_outlier"] = float(N[flag].sum() / (den_np[:, None] * flag).sum())
            out["outliers"]["mean_tf_other"] = float(N[~flag].sum() / (den_np[:, None] * ~flag).sum())
        out["proxies"] = {}
        for k in PROXIES:
            arrays[f"site{s}/proxy/{k}"] = px[k].astype(np.float32)
            within = mean_ci(rank_correlation(px[k], tf_pair))        # across positions, within each pair
            across = float(rank_correlation(px[k].mean(0, keepdims=True), per_pos[None, :])[0])   # mean proxy against the map
            out["proxies"][k] = {"within_pair": within, "across_positions": across}
        R["sites"][str(s)] = out
        m = out["map"]
        print(f"\nSITE {s}")
        print(f"  map: sum of the single-token fractions {m['sum_of_single_tokens']['value']:.4f} [{m['sum_of_single_tokens']['lo90']:+.4f}, {m['sum_of_single_tokens']['hi90']:+.4f}]; "
              f"largest position {m['largest']:.5f}, median {m['median']:.5f}; top tenth of the positions holds {m['share_of_sum_in_top_10_percent']:.2f} of the sum")
        print("  dose (transmitted fraction when k tokens are swapped together):")
        print(f"    {'k':>6s}" + "".join(f"{r:>28s}" for r in RULES))
        for k in doses:
            print(f"    {k:6d}" + "".join(f"{out['dose'][r][str(k)]['value']:12.4f} [{out['dose'][r][str(k)]['lo90']:+.4f}, {out['dose'][r][str(k)]['hi90']:+.4f}]" for r in RULES))
        o = out["outliers"]
        print(f"  outliers (norm more than {args.outlier_z:g} robust standard deviations above the image's median): {o['share_of_tokens']:.4f} of the tokens, in {o['pairs_with_any']} pairs"
              + (f"; mean fraction {o['mean_tf_outlier']:.5f} against {o['mean_tf_other']:.5f} for the other tokens" if "mean_tf_outlier" in o else ""))
        print("  proxies (rank correlation with the measured fraction; within a pair across positions [90%], and of the means across positions):")
        for k in PROXIES:
            w = out["proxies"][k]["within_pair"]
            print(f"    {k:15s} {w['value']:+.3f} [{w['lo90']:+.3f}, {w['hi90']:+.3f}]   {out['proxies'][k]['across_positions']:+.3f}")
    checkpoint("all")

    # ------------------------------------------------------------------ quick figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, len(sites), figsize=(5.2 * len(sites), 8), squeeze=False)
        for j, s in enumerate(sites):
            grid = np.full(lay.n_patches, np.nan)
            grid[pos] = R["sites"][str(s)]["map"]["per_position"]
            im = axes[0, j].imshow(grid.reshape(lay.grid_h, lay.grid_w), cmap="Blues")
            axes[0, j].set_title(f"site {s}: fraction transmitted by each background token"); axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
            fig.colorbar(im, ax=axes[0, j], fraction=0.046)
            for rule, color in zip(RULES, ("#666666", "#257de0", "#f47230")):
                d = R["sites"][str(s)]["dose"][rule]
                axes[1, j].plot(doses, [d[str(k)]["value"] for k in doses], marker="o", lw=2, color=color, label=f"chosen by {rule}" if rule != "random" else "chosen at random")
            axes[1, j].set_xscale("log", base=2); axes[1, j].set_xlabel("tokens swapped together"); axes[1, j].set_ylabel("transmitted fraction")
            axes[1, j].set_title(f"site {s}: dose"); axes[1, j].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "tokens.png"), dpi=130); plt.close(fig)
    except Exception as e:                                           # a figure must never cost the run
        print(f"figure skipped: {e!r}")
    print(f"\nwrote tokens_results.json, tokens_arrays.npz and tokens.png to {args.out} ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
