"""Checks that every baseline condition puts the intended values where it should.

The baseline replaces tokens at the input of every block after the first. These checks look
inside the model, at the stream that enters the last block, and confirm that each condition
wrote exactly what its name says. They also check the calibration statistics against a
direct computation and the summary statistics on planted numbers. Random weights are
enough: these are properties of the code, not of DINOv2.

    python test_baseline.py
"""

from __future__ import annotations

import sys

import numpy as np
import timm
import torch

from baseline import Heads, Moments, condition_plans, summarize
from regpatch import Interchange

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def build(name: str, seed: int = 0):
    torch.manual_seed(seed)
    model = timm.create_model(name, pretrained=False, img_size=224, num_classes=0).eval()
    for blk in model.blocks:                       # LayerScale starts near zero; open it so tokens really mix
        blk.ls1.gamma.fill_(1.0); blk.ls2.gamma.fill_(1.0)
    model.reg_token.normal_(std=1.0)
    return model


def run_checks() -> None:
    torch.set_grad_enabled(False)
    model = build("vit_small_patch14_reg4_dinov2")
    ic = Interchange(model)
    lay, L, D = ic.layout, ic.L, model.embed_dim
    sites = list(range(1, L))
    n = 3
    g = torch.Generator().manual_seed(1)
    x, xd = torch.randn(n, 3, 224, 224, generator=g), torch.randn(n, 3, 224, 224, generator=g)
    mean_vals, std_vals = {}, {}
    for s in sites:                                # stand-in calibration statistics, different at every site
        mean_vals[s], std_vals[s] = torch.zeros(lay.n_tokens, D), torch.zeros(lay.n_tokens, D)
        mean_vals[s][: lay.n_prefix] = torch.randn(lay.n_prefix, D, generator=g)
        std_vals[s][: lay.n_prefix] = torch.rand(lay.n_prefix, D, generator=g) + 0.5

    # Capture the stream as the first and the last edited block actually receive it. The hooks
    # sit on norm1, inside the block, so they see the stream after any replacement.
    seen = {}
    h_first = model.blocks[sites[0]].norm1.register_forward_pre_hook(lambda m, a: seen.__setitem__("first", a[0].detach().clone()))
    h_last = model.blocks[sites[-1]].norm1.register_forward_pre_hook(lambda m, a: seen.__setitem__("last", a[0].detach().clone()))
    reg, cls, last = lay.reg_indices, lay.cls_index, sites[-1]

    def run(plan=None, don=None):
        out = ic.run(x, don, plan)
        return ic.cls(out["rec"]), seen["first"][:n].clone(), seen["last"][:n].clone()

    z0, first0, last0 = run()
    ic.run(xd)
    don_last = seen["last"][:n].clone()            # the donors' clean stream entering the last block
    plans = condition_plans(lay, x, xd, sites, mean_vals, std_vals, seed=5)
    print("conditions built:", ", ".join(plans))
    check("all seven interventions are defined",
          set(plans) == {"own_reg", "zero_reg", "mean_reg", "noise_reg", "other_reg", "mean_cls", "other_patch"})
    check("without a donor image, only the conditions that need none are built",
          set(condition_plans(lay, x, None, sites, mean_vals, std_vals, seed=5)) == {"own_reg", "zero_reg", "mean_reg", "noise_reg", "mean_cls"})

    md = lambda a, b: float((a - b).abs().max())
    z, first, lastc = run(*plans["own_reg"])
    check("own_reg leaves the output exactly as it was", md(z, z0) == 0.0, f"max diff {md(z, z0):.1e}")

    z, first, lastc = run(*plans["zero_reg"])
    check("zero_reg: registers entering the last block are zero", float(lastc[:, reg].abs().max()) == 0.0)
    check("zero_reg: patch tokens at the first edited block are untouched", md(first[:, lay.patch_start:], first0[:, lay.patch_start:]) == 0.0)
    check("zero_reg: registers at the first edited block are already zero", float(first[:, reg].abs().max()) == 0.0)
    check("zero_reg changes the registers the model would otherwise hold", md(lastc[:, reg], last0[:, reg]) > 1e-3)

    z, first, lastc = run(*plans["mean_reg"])
    check("mean_reg: registers entering the last block equal the calibration mean of that site",
          md(lastc[:, reg], mean_vals[last][reg].expand(n, -1, -1)) < 1e-6)
    check("mean_reg: the same registers for every image", md(lastc[0, reg], lastc[-1, reg]) == 0.0)

    z, first, lastc = run(*plans["noise_reg"])
    zscore = (lastc[:, reg] - mean_vals[last][reg]) / std_vals[last][reg]
    check("noise_reg: noise has the calibration mean and spread", abs(float(zscore.mean())) < 0.1 and 0.9 < float(zscore.std()) < 1.1,
          f"z mean {float(zscore.mean()):+.3f}, z std {float(zscore.std()):.3f}")
    check("noise_reg: different noise for different images", md(lastc[0, reg], lastc[-1, reg]) > 1e-3)
    _, _, again = run(*plans["noise_reg"])
    check("noise_reg: reproducible for a fixed seed", md(again, lastc) == 0.0)
    other_seed = condition_plans(lay, x, xd, sites, mean_vals, std_vals, seed=6)["noise_reg"]
    check("noise_reg: a new seed gives new noise", md(run(*other_seed)[2][:, reg], lastc[:, reg]) > 1e-3)
    first_noise = (first[:, reg] - mean_vals[sites[0]][reg]) / std_vals[sites[0]][reg]
    check("noise_reg: independent noise at different sites", abs(float((first_noise * zscore).mean())) < 0.1)

    z, first, lastc = run(*plans["other_reg"])
    check("other_reg: registers entering the last block are the donor's own", md(lastc[:, reg], don_last[:, reg]) == 0.0)
    check("other_reg: the donor differs from the recipient there", md(don_last[:, reg], last0[:, reg]) > 1e-3)

    z, first, lastc = run(*plans["mean_cls"])
    check("mean_cls: CLS entering the last block equals its calibration mean", md(lastc[:, cls], mean_vals[last][cls].expand(n, -1)) < 1e-6)
    check("mean_cls changes the output", md(z, z0) > 1e-3)

    ps = lay.patch_start
    z, first, lastc = run(*plans["other_patch"])
    check("other_patch: patch tokens entering the last block are the donor's own", md(lastc[:, ps:], don_last[:, ps:]) == 0.0)
    check("other_patch: the donor's patch tokens differ from the recipient's there", md(don_last[:, ps:], last0[:, ps:]) > 1e-3)
    check("other_patch: CLS and registers at the first edited block are still the recipient's", md(first[:, :ps], first0[:, :ps]) == 0.0)
    check("other_patch changes the output", md(z, z0) > 1e-3)
    h_first.remove(); h_last.remove()

    # ---- calibration statistics: the running sums must equal a direct computation
    mom = Moments(sites, lay.n_prefix, D)
    plain = lambda fn, *a, **k: fn(*a, **k)
    mom.add(ic, x, plain); mom.add(ic, xd, plain)
    mu, sd = mom.finish(lay.n_tokens)
    both = ic.collect(torch.cat([x, xd]), sites)
    direct_mu = both[last][:, : lay.n_prefix].double().mean(0).float()
    direct_sd = both[last][:, : lay.n_prefix].double().std(0, unbiased=False).float()
    check("calibration: the mean equals a direct mean over the same images", md(mu[last][: lay.n_prefix], direct_mu) < 1e-5,
          f"max diff {md(mu[last][: lay.n_prefix], direct_mu):.1e}")
    check("calibration: the spread equals a direct standard deviation",
          md(sd[last][: lay.n_prefix], direct_sd) < 1e-4 and float(direct_sd.max()) > 1e-3,
          f"max diff {md(sd[last][: lay.n_prefix], direct_sd):.1e}, largest spread {float(direct_sd.max()):.2f}")
    check("calibration: nothing is defined for patch tokens", float(mu[last][lay.n_prefix:].abs().max()) == 0.0 and mom.n == 2 * n)

    # ---- the two linear heads: logits, answers and scores must agree with one another
    hr = np.random.default_rng(3)
    sp_lab, br_lab = hr.integers(0, 2, 240), hr.integers(0, 5, 240)
    centers = hr.normal(0, 2.0, (5, 24)) + np.outer(np.arange(5) % 2, np.ones(24))
    feats = (centers[br_lab] + (sp_lab[:, None] * 1.5) + hr.normal(0, 1.0, (240, 24))).astype(np.float32)
    heads = Heads(feats, sp_lab, br_lab, C=1.0, device="cpu")
    zt = torch.as_tensor(feats)
    d, lb = heads.logits(zt)
    p_sp, p_br = heads.predict(zt)
    mt = heads.metrics(zt, sp_lab, br_lab)
    check("heads: logits have one log-odds per image and one logit per breed", tuple(d.shape) == (240,) and tuple(lb.shape) == (240, 5))
    check("heads: the answers are the sign of the log-odds and the largest breed logit",
          bool(((d > 0).long() == p_sp).all()) and bool((lb.argmax(-1) == p_br).all()))
    check("heads: correctness and margin follow from the answers",
          bool((mt["correct_sp"] == (p_sp == torch.as_tensor(sp_lab))).all()) and bool((mt["correct_br"] == (p_br == torch.as_tensor(br_lab))).all())
          and bool(((mt["margin"] > 0) == mt["correct_sp"]).all()),
          f"train accuracy cat/dog {heads.train_acc['species']:.2f}, breed {heads.train_acc['breed']:.2f}")

    # ---- summary statistics on planted numbers
    rng = np.random.default_rng(0)
    m = 4000
    species = (np.arange(m) % 3 > 0).astype(int)                      # one cat for every two dogs, like the dataset
    def arrays(p_sp, p_br):
        return {"correct_sp": rng.random(m) < p_sp, "correct_br": rng.random(m) < p_br, "pred_sp": species.copy(),
                "pred_br": np.zeros(m, dtype=int), "margin": np.ones(m), "cos": np.ones(m), "shift": np.zeros(m)}
    clean = arrays(0.95, 0.80)
    worse = arrays(0.95, 0.80)
    worse["correct_sp"] = clean["correct_sp"] & (rng.random(m) > 0.10)        # loses one in ten of its correct answers
    worse["correct_br"] = clean["correct_br"] & (rng.random(m) > 0.10)
    rows = summarize({"clean": clean, "same": {k: v.copy() for k, v in clean.items()}, "worse": worse},
                     species, [("img", np.arange(m))], margin=0.01, n_boot=300, seed=0)
    check("summary: an identical condition is flat with zero difference",
          rows["same"]["breed_diff"] == 0.0 and rows["same"]["breed_verdict"] == "flat" and rows["same"]["species_verdict"] == "flat")
    check("summary: a planted 8-point breed drop is recovered and called changed",
          abs(rows["worse"]["breed_diff"] + 0.08) < 0.015 and rows["worse"]["breed_verdict"] == "changed", f"diff {rows['worse']['breed_diff']:+.3f}")
    check("summary: a planted cat-versus-dog drop is called changed", rows["worse"]["species_verdict"] == "changed", f"diff {rows['worse']['species_diff']:+.3f}")
    bal = 0.5 * (clean["correct_sp"][species == 0].mean() + clean["correct_sp"][species == 1].mean())
    check("summary: cat versus dog is balanced accuracy", abs(rows["clean"]["species_bal_acc"] - bal) < 1e-9)
    # With few images, a change that nets out to zero must not be called flat: one answer is
    # lost and one is gained, so the difference is exactly 0 but the interval is wide.
    small = {k: v[:60] for k, v in clean.items()}
    noisy = {k: v.copy() for k, v in small.items()}
    lost, gained = np.nonzero(small["correct_br"])[0][0], np.nonzero(~small["correct_br"])[0][0]
    noisy["correct_br"][[lost, gained]] = ~noisy["correct_br"][[lost, gained]]
    rows_small = summarize({"clean": small, "noisy": noisy}, species[:60], [("img", np.arange(60))], margin=0.01, n_boot=300, seed=0)
    check("summary: zero net change on few images is inconclusive, not a false flat",
          rows_small["noisy"]["breed_diff"] == 0.0 and rows_small["noisy"]["breed_verdict"] == "inconclusive",
          f"interval [{rows_small['noisy']['breed_lo90']:+.3f}, {rows_small['noisy']['breed_hi90']:+.3f}]")
    # Movement toward the donor and agreement with the donor's answer, on planted numbers.
    moved = {k: v.copy() for k, v in clean.items()}
    den = rng.gamma(4.0, 0.25, m)
    moved["tf_num"], moved["tf_den"], moved["off"] = (0.30 + rng.normal(0, 0.05, m)) * den, den, np.full(m, 0.1)
    moved["as_donor_sp"], moved["as_donor_br"] = rng.random(m) < 0.90, rng.random(m) < 0.70
    base = dict(clean, as_donor_sp=np.zeros(m, bool), as_donor_br=np.zeros(m, bool))
    donor = rng.integers(0, m, m)
    rows_tf = summarize({"clean": base, "moved": moved}, species, [("img", np.arange(m))], margin=0.01, n_boot=300, seed=0,
                        ids_tf=[("img", np.arange(m)), ("img", donor)])
    r = rows_tf["moved"]
    check("summary: a planted movement of 0.30 toward the donor is recovered with its interval",
          abs(r["tf_toward_donor"] - 0.30) < 0.01 and r["tf_lo90"] < 0.30 < r["tf_hi90"] and r["tf_hi90"] - r["tf_lo90"] < 0.03,
          f"{r['tf_toward_donor']:.3f} [{r['tf_lo90']:.3f}, {r['tf_hi90']:.3f}]")
    check("summary: agreement with the donor's answer is reported",
          abs(r["species_as_donor"] - 0.90) < 0.02 and abs(r["breed_as_donor"] - 0.70) < 0.03 and rows_tf["clean"]["species_as_donor"] == 0.0)


if __name__ == "__main__":
    run_checks()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
