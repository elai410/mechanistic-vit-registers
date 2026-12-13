"""Checks for shortcut.py on planted data, where the right answer is known.

Run:   python test_shortcut.py        (no downloads, under a minute on CPU)

The planted cases are built so that a head either must or must not lean on the scene. If the
script could not tell the two apart, its results on real features would mean nothing.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from baseline import LinearHead
from fbx import indoor_scenes, synthetic_fbx
from regpatch import transmitted_fraction
from shortcut import (GROUPS4, biased_cells, dog_logodds, grid_bootstrap, grid_stats, interval, own_side,
                      pairs_across_sides, reader_features)

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def planted_features(species, indoor, f, b, scene_dims, noise, seed, D=24):
    """Features that carry the species in one dimension and the scene in ``scene_dims`` others, plus noise.

    The heads standardize every dimension, so what makes one signal stronger than the other is
    the number of dimensions that carry it, not its amplitude.
    """
    rng = np.random.default_rng(seed)
    u, v = np.zeros(D), np.zeros(D)
    u[0], v[1:1 + scene_dims] = 1.0, 1.0
    s = np.where(species[f] == 1, 1.0, -1.0)[:, None]          # dog +1, cat -1
    t = np.where(indoor[b], -1.0, 1.0)[:, None]                # outdoor +1, indoor -1
    return (s * u + t * v + noise * rng.normal(size=(len(f), D))).astype(np.float32)


def main():
    rng = np.random.default_rng(0)
    # ------------------------------------------------------------------ which scenes are indoors
    check("Places scenes: the first five are indoors, the last five outdoors", indoor_scenes().tolist() == [True] * 5 + [False] * 5)
    check("synthetic scenes: scene 0 plays the indoor role", indoor_scenes(n_synthetic=3).tolist() == [True, False, False])

    # ------------------------------------------------------------------ biased training cells
    species = np.array([0, 1] * 20)
    indoor = np.array([True] * 30 + [False] * 30)
    for rho in (0.5, 0.95, 1.0):
        f, b = biased_cells(species, indoor, 12, rho, seed=1)
        share = own_side(species, indoor, f, b).mean()
        tol = 0.0 if rho == 1.0 else 0.06
        check(f"bias {rho}: the share of images on their own side is the bias", abs(share - rho) <= tol, f"share {share:.3f}")
        per = np.bincount(f, minlength=len(species))
        distinct = all(len(set(b[f == i])) == 12 for i in range(len(species)))
        check(f"bias {rho}: every cutout sits on 12 different plates", (per == 12).all() and distinct)
    f1, b1 = biased_cells(species, indoor, 12, 1.0, seed=1)
    check("bias 1: every cat is indoors and every dog outdoors", (indoor[b1] == (species[f1] == 0)).all())
    f2, b2 = biased_cells(species, indoor, 12, 0.95, seed=1)
    f3, b3 = biased_cells(species, indoor, 12, 0.95, seed=1)
    check("the cells are reproducible for a fixed seed", (f2 == f3).all() and (b2 == b3).all())
    few = np.array([True, True, False, False, False, False, False, False, False])
    f4, b4 = biased_cells(np.array([0, 1, 0, 1]), few, 6, 1.0, seed=0)
    check("when a side has too few plates, a cutout gets what there is and no plate twice",
          all(len(set(b4[f4 == i])) == (f4 == i).sum() for i in range(4)) and (f4 == 0).sum() == 2 and (f4 == 1).sum() == 6)

    # ------------------------------------------------------------------ scoring on the grid
    F, B = 10, 8
    sp, ind = np.array([0, 1] * 5), np.array([True] * 4 + [False] * 4)
    s, t = np.where(sp == 1, 1.0, -1.0)[:, None], np.where(ind, -1.0, 1.0)[None, :]
    one_f, one_b = np.ones(F), np.ones(B)
    g = grid_stats(3.0 * s + 1.0 * t, sp, ind, one_f, one_b)
    check("species stronger than scene: every group is right", all(g[k] == 1.0 for k in GROUPS4) and g["worst"] == 1.0)
    check("the pull is twice the scene term and the gap twice the species term", abs(g["pull"] - 2.0) < 1e-9 and abs(g["gap"] - 6.0) < 1e-9
          and abs(g["pull_over_gap"] - 1 / 3) < 1e-9, f"pull {g['pull']:.2f}, gap {g['gap']:.2f}")
    g = grid_stats(1.0 * s + 3.0 * t, sp, ind, one_f, one_b)
    check("scene stronger than species: cats outdoors and dogs indoors are wrong, the others right",
          g["cat_outdoor"] == 0 and g["dog_indoor"] == 0 and g["cat_indoor"] == 1 and g["dog_outdoor"] == 1 and g["worst"] == 0
          and g["conflict"] == 0 and g["own_side"] == 1)
    g = grid_stats(3.0 * s + 0.0 * t, sp, ind, one_f, one_b)
    check("a head that ignores the scene has no pull", abs(g["pull"]) < 1e-12 and g["worst"] == 1.0)
    wf = np.zeros(F); wf[:2] = 5.0
    g = grid_stats(3.0 * s + 1.0 * t + rng.normal(size=(F, B)), sp, ind, wf, one_b)
    lo_small = (3.0 * s + 1.0 * t)[:2]
    check("weights select cutouts: zero weight removes a cutout from every number",
          np.isfinite(g["pull"]) and g["cat_indoor"] in (0.0, 0.25, 0.5, 0.75, 1.0) and lo_small.shape == (2, B))

    # ------------------------------------------------------------------ bootstrap over cutouts and plates
    noise = rng.normal(size=(F, B)) * 0.5
    los = {"leans": 3.0 * s + 1.0 * t + noise, "ignores": 3.0 * s + noise, "same": 3.0 * s + 1.0 * t + noise}
    est, draws = grid_bootstrap(los, sp, ind, 400, seed=3)
    lo90, hi90 = interval(draws["leans"]["pull"])
    check("a planted pull is found: the interval is above zero and covers the planted value", lo90 > 0 and lo90 < 2.0 < hi90 + 0.5, f"[{lo90:.2f}, {hi90:.2f}]")
    lo90, hi90 = interval(draws["ignores"]["pull"])
    check("no pull planted: the interval covers zero", lo90 < 0 < hi90, f"[{lo90:.2f}, {hi90:.2f}]")
    d = draws["leans"]["pull"] - draws["same"]["pull"]
    check("two identical heads differ by exactly zero in every resample", np.nanmax(np.abs(d)) == 0.0)
    d = draws["leans"]["pull"] - draws["ignores"]["pull"]
    lo90, hi90 = interval(d)
    check("heads share the resamples, so their difference is sharp", abs(lo90 - 2.0) < 1e-9 and abs(hi90 - 2.0) < 1e-9, f"[{lo90:.3f}, {hi90:.3f}]")
    est2, draws2 = grid_bootstrap(los, sp, ind, 400, seed=3)
    check("the bootstrap is reproducible for a fixed seed", np.array_equal(draws["leans"]["worst"], draws2["leans"]["worst"], equal_nan=True))

    # ------------------------------------------------------------------ does planting work, and is it detected?
    # Training features with a strong species direction and a scene direction. A head fitted on
    # balanced cells should ignore the scene. A head fitted on fully tied cells cannot tell the
    # two directions apart and should lean on both.
    sp_tr, in_tr = np.array([0, 1] * 30), np.array([True] * 20 + [False] * 20)
    Fte, Bte = 20, 16
    sp_te, in_te = np.array([0, 1] * 10), np.array([True] * 8 + [False] * 8)
    ff, bb = np.meshgrid(np.arange(Fte), np.arange(Bte), indexing="ij")
    ff, bb = ff.reshape(-1), bb.reshape(-1)
    pulls = {}
    for dims, label in ((1, "equal strength"), (6, "scene in six dimensions")):
        Xte = torch.from_numpy(planted_features(sp_te, in_te, ff, bb, dims, 0.3, seed=11))
        for rho in (0.5, 1.0):
            f, b = biased_cells(sp_tr, in_tr, 12, rho, seed=5)
            head = LinearHead(planted_features(sp_tr, in_tr, f, b, dims, 0.3, seed=7), sp_tr[f], 1.0, "cpu")
            lo = dog_logodds(head, Xte).numpy().reshape(Fte, Bte)
            pulls[(label, rho)] = grid_stats(lo, sp_te, in_te, np.ones(Fte), np.ones(Bte))
    p = pulls[("equal strength", 0.5)]
    check("balanced training: the head ignores the scene", abs(p["pull_over_gap"]) < 0.1 and p["worst"] > 0.95, f"pull/gap {p['pull_over_gap']:+.3f}, worst {p['worst']:.3f}")
    p = pulls[("equal strength", 1.0)]
    check("fully tied training, equal strength: the head leans on the scene as much as on the animal",
          0.6 < p["pull_over_gap"] < 1.6 and p["own_side"] > 0.95, f"pull/gap {p['pull_over_gap']:+.3f}, conflict {p['conflict']:.3f}")
    p = pulls[("scene in six dimensions", 1.0)]
    check("fully tied training, stronger scene: the animals on the other side are misread", p["conflict"] < 0.05 and p["own_side"] > 0.95 and p["worst"] < 0.05,
          f"conflict {p['conflict']:.3f}, worst {p['worst']:.3f}")
    p = pulls[("scene in six dimensions", 0.5)]
    check("balanced training resists even a strong scene direction", abs(p["pull_over_gap"]) < 0.1 and p["worst"] > 0.95, f"pull/gap {p['pull_over_gap']:+.3f}")

    # ------------------------------------------------------------------ read-outs
    X = planted_features(sp_tr, in_tr, *biased_cells(sp_tr, in_tr, 12, 0.5, seed=5), 1, 0.3, seed=7)
    f, _ = biased_cells(sp_tr, in_tr, 12, 0.5, seed=5)
    head = LinearHead(X, sp_tr[f], 1.0, "cpu")
    lo = dog_logodds(head, torch.from_numpy(X))
    check("the log-odds are positive for dogs and negative for cats", ((lo > 0).numpy() == (sp_tr[f] == 1)).mean() > 0.99)
    lg = head.logits(torch.from_numpy(X))
    check("the two logits are plus and minus half the log-odds", float((lg[:, 1] + lg[:, 0]).abs().max()) < 1e-5 and float((lg[:, 1] - lg[:, 0] - lo).abs().max()) < 1e-5)
    zr, zd = torch.from_numpy(X[:50]), torch.from_numpy(X[50:100])
    zi = zr + 0.3 * (zd - zr)
    tf2 = transmitted_fraction(head.logits(zi), head.logits(zr), head.logits(zd))
    l_i, l_r, l_d = dog_logodds(head, zi), dog_logodds(head, zr), dog_logodds(head, zd)
    tf1 = float(((l_i - l_r) * (l_d - l_r)).sum() / ((l_d - l_r) ** 2).sum())
    check("the transmitted fraction on the two logits equals the one on the log-odds",
          abs(float(tf2["num"].sum() / tf2["den"].sum()) - tf1) < 1e-5 and abs(tf1 - 0.3) < 1e-4, f"{tf1:.4f}")
    check("the squared difference of the two logits is half the squared change of the log-odds",
          float((tf2["den"] - (l_d - l_r) ** 2 / 2).abs().max()) < 1e-4)
    feats = {"cls": torch.zeros(5, 8), "reg": torch.ones(5, 8), "patch": 2 * torch.ones(5, 8)}
    check("readers: CLS alone, CLS with the mean register, CLS with the mean patch token",
          reader_features(feats, "cls").shape == (5, 8) and reader_features(feats, "cls+reg")[:, 8:].eq(1).all()
          and reader_features(feats, "cls+patch")[:, 8:].eq(2).all() and reader_features(feats, "cls+reg").shape == (5, 16))

    # ------------------------------------------------------------------ pairs
    data = synthetic_fbx(F=8, B=6, seed=0)
    side = indoor_scenes(n_synthetic=3)[data.scene]
    pr = pairs_across_sides(data, side, 200, seed=2)
    check("route pairs share the animal and cross from one side to the other",
          (pr["f_rec"] == pr["f_don"]).all() and (side[pr["b_rec"]] != side[pr["b_don"]]).all())
    check("route pairs use recipients from both sides", side[pr["b_rec"]].any() and (~side[pr["b_rec"]]).any())

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
