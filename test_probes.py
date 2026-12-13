"""Checks for the probes, the scene head and the training set.

Run:   python test_probes.py        (no downloads, under a minute on CPU)

They use planted data, where the right answer is known: a probe must find a label that was
put into the features, must sit at chance on shuffled labels and on held-out identities, and
must agree with scikit-learn's own logistic regression.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

from baseline import LinearHead
from fbx import load_folder_backgrounds, sample_cells, synthetic_fbx
from probes import class_index, fit_linear_probes, probe_site, shuffled_labels, standardize, token_summaries
from regpatch import TokenLayout, group_names, group_summaries

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def planted(n_ids: int, per_id: int, k: int, d: int, signal: float, rng) -> tuple:
    """Features in which each identity has its own offset and each class its own direction."""
    label_of = np.arange(n_ids) % k
    ids = np.repeat(np.arange(n_ids), per_id)
    dirs = rng.normal(size=(k, d))
    own = rng.normal(size=(n_ids, d))
    X = signal * dirs[label_of[ids]] + own[ids] + rng.normal(size=(len(ids), d))
    return X.astype(np.float32), label_of[ids], ids


def run_solver_checks() -> None:
    print("\n=== the probe solver against scikit-learn ===")
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    for k, tag in ((5, "five classes"), (2, "two classes")):
        X, y, _ = planted(60, 6, k, 12, 0.6, rng)
        Xt = torch.as_tensor(X)[None]
        Xs, _ = standardize(Xt, Xt)
        W, b = fit_linear_probes(Xs, torch.as_tensor(y)[None, None], k, C=1.0)
        mine = torch.softmax(Xs[0] @ W[0, 0] + b[0, 0], -1).numpy()
        ref = LogisticRegression(C=1.0, max_iter=10000, tol=1e-10).fit(Xs[0].numpy(), y)
        theirs = ref.predict_proba(Xs[0].numpy())
        gap = float(np.abs(mine - theirs).max())
        check(f"same class probabilities as scikit-learn ({tag})", gap < 2e-3, f"largest difference {gap:.1e}")

    # Several problems fitted together must each equal the same problem fitted alone.
    X, y, ids = planted(40, 5, 4, 10, 0.5, rng)
    X2, _, _ = planted(40, 5, 4, 10, 0.5, rng)
    Xs, _ = standardize(torch.as_tensor(np.stack([X, X2])), torch.as_tensor(np.stack([X, X2])))
    sets = np.concatenate([y[None], shuffled_labels(y, ids, 2, seed=3)])                    # (3, n)
    Y = torch.as_tensor(sets)[None].expand(2, -1, -1).contiguous()
    W, b = fit_linear_probes(Xs, Y, 4)
    worst = 0.0
    for g in range(2):
        for r in range(3):
            w1, b1 = fit_linear_probes(Xs[g:g + 1], Y[g:g + 1, r:r + 1], 4)
            p_joint = torch.softmax(Xs[g] @ W[g, r] + b[g, r], -1)
            p_alone = torch.softmax(Xs[g] @ w1[0, 0] + b1[0, 0], -1)
            worst = max(worst, float((p_joint - p_alone).abs().max()))
    check("problems fitted together equal the same problems fitted alone", worst < 5e-3, f"largest difference {worst:.1e}")


def run_probe_checks() -> None:
    print("\n=== probes on planted data ===")
    rng = np.random.default_rng(1)
    k, d = 4, 24
    dirs = rng.normal(size=(k, d))

    def make(n_ids, per_id, signal):
        label_of = np.arange(n_ids) % k
        ids = np.repeat(np.arange(n_ids), per_id)
        X = signal * dirs[label_of[ids]] + rng.normal(size=(n_ids, d))[ids] + 0.5 * rng.normal(size=(len(ids), d))
        return X.astype(np.float32), label_of[ids], ids

    # group 0 carries the label, group 1 carries only identity (no label information)
    Xa, y_tr, ids_tr = make(80, 6, 1.5)
    Xb, _, _ = make(80, 6, 0.0)
    Xa_te, y_te, _ = make(40, 6, 1.5)
    Xb_te, _, _ = make(40, 6, 0.0)
    Xtr = torch.as_tensor(np.stack([Xa, Xb]))
    Xte = torch.as_tensor(np.stack([Xa_te, Xb_te]))
    out = probe_site(Xtr, Xte, y_tr, y_te, ids_tr, k, C=1.0, n_controls=5, seed=0)
    acc = out["hits"].mean(-1)
    ctrl = out["control_hits"].mean(-1)                                # (groups, controls)
    check("a planted label is read on held-out identities", acc[0] > 0.9, f"accuracy {acc[0]:.3f}")
    check("a token without the label sits at chance on held-out identities", abs(acc[1] - 1 / k) < 0.12, f"accuracy {acc[1]:.3f}, chance {1 / k:.3f}")
    check("the shuffled-label control sits at chance, even where the label is present",
          abs(ctrl[0].mean() - 1 / k) < 0.12 and abs(ctrl[1].mean() - 1 / k) < 0.12, f"controls {ctrl[0].mean():.3f} and {ctrl[1].mean():.3f}")

    # With fewer identities than dimensions a probe can memorize which animal is which. That shows
    # up as a high training score and nothing on new identities, which is why the test images
    # must show animals and plates the probe has never seen.
    Xm, y_m, ids_m = make(16, 8, 0.0)
    Xm_te, y_m_te, _ = make(16, 8, 0.0)
    mem = probe_site(torch.as_tensor(Xm)[None], torch.as_tensor(Xm_te)[None], y_m, y_m_te, ids_m, k, C=1.0, n_controls=0, seed=0)
    check("memorized identities score high in training and at chance on new identities",
          mem["train_acc"][0] > 0.9 and mem["hits"][0].mean() < 0.6, f"train {mem['train_acc'][0]:.3f}, test {mem['hits'][0].mean():.3f}")

    # shuffled labels: constant within an identity, same class counts, and actually different
    sh = shuffled_labels(y_tr, ids_tr, 3, seed=5)
    within = all(len(set(sh[r][ids_tr == i])) == 1 for r in range(3) for i in range(0, 80, 7))
    same_counts = all(np.array_equal(np.bincount(sh[r], minlength=k), np.bincount(y_tr, minlength=k)) for r in range(3))
    check("shuffled labels stay constant within an identity and keep the class counts",
          within and same_counts and not np.array_equal(sh[0], y_tr) and not np.array_equal(sh[0], sh[1]))

    # a feature that never varies must not blow up
    Xc = Xtr.clone(); Xc[1] = 3.0
    Xc_te = Xte.clone(); Xc_te[1] = 3.0
    s_tr, s_te = standardize(Xc, Xc_te)
    out = probe_site(Xc, Xc_te, y_tr, y_te, ids_tr, k, C=1.0, n_controls=2, seed=0)
    check("a constant token is standardized to zero and its probe sits at chance",
          float(s_tr[1].abs().max()) < 1e-3 and torch.isfinite(s_te).all().item() and abs(out["hits"][1].mean() - 1 / k) < 0.12,
          f"largest standardized value {float(s_tr[1].abs().max()):.1e}, accuracy {out['hits'][1].mean():.3f}")

    tr_idx, te_idx, n_cls = class_index(np.array([3, 3, 7, 9]), np.array([9, 7, 4]))
    check("class indices follow the training classes; an unseen test label is a miss",
          tr_idx.tolist() == [0, 0, 1, 2] and te_idx.tolist() == [2, 1, -1] and n_cls == 3)


def run_summary_checks() -> None:
    print("\n=== token summaries ===")
    lay = TokenLayout(n_reg=4, grid_h=4, grid_w=4)
    g = torch.Generator().manual_seed(0)
    h = torch.randn(3, lay.n_tokens, 8, generator=g)
    fg_w = torch.zeros(3, 16); fg_w[:, :5] = 1
    bg_w = torch.zeros(3, 16); bg_w[:, 9:] = 1
    S = group_summaries(lay, h, fg_w, bg_w)
    names = group_names(lay)
    ok = (names == ["cls", "reg0", "reg1", "reg2", "reg3", "fg_patches", "bg_patches"] and S.shape == (3, 7, 8)
          and torch.equal(S[:, 0], h[:, 0]) and torch.equal(S[:, 3], h[:, 3])
          and torch.allclose(S[:, 5], h[:, 5:10].mean(1), atol=1e-6) and torch.allclose(S[:, 6], h[:, 14:].mean(1), atol=1e-6))
    check("summaries are CLS, each register, and the two patch means, in that order", ok)
    common_w = torch.zeros(16); common_w[12:] = 1
    Sc = group_summaries(lay, h, fg_w, bg_w, common_w)
    check("the common-background summary is appended last and averages the same positions in every image",
          group_names(lay, common=True)[-1] == "bg_common" and Sc.shape == (3, 8, 8) and torch.equal(Sc[:, :7], S)
          and torch.allclose(Sc[:, 7], h[:, 17:].mean(1), atol=1e-6))
    lay0 = TokenLayout(n_reg=0, grid_h=4, grid_w=4)
    S0 = group_summaries(lay0, h[:, :lay0.n_tokens], fg_w, bg_w)
    check("without registers there are three summaries", group_names(lay0) == ["cls", "fg_patches", "bg_patches"] and S0.shape == (3, 3, 8))


def run_head_and_set_checks() -> None:
    print("\n=== scene head and training set ===")
    rng = np.random.default_rng(2)
    X, y, _ = planted(90, 5, 3, 16, 1.5, rng)
    labels = np.array([10, 20, 30])[y]                                  # arbitrary label values
    head = LinearHead(X, labels, 1.0, "cpu")
    z = torch.as_tensor(X)
    lg = head.logits(z)
    check("a linear head returns one logit per class and the original label values",
          lg.shape == (len(X), 3) and set(head.predict(z).tolist()) <= {10, 20, 30} and head.train_acc > 0.9, f"train accuracy {head.train_acc:.3f}")
    from sklearn.linear_model import LogisticRegression

    ref = LogisticRegression(C=1.0, max_iter=5000).fit((X - head.mu) / head.sd, labels)
    same = float(np.abs(torch.softmax(lg, -1).numpy() - ref.predict_proba((X - head.mu) / head.sd)).max())
    check("its probabilities are scikit-learn's", same < 1e-4, f"largest difference {same:.1e}")
    two = LinearHead(X, (y > 0).astype(int), 1.0, "cpu")
    ref2 = LogisticRegression(C=1.0, max_iter=5000).fit((X - two.mu) / two.sd, (y > 0).astype(int))
    same2 = float(np.abs(torch.softmax(two.logits(z), -1).numpy() - ref2.predict_proba((X - two.mu) / two.sd)).max())
    check("with two classes it still returns two logits that give scikit-learn's probabilities",
          two.logits(z).shape == (len(X), 2) and same2 < 1e-4, f"largest difference {same2:.1e}")

    # plates: a second draw that excludes the first shares nothing with it, and the first draw is unchanged
    with tempfile.TemporaryDirectory() as tmp:
        for scene in ("beach", "kitchen"):
            os.makedirs(os.path.join(tmp, scene))
            for i in range(7):
                Image.fromarray((rng.random((32, 32, 3)) * 255).astype(np.uint8)).save(os.path.join(tmp, scene, f"{i}.png"))
        _, scene_a, uid_a = load_folder_backgrounds(tmp, per_scene=2, seed=0)
        _, _, uid_a2 = load_folder_backgrounds(tmp, per_scene=2, seed=0, exclude=())
        _, scene_b, uid_b = load_folder_backgrounds(tmp, per_scene=4, seed=1000, exclude=uid_a)
        check("training plates share no file with the test plates", not set(uid_a) & set(uid_b) and len(uid_b) == 8 and uid_a == uid_a2)
        check("scene numbers mean the same thing in both sets",
              {u.split("/")[0]: s for u, s in zip(uid_a, scene_a)} == {u.split("/")[0]: s for u, s in zip(uid_b, scene_b)})
        try:
            load_folder_backgrounds(tmp, per_scene=6, seed=1000, exclude=uid_a)
            refused = False
        except ValueError:
            refused = True
        check("asking for more training plates than remain is refused", refused)

    f, b = sample_cells(F=10, B=7, per_fg=4, seed=0)
    per_animal = [len(set(b[f == i])) for i in range(10)]
    check("every training cutout is placed on the requested number of distinct plates",
          len(f) == 40 and per_animal == [4] * 10 and len(set(b.tolist())) > 4)

    # token summaries from a real (random-weight) model have the right shape and match a direct computation
    from regpatch import Interchange
    from test_sanity import build                                       # a random model whose blocks really mix the tokens

    ic = Interchange(build("vit_small_patch14_reg4_dinov2", pretrained=False))
    data = synthetic_fbx(F=3, B=2, seed=0)
    ff, bb = np.array([0, 1, 2, 0]), np.array([0, 1, 0, 1])
    sites = [0, 6, 12]
    S = token_summaries(ic, data, ff, bb, sites, lambda fn, *a, **k: fn(*a, **k), batch=3)
    streams = ic.collect(data.images(ff, bb), sites)
    direct = torch.stack([group_summaries(ic.layout, streams[s], data.fg_interior[ff].float(), data.bg_pure[ff].float()) for s in sites], 1)
    check("extracted summaries have shape (images, sites, groups, width) and match a direct computation",
          S.shape == (4, 3, 7, 384) and float((S - direct).abs().max()) < 1e-4, f"largest difference {float((S - direct).abs().max()):.1e}")

    # Positions that are background for every cutout: the same plate gives the same summary at site 0
    # whatever the animal, and a different one once the blocks have mixed the tokens. Each image's own
    # background positions depend on the animal's outline, so that summary differs from the start.
    other = synthetic_fbx(F=4, B=2, seed=7)
    common = data.common_background(other)
    inside = all(bool((common <= d.bg_pure[i]).all()) for d in (data, other) for i in range(d.F))
    check("common background positions are background in every cutout of both sets", inside and int(common.sum()) > 8, f"{int(common.sum())} positions")
    pair_f, pair_b = np.array([0, 1]), np.array([0, 0])                 # two animals on one plate
    Sp = token_summaries(ic, data, pair_f, pair_b, [0, 6], lambda fn, *a, **k: fn(*a, **k), batch=2, common=common)
    scale = float(Sp[:, 0, 7].abs().mean())
    same0 = float((Sp[0, 0, 7] - Sp[1, 0, 7]).abs().max()) / scale
    later = float((Sp[0, 1, 7] - Sp[1, 1, 7]).abs().max()) / scale
    own0 = float((Sp[0, 0, 6] - Sp[1, 0, 6]).abs().max()) / scale
    check("at site 0 the common-background summary cannot tell two animals apart; later it can",
          Sp.shape == (2, 2, 8, 384) and same0 < 1e-5 and later > 1e-3, f"relative difference {same0:.1e} at site 0, {later:.1e} at site 6")
    check("each image's own background positions already differ at site 0 (why the common ones are used)", own0 > 1e-4, f"relative difference {own0:.1e}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    run_solver_checks()
    run_probe_checks()
    run_summary_checks()
    run_head_and_set_checks()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
