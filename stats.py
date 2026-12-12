"""Statistics for the crossed foreground x background design.

Three tools:
  variance_components   how much of a token's variation is driven by the foreground,
                        by the background, or by neither (interaction + noise), and how
                        much of the token is a constant shared by every image
  pigeonhole_bootstrap  confidence intervals that respect the fact that the same animals
                        and the same backgrounds appear in many image pairs
  equivalence           a negligible / present / used decision from a confidence interval
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def variance_components(V: np.ndarray) -> Dict[str, float]:
    """Two-way random-effects decomposition for vectors on a fully crossed grid.

    V has shape (F, B, D): one D-dimensional vector for every (foreground f, background b).
    Model:  V[f, b] = mu + a[f] + c[b] + e[f, b]
    with a, c, e independent, zero-mean. Variances are summed over the D dimensions
    (traces of the covariance matrices), so they are in squared-norm units.

    Method-of-moments estimators (one observation per cell):
        MS_fg  = B * sum_f |mean_f - mu|^2 / (F - 1)          E = var_int + B * var_fg
        MS_bg  = F * sum_b |mean_b - mu|^2 / (B - 1)          E = var_int + F * var_bg
        MS_int = sum_fb |residual|^2 / ((F - 1)(B - 1))       E = var_int
    so var_fg = (MS_fg - MS_int) / B and var_bg = (MS_bg - MS_int) / F.
    Negative estimates are clipped to zero.

    Returns fractions of the image-specific variance (fg, bg, inter sum to 1) and
    const_frac = |mu|^2 / (|mu|^2 + total variance): the share of the token's mean
    squared norm that is the same in every image.
    """
    V = np.asarray(V, dtype=np.float64)
    assert V.ndim == 3, "expected (F, B, D)"
    F_, B_, _ = V.shape
    assert F_ > 1 and B_ > 1, "need at least 2 foregrounds and 2 backgrounds"
    mu = V.mean(axis=(0, 1))
    row = V.mean(axis=1)                       # (F, D) foreground means
    col = V.mean(axis=0)                       # (B, D) background means
    ss_fg = B_ * ((row - mu) ** 2).sum()
    ss_bg = F_ * ((col - mu) ** 2).sum()
    resid = V - row[:, None, :] - col[None, :, :] + mu
    ss_int = (resid ** 2).sum()
    ms_fg = ss_fg / (F_ - 1)
    ms_bg = ss_bg / (B_ - 1)
    ms_int = ss_int / ((F_ - 1) * (B_ - 1))
    var_fg = max((ms_fg - ms_int) / B_, 0.0)
    var_bg = max((ms_bg - ms_int) / F_, 0.0)
    var_int = ms_int
    total = var_fg + var_bg + var_int
    mean_energy = float((mu ** 2).sum())
    return {
        "fg": var_fg / total if total > 0 else 0.0,
        "bg": var_bg / total if total > 0 else 0.0,
        "inter": var_int / total if total > 0 else 0.0,
        "var_fg": var_fg,
        "var_bg": var_bg,
        "var_int": var_int,
        "var_total": total,
        "mean_energy": mean_energy,
        "const_frac": mean_energy / (mean_energy + total) if (mean_energy + total) > 0 else 0.0,
    }


def pigeonhole_bootstrap(
    num: np.ndarray,
    den: np.ndarray,
    ids: Sequence[np.ndarray],
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap a pooled ratio sum(num)/sum(den) with crossed clustering.

    Every image pair touches several identities (one or two animals, one or two
    backgrounds), and each identity appears in many pairs, so pairs are not independent.
    The pigeonhole bootstrap resamples identities, not pairs: each identity gets a
    resampling count, and a pair's weight is the product of the counts of the identities
    it touches. This gives conservative intervals for crossed designs.

    num, den  per-pair numerator and denominator (den = 1 for a plain mean)
    ids       one entry per identity a pair touches, each a tuple (space, array) where
              ``space`` names the kind of identity and ``array`` gives its integer index
              for every pair. Entries with the same space name share one resampling draw.
              Example for object-swap pairs:
                  [("fg", recipient_animal), ("fg", donor_animal), ("bg", shared_scene)]
              A bare array is treated as its own space.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    n = len(num)
    spaces: Dict[str, int] = {}
    slots = []
    for k, item in enumerate(ids):
        name, arr = item if isinstance(item, tuple) else (f"_slot{k}", item)
        arr = np.asarray(arr)
        assert len(arr) == n
        spaces[name] = max(spaces.get(name, 0), int(arr.max()) + 1)
        slots.append((name, arr))
    rng = np.random.default_rng(seed)
    est = float(num.sum() / den.sum())
    boots = np.empty(n_boot)
    for b in range(n_boot):
        counts = {name: rng.multinomial(size, np.full(size, 1.0 / size)) for name, size in spaces.items()}
        w = np.ones(n)
        for name, arr in slots:
            w = w * counts[name][arr]
        d = (w * den).sum()
        boots[b] = (w * num).sum() / d if d > 0 else np.nan
    boots = boots[~np.isnan(boots)]
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "se": float(boots.std(ddof=1)), "n_boot": int(len(boots))}


def equivalence(lo90: float, hi90: float, bound: float, used: float = None) -> str:
    """Verdict from a 90% interval (two one-sided tests at the 5% level).

    'negligible'    the whole interval lies inside (-bound, +bound)
    'used'          only when ``used`` is given: the whole interval lies beyond +-used
    'present'       the whole interval lies beyond +-bound (and, when ``used`` is given,
                    not wholly beyond +-used): a real but small effect
    'inconclusive'  anything else
    """
    if -bound < lo90 and hi90 < bound:
        return "negligible"
    if used is not None and (lo90 >= used or hi90 <= -used):
        return "used"
    if lo90 >= bound or hi90 <= -bound:
        return "present"
    return "inconclusive"


def paired_summary(x: np.ndarray) -> Tuple[float, float]:
    """Mean and standard error of per-pair values (for quick looks, not for claims)."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
