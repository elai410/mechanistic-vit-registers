"""Checks for normalized.py: the constant share of a token before and after LayerNorm, on planted tokens.

Run:   python test_normalized.py        (no model, no downloads, a few seconds on CPU)
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from normalized import describe, measure

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def planted(F: int, B: int, D: int, const: float, animal: float, scene: float, seed: int = 0) -> torch.Tensor:
    """Tokens on an F x B grid, animal-major: a constant vector plus an animal part and a scene part of given sizes."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(D, generator=g); mu = const * mu / mu.norm()
    a = torch.randn(F, D, generator=g); a = animal * (a - a.mean(0)) / np.sqrt(D)
    c = torch.randn(B, D, generator=g); c = scene * (c - c.mean(0)) / np.sqrt(D)
    return (mu[None, None] + a[:, None] + c[None, :]).reshape(F * B, D)


def main():
    torch.set_grad_enabled(False)
    F, B, D = 12, 9, 64

    # ------------------------------------------------------------------ the decomposition
    x = planted(F, B, D, const=3.0, animal=1.0, scene=0.0)
    d = describe(x.double().numpy().reshape(F, B, D))
    check("a token that follows the animal alone has an animal share of 1", abs(d["animal"] - 1) < 1e-6 and d["scene"] < 1e-6, f"animal {d['animal']:.3f} scene {d['scene']:.3f}")
    x = planted(F, B, D, const=3.0, animal=0.0, scene=1.0)
    d = describe(x.double().numpy().reshape(F, B, D))
    check("a token that follows the scene alone has a scene share of 1", abs(d["scene"] - 1) < 1e-6 and d["animal"] < 1e-6)
    x = planted(F, B, D, const=3.0, animal=1.0, scene=1.0)
    d = describe(x.double().numpy().reshape(F, B, D))
    expect = 9.0 / (9.0 + d["rms_specific"] ** 2)
    check("the constant share is the squared constant over the mean squared norm", abs(d["const"] - expect) < 1e-6, f"{d['const']:.4f}")
    check("the sizes add up: norm squared = constant squared + image-specific squared", abs(d["rms_norm"] ** 2 - 9.0 - d["rms_specific"] ** 2) < 1e-3)

    # ------------------------------------------------------------------ LayerNorm with no outlier dimensions
    plain = torch.nn.LayerNorm(D)
    m = measure(x, plain, F, B, top=4, device="cpu")
    check("the stream numbers of measure() are those of describe()", abs(m["stream"]["const"] - d["const"]) < 1e-9)
    check("an untrained LayerNorm leaves the constant share of an ordinary token almost unchanged", abs(m["normalized"]["const"] - m["stream"]["const"]) < 0.05,
          f"{m['stream']['const']:.3f} -> {m['normalized']['const']:.3f}")
    m2 = measure(7.5 * x, plain, F, B, top=4, device="cpu")
    check("scaling the token changes neither the constant share in the stream nor after LayerNorm",
          abs(m2["stream"]["const"] - m["stream"]["const"]) < 1e-9 and abs(m2["normalized"]["const"] - m["normalized"]["const"]) < 1e-4)

    # ------------------------------------------------------------------ a high-norm token whose norm sits in two dimensions
    y = planted(F, B, D, const=0.0, animal=1.0, scene=1.0, seed=1)
    y[:, 3] += 40.0; y[:, 17] -= 30.0                                   # a constant in two outlier dimensions
    m = measure(y, plain, F, B, top=2, device="cpu")
    check("the two outlier dimensions are found and hold almost all of the squared norm", m["top_share"] > 0.99 and m["k"] == 2, f"top share {m['top_share']:.4f}")
    check("in the stream the token is nearly constant", m["stream"]["const"] > 0.99, f"{m['stream']['const']:.4f}")
    check("without the outlier dimensions it is not constant at all", m["trimmed"]["const"] < 0.05, f"{m['trimmed']['const']:.4f}")
    check("an untrained LayerNorm keeps it nearly constant, because it rescales the whole token", m["normalized"]["const"] > 0.99)
    shrink = torch.nn.LayerNorm(D)
    shrink.weight[3] = 0.01; shrink.weight[17] = 0.01                   # a LayerNorm that has learned to shrink those two dimensions
    m = measure(y, shrink, F, B, top=2, device="cpu")
    check("a LayerNorm that shrinks the outlier dimensions lowers the constant share a block reads", m["normalized"]["const"] < 0.5 < m["stream"]["const"],
          f"{m['stream']['const']:.3f} -> {m['normalized']['const']:.3f}")
    check("its weight on the outlier dimensions is reported as smaller than on all dimensions", m["ln_weight_top"] < 0.05 < m["ln_weight_all"])
    check("the image-specific size after LayerNorm is reported and is below the size of the token", 0 < m["normalized"]["rms_specific"] < m["normalized"]["rms_norm"])

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
