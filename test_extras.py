"""Checks for extras.py: which optional runs are accepted, on small made-up results.

Run:   python test_extras.py        (no model, no downloads, a few seconds on CPU)
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile

import numpy as np

from extras import KINDS, OUTPUTS, SOURCES, check_dense, check_shares, rows_of, store

RESULTS = []


def check(name: str, ok: bool, note: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   {note}" if note else ""))


def made_up(pairs: int = 6, seed: int = 0):
    """A dense run and the stored interchange run it repeats: results and per-pair arrays that agree."""
    rng = np.random.default_rng(seed)
    A, P = {}, {}
    R = {"finished": "all", "args": {"pairs": pairs}, "model": {"registers": 4}, "clean": {}, "used": {}, "head_readout": {},
         "sets": {"test_cutouts": ["cat_1", "dog_2"], "test_plates": ["plate_1"]},
         "patch_head": {"images": 10, "tokens": 320, "train_accuracy": 0.99}}
    ref = {"args": {"pairs": pairs}, "used": {}, "fbx": {"fg_uid": ["cat_1", "dog_2"], "bg_uid": ["plate_1"]}}
    for k in KINDS:
        for v in ("f_rec", "b_rec", "f_don", "b_don"):
            A[f"{k}/{v}"] = P[f"{k}/{v}"] = rng.integers(0, 5, pairs)
        A[f"{k}/f_unrelated"] = P[f"{k}/f_sham"] = rng.integers(0, 5, pairs)
        A[f"{k}/b_unrelated"] = P[f"{k}/b_sham"] = rng.integers(0, 5, pairs)
        R["clean"][k] = {"score_animal": 0.3, "score_background": 0.1, "top_inside": 0.5, "top_k_inside": 0.5, "outlier_background": 0.01, "outlier_animal": 0.0, "share_animal": 0.1, "images": pairs}
        R["used"][k], ref["used"][k] = {}, {}
        for out in ("cls", "patch_same", "patch_diff"):
            A[f"{k}/{out}/den"] = rng.uniform(1.0, 2.0, pairs)
            for src in SOURCES:
                A[f"{k}/{out}/{src}/num"] = rng.uniform(0.0, 0.2, pairs)
                A[f"{k}/{out}/{src}/sq"] = rng.uniform(0.0, 0.2, pairs)
        for term in ["den"] + [f"{src}/{t}" for src in SOURCES for t in ("num", "sq")]:
            A[f"{k}/patch_all/{term}"] = A[f"{k}/patch_same/{term}"] + A[f"{k}/patch_diff/{term}"]
        for out in OUTPUTS:
            R["used"][k][out] = {}
            for src in SOURCES:
                tf = float(A[f"{k}/{out}/{src}/num"].sum() / A[f"{k}/{out}/den"].sum())
                R["used"][k][out][src] = {"tf": tf, "lo90": tf - 0.01, "hi90": tf + 0.01, "verdict": "present", "moved": 0.1, "cos": 0.9, "rel": 0.01,
                                          "tf_minus_unrelated": 0.0, "minus_unrelated_lo90": -0.01, "minus_unrelated_hi90": 0.01}
        P[f"{k}/den"] = A[f"{k}/cls/den"]
        P[f"{k}/reg/clamp/num"] = np.stack([A[f"{k}/cls/paired/num"], rng.uniform(0, 0.2, pairs)])          # one row per start site, the first site first
        P[f"{k}/reg_sham/clamp/num"] = np.stack([A[f"{k}/cls/unrelated/num"], rng.uniform(0, 0.2, pairs)])
        ref["used"][k] = {"reg": {"clamp": [{"tf": R["used"][k]["cls"]["paired"]["tf"]}]}, "reg_sham": {"clamp": [{"tf": R["used"][k]["cls"]["unrelated"]["tf"]}]}}
        answers = {"animal": 0.9, "background": 0.95, "same_as_clean": 1.0, "miou": 0.85}
        R["head_readout"][k] = {c: dict(answers) for c in ("clean",) + SOURCES}
    return R, A, ref, P


def write(folder: str, name: str, R: dict, A=None, file: str = "dense_results.json") -> str:
    path = os.path.join(folder, name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, file), "w") as fh:
        json.dump(R, fh)
    if A is not None:
        np.savez_compressed(os.path.join(path, file.replace("_results.json", "_arrays.npz")), **A)
    return path


def verdict(R, A, ref, P, name="dense_S_reg") -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        screened = os.path.join(tmp, "screened")
        if ref is not None:
            write(screened, "pilot_S_reg", ref, P, file="pilot_results.json")
        return check_dense(name, write(os.path.join(tmp, "new"), name, R, A), screened).accepted


def main():
    R, A, ref, P = made_up()
    check("a run that repeats the stored run is accepted", verdict(R, A, ref, P))

    R2 = copy.deepcopy(R); R2["args"]["pairs"] = 7
    check("a run with another number of pairs is rejected", not verdict(R2, A, ref, P))
    A2 = dict(A); A2["swap_scene/f_rec"] = (A["swap_scene/f_rec"] + 1) % 5
    check("a run on other pairs is rejected", not verdict(R, A2, ref, P))
    A2 = dict(A); A2["swap_object/b_unrelated"] = (A["swap_object/b_unrelated"] + 1) % 5
    check("a run with other unrelated images is rejected", not verdict(R, A2, ref, P))
    R2 = copy.deepcopy(R); R2["sets"]["test_plates"] = ["another_plate"]
    check("a run on another image set is rejected", not verdict(R2, A, ref, P))

    def shifted(by):
        R3, A3 = copy.deepcopy(R), dict(A)
        A3["swap_scene/cls/paired/num"] = A["swap_scene/cls/paired/num"] + by * A["swap_scene/cls/den"]
        row = R3["used"]["swap_scene"]["cls"]["paired"]
        row["tf"] += by; row["lo90"] += by; row["hi90"] += by
        return R3, A3
    check("a class-token fraction 0.002 off the stored one is rejected", not verdict(*shifted(0.002), ref, P))
    check("a class-token fraction 0.0005 off the stored one is accepted", verdict(*shifted(0.0005), ref, P))

    R2 = copy.deepcopy(R); R2["used"]["swap_object"]["patch_same"]["mean"]["tf"] += 0.01
    check("a fraction in the results file that does not follow from the per-pair values is rejected", not verdict(R2, A, ref, P))
    A2 = dict(A); A2["swap_object/patch_all/den"] = A["swap_object/patch_all/den"] * 1.01
    R2 = copy.deepcopy(R)
    for src in SOURCES:
        row = R2["used"]["swap_object"]["patch_all"][src]
        tf = float(A2[f"swap_object/patch_all/{src}/num"].sum() / A2["swap_object/patch_all/den"].sum())
        row["tf"], row["lo90"], row["hi90"] = tf, tf - 0.01, tf + 0.01
    check("parts that do not add up to all patches are rejected", not verdict(R2, A2, ref, P))
    R2 = copy.deepcopy(R); R2["finished"] = "swap_object"
    check("a run that did not reach its end is rejected", not verdict(R2, A, ref, P))
    check("a run with registers and no stored run to compare with is rejected", not verdict(R, A, None, None))

    R2 = copy.deepcopy(R); R2["patch_head"] = {"error": "RuntimeError('made up')"}; R2["head_readout"] = {}
    check("a run whose patch head failed is still accepted", verdict(R2, A, ref, P))
    R2 = copy.deepcopy(R); R2["head_readout"]["swap_scene"]["zero"]["animal"] = 1.3
    check("answers of the patch head outside 0 to 1 are rejected", not verdict(R2, A, ref, P))

    Rn = copy.deepcopy(R); Rn["model"]["registers"] = 0; Rn["used"] = {}
    for k in KINDS:
        Rn["head_readout"][k] = {"clean": Rn["head_readout"][k]["clean"]}
    check("a run of a model without registers needs no stored run", verdict(Rn, {k: v for k, v in A.items() if k.count("/") == 1}, None, None, name="dense_S_noreg"))

    reads = {"finished": "all", "reads": {"reg0": [{"block": 0, "mass": 0.1, "const": 0.9, "animal": 0.2, "scene": 0.7, "inter": 0.1, "rms_norm": 1.0, "rms_specific": 0.3}]}}
    one = {"const": 0.99, "animal": 0.1, "scene": 0.8, "inter": 0.1, "rms_norm": 5.0, "rms_specific": 0.5}
    normalized = {"finished": "all", "tokens": {"measures": {"reg0": [{"site": 11, "stream": one, "normalized": dict(one, const=0.9), "trimmed": one, "k": 10, "top_share": 0.5, "top1_share": 0.2, "ln_weight_top": 0.1, "ln_weight_all": 1.0}]}}}
    check("the rows of a reads file and of a normalized file are read", len(rows_of(reads, "reads")) == 1 and [r["what"] for r in rows_of(normalized, "normalized")] == ["stream", "normalized", "trimmed"])
    with tempfile.TemporaryDirectory() as tmp:
        ok = check_shares("reads_S_reg", write(tmp, "reads_S_reg", reads, file="reads_results.json"), "reads_results.json", []).accepted
        bad = copy.deepcopy(reads); bad["reads"]["reg0"][0]["const"] = 1.4
        no = check_shares("reads_B_reg", write(tmp, "reads_B_reg", bad, file="reads_results.json"), "reads_results.json", []).accepted
        check("a reads file is accepted, and one with a constant share above 1 is rejected", ok and not no)

    with tempfile.TemporaryDirectory() as tmp:
        screened, new = os.path.join(tmp, "screened"), os.path.join(tmp, "new")
        write(screened, "pilot_S_reg", ref, P, file="pilot_results.json")
        path = write(os.path.join(new, "runs"), "dense_S_reg", R, A)
        with open(os.path.join(path, "run.log"), "w") as fh:
            fh.write("a log\n")
        bad = copy.deepcopy(R); bad["finished"] = "no"
        write(os.path.join(new, "runs"), "dense_B_reg", bad, A)
        store(new, screened, force=False)
        kept = sorted(os.listdir(os.path.join(screened, "dense_S_reg")))
        check("storing copies the results and the per-pair values of an accepted run, and no log", kept == ["dense_arrays.npz", "dense_results.json"])
        check("storing leaves a rejected run out", not os.path.exists(os.path.join(screened, "dense_B_reg")))
        changed = copy.deepcopy(R); changed["minutes"] = 99
        write(os.path.join(new, "runs"), "dense_S_reg", changed, A)
        store(new, screened, force=False)
        with open(os.path.join(screened, "dense_S_reg", "dense_results.json")) as fh:
            check("a stored run is not replaced unless asked", "minutes" not in json.load(fh))

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
