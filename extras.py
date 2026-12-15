"""Checks, stores and tabulates the optional runs: dense.py, reads.py and normalized.py.

    python extras.py check FOLDER      FOLDER holds runs/<name>/..., as in the unpacked runs_extra.zip
    python extras.py store FOLDER      the same checks, then copies every run that passes to runs/screened/<name>/
    python extras.py show              what the stored runs say, printed, and written as CSV to runs/screened/analysis/

Nothing here runs a model. --screened names the folder of stored runs (default runs/screened).

A dense run of a model with registers is accepted only if it repeats the stored interchange run
(pilot.py) of that model: the same pairs and the same unrelated images, and class-token fractions
within 0.001 of the stored ones. Under that rule its patch read-out may be quoted beside the stored
numbers. The patch head is checked but not required: a run whose head failed is still accepted,
and the check says so.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

KINDS = ("swap_object", "swap_scene")
SOURCES = ("paired", "unrelated", "mean", "zero")
OUTPUTS = ("cls", "patch_same", "patch_diff", "patch_all")
LIMIT = 0.001                                                    # class-token fractions: largest allowed difference from the stored run
LETTERS = ("S", "B", "L", "G")


def vit(letter: str) -> str:
    return "ViT-g" if letter == "G" else f"ViT-{letter}"


def load_json(path: str, file: str) -> Optional[dict]:
    full = os.path.join(path, file)
    if not os.path.exists(full):
        return None
    with open(full) as fh:
        return json.load(fh)


def find_runs(folder: str) -> Dict[str, str]:
    """Run folders named dense_*, reads_* or normalized_* in FOLDER or in FOLDER/runs."""
    out: Dict[str, str] = {}
    for base in (folder, os.path.join(folder, "runs")):
        for path in sorted(glob.glob(os.path.join(base, "*"))):
            name = os.path.basename(path)
            if os.path.isdir(path) and name.split("_")[0] in ("dense", "reads", "normalized") and name not in out:
                out[name] = path
    return out


class Report:
    """Collects the lines of one run's check. A failed requirement rejects the run, a note does not."""

    def __init__(self, name: str):
        self.name, self.lines, self.accepted = name, [], True

    def require(self, ok: bool, text: str) -> bool:
        self.lines.append(f"  [{'ok' if ok else 'FAIL'}] {text}")
        self.accepted = self.accepted and bool(ok)
        return bool(ok)

    def note(self, text: str) -> None:
        self.lines.append(f"  [note] {text}")

    def show(self) -> None:
        print(f"\n{self.name}: {'ACCEPTED' if self.accepted else 'REJECTED'}")
        print("\n".join(self.lines))


def check_dense(name: str, path: str, screened: str) -> Report:
    rep = Report(name)
    R = load_json(path, "dense_results.json")
    if not rep.require(R is not None and R.get("finished") == "all", "the run reached its end and wrote dense_results.json"):
        return rep
    arrays_path = os.path.join(path, "dense_arrays.npz")
    if not rep.require(os.path.exists(arrays_path), "dense_arrays.npz is there"):
        return rep
    A = np.load(arrays_path)
    with_registers = R["model"]["registers"] > 0
    c = R["clean"]
    rep.require(all(k in c for k in KINDS) and all(0 <= c[k]["outlier_background"] <= 1 and -1 <= c[k]["score_animal"] <= 1 for k in KINDS),
                "the description of the clean patch outputs is complete and in range")

    if with_registers:
        letter = name.split("_")[1]
        ref_dir = os.path.join(screened, f"pilot_{letter}_reg")
        ref = load_json(ref_dir, "pilot_results.json")
        if rep.require(ref is not None and os.path.exists(os.path.join(ref_dir, "pilot_arrays.npz")), f"the stored interchange run {ref_dir} is there to compare with"):
            P = np.load(os.path.join(ref_dir, "pilot_arrays.npz"))
            rep.require(ref["args"]["pairs"] == R["args"]["pairs"], f"the same number of pairs as the stored run ({ref['args']['pairs']}; this run {R['args']['pairs']})")
            mine, theirs = R.get("sets"), ref.get("fbx", {})
            if mine and theirs.get("fg_uid"):
                rep.require(list(mine["test_cutouts"]) == list(theirs["fg_uid"]) and list(mine["test_plates"]) == list(theirs["bg_uid"]),
                            f"the images are those of the stored run ({len(theirs['fg_uid'])} cutouts on {len(theirs['bg_uid'])} plates)")
            else:
                rep.note("the image set could not be compared by name: one of the two runs does not list it")
            same_len = all(len(P[f"{k}/f_rec"]) == len(A[f"{k}/f_rec"]) for k in KINDS)
            if rep.require(same_len and all(np.array_equal(P[f"{k}/{v}"], A[f"{k}/{v}"]) for k in KINDS for v in ("f_rec", "b_rec", "f_don", "b_don")),
                           "the pairs are the pairs of the stored run"):
                rep.require(all(np.array_equal(P[f"{k}/f_sham"], A[f"{k}/f_unrelated"]) and np.array_equal(P[f"{k}/b_sham"], A[f"{k}/b_unrelated"]) for k in KINDS),
                            "the unrelated images are those of the stored run")
                worst, worst_pair = 0.0, 0.0
                for k in KINDS:
                    scale = float(np.abs(P[f"{k}/den"]).mean())
                    for src, group in (("paired", "reg"), ("unrelated", "reg_sham")):
                        new = float(A[f"{k}/cls/{src}/num"].sum() / A[f"{k}/cls/den"].sum())
                        stored = float(ref["used"][k][group]["clamp"][0]["tf"])
                        worst = max(worst, abs(new - stored))
                        worst_pair = max(worst_pair, float(np.abs(P[f"{k}/{group}/clamp/num"][0] - A[f"{k}/cls/{src}/num"]).max()) / scale)
                        rep.lines.append(f"         {k} {src}: stored {stored:+.4f}, this run {new:+.4f}")
                rep.require(worst <= LIMIT, f"class-token fractions within {LIMIT} of the stored run (largest difference {worst:.5f})")
                rep.note(f"largest difference for a single pair, over the mean squared distance: {worst_pair:.1e}")
        ok_json = True
        for k in KINDS:
            for out in OUTPUTS:
                den = A[f"{k}/{out}/den"]
                for src in SOURCES:
                    row = R["used"][k][out][src]
                    ok_json = ok_json and abs(row["tf"] - float(A[f"{k}/{out}/{src}/num"].sum() / den.sum())) < 1e-9 and -1.0001 <= row["cos"] <= 1.0001 and row["lo90"] <= row["tf"] <= row["hi90"]
        rep.require(ok_json, "every fraction in the results file follows from the per-pair values, and lies inside its interval")
        ok_sum = True
        for k in KINDS:
            for term in [f"{src}/{t}" for src in SOURCES for t in ("num", "sq")] + ["den"]:
                parts = A[f"{k}/patch_same/{term}"] + A[f"{k}/patch_diff/{term}"]
                ok_sum = ok_sum and bool(np.allclose(parts, A[f"{k}/patch_all/{term}"], rtol=1e-4, atol=1e-6 * float(np.abs(A[f"{k}/patch_all/den"]).mean())))
        rep.require(ok_sum, "patches with identical pixels and the other patches add up to all patches")

    head = R.get("patch_head")
    if not head:
        rep.note("the run has no patch head (--head-images 0)")
    elif "error" in head:
        rep.note(f"the patch head failed and is left out: {head['error']}")
    else:
        hr = R.get("head_readout", {})
        ok_head = all(k in hr and "clean" in hr[k] for k in KINDS) and all(0 <= hr[k][cnd][v] <= 1 for k in KINDS for cnd in hr[k] for v in ("animal", "background", "same_as_clean", "miou"))
        ok_head = ok_head and all(hr[k]["clean"]["same_as_clean"] == 1.0 for k in KINDS)
        if with_registers:
            ok_head = ok_head and all(src in hr[k] for k in KINDS for src in SOURCES)
        rep.require(ok_head, "the answers of the patch head are complete and in range")
        if ok_head:
            clean = hr["swap_scene"]["clean"]
            rep.note(f"patch head: {head['tokens']} training tokens from {head['images']} images, accuracy on them {head['train_accuracy']:.3f}; "
                     f"on the clean test images: animal patches {clean['animal']:.3f}, background patches {clean['background']:.3f}, mean IoU {clean['miou']:.3f}")
            if clean["animal"] < 0.5:
                rep.note("the head names fewer than half of the animal patches on clean images: read its answers under a swap with care")
    return rep


def check_shares(name: str, path: str, file: str, rows: List[dict]) -> Report:
    rep = Report(name)
    R = load_json(path, file)
    if not rep.require(R is not None and R.get("finished") == "all", f"the run reached its end and wrote {file}"):
        return rep
    got = rows_of(R, name.split("_")[0])
    rep.require(len(got) > 0, "the results hold measurements")
    rep.require(all(-1e-6 <= r["const"] <= 1 + 1e-6 for r in got), "every constant share lies between 0 and 1")
    rep.require(all(abs(r["animal"] + r["scene"] + r["inter"] - 1) < 1e-3 for r in got if r["rms_specific"] > 0), "animal, scene and interaction shares add up to 1")
    return rep


def rows_of(R: dict, kind: str) -> List[dict]:
    """Flat rows of a reads or normalized results file."""
    rows = []
    if kind == "reads":
        for source, entries in R["reads"].items():
            for e in entries:
                rows.append({"source": source, **e})
    else:
        for token, entries in R["tokens"]["measures"].items():
            for e in entries:
                for what in ("stream", "normalized", "trimmed"):
                    rows.append({"token": token, "site": e["site"], "what": what, "top_share": e["top_share"], "ln_weight_top": e["ln_weight_top"], "ln_weight_all": e["ln_weight_all"], **e[what]})
    return rows


def check_folder(folder: str, screened: str) -> Dict[str, Tuple[str, Report]]:
    runs = find_runs(folder)
    if not runs:
        print(f"no run folders named dense_*, reads_* or normalized_* in {folder} or {os.path.join(folder, 'runs')}")
    out = {}
    for name, path in runs.items():
        kind = name.split("_")[0]
        rep = check_dense(name, path, screened) if kind == "dense" else check_shares(name, path, f"{kind}_results.json", [])
        rep.show()
        out[name] = (path, rep)
    accepted = [n for n, (_, r) in out.items() if r.accepted]
    print(f"\n{len(accepted)} of {len(out)} runs accepted" + ("" if len(accepted) == len(out) else "; rejected: " + ", ".join(n for n in out if n not in accepted)))
    return out


def store(folder: str, screened: str, force: bool) -> None:
    for name, (path, rep) in check_folder(folder, screened).items():
        target = os.path.join(screened, name)
        if not rep.accepted:
            print(f"not stored (rejected): {name}")
            continue
        if os.path.exists(target) and not force:
            print(f"not stored (already there, use --force to replace): {target}")
            continue
        os.makedirs(target, exist_ok=True)
        for file in sorted(os.listdir(path)):
            if file.endswith(".json") or file.endswith(".npz"):          # no logs: they show the home path of the account that ran them
                shutil.copy2(os.path.join(path, file), os.path.join(target, file))
        print(f"stored: {target}")


def write_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)")


def show(screened: str) -> None:
    used, heads, cleans, reads, normalized = [], [], [], [], []
    for letter in LETTERS:
        for reg in ("reg", "noreg"):
            R = load_json(os.path.join(screened, f"dense_{letter}_{reg}"), "dense_results.json")
            if R is None:
                continue
            for k in KINDS:
                cleans.append({"model": letter, "registers": reg, "kind": k, **R["clean"][k]})
                for cnd, row in R.get("head_readout", {}).get(k, {}).items():
                    heads.append({"model": letter, "registers": reg, "kind": k, "condition": cnd, **row})
                for out, by_source in R.get("used", {}).get(k, {}).items():
                    for src, row in by_source.items():
                        extra = {}
                        if "tf_minus_unrelated" in row:                  # the share that is specific to the paired image, as in the paper's corrected fraction
                            extra = {"specific": 2 * row["tf_minus_unrelated"], "specific_lo90": 2 * row["minus_unrelated_lo90"], "specific_hi90": 2 * row["minus_unrelated_hi90"]}
                        used.append({"model": letter, "kind": k, "output": out, "source": src, **row, **extra})
        for kind, rows in (("reads", reads), ("normalized", normalized)):
            R = load_json(os.path.join(screened, f"{kind}_{letter}_reg"), f"{kind}_results.json")
            if R is not None:
                rows.extend({"model": letter, **r} for r in rows_of(R, kind))

    if not (used or cleans or reads or normalized):
        print(f"no optional runs are stored in {screened}")
        return
    if used:
        print("\nREGISTERS HELD FROM THE FIRST SITE ON, read on the outputs. Per model and kind of pair:")
        print("  output      paired [90% interval] verdict | specific = 2 x (paired - unrelated) [interval] | mean: cosine to clean, relative change | zero: cosine, relative change")
        index = {(r["model"], r["kind"], r["output"], r["source"]): r for r in used}
        for letter in LETTERS:
            for k in KINDS:
                if (letter, k, "cls", "paired") not in index:
                    continue
                print(f"  {vit(letter)}, {k}  (patch_same = {'background' if k == 'swap_object' else 'inside the animal'})")
                for out in OUTPUTS:
                    p, m, z = (index[(letter, k, out, s)] for s in ("paired", "mean", "zero"))
                    print(f"    {out:10s} {p['tf']:+.3f} [{p['lo90']:+.3f}, {p['hi90']:+.3f}] {p['verdict']:12s} | {p['specific']:+.3f} [{p['specific_lo90']:+.3f}, {p['specific_hi90']:+.3f}] | "
                          f"{m['cos']:.4f}, {m['rel']:.4f} | {z['cos']:.4f}, {z['rel']:.4f}")
    if heads:
        print("\nPATCH HEAD (background, cat or dog for every patch):  animal patches right (minus clean [interval]) | background patches right | same answer as clean | mean IoU")
        for r in heads:
            if r["kind"] != "swap_scene":
                continue                                             # the first images of both kinds of pair are drawn from one grid: one kind is enough to read
            diff = f" ({r['animal_minus_clean']:+.3f} [{r['animal_minus_clean_lo90']:+.3f}, {r['animal_minus_clean_hi90']:+.3f}])" if "animal_minus_clean" in r else ""
            print(f"  {vit(r['model'])} {r['registers']:5s} {r['condition']:10s} {r['animal']:.3f}{diff} | {r['background']:.3f} | {r['same_as_clean']:.3f} | {r['miou']:.3f}")
    if cleans:
        print("\nCLEAN PATCH OUTPUTS:  similarity to the class token inside the animal, on the background | highest-score patch inside the animal | norm outliers among background tokens")
        for r in cleans:
            if r["kind"] == "swap_scene":
                print(f"  {vit(r['model'])} {r['registers']:5s} {r['score_animal']:.3f}, {r['score_background']:.3f} | {100 * r['top_inside']:.0f}% (the animal covers {100 * r['share_animal']:.0f}% of the patches) | {100 * r['outlier_background']:.2f}%")
    if reads:
        print("\nWHAT THE CLASS TOKEN READS, last measured block:  source: constant share / size of the image-specific part / attention")
        for letter in LETTERS:
            rows = [r for r in reads if r["model"] == letter]
            if rows:
                last = max(r["block"] for r in rows)
                print(f"  {vit(letter)}, block {last}:  " + "   ".join(f"{r['source']} {r['const']:.3f} / {r['rms_specific']:.2f} / {r['mass']:.2f}" for r in rows if r["block"] == last))
    if normalized:
        print("\nCONSTANT SHARE of each register, last measured site:  on the stream | after LayerNorm | with the largest dimensions removed   (share of the norm in those dimensions)")
        for letter in LETTERS:
            rows = [r for r in normalized if r["model"] == letter and r["token"].startswith("reg")]
            if rows:
                last = max(r["site"] for r in rows)
                for token in sorted({r["token"] for r in rows}):
                    by = {r["what"]: r for r in rows if r["token"] == token and r["site"] == last}
                    print(f"  {vit(letter)} site {last} {token}: {by['stream']['const']:.4f} | {by['normalized']['const']:.4f} | {by['trimmed']['const']:.4f}   ({by['stream']['top_share']:.2f})")
    analysis = os.path.join(screened, "analysis")
    for file, rows in (("extra_dense.csv", used), ("extra_patch_head.csv", heads), ("extra_clean_patches.csv", cleans), ("extra_reads.csv", reads), ("extra_normalized.csv", normalized)):
        write_csv(os.path.join(analysis, file), rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("check", "store", "show"))
    ap.add_argument("folder", nargs="?", default=None, help="for check and store: the folder that holds runs/<name>/ (the unpacked runs_extra.zip)")
    ap.add_argument("--screened", default=os.path.join("runs", "screened"), help="the folder of stored runs")
    ap.add_argument("--force", action="store_true", help="store: replace a run that is already stored")
    args = ap.parse_args()
    if args.action == "show":
        show(args.folder or args.screened)
        return
    if not args.folder:
        sys.exit("check and store need the folder that holds the runs")
    if args.action == "check":
        results = check_folder(args.folder, args.screened)
        sys.exit(0 if results and all(r.accepted for _, r in results.values()) else 1)
    store(args.folder, args.screened, args.force)


if __name__ == "__main__":
    main()
