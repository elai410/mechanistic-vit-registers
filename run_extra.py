"""Runs the optional runs (dense.py, reads.py, normalized.py) on any machine and packs their results.

    python run_extra.py                    every run for all four sizes (a GPU is needed for ViT-L and ViT-g)
    python run_extra.py --sizes S B        the two small models only
    python run_extra.py --only dense       only the patch read-out
    python run_extra.py --smoke            the same command lines with --synthetic and a few pairs: tests the commands, no download

A run that has finished is skipped, a run that fails does not stop the others, and at the end
runs_extra.zip holds every results file. Check and store what comes back with extras.py.

On the Yale cluster use cluster/extra_cell.py instead: it runs the same list inside the notebook
session, after the setup cell. On another machine: clone the repository, install requirements.txt,
and run this file from the repository folder. The first run downloads Oxford-IIIT Pet and the
Places365 validation images into ./data, and the DINOv2 weights.

The dense runs take the number of pairs of the stored interchange run of the same model
(runs/screened/pilot_<size>_reg), so that they read the same pairs and their class-token
fractions can be compared with the stored ones.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
import zipfile
from typing import List, Optional, Sequence, Tuple

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"     # the screened image set of every stored run
SIZES = [("S", "small", 1, 32, 1000), ("B", "base", 1, 32, 1000), ("L", "large", 2, 32, 500), ("G", "giant", 4, 16, 300)]   # letter, name, step between start sites, batch, pairs of the stored interchange run
KINDS = ("dense", "reads", "normalized")


def stored_pairs(repo: str, letter: str, fallback: int) -> int:
    """The number of pairs of the stored interchange run of this size."""
    try:
        with open(os.path.join(repo, "runs", "screened", f"pilot_{letter}_reg", "pilot_results.json")) as fh:
            return int(json.load(fh)["args"]["pairs"])
    except Exception:
        return fallback


def run_list(repo: str, sizes: Optional[Sequence[str]] = None, only: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
    """(name, command) for every optional run, the most asked for first. A command is 'script.py arguments'."""
    chosen = [row for row in SIZES if sizes is None or row[0] in sizes]
    kinds = KINDS if only is None else tuple(only)
    runs: List[Tuple[str, str]] = []
    if "dense" in kinds:
        for letter, size, step, batch, pairs in chosen:               # the register swap read on the patch tokens
            n = stored_pairs(repo, letter, pairs)
            runs.append((f"dense_{letter}_reg", f"dense.py {SET} --pairs {n} --batch {batch // 2} --model vit_{size}_patch14_reg4_dinov2.lvd142m "
                         f"--reference runs/screened/pilot_{letter}_reg/pilot_results.json --out runs/dense_{letter}_reg"))
    for letter, size, step, batch, pairs in chosen:
        reg = f"--model vit_{size}_patch14_reg4_dinov2.lvd142m"
        if "reads" in kinds:
            runs.append((f"reads_{letter}_reg", f"reads.py {SET} --site-step {step} --batch {batch} {reg} --out runs/reads_{letter}_reg"))
        if "normalized" in kinds:
            runs.append((f"normalized_{letter}_reg", f"normalized.py {SET} --site-step {step} --batch {batch} {reg} --out runs/normalized_{letter}_reg"))
    if "dense" in kinds:
        for letter, size, step, batch, pairs in chosen:               # without registers there is nothing to swap: clean patch outputs and the patch head
            n = stored_pairs(repo, letter, pairs)
            runs.append((f"dense_{letter}_noreg", f"dense.py {SET} --pairs {n} --batch {batch // 2} --model vit_{size}_patch14_dinov2.lvd142m --out runs/dense_{letter}_noreg"))
    return runs


def finished(repo: str, base: str, name: str) -> bool:
    """Has this run reached its end?"""
    for path in glob.glob(os.path.join(repo, base, name, "*_results.json")):
        try:
            with open(path) as fh:
                if json.load(fh).get("finished") == "all":
                    return True
        except Exception:
            pass
    return False


def pack(repo: str, base: str, names: Sequence[str], target: str) -> int:
    """Zip the results files (json and npz) and the logs of the named runs. Returns the number of results files."""
    count = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            folder = os.path.join(repo, base, name)
            for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
                if file.endswith(".json") or file.endswith(".npz"):
                    z.write(os.path.join(folder, file), os.path.join("runs", name, file))
                    count += 1
            log = os.path.join(repo, base, "logs", name.lower() + ".log")
            if os.path.exists(log):
                z.write(log, os.path.join("runs", "logs", name.lower() + ".log"))
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="*", default=None, choices=[row[0] for row in SIZES], help="model sizes (default: all four)")
    ap.add_argument("--only", nargs="*", default=None, choices=KINDS, help="kinds of run (default: all three)")
    ap.add_argument("--smoke", action="store_true", help="test the command lines: random weights, synthetic images, a few pairs, results under runs_smoke/")
    ap.add_argument("--zip", default="runs_extra.zip", help="where the results are packed")
    args = ap.parse_args()

    repo = os.path.dirname(os.path.abspath(__file__))
    base = "runs_smoke" if args.smoke else "runs"
    runs = run_list(repo, args.sizes, args.only)
    os.makedirs(os.path.join(repo, base, "logs"), exist_ok=True)
    for name, command in runs:
        if args.smoke:
            parts = shlex.split(command.replace(" --out runs/", " --out runs_smoke/"))
            if "--pairs" in parts:
                parts[parts.index("--pairs") + 1] = "6"
                parts += ["--boot", "30"]
            if "--reference" in parts:                                  # the stored run has other pairs than a smoke test
                del parts[parts.index("--reference"): parts.index("--reference") + 2]
            parts.append("--synthetic")
        else:
            parts = shlex.split(command)
        if finished(repo, base, name):
            print(f"[{name}: already finished, skipped]", flush=True)
            continue
        print(f"\n{'=' * 96}\n{name}:  python {' '.join(parts)}", flush=True)
        start = time.time()
        log_path = os.path.join(repo, base, "logs", name.lower() + ".log")
        with open(log_path, "w") as log:
            proc = subprocess.Popen([sys.executable] + parts, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            code = proc.wait()
        print(f"[{name}: {'finished' if code == 0 and finished(repo, base, name) else 'FAILED, the log is ' + log_path} after {(time.time() - start) / 60:.1f} minutes]", flush=True)

    done = [name for name, _ in runs if finished(repo, base, name)]
    print(f"\n{'=' * 96}\nfinished: {len(done)} of {len(runs)} runs" + ("" if len(done) == len(runs) else "; not finished: " + ", ".join(n for n, _ in runs if n not in done)))
    target = os.path.join(repo, base, "smoke.zip") if args.smoke else os.path.abspath(args.zip)
    count = pack(repo, base, [name for name, _ in runs], target)
    print(f"packed: {target}  ({count} results files, {os.path.getsize(target) / 1e6:.2f} MB)")
    sys.exit(0 if len(done) == len(runs) else 1)


if __name__ == "__main__":
    main()
