# Optional runs that reviewers of the final draft asked for. Needs the setup cell to have run in this session.
#
# None of these runs has been made on the cluster. Every run is skipped if it has already finished, and a run
# that fails does not stop the cell, so the cell can be run again after a "git pull" that adds runs to the list.
# Expect on an RTX A5000: dense with registers, eight forward passes per pair, one to two minutes for ViT-S, ViT-B
# and ViT-L and about six for ViT-g; normalized and reads, one clean pass over the 1,885 images each, under a
# minute for ViT-S and ViT-B, about two for ViT-L and about five for ViT-g; dense without registers, under a minute.
import os, json, glob, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
SIZES = [("S", "small", 1, 32, 300), ("B", "base", 1, 32, 300), ("L", "large", 2, 32, 200), ("G", "giant", 4, 16, 300)]   # letter, name, step between start sites, batch, pairs of the stored run
RUNS = []
for letter, size, step, batch, pairs in SIZES:                         # the register swap read out on the patch tokens: the most asked for, so first
    RUNS.append((f"dense_{letter}_reg", f"dense.py {SET} --pairs {pairs} --batch {batch // 2} --model vit_{size}_patch14_reg4_dinov2.lvd142m "
                 f"--reference runs/screened/pilot_{letter}_reg/pilot_results.json --out runs/dense_{letter}_reg"))
for letter, size, step, batch, pairs in SIZES:
    reg = f"--model vit_{size}_patch14_reg4_dinov2.lvd142m"
    RUNS.append((f"reads_{letter}_reg", f"reads.py {SET} --site-step {step} --batch {batch} {reg} --out runs/reads_{letter}_reg"))
    RUNS.append((f"normalized_{letter}_reg", f"normalized.py {SET} --site-step {step} --batch {batch} {reg} --out runs/normalized_{letter}_reg"))
for letter, size, step, batch, pairs in SIZES:                         # without registers there is nothing to swap: clean patch outputs only
    RUNS.append((f"dense_{letter}_noreg", f"dense.py {SET} --pairs {pairs} --batch {batch // 2} --model vit_{size}_patch14_dinov2.lvd142m --out runs/dense_{letter}_noreg"))
RUNS = globals().get("EXTRA_RUNS", RUNS)


def load(run_name):
    """The results of a run that reached its end, or None."""
    for path in glob.glob(os.path.join(REPO, "runs", run_name, "*_results.json")):
        try:
            with open(path) as fh:
                d = json.load(fh)
            if d.get("finished") == "all":
                return d
        except Exception:
            pass
    return None


for run_name, command in RUNS:
    if load(run_name) is not None:
        print(f"\n[{run_name}: already finished, skipped]")
        continue
    try:
        run(run_name, command)
    except Stop:
        print(f"The run {run_name} failed. The cell goes on. Send me the zip anyway, it holds the log.")

done = [name for name, _ in RUNS if load(name) is not None]
print(f"\n{'=' * 96}\nfinished: {len(done)} of {len(RUNS)} runs" + ("" if len(done) == len(RUNS) else "; not finished: " + ", ".join(n for n, _ in RUNS if n not in done)))

path = os.path.join(WORK, "runs_extra.zip")
count = 0
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for run_name, _ in RUNS:
        folder = os.path.join(REPO, "runs", run_name)
        for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
            if file.endswith(".json") or file.endswith(".npz"):
                z.write(os.path.join(folder, file), os.path.join("runs", run_name, file))
                count += 1
        log = os.path.join(REPO, "runs", "logs", run_name.lower() + ".log")
        if os.path.exists(log):
            z.write(log, os.path.relpath(log, REPO))
print(f"Send back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.2f} MB)")
