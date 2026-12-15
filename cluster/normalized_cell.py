# Optional: the constant share of every register before and after LayerNorm, for the four models with registers.
# Needs the setup cell to have run in this session.
#
# This cell has not been run on the cluster. Each run is one clean pass over the 1,885 images of the grid and
# no intervention: expect under a minute for ViT-S and ViT-B, about two for ViT-L and about five for ViT-g on
# an RTX A5000. The weights are already on disk. A run that fails does not stop the cell, and a finished run is
# skipped, so the cell can be run again.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
RUNS = globals().get("NORMALIZED_RUNS", [
    ("normalized_S_reg", f"normalized.py {SET} --site-step 1 --model vit_small_patch14_reg4_dinov2.lvd142m --out runs/normalized_S_reg"),
    ("normalized_B_reg", f"normalized.py {SET} --site-step 1 --model vit_base_patch14_reg4_dinov2.lvd142m --out runs/normalized_B_reg"),
    ("normalized_L_reg", f"normalized.py {SET} --site-step 2 --model vit_large_patch14_reg4_dinov2.lvd142m --out runs/normalized_L_reg"),
    ("normalized_G_reg", f"normalized.py {SET} --site-step 4 --batch 16 --model vit_giant_patch14_reg4_dinov2.lvd142m --out runs/normalized_G_reg"),
])


def load(run_name):
    """The results of a run that reached its end, or None."""
    try:
        with open(os.path.join(REPO, "runs", run_name, "normalized_results.json")) as fh:
            d = json.load(fh)
        return d if d.get("finished") == "all" else None
    except Exception:
        return None


for run_name, command in RUNS:
    if load(run_name) is not None:
        print(f"\n[{run_name}: already finished, skipped]")
        continue
    try:
        run(run_name, command)
    except Stop:
        print(f"The run {run_name} failed. The cell goes on. Send me the zip anyway, it holds the log.")

print(f"\n{'=' * 104}\nRegisters at the last start site: constant share in the stream | after LayerNorm | without the 10 largest dimensions\n{'=' * 104}")
for run_name, _ in RUNS:
    d = load(run_name)
    if d is None:
        print(f"{run_name}: no finished run")
        continue
    try:
        step = d["args"]["site_step"]
        site = max(s for s in d["model"]["sites"] if s % step == 0)
        cells = []
        for name in d["tokens"]["names"]:
            if name.startswith("reg"):
                m = next(e for e in d["tokens"]["measures"][name] if e["site"] == site)
                cells.append(f"{name} {m['stream']['const']:.3f} | {m['normalized']['const']:.3f} | {m['trimmed']['const']:.3f}")
        print(f"{run_name} (site {site}): " + ";  ".join(cells))
    except Exception as error:
        print("the summary could not be made:", error)

path = os.path.join(WORK, "runs_normalized.zip")
count = 0
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for run_name, _ in RUNS:
        folder = os.path.join(REPO, "runs", run_name)
        for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
            if file.endswith(".json"):
                z.write(os.path.join(folder, file), os.path.join("runs", run_name, file))
                count += 1
        log = os.path.join(REPO, "runs", "logs", run_name.lower() + ".log")
        if os.path.exists(log):
            z.write(log, os.path.relpath(log, REPO))
print(f"\nSend back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.2f} MB)")
