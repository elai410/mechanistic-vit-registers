# Optional: the linear probes for DINOv2 ViT-g/14, with and without registers.
# Needs the setup cell to have run in this session.
#
# This cell has not been run on the cluster. The probe script took under four minutes per model at ViT-L/14 on an
# RTX A5000; expect about ten per model here. The weights are already on disk after cluster/giant_cell.py.
# Sites: every third block, which includes the last two sites. A run that fails does not stop the cell, and a
# finished run is skipped, so the cell can be run again.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
probe = "--site-step 3 --batch 32"
RUNS = globals().get("GIANT_PROBE_RUNS", [
    ("probes_G_reg",   f"probes.py {SET} {probe} --model vit_giant_patch14_reg4_dinov2.lvd142m --out runs/probes_G_reg"),
    ("probes_G_noreg", f"probes.py {SET} {probe} --model vit_giant_patch14_dinov2.lvd142m --out runs/probes_G_noreg"),
])


def load(run_name):
    """The results of a run that reached its end, or None."""
    try:
        with open(os.path.join(REPO, "runs", run_name, "probes_results.json")) as fh:
            d = json.load(fh)
        return d if "probes" in d and "minutes" in d else None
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

print(f"\n{'=' * 96}\nViT-g/14  probe accuracy with 90% interval (shuffled-label control in brackets)\n{'=' * 96}")
for run_name, _ in RUNS:
    d = load(run_name)
    if d is None:
        print(f"{run_name}: no finished run")
        continue
    try:
        print(f"{run_name}: chance for breed {d['chance']['breed']:.3f}, for scene {d['chance']['scene']:.3f}")
        for group in d["probes"]["breed"]:
            cells = []
            for task in ("breed", "scene"):
                for e in d["probes"][task][group][-2:]:
                    cells.append(f"{task} at site {e['site']}: {e['acc']:.3f} [{e['lo90']:.3f}, {e['hi90']:.3f}] ({e['control']:.3f})")
            print(f"  {group:11s} " + ";  ".join(cells))
    except Exception as error:
        print("the summary could not be made:", error)

path = os.path.join(WORK, "runs_G_probes.zip")
count = 0
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for run_name, _ in RUNS:
        folder = os.path.join(REPO, "runs", run_name)
        for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
            if file.endswith((".json", ".png", ".npz")):
                z.write(os.path.join(folder, file), os.path.join("runs", run_name, file))
                count += 1
        log = os.path.join(REPO, "runs", "logs", run_name.lower() + ".log")
        if os.path.exists(log):
            z.write(log, os.path.relpath(log, REPO))
print(f"\nSend back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.1f} MB)")
