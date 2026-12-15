# Optional runs: the register swap read on the patch tokens and by a patch head (dense.py), what the class
# token reads from each register (reads.py) and the constant share after LayerNorm (normalized.py).
# Needs the setup cell to have run in this session.
#
# None of these runs has been made on the cluster. Every run is skipped if it has already finished, and a run
# that fails does not stop the cell, so the cell can be run again. The list of runs is in run_extra.py, which
# also runs them on a machine without this notebook. The dense runs take the number of pairs of the stored
# interchange run, so they read the same pairs and must repeat its class-token fractions.
# Not measured, expected on an RTX A5000: dense with registers, eight forward passes per pair plus the images
# for the patch head, a few minutes each for ViT-S, ViT-B and ViT-L and five to ten for ViT-g; normalized and
# reads, one clean pass over the 1,885 images each, under a minute for ViT-S and ViT-B, about two for ViT-L and
# about five for ViT-g; dense without registers, one to two minutes.
# To run a part, set before this cell, for example:  EXTRA_SIZES = ["S", "B"]   or   EXTRA_ONLY = ["dense"]
import importlib, os, sys
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import run_extra
importlib.reload(run_extra)                                            # a "git pull" in this session may have changed the list

RUNS = globals().get("EXTRA_RUNS") or run_extra.run_list(REPO, sizes=globals().get("EXTRA_SIZES"), only=globals().get("EXTRA_ONLY"))
for run_name, command in RUNS:
    if run_extra.finished(REPO, "runs", run_name):
        print(f"\n[{run_name}: already finished, skipped]")
        continue
    try:
        run(run_name, command)
    except Stop:
        print(f"The run {run_name} failed. The cell goes on. Send me the zip anyway, it holds the log.")

done = [name for name, _ in RUNS if run_extra.finished(REPO, "runs", name)]
print(f"\n{'=' * 96}\nfinished: {len(done)} of {len(RUNS)} runs" + ("" if len(done) == len(RUNS) else "; not finished: " + ", ".join(n for n, _ in RUNS if n not in done)))

path = os.path.join(WORK, "runs_extra.zip")
count = run_extra.pack(REPO, "runs", [name for name, _ in RUNS], path)
print(f"Send back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.2f} MB)")
