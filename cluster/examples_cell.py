# Example stimuli for the paper: a few pairs of the runs, drawn with the sham image and the matched image of each.
# Needs the setup cell to have run in this session. No model is run and no GPU is needed; it takes about as long
# as loading the images (a minute or two). Run it again with other numbers in EXAMPLE_PAIRS to see other pairs.
#
# The pictures are photos from the Oxford-IIIT Pet and Places365 datasets, so they are not put in the repository:
# the cell zips them into your home folder. Credit both datasets where a figure is shown.
import os, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
PAIRS = globals().get("EXAMPLE_PAIRS", [0, 1, 2, 3, 4, 5, 6, 7])
try:
    run("examples", f"examples.py {SET} --pairs 1000 --pair {' '.join(str(k) for k in PAIRS)} --out runs/examples")
except Stop:
    print("The example pictures failed. Send me what the cell printed above.")

folder = os.path.join(REPO, "runs", "examples")
path = os.path.join(WORK, "runs_examples.zip")
count = 0
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
        if file.endswith((".png", ".json")):
            z.write(os.path.join(folder, file), os.path.join("runs", "examples", file))
            count += 1
print(f"Send back, or keep for the paper: {path}  ({count} files, {os.path.getsize(path) / 1e6:.1f} MB)")
print("Pair k is pair k of the ViT-S and ViT-B runs (1,000 pairs). Pick the pair that shows the design best.")
