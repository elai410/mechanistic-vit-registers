# Controls for the register result. Needs the setup cell to have run in this session.
#
# Every run is the pilot for a model with registers, on the screened image set, with the settings of the
# original run of that size. Two things are new:
#   1. Matched source (in every run). Registers are taken from an image that shares with the donor the one
#      thing the pair differs in. On scene pairs that is another animal on the donor's plate, on object
#      pairs the donor's animal on another plate. If register content follows the scene and not the animal,
#      the first transmits as much as the donor's own registers and the second transmits nothing.
#   2. Size of the animal. The same 65 animals are drawn larger (box 0.80 of the canvas) and smaller (0.45)
#      than in the standard set (0.62). If registers simply carried whatever fills most of the image, their
#      share on object pairs would grow with the animal.
# The standard-size runs come first, for every model, because they carry the matched source for the numbers
# already reported. Finished runs are skipped, so the cell can be run again after an interruption.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SIZES = globals().get("CONTROL_SIZES", ["S", "B", "L"])        # set CONTROL_SIZES or CONTROL_BOXES before running this file to change them
BOXES = globals().get("CONTROL_BOXES", [0.62, 0.80, 0.45])
SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
NAME = {"S": "small", "B": "base", "L": "large"}
STANDARD = 0.62


def folder_of(box, size):
    return f"runs/control_box{round(100 * box)}_{size}_reg"


def load(folder):
    """The results of a finished run, or None."""
    path = os.path.join(REPO, folder, "pilot_results.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            d = json.load(fh)
    except Exception:
        return None
    return d if d.get("finished") == "all" else None


def show(row, key="tf", lo="lo90", hi="hi90"):
    return f"{row[key]:+.3f} [{row[lo]:+.3f}, {row[hi]:+.3f}]"


folders = []
for box in BOXES:
    for SIZE in SIZES:
        out = folder_of(box, SIZE)
        folders.append(out)
        if load(out) is not None:
            print(f"\n[{out}: already finished, skipped]")
            continue
        settings = "--pairs 500 --site-step 2 --batch 50" if SIZE == "L" else "--pairs 1000"
        size_flag = "" if abs(box - STANDARD) < 1e-9 else f"--box-frac {box}"
        try:
            run(os.path.basename(out), f"pilot.py {SET} {settings} {size_flag} --model vit_{NAME[SIZE]}_patch14_reg4_dinov2.lvd142m --out {out}")
        except Stop:
            print(f"The run {out} failed. The cell goes on with the next one. Send me the zips anyway, they hold the log.")

print(f"\n{'=' * 96}\nCONTROLS  registers held from the first site on: transmitted fraction with 90% interval\n{'=' * 96}")
for SIZE in SIZES:
    print(f"\nViT-{SIZE}/14 with registers")
    for box in BOXES:
        d = load(folder_of(box, SIZE))
        if d is None:
            print(f"  animal box {box:.2f}: no finished run")
            continue
        try:
            fb, heads = d["fbx"], d.get("heads", {})
            print(f"  animal box {box:.2f} of the canvas ({fb['fg_interior_patches_mean']:.1f} patches inside the animal on average, {fb['bg_pure_patches_mean']:.1f} outside, "
                  f"{fb['bg_common_patches']} outside every animal); built-in checks {'pass' if d.get('sanity_pass') else 'FAIL'}; "
                  f"clean breed accuracy {heads.get('grid_breed_acc', float('nan')):.3f}")
            for donor, label in (("swap_object", "object pairs"), ("swap_scene", "scene pairs ")):
                reg, sham = d["used"][donor]["reg"]["clamp"][0], d["used"][donor]["reg_sham"]["clamp"][0]
                m = d["used_extras"][donor]["reg_matched"]
                print(f"    {label}: donor swap {show(reg)} ({reg['verdict']}); sham {show(sham)}; matched source {show(m)}")
                print(f"                  matched minus donor swap {show(m, 'tf_minus_donor_swap', 'minus_donor_swap_lo90', 'minus_donor_swap_hi90')}; "
                      f"matched minus sham {show(m, 'tf_minus_sham', 'minus_sham_lo90', 'minus_sham_hi90')}")
        except Exception as error:
            print(f"  animal box {box:.2f}: the summary could not be made:", error)
    # The standard-size run repeats the original pilot of this model. Its shared numbers should be the same.
    first, again = load(f"runs/pilot_{SIZE}_reg"), load(folder_of(STANDARD, SIZE))
    if first is not None and again is not None:
        gaps = [abs(a["tf"] - b["tf"]) for donor in first["used"] for group in first["used"][donor] for mode in first["used"][donor][group]
                for a, b in zip(first["used"][donor][group][mode], again["used"][donor][group][mode])]
        print(f"  the standard-size run against the original run of Dec 13: {len(gaps)} transmitted fractions, largest difference {max(gaps):.2e}")
print("\nmatched source on scene pairs: another animal, of the other species, on the donor's plate")
print("matched source on object pairs: the donor's animal on a plate from another scene category")

for name, wanted in (("runs_controls_results.zip", (".json", ".png")), ("runs_controls_arrays.zip", (".npz",))):
    path = os.path.join(WORK, name)
    count = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in folders:
            full_path = os.path.join(REPO, folder)
            for file in (sorted(os.listdir(full_path)) if os.path.isdir(full_path) else []):
                if file.endswith(wanted):
                    z.write(os.path.join(full_path, file), os.path.join(folder, file))
                    count += 1
            log = os.path.join(REPO, "runs", "logs", os.path.basename(folder).lower() + ".log")
            if wanted[0] == ".json" and os.path.exists(log):
                z.write(log, os.path.relpath(log, REPO))
    print(f"Send back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.1f} MB)")
