# Optional: the main runs for DINOv2 ViT-g/14, the largest model of the family and the only one of the four
# sizes that is not distilled. Needs the setup cell to have run in this session.
#
# On an RTX A5000 the four runs took 48, 24, 70 and 29 minutes. The first run downloads about 4.5 GB of weights,
# and so does the last. A run that fails does not stop the cell, and finished runs are skipped, so the cell can
# be run again. The pilot without registers can fail its built-in comparison of the fast route with the full
# run (it printed `sanity: FAIL` at 4.9e-2); cluster/route_check_cell.py with ROUTE_CHECK_SIZE = "G" then
# compares the reported fractions through both routes.
#
# Order: the pilot with registers (with the matched register source), remove against replace, the baseline,
# then the pilot without registers. Settings are smaller than for ViT-L: 300 pairs and every fourth site.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
reg, noreg = "--model vit_giant_patch14_reg4_dinov2.lvd142m", "--model vit_giant_patch14_dinov2.lvd142m"
pilot = "--pairs 300 --site-step 4 --batch 25"
RUNS = globals().get("GIANT_RUNS", [
    ("pilot_G_reg",     f"pilot.py {SET} {pilot} {reg} --out runs/pilot_G_reg"),
    ("mechanism_G_reg", f"mechanism.py {SET} --batch 25 {reg} --out runs/mechanism_G_reg"),
    ("baseline_G_reg",  f"baseline.py {SET} --batch 16 {reg} --out runs/baseline_G_reg"),
    ("pilot_G_noreg",   f"pilot.py {SET} {pilot} {noreg} --out runs/pilot_G_noreg"),
])


def load(run_name):
    """The results of a finished run, or None."""
    folder = os.path.join(REPO, "runs", run_name)
    for file in (os.listdir(folder) if os.path.isdir(folder) else []):
        if file.endswith("_results.json"):
            try:
                with open(os.path.join(folder, file)) as fh:
                    d = json.load(fh)
                return d if d.get("finished", "all") == "all" else None
            except Exception:
                return None
    return None


def show(row, key="tf", lo="lo90", hi="hi90"):
    return f"{row[key]:+.3f} [{row[lo]:+.3f}, {row[hi]:+.3f}]"


for run_name, command in RUNS:
    if load(run_name) is not None:
        print(f"\n[{run_name}: already finished, skipped]")
        continue
    try:
        run(run_name, command)
    except Stop:
        print(f"The run {run_name} failed. The cell goes on with the next one. Send me the zips anyway, they hold the log.")

print(f"\n{'=' * 96}\nViT-g/14  registers held from the first site on: transmitted fraction with 90% interval\n{'=' * 96}")
d = load("pilot_G_reg")
if d is None:
    print("no finished pilot with registers")
else:
    try:
        print(f"built-in checks {'pass' if d.get('sanity_pass') else 'FAIL'}; clean breed accuracy on the test grid {d.get('heads', {}).get('grid_breed_acc', float('nan')):.3f}")
        for donor, label in (("swap_object", "object pairs"), ("swap_scene", "scene pairs ")):
            r, s, m = d["used"][donor]["reg"]["clamp"][0], d["used"][donor]["reg_sham"]["clamp"][0], d["used_extras"][donor]["reg_matched"]
            print(f"  {label}: donor swap {show(r)} ({r['verdict']}); sham {show(s)}; matched source {show(m)}; matched minus donor swap "
                  f"{show(m, 'tf_minus_donor_swap', 'minus_donor_swap_lo90', 'minus_donor_swap_hi90')}")
    except Exception as error:
        print("the summary could not be made:", error)

names = [run_name for run_name, _ in RUNS]
for zip_name, wanted in (("runs_G_results.zip", (".json", ".png")), ("runs_G_arrays.zip", (".npz",))):
    path = os.path.join(WORK, zip_name)
    count = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for run_name in names:
            folder = os.path.join(REPO, "runs", run_name)
            for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
                if file.endswith(wanted):
                    z.write(os.path.join(folder, file), os.path.join("runs", run_name, file))
                    count += 1
            log = os.path.join(REPO, "runs", "logs", run_name.lower() + ".log")
            if wanted[0] == ".json" and os.path.exists(log):
                z.write(log, os.path.relpath(log, REPO))
    print(f"Send back: {path}  ({count} files, {os.path.getsize(path) / 1e6:.1f} MB)")
