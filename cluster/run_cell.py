# The runs for one model size on the Yale cluster. The setup cell (cluster/setup_cell.py) must have run in this notebook
# session: it defines run, Stop, DONE, WORK and REPO. Run this cell with SIZE = "S" first, then "B", then "L". A run that
# already finished is skipped, so the cell can be run again after a session ends and it continues where it stopped.
import json, zipfile

SIZE = "S"                               # "S", "B" or "L"
SET = ""                                 # the plates and cutouts left out after screening, e.g. "--drop-bg 3 11 --drop-fg 5"
REDO = False                             # True runs everything again, also what already finished

name = {"S": "small", "B": "base", "L": "large"}[SIZE]
reg, noreg = f"--model vit_{name}_patch14_reg4_dinov2.lvd142m", f"--model vit_{name}_patch14_dinov2.lvd142m"
large = SIZE == "L"
pilot = "--pairs 500 --site-step 2 --batch 50" if large else "--pairs 1000"
base = "--batch 32" if large else ""
probe = "--site-step 2 --batch 64" if large else ""
short = "--site-step 2 --pairs 300 --batch 50" if large else ""
small_batch = "--batch 50" if large else ""
gate = "--batch 16 --epochs 2 --multiples 0.1 1 --random-sets 2" if large else ""
dream = "--pairs 48 --batch 16" if large else ""
RUNS = [                                 # the most important runs first
    (f"pilot_{SIZE}_reg",      f"pilot.py {SET} {pilot} {reg} --out runs/pilot_{SIZE}_reg"),
    (f"baseline_{SIZE}_reg",   f"baseline.py {SET} {base} {reg} --out runs/baseline_{SIZE}_reg"),
    (f"probes_{SIZE}_reg",     f"probes.py {SET} {probe} {reg} --out runs/probes_{SIZE}_reg"),
    (f"pilot_{SIZE}_noreg",    f"pilot.py {SET} {pilot} {noreg} --out runs/pilot_{SIZE}_noreg"),
    (f"probes_{SIZE}_noreg",   f"probes.py {SET} {probe} {noreg} --out runs/probes_{SIZE}_noreg"),
    (f"unread_{SIZE}_reg",     f"unread.py {SET} {small_batch} {reg} --out runs/unread_{SIZE}_reg"),
    (f"tokens_{SIZE}_reg",     f"tokens.py {SET} {small_batch} {reg} --out runs/tokens_{SIZE}_reg"),
    (f"tokens_{SIZE}_noreg",   f"tokens.py {SET} {small_batch} {noreg} --out runs/tokens_{SIZE}_noreg"),
    (f"mechanism_{SIZE}_reg",  f"mechanism.py {SET} {small_batch} {reg} --out runs/mechanism_{SIZE}_reg"),
    (f"shortcut_{SIZE}_reg",   f"shortcut.py {SET} {short} {reg} --out runs/shortcut_{SIZE}_reg"),
    (f"shortcut_{SIZE}_noreg", f"shortcut.py {SET} {short} {noreg} --out runs/shortcut_{SIZE}_noreg"),
    (f"gate_{SIZE}_reg",       f"gate.py {SET} {gate} {reg} --out runs/gate_{SIZE}_reg"),
    (f"dream_{SIZE}_reg",      f"dream.py {SET} {dream} {reg} --out runs/dream_{SIZE}_reg"),
]


def finished(run_name):
    """True if the run's results file exists and says the run reached its end."""
    folder = os.path.join(REPO, "runs", run_name)
    for file in (os.listdir(folder) if os.path.isdir(folder) else []):
        if file.endswith("_results.json"):
            try:
                with open(os.path.join(folder, file)) as fh:
                    return json.load(fh).get("finished", "all") == "all"
            except Exception:
                return False
    return False


def pack(path, wanted):
    """Zip the files under runs/ whose names end in one of ``wanted``. Returns the number of files."""
    count = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, _, files in os.walk(os.path.join(REPO, "runs")):
            for file in sorted(files):
                if file.endswith(wanted):
                    full = os.path.join(folder, file)
                    z.write(full, os.path.relpath(full, REPO))
                    count += 1
    return count


try:
    run("Code update", "git pull --ff-only", python=False)
except Stop:
    print("The code could not be updated. The runs use the code that is there.")
print("Code version:", quiet(f"git -C {shlex.quote(REPO)} log -1 --format='%h %s'"))
skipped = []
for run_name, command in RUNS:
    if finished(run_name) and not REDO:
        skipped.append(run_name)
        print(f"\n{run_name}: already finished, skipped")
        continue
    try:
        run(run_name, command)
    except Stop:
        print(f"{run_name} failed. Going on with the next run.")

print(f"\n{'=' * 96}\nSUMMARY for size {SIZE}\n{'=' * 96}")
for run_name, _ in RUNS:
    passed, seconds = DONE.get(run_name, (None, 0))
    state = "finished earlier" if run_name in skipped else "not run" if passed is None else "passed" if passed else "FAILED"
    print(f"  {state:16s}  {run_name}" + (f"  ({seconds / 60:.1f} min)" if passed is not None and run_name not in skipped else ""))
small, big = os.path.join(WORK, "runs_results.zip"), os.path.join(WORK, "runs_arrays.zip")
n_small, n_big = pack(small, (".json", ".log", ".png", ".csv", ".md")), pack(big, (".npz",))
print(f"\nSend back first: {small}  ({n_small} files, {os.path.getsize(small) / 1e6:.1f} MB)")
print(f"Then, when convenient: {big}  ({n_big} files, {os.path.getsize(big) / 1e6:.1f} MB)")
