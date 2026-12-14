# Route check for the shortcut script, for the models without registers whose built-in check was flagged.
# For each size the same shortcut run is made twice, on the same pairs and with the settings of the original
# run: once with the fast route and once with --full-run. Needs the setup cell to have run in this session.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SIZES = globals().get("ROUTE_CHECK_SIZES", ["B", "L"])     # set ROUTE_CHECK_SIZES before running this file to change it
SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"
RULE = 0.002                                               # fixed in advance: a tenth of the bound for "negligible"


def route_fractions(folder):
    """Every transmitted fraction of one shortcut run's route trace, keyed by group, mode, site, read-out and kind."""
    with open(os.path.join(REPO, folder, "shortcut_results.json")) as fh:
        d = json.load(fh)
    got = {}
    for group, modes in d["route"].items():
        for mode, rows in modes.items():
            for row in rows:
                for label, entry in row.items():
                    if isinstance(entry, dict):
                        for k, v in entry.items():
                            if k.startswith("tf") and isinstance(v, (int, float)) and v == v:
                                got[(group, mode, row["site"], label, k)] = v
    return got, d.get("route_mode", "fast (continue from recorded clean streams)")


def compare(a, b):
    shared = sorted(set(a) & set(b))
    gaps = {k: abs(a[k] - b[k]) for k in shared}
    worst = max(gaps, key=gaps.get)
    return shared, gaps, worst


folders = []
for SIZE in SIZES:
    name = {"S": "small", "B": "base", "L": "large"}[SIZE]
    extra = "--site-step 2 --pairs 300 --batch 50" if SIZE == "L" else ""
    out = {route: f"runs/routecheck_shortcut_{SIZE}_noreg_{route}" for route in ("fast", "full")}
    folders += list(out.values())
    for route, flag in (("fast", ""), ("full", "--full-run")):
        try:
            run(f"routecheck_shortcut_{SIZE}_noreg_{route}",
                f"shortcut.py {SET} {extra} {flag} --model vit_{name}_patch14_dinov2.lvd142m --out {out[route]}")
        except Stop:
            print(f"The {route} run for {SIZE} failed. Send me the zip anyway, it holds the log.")
    print(f"\n{'=' * 96}\nSHORTCUT ROUTE CHECK for ViT-{SIZE}/14 without registers\n{'=' * 96}")
    try:
        fast, mode_fast = route_fractions(out["fast"])
        full, mode_full = route_fractions(out["full"])
        shared, gaps, worst = compare(fast, full)
        print(f"routes compared: '{mode_fast}' against '{mode_full}'")
        print(f"transmitted fractions compared: {len(shared)}")
        print(f"largest difference: {gaps[worst]:.2e} at {worst}  (fast {fast[worst]:.6f}, full {full[worst]:.6f})")
        print(f"differences above {RULE}: {sum(g > RULE for g in gaps.values())}")
        print(f"rule fixed in advance: the routes agree if no transmitted fraction differs by more than {RULE}")
        print("RESULT:", "the routes agree" if gaps[worst] <= RULE and mode_fast != mode_full else "the routes DISAGREE" if mode_fast != mode_full else "NOT A COMPARISON: both runs used the same route")
        original = f"runs/shortcut_{SIZE}_noreg"
        if os.path.exists(os.path.join(REPO, original, "shortcut_results.json")):
            first, _ = route_fractions(original)
            shared, gaps, worst = compare(first, full)
            print(f"the original run of this model against the full run: {len(shared)} fractions, largest difference {gaps[worst]:.2e} at {worst}")
    except Exception as error:
        print("The comparison could not be made:", error)

path = os.path.join(WORK, "runs_routecheck_shortcut.zip")
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for folder in folders:
        full_path = os.path.join(REPO, folder)
        for file in (sorted(os.listdir(full_path)) if os.path.isdir(full_path) else []):
            if file.endswith((".json", ".png")):
                z.write(os.path.join(full_path, file), os.path.join(folder, file))
        log = os.path.join(REPO, "runs", "logs", os.path.basename(folder).lower() + ".log")
        if os.path.exists(log):
            z.write(log, os.path.relpath(log, REPO))
print(f"\nSend back: {path}")
