# Route check for one model without registers: the same 200 pairs through the fast route and through the full run.
# Needs the four setup lines to have run in this session.
import os, json, zipfile
assert "run" in globals() and "REPO" in globals(), "Run the four setup lines first in this session."

SIZE = globals().get("ROUTE_CHECK_SIZE", "B")   # set ROUTE_CHECK_SIZE = "L", "S" or "G" before running this file for another size
SIZE = "G" if SIZE in ("g", "G", "giant") else SIZE
SET = "--drop-bg 2 4 10 16 20 29 31 33 34 35 36 --drop-fg 2 9 13 16 21 36 48 63 66"

name = {"S": "small", "B": "base", "L": "large", "G": "giant"}[SIZE]
shown = "g" if SIZE == "G" else SIZE
# Sites and batch as in the main run of the same size, so that the same swaps are compared.
extra = {"L": "--site-step 2 --batch 50", "G": "--site-step 4 --batch 25"}.get(SIZE, "")
out = {route: f"runs/routecheck_{SIZE}_noreg_{route}" for route in ("fast", "full")}


def finished(folder):
    """True if this folder holds the results of a run that reached its end."""
    try:
        with open(os.path.join(REPO, folder, "pilot_results.json")) as fh:
            return json.load(fh).get("finished", "all") == "all"
    except Exception:
        return False


for route, flag in (("fast", ""), ("full", "--full-run")):
    if finished(out[route]):
        print(f"\n[routecheck_{SIZE}_noreg_{route}: already finished, skipped]")
        continue
    try:
        run(f"routecheck_{SIZE}_noreg_{route}",
            f"pilot.py {SET} --pairs 200 {extra} {flag} --model vit_{name}_patch14_dinov2.lvd142m --out {out[route]}")
    except Stop:
        print(f"The {route} run failed. Send me the zip anyway, it holds the log.")


def fractions(folder):
    """Every transmitted fraction of one pilot run, keyed by donor, group, mode, site and read-out."""
    with open(os.path.join(REPO, folder, "pilot_results.json")) as fh:
        d = json.load(fh)
    got = {}
    for donor, groups in d["used"].items():
        for group, modes in groups.items():
            for mode, entries in modes.items():
                for e in entries:
                    for k, v in e.items():
                        if k.startswith("tf") and not k.endswith(("lo90", "hi90")) and isinstance(v, (int, float)) and v == v:
                            got[(donor, group, mode, e["site"], k)] = v
    return got, d["route"]


try:
    fast, route_fast = fractions(out["fast"])
    full, route_full = fractions(out["full"])
    shared = sorted(set(fast) & set(full))
    gaps = {k: abs(fast[k] - full[k]) for k in shared}
    worst = max(gaps, key=gaps.get)
    print(f"\n{'=' * 96}\nROUTE CHECK for ViT-{shown}/14 without registers\n{'=' * 96}")
    print(f"routes compared: '{route_fast}' against '{route_full}'")
    print(f"transmitted fractions compared: {len(shared)}")
    print(f"largest difference: {gaps[worst]:.5f} at {worst}  (fast {fast[worst]:.5f}, full {full[worst]:.5f})")
    print(f"differences above 0.002: {sum(g > 0.002 for g in gaps.values())}")
    print("rule fixed in advance: the routes agree if no transmitted fraction differs by more than 0.002")
    print("RESULT:", "the routes agree" if gaps[worst] <= 0.002 else "the routes DISAGREE")
    print("held from the first site on, embedding read-out (fast | full):")
    for donor in ("swap_object", "swap_scene"):
        cells = [f"{group} {fast[k]:+.4f} | {full[k]:+.4f}" for group in ("cls", "pix_same", "pix_diff")
                 for k in [(donor, group, "clamp", 0, "tf")] if k in gaps]
        print(f"  {donor}: " + ";  ".join(cells))
except Exception as error:
    print("The comparison could not be made:", error)

path = os.path.join(WORK, f"runs_routecheck_{SIZE}.zip")
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for route in out:
        folder = os.path.join(REPO, out[route])
        for file in (sorted(os.listdir(folder)) if os.path.isdir(folder) else []):
            if file.endswith((".json", ".png")):
                z.write(os.path.join(folder, file), os.path.join(out[route], file))
        log = os.path.join(REPO, "runs", "logs", f"routecheck_{SIZE.lower()}_noreg_{route}.log")
        if os.path.exists(log):
            z.write(log, os.path.relpath(log, REPO))
print(f"\nSend back: {path}")
