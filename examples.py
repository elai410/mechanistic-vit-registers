"""Example stimuli for the paper: one pair of each kind, with the images whose registers stand in.

    python examples.py --drop-bg ... --drop-fg ... --pair 0 1 2 --out runs/examples

For every number given to --pair it writes examples_pair<k>.png, 5.5 in wide, two rows of four images:

    a pair that differs in the animal:   image that is run | paired image | unrelated image (sham) | matched image
    a pair that differs in the scene:    image that is run | paired image | unrelated image (sham) | matched image

and examples.json, which names the cutouts and plates shown. No model is run.

Pass the same --data, --fg-per-breed, --bg-per-scene, --drop-bg, --drop-fg, --seed and --pairs as for
pilot.py. Pair k here is then pair k of that run, with the sham image and the matched image that the
run used for it (the matched image is used by the control runs of cluster/controls_cell.py).

The pictures are photos from the Oxford-IIIT Pet and Places365 datasets. Credit both where a figure is shown.

Smoke test without any download:
    python examples.py --synthetic --out ./examples_smoke
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fbx import STANDARD_BOX_FRAC, load_test_set, synthetic_fbx

INK, INK2 = "#191919", "#666666"
ROLES = ["image that is run", "paired image", "unrelated image (sham)", "matched image"]
ROWS = {"swap_object": ("A pair that differs in the animal",
                        ["", "another animal\non the same scene", "drawn at random from\nall animals and scenes", "the paired animal\non another scene"]),
        "swap_scene": ("A pair that differs in the scene",
                       ["", "the same animal\non another scene", "drawn at random from\nall animals and scenes", "another animal\non the paired scene"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="./examples_out")
    ap.add_argument("--fg-per-breed", type=int, default=2, help="animal cutouts per breed (37 breeds)")
    ap.add_argument("--bg-per-scene", type=int, default=4, help="background plates per scene category (10 scenes)")
    ap.add_argument("--bg-dir", default=None, help="use your own plates: a folder with one sub-folder per scene (skips Places365)")
    ap.add_argument("--drop-bg", type=int, nargs="*", default=[], help="plate numbers to leave out, as printed on plates.jpg")
    ap.add_argument("--drop-fg", type=int, nargs="*", default=[], help="cutout numbers to leave out, as printed on animals.jpg")
    ap.add_argument("--pairs", type=int, default=1000, help="pairs per kind in the run whose pairs are shown (1000 for ViT-S and ViT-B, 500 for ViT-L)")
    ap.add_argument("--pair", type=int, nargs="*", default=[0], help="which pairs to show; one figure per number")
    ap.add_argument("--box-frac", type=float, default=STANDARD_BOX_FRAC, help="size of the animal, as in pilot.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=float, default=5.5, help="width of the figure in inches")
    ap.add_argument("--synthetic", action="store_true", help="synthetic images, for a smoke test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.synthetic:
        data = synthetic_fbx(F=8, B=6, seed=args.seed)
        args.pairs = min(args.pairs, 8)
    else:
        data, _ = load_test_set(args.data, args.fg_per_breed, args.bg_per_scene, bg_dir=args.bg_dir, drop_fg=args.drop_fg, drop_bg=args.drop_bg,
                                seed=args.seed, box_frac=args.box_frac)
    print(f"{data.F} cutouts x {data.B} plates")

    # The same draws as in pilot.py: the pairs, the sham image and the matched image of every pair.
    pairs = {"swap_object": data.pairs_delta_fg(args.pairs, seed=args.seed + 1), "swap_scene": data.pairs_delta_bg(args.pairs, seed=args.seed + 2)}
    sham = data.pairs_delta_both(args.pairs, seed=args.seed + 3)
    matched = {name: data.matched_sources(pr, "fg" if name == "swap_object" else "bg", seed=args.seed + 5) for name, pr in pairs.items()}

    k_scale = args.width / 5.5                                           # the layout is written in inches for a figure 5.5 in wide
    side, gap, edge, head, foot, between = 1.26, 0.10, 0.08, 0.24, 0.50, 0.10
    height = 2 * (head + side + foot) + between
    record = {}
    for k in args.pair:
        if not 0 <= k < args.pairs:
            print(f"pair {k} does not exist: the run has pairs 0 to {args.pairs - 1}")
            continue
        fig = plt.figure(figsize=(args.width, height * k_scale), facecolor="white")
        record[str(k)] = {}
        for i, (name, (title, notes)) in enumerate(ROWS.items()):
            pr, m = pairs[name], matched[name]
            cells = [(int(pr["f_rec"][k]), int(pr["b_rec"][k])), (int(pr["f_don"][k]), int(pr["b_don"][k])),
                     (int(sham["f_don"][k]), int(sham["b_don"][k])), (int(m["f"][k]), int(m["b"][k]))]
            x = data.images([c[0] for c in cells], [c[1] for c in cells], normalize=False).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
            bottom = height - (i + 1) * (head + side) - i * (foot + between)
            fig.text(edge / 5.5, (bottom + side + 0.07) / height, title, ha="left", va="bottom", fontsize=8, color=INK)
            for j, (f, b) in enumerate(cells):
                left = edge + j * (side + gap)
                ax = fig.add_axes([left / 5.5, bottom / height, side / 5.5, side / height])
                ax.imshow(x[j], interpolation="lanczos")
                ax.set_axis_off()
                fig.text(left / 5.5, (bottom - 0.05) / height, ROLES[j], ha="left", va="top", fontsize=8, color=INK)
                fig.text(left / 5.5, (bottom - 0.19) / height, notes[j], ha="left", va="top", fontsize=7, color=INK2, linespacing=1.15)
            record[str(k)][name] = {role: {"cutout": f, "cutout_name": str(data.fgs[f].uid), "plate": b, "plate_name": str(data.bg_uid[b])}
                                    for role, (f, b) in zip(ROLES, cells)}
        path = os.path.join(args.out, f"examples_pair{k}.png")
        fig.savefig(path, dpi=400)
        plt.close(fig)
        print(f"wrote {path}")
    with open(os.path.join(args.out, "examples.json"), "w") as fh:
        json.dump({"args": vars(args), "pairs": record}, fh, indent=1)
    print("The pictures show photos of the Oxford-IIIT Pet and Places365 datasets: credit both where a figure is shown.")


if __name__ == "__main__":
    main()
