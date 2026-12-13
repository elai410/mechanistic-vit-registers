"""Figures and tables for the paper, drawn from the saved results of the runs.

    python figures.py runs/pilot_S_reg runs/pilot_S_noreg runs/baseline_S_reg runs/probes_S_reg --out figures
    python figures.py runs --skip unscreened --out figures        # every run found under runs/

Each folder is searched for pilot_results.json, baseline_results.json and probes_results.json.
Nothing is recomputed: every number drawn here was printed by the run that made it. A
figure is skipped when no run holds what it needs.

    table1_baseline.md / .csv   the baseline: accuracy under each replacement, per model
    fig1_baseline.png           the same as changes from clean, against the preset margin
    fig2_stored.png             what each token holds: constant share, object and scene shares
    fig2_probes.png             what can be read from each token: probe accuracy by depth
    fig3_used.png               what the output uses: transmitted fraction for every token group
    fig4_registers.png          registers against the sham, and the final-register control
    fig5_lazy.png               background-position tokens, with and without registers
    fig6_heads.png              the same swaps read through the linear heads
    table_used.md / .csv        the headline numbers behind figures 3 to 6

Next to every figure a .csv holds the values it shows.

Colors mean the same thing in every figure. Token groups: CLS blue, registers orange, object
patches green, background patches yellow, the sham and other references gray. Kind of
information: object green, scene yellow. Model with registers orange, without blue.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

# ---- one visual system for every figure -------------------------------------------------
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GROUP_COLOR = {"cls": BLUE, "reg": ORANGE, "object": GREEN, "background": YELLOW, "reg_sham": INK2}
GROUP_LABEL = {"cls": "CLS", "reg": "registers", "object": "object patches", "background": "background patches",
               "reg_sham": "registers of an unrelated image (sham)"}
SIZE_COLOR = {"S": "#84b9f3", "B": "#257de0", "L": "#0f4a96", "g": "#0e3d7e"}       # one hue, light to dark
SIZE_ORDER = ["S", "B", "L", "g"]
LW, MS, RING = 1.5, 4.2, 0.8                                                         # line width, marker size and its surface ring, in points
SWAPS = {"swap_object": "animal differs", "swap_scene": "scene differs"}
# In a pair that differs in the animal, the patches that differ are the object's and the patches
# that are identical show background. In a pair that differs in the scene it is the other way round.
PATCH_ROLE = {"swap_object": {"pix_diff": "object", "pix_same": "background"},
              "swap_scene": {"pix_same": "object", "pix_diff": "background"}}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.titlelocation": "left",
})


# --------------------------------------------------------------------------------------
# Finding and naming the runs
# --------------------------------------------------------------------------------------
def model_tag(name: str) -> Tuple[str, bool]:
    """('S' | 'B' | 'L' | 'g', has registers) from a timm model name."""
    low = name.lower()
    for word, size in (("small", "S"), ("base", "B"), ("large", "L"), ("giant", "g")):
        if f"vit_{word}" in low:
            return size, "reg4" in low or "_reg" in low
    raise ValueError(f"cannot read the model size from {name!r}")


def model_label(key: Tuple[str, bool], short: bool = False) -> str:
    size, reg = key
    if short:
        return f"ViT-{size}" + ("+reg" if reg else "")
    return f"ViT-{size}/14 " + ("with registers" if reg else "without registers")


def sort_key(key: Tuple[str, bool]):
    return (SIZE_ORDER.index(key[0]), not key[1])


def find_runs(paths: Sequence[str], skip: Sequence[str]) -> Dict[str, Dict[Tuple[str, bool], Dict]]:
    """{'pilot' | 'baseline' | 'probes': {(size, registers): results}} from the given folders."""
    kinds = {"pilot_results.json": "pilot", "baseline_results.json": "baseline", "probes_results.json": "probes"}
    found: Dict[str, Dict[Tuple[str, bool], Dict]] = {k: {} for k in kinds.values()}
    where: Dict[Tuple[str, Tuple[str, bool]], str] = {}
    for root in paths:
        for folder, _, files in sorted(os.walk(root)):
            if any(s in folder for s in skip):
                continue
            for fname, kind in kinds.items():
                if fname in files:
                    with open(os.path.join(folder, fname)) as fh:
                        R = json.load(fh)
                    if R.get("args", {}).get("synthetic"):
                        print(f"note: {folder} is a smoke test on synthetic images")
                    key = model_tag(R["args"]["model"])
                    if key in found[kind]:
                        raise SystemExit(f"two {kind} runs for {model_label(key)}: {where[(kind, key)]} and {folder}. "
                                         f"Name the folders you want, or leave one out with --skip.")
                    R["_folder"] = folder
                    found[kind][key] = R
                    where[(kind, key)] = folder
    return {kind: dict(sorted(runs.items(), key=lambda kv: sort_key(kv[0]))) for kind, runs in found.items()}


# --------------------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------------------
def line(ax, xs, ys, color, lo=None, hi=None, label=None, lw=LW, marker=True, alpha=1.0, zorder=3):
    """A series: 2 px line, markers ringed in the surface color, interval as a light wash."""
    if lo is not None and hi is not None:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=zorder - 1)
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, label=label, zorder=zorder,
            marker="o" if marker else None, ms=MS, mfc=color, mec=SURFACE, mew=RING)


def reference(ax, y, text=None, inside=False):
    """A threshold: dashed, in the secondary ink. Its name goes at its right end.

    By default the name sits just outside the plot, where it cannot cover data (leave room
    there). With inside=True it sits on the line, for plots whose right edge is empty.
    """
    ax.axhline(y, color=INK2, lw=1.0, ls=(0, (5, 3.5)), zorder=1.5)
    if text and inside:
        ax.annotate(text, xy=(0.995, y), xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.5, color=INK2, path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    elif text:
        note = ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                           ha="left", va="center", fontsize=6.5, color=INK2, annotation_clip=False)
        note.set_in_layout(False)                                        # the caller leaves room for it


def titles(ax, main: str, sub: Optional[str] = None):
    """A panel title in the primary ink, with an optional second line in the secondary ink."""
    ax.set_title(main, pad=15 if sub else 5)
    if sub:
        note = ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points", ha="left", va="bottom",
                           fontsize=7, color=INK2, annotation_clip=False)
        note.set_in_layout(False)                                        # a long second line must not squeeze the plot


def direct_labels(ax, series: Dict[str, Tuple[Sequence[float], Sequence[float]]], colors: Dict[str, str], names: Dict[str, str]):
    """Name each line once, at the site where it stands furthest from the other lines.

    The text stays in the ink color; a dot in the series color ties it to its line. A label
    is left out when no site gives it room, and the legend carries the name instead.
    """
    lo, hi = ax.get_ylim()
    room = 0.07 * (hi - lo)
    taken: List[Tuple[float, float]] = []
    for key, (xs, ys) in series.items():
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        others = [np.interp(xs, np.asarray(ox, float), np.asarray(oy, float)) for k, (ox, oy) in series.items() if k != key]
        near = np.min(np.abs(np.stack(others) - ys), axis=0) if others else np.full(len(xs), np.inf)
        # a label is about a quarter of the plot wide: it needs room at the sites on either side as well
        gap = np.array([near[max(0, i - 1): i + 2].min() for i in range(len(xs))])
        span = xs[-1] - xs[0]
        inner = [i for i in range(len(xs)) if xs[0] + 0.24 * span <= xs[i] <= xs[-1] - 0.24 * span] or list(range(len(xs)))
        order = sorted(inner, key=lambda i: -gap[i])
        for i in order:
            if gap[i] < room:
                break
            above = ys[i] + room * 0.9 <= hi - room * 0.3
            y = ys[i] + room * 0.8 if above else ys[i] - room * 0.8
            if any(abs(xs[i] - tx) < 0.22 * (xs[-1] - xs[0]) and abs(y - ty) < room for tx, ty in taken):
                continue
            ax.annotate(names[key], xy=(xs[i], y), ha="center", va="bottom" if above else "top", fontsize=6.5, color=INK,
                        zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
            taken.append((xs[i], y))
            break


def shared_legend(fig, handles_labels: Sequence[Tuple[object, str]], y: float = 0.0, ncol: Optional[int] = None):
    handles, labels = zip(*handles_labels)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels), frameon=False,
               handlelength=1.6, columnspacing=1.6, handletextpad=0.5)


def key_line(color, lw=LW, ls="-", marker=True):
    return plt.Line2D([], [], color=color, lw=lw, ls=ls, marker="o" if marker else None, ms=MS, mfc=color, mec=SURFACE, mew=RING)


def key_patch(color, alpha=1.0):
    return plt.Rectangle((0, 0), 1, 1, fc=color, ec="none", alpha=alpha)


def save(fig, out: str, name: str, rows: List[Dict], note: Optional[str] = None):
    if note:
        fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=6.5, color=INK2)
    path = os.path.join(out, name + ".png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    write_csv(os.path.join(out, name + ".csv"), rows)
    print(f"wrote {path}")


def write_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def col(rows: List[Dict], key: str) -> List[float]:
    return [r[key] for r in rows]


def has(rows: List[Dict], key: str) -> bool:
    return bool(rows) and all(key in r for r in rows)


def series_of(used: Dict, swap: str) -> Dict[str, str]:
    """{group name in the results: role} for one kind of pair, in drawing order."""
    out = {"cls": "cls"}
    for g, role in PATCH_ROLE[swap].items():
        out[g] = role
    if "reg" in used[swap]:
        out["reg"] = "reg"
    if "reg_sham" in used[swap]:
        out["reg_sham"] = "reg_sham"
    order = ["cls", "reg", "object", "background", "reg_sham"]
    return dict(sorted(out.items(), key=lambda kv: order.index(kv[1])))


# --------------------------------------------------------------------------------------
# Table 1 and figure 1: the baseline
# --------------------------------------------------------------------------------------
CONDITION_LABEL = {"clean": "nothing (clean)", "own_reg": "their own values (check)", "zero_reg": "zeros", "mean_reg": "their mean",
                   "noise_reg": "noise", "other_reg": "another photo's registers", "mean_cls": "CLS held at its mean (reference)",
                   "other_patch": "another photo's patch tokens (control)"}
SET_LABEL = {"natural": "natural photos", "composites": "composites"}


def table_baseline(runs: Dict, out: str):
    rows = []
    for key, R in runs.items():
        for setname, res in R["results"].items():
            if "conditions" not in res:
                continue
            for cond, r in res["conditions"].items():
                row = {"model": model_label(key), "set": setname, "n_images": res["n_images"], "condition": cond,
                       "species_bal_acc": r["species_bal_acc"], "breed_acc": r["breed_acc"], "cos_to_clean": r["cos_to_clean"]}
                for k in ("species_diff", "species_lo90", "species_hi90", "species_verdict", "breed_diff", "breed_lo90", "breed_hi90",
                          "breed_verdict", "breed_flip_rate", "tf_toward_donor", "tf_lo90", "tf_hi90", "off_axis",
                          "species_as_donor", "breed_as_donor"):
                    if k in r:
                        row[k] = r[k]
                rows.append(row)
    if not rows:
        return
    write_csv(os.path.join(out, "table1_baseline.csv"), rows)
    f3 = lambda v: f"{v:.3f}"
    lines = []
    for model in dict.fromkeys(r["model"] for r in rows):
        for setname in dict.fromkeys(r["set"] for r in rows if r["model"] == model):
            sub = [r for r in rows if r["model"] == model and r["set"] == setname]
            lines += [f"**{model}, {SET_LABEL.get(setname, setname)} (n = {sub[0]['n_images']})**", "",
                      "| Replaced by | Cat vs dog | Change [90% interval] | Verdict | Breed | Change [90% interval] | Verdict | Cosine to clean |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in sub:
                if "species_diff" in r:
                    sp = f"{r['species_diff']:+.3f} [{r['species_lo90']:+.3f}, {r['species_hi90']:+.3f}]"
                    br = f"{r['breed_diff']:+.3f} [{r['breed_lo90']:+.3f}, {r['breed_hi90']:+.3f}]"
                    sv, bv = r["species_verdict"], r["breed_verdict"]
                else:
                    sp = br = sv = bv = ""
                lines.append(f"| {CONDITION_LABEL.get(r['condition'], r['condition'])} | {f3(r['species_bal_acc'])} | {sp} | {sv} | "
                             f"{f3(r['breed_acc'])} | {br} | {bv} | {f3(r['cos_to_clean'])} |")
            lines.append("")
    with open(os.path.join(out, "table1_baseline.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.join(out, 'table1_baseline.md')}")


def fig_baseline(runs: Dict, out: str):
    runs = {k: R for k, R in runs.items() if k[1]}                       # the replacements only exist with registers
    sets = [s for s in ("natural", "composites") if any("conditions" in R["results"].get(s, {}) for R in runs.values())]
    if not runs or not sets:
        return
    conds = ["zero_reg", "mean_reg", "noise_reg", "other_reg", "mean_cls", "other_patch"]
    conds = [c for c in conds if any(c in R["results"][s].get("conditions", {}) for R in runs.values() for s in sets if s in R["results"])]
    heads = [("species", "cat vs dog, balanced accuracy"), ("breed", "breed, accuracy")]
    span = 0.06                                                          # the axis shows changes within 6 points
    keys = list(runs)
    fig, axes = plt.subplots(len(sets), 2, figsize=(7.2, (0.30 + 0.05 * len(keys)) * len(conds) * len(sets) + 0.55 * len(sets) + 0.8),
                             squeeze=False, sharex=True)
    rows_csv = []
    for i, setname in enumerate(sets):
        for j, (head, title) in enumerate(heads):
            ax = axes[i][j]
            ax.axvspan(-0.01, 0.01, color=GRID, alpha=0.8, lw=0, zorder=0)
            ax.axvline(0, color=AXIS, lw=0.6, zorder=1)
            for ci, cond in enumerate(conds):
                for ki, key in enumerate(keys):
                    r = runs[key]["results"].get(setname, {}).get("conditions", {}).get(cond)
                    if r is None or f"{head}_diff" not in r:
                        continue
                    y = ci + (ki - (len(keys) - 1) / 2) * 0.7 / max(len(keys), 1)
                    d, lo, hi = r[f"{head}_diff"], r[f"{head}_lo90"], r[f"{head}_hi90"]
                    color = SIZE_COLOR[key[0]] if len(keys) > 1 else BLUE
                    rows_csv.append({"set": setname, "head": head, "condition": cond, "model": model_label(key), "change": d, "lo90": lo, "hi90": hi,
                                     "verdict": r[f"{head}_verdict"]})
                    arrow = dict(arrowstyle="-|>", color=color, lw=LW, mutation_scale=7, shrinkA=0, shrinkB=0)
                    if abs(d) > span:                                    # the estimate itself is off the scale: say so with the number
                        edge = -span if d < 0 else span
                        ax.annotate("", xy=(edge, y), xytext=(edge * 0.82, y), arrowprops=arrow)
                        ax.annotate(f"{d:+.3f}", xy=(edge * 0.78, y), ha="left" if d < 0 else "right", va="center", fontsize=6.5, color=INK)
                        continue
                    ax.plot([max(lo, -span), min(hi, span)], [y, y], color=color, lw=LW, zorder=3)
                    for end, edge in ((lo, -span), (hi, span)):          # an interval that runs off the scale ends in an arrowhead
                        if abs(end) > span:
                            ax.annotate("", xy=(edge, y), xytext=(edge * 0.93, y), arrowprops=arrow)
                    ax.plot([d], [y], "o", ms=MS + 0.6, mfc=color, mec=SURFACE, mew=RING, zorder=4)
            ax.set_xlim(-span, span)
            ax.set_xticks([-0.05, 0.0, 0.05])
            ax.set_xticklabels(["-0.05", "0", "+0.05"])
            ax.set_ylim(len(conds) - 0.5, -0.5)
            ax.set_yticks(range(len(conds)))
            ax.set_yticklabels([CONDITION_LABEL[c] for c in conds] if j == 0 else [""] * len(conds))
            ax.grid(False)
            titles(ax, SET_LABEL[setname], title)
            if i == len(sets) - 1:
                ax.set_xlabel("change from clean, with 90% interval")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    entries = [(key_patch(GRID, 0.8), "preset margin: within 1 point of clean")]
    if len(keys) > 1:
        entries = [(key_line(SIZE_COLOR[k[0]]), model_label(k)) for k in keys] + entries
    shared_legend(fig, entries, y=0.005)
    save(fig, out, "fig1_baseline", rows_csv)


# --------------------------------------------------------------------------------------
# Figure 2: stored
# --------------------------------------------------------------------------------------
STORED_LABEL = {"cls": "CLS", "fg_patches": "object\npatches", "background": "background\npatches"}


def fig_stored(runs: Dict, out: str):
    if not runs:
        return
    groups: List[str] = []
    for R in runs.values():
        groups += [g for g in R["stored"] if g not in groups]
    # One background column: the positions that are background for every cutout where a run has them
    # ('bg_common'), else each image's own background positions ('bg_patches').
    order = ["cls"] + sorted(g for g in groups if g.startswith("reg")) + ["fg_patches", "background"]
    groups = [g for g in order if g in groups or g == "background"]
    fig, axes = plt.subplots(len(runs), len(groups), figsize=(max(1.02 * len(groups) + 0.75, 5.0), 1.45 * len(runs) + 0.85), squeeze=False, sharey=True)
    rows_csv = []
    for i, (key, R) in enumerate(runs.items()):
        for j, g in enumerate(groups):
            ax = axes[i][j]
            if g == "background":
                g = "bg_common" if "bg_common" in R["stored"] else "bg_patches"
            if g not in R["stored"]:
                ax.set_axis_off()
                continue
            rows = R["stored"][g]
            xs = np.asarray(col(rows, "site"), float)
            width = 0.66 * (np.min(np.diff(xs)) if len(xs) > 1 else 1.0)
            fg, bg, inter = (np.asarray(col(rows, k)) for k in ("fg", "bg", "inter"))
            for bottom, h, color in ((0, fg, GREEN), (fg, bg, YELLOW), (fg + bg, inter, AXIS)):
                ax.bar(xs, h, width, bottom=bottom, color=color, ec=SURFACE, lw=0.4, zorder=2)
            ax.plot(xs, col(rows, "const_frac"), color=INK, lw=LW * 0.85, zorder=4, marker="o", ms=MS - 1.6, mfc=INK, mec=SURFACE, mew=0.6)
            for r in rows:
                rows_csv.append({"model": model_label(key), "token": g, "site": r["site"], "constant_share": r["const_frac"],
                                 "object_share": r["fg"], "scene_share": r["bg"], "interaction_share": r["inter"]})
            ax.set_ylim(0, 1.0)
            ax.set_xlim(xs[0] - 0.9, xs[-1] + 0.9)
            ax.set_xticks([xs[0], xs[len(xs) // 2], xs[-1]])
            if i == 0:
                ax.set_title(STORED_LABEL.get(groups[j], g.replace("reg", "register\n")), fontsize=8)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\nshare")
    fig.tight_layout(rect=(0, 0.19 / (0.45 * len(runs) + 0.55), 1, 1), w_pad=0.6)
    shared_legend(fig, [(key_patch(GREEN), "follows the animal"), (key_patch(YELLOW), "follows the scene"), (key_patch(AXIS), "neither"),
                        (key_line(INK, lw=LW * 0.85), "constant share of the whole token")], y=0.005)
    save(fig, out, "fig2_stored", rows_csv)


TOKEN_NAMES = {"cls": "CLS", "reg": "registers", "object": "object patches", "background": "background patches"}


def fig_probes(runs: Dict, out: str):
    if not runs:
        return
    tasks = [("species", "cat or dog", "balanced accuracy"), ("breed", "breed", "accuracy"), ("scene", "scene category", "accuracy")]
    fig, axes = plt.subplots(len(runs), len(tasks), figsize=(7.4, 1.75 * len(runs) + 1.0), squeeze=False, sharey=True)
    rows_csv = []
    for i, (key, R) in enumerate(runs.items()):
        for j, (task, title, sub) in enumerate(tasks):
            ax = axes[i][j]
            P = R["probes"][task]
            controls = [r for g in P for r in P[g] if "control" in r]
            sites = sorted({r["site"] for g in P for r in P[g]})
            if controls:                                                 # where the shuffled-label probes of every token landed
                lo = [min(r["control_min"] for r in controls if r["site"] == s) for s in sites]
                hi = [max(r["control_max"] for r in controls if r["site"] == s) for s in sites]
                ax.fill_between(sites, lo, hi, color=AXIS, alpha=0.5, lw=0, zorder=1)
            reference(ax, R["chance"][task], f"{R['chance'][task]:.2f}")
            drawn = {}
            for g, rows in P.items():
                if g == "bg_patches" and "bg_common" in P:               # the background line is the common positions where a run has them
                    continue
                role = "cls" if g == "cls" else "reg" if g.startswith("reg") else "object" if g == "fg_patches" else "background"
                thin = role == "reg"
                line(ax, col(rows, "site"), col(rows, "acc"), GROUP_COLOR[role], None if thin else col(rows, "lo90"), None if thin else col(rows, "hi90"),
                     lw=LW * (0.7 if thin else 1.0), marker=not thin, alpha=0.85 if thin else 1.0)
                drawn.setdefault(role, (col(rows, "site"), col(rows, "acc")))
                for r in rows:
                    rows_csv.append({"model": model_label(key), "label": task, "token": g, **{k: r[k] for k in r}})
            ax.set_ylim(0, 1.03)
            if i == 0:
                titles(ax, title, f"{sub}, unseen images")
                direct_labels(ax, drawn, GROUP_COLOR, TOKEN_NAMES)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\nprobe accuracy")
    fig.tight_layout(rect=(0, 0.22 / (0.55 * len(runs) + 0.45), 0.965, 1), w_pad=3.2)
    chance_key = plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (5, 3.5)))
    shared_legend(fig, [(key_line(BLUE), "CLS"), (key_line(ORANGE, lw=LW * 0.7, marker=False), "each register"), (key_line(GREEN), "object patches"),
                        (key_line(YELLOW), "background patches"), (key_patch(AXIS, 0.5), "shuffled-label controls"), (chance_key, "chance")], y=0.005)
    save(fig, out, "fig2_probes", rows_csv)


# --------------------------------------------------------------------------------------
# Figures 3 to 6: used
# --------------------------------------------------------------------------------------
MODE_LABEL = {"single": "swapped once, at this site", "clamp": "held at the donor's values from this site on"}


def legend_room(n_rows: int) -> float:
    """Share of the figure height kept free at the bottom for the legend."""
    return 0.24 / (0.55 * n_rows + 0.45)


def fig_used(runs: Dict, out: str):
    if not runs:
        return
    panels = [(swap, mode) for swap in SWAPS for mode in ("single", "clamp")]
    fig, axes = plt.subplots(len(runs), 4, figsize=(7.6, 1.75 * len(runs) + 1.15), squeeze=False, sharey=True)
    rows_csv = []
    for i, (key, R) in enumerate(runs.items()):
        for j, (swap, mode) in enumerate(panels):
            ax = axes[i][j]
            drawn = {}
            for g, role in series_of(R["used"], swap).items():
                rows = R["used"][swap][g][mode]
                sham = role == "reg_sham"
                line(ax, col(rows, "site"), col(rows, "tf"), GROUP_COLOR[role], col(rows, "lo90"), col(rows, "hi90"), marker=not sham,
                     lw=LW * (0.8 if sham else 1.0), zorder=2 if sham else 3)
                if not sham:
                    drawn[role] = (col(rows, "site"), col(rows, "tf"))
                for r in rows:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "mode": mode, "tokens": GROUP_LABEL[role], "site": r["site"],
                                     "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "off_axis": r["off"], "verdict": r["verdict"]})
            ax.set_ylim(-0.04, 1.04)
            if i == 0:
                titles(ax, SWAPS[swap], "swapped once, at this site" if mode == "single" else "held from this site on")
                direct_labels(ax, drawn, GROUP_COLOR, TOKEN_NAMES)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction")
    fig.tight_layout(rect=(0, legend_room(len(runs)) - 0.02, 1, 1))
    roles = ["cls", "reg", "object", "background", "reg_sham"]
    present = [r for r in roles if any(r in series_of(R["used"], s).values() for R in runs.values() for s in SWAPS)]
    shared_legend(fig, [(key_line(GROUP_COLOR[r], marker=r != "reg_sham"), GROUP_LABEL[r]) for r in present], y=0.045 / (0.55 * len(runs) + 0.45), ncol=3)
    save(fig, out, "fig3_used", rows_csv,
         note="When the animal differs, the background patches show identical pixels in both images. When the scene differs, the object patches do.")


def fig_registers(runs: Dict, out: str):
    runs = {k: R for k, R in runs.items() if "reg" in R["used"]["swap_object"]}
    if not runs:
        return
    # Two zoomed panels on one scale, a gap that holds the names of the two preset bounds, then two more panels.
    fig = plt.figure(figsize=(7.6, 1.75 * len(runs) + 1.0))
    gs = fig.add_gridspec(len(runs), 6, width_ratios=[1, 1, 0.62, 1, 0.14, 1], wspace=0.2, hspace=0.5,
                          left=0.095, right=0.985, top=1 - 0.42 / (1.75 * len(runs) + 1.0), bottom=legend_room(len(runs)) + 0.055)
    rows_csv = []
    kind = {"swap_object": GREEN, "swap_scene": YELLOW}
    for i, (key, R) in enumerate(runs.items()):
        a0 = fig.add_subplot(gs[i, 0])
        ax_zoom = [a0, fig.add_subplot(gs[i, 1], sharey=a0)]
        ax_diff, ax_ctrl = fig.add_subplot(gs[i, 3]), fig.add_subplot(gs[i, 5])
        top = 0.0
        for ax, swap in zip(ax_zoom, SWAPS):
            reg, sham = R["used"][swap]["reg"]["clamp"], R["used"][swap]["reg_sham"]["clamp"]
            line(ax, col(sham, "site"), col(sham, "tf"), INK2, col(sham, "lo90"), col(sham, "hi90"), marker=False, lw=LW * 0.8, zorder=2)
            line(ax, col(reg, "site"), col(reg, "tf"), ORANGE, col(reg, "lo90"), col(reg, "hi90"))
            top = max(top, max(col(reg, "hi90") + col(sham, "hi90")))
            for name, rows in (("registers", reg), ("sham", sham)):
                for r in rows:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "series": name, "site": r["site"], "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"]})
            if i == 0:
                titles(ax, SWAPS[swap], "held from this site on")
        a0.set_ylim(-0.02, max(0.08, top * 1.12))
        plt.setp(ax_zoom[1].get_yticklabels(), visible=False)
        for ax in ax_zoom:
            reference(ax, 0.05, "used:\nbeyond 0.05" if ax is ax_zoom[1] else None)
            reference(ax, 0.02, "negligible:\nwithin 0.02" if ax is ax_zoom[1] else None)
        ax_diff.axhline(0, color=AXIS, lw=0.6, zorder=1)
        for swap in SWAPS:
            reg = R["used"][swap]["reg"]["clamp"]
            if has(reg, "tf_minus_sham"):
                line(ax_diff, col(reg, "site"), col(reg, "tf_minus_sham"), kind[swap], col(reg, "minus_sham_lo90"), col(reg, "minus_sham_hi90"))
                for r in reg:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "series": "registers minus sham", "site": r["site"],
                                     "tf": r["tf_minus_sham"], "lo90": r["minus_sham_lo90"], "hi90": r["minus_sham_hi90"]})
            else:                                                        # older results hold the two curves, not their paired difference
                sham = R["used"][swap]["reg_sham"]["clamp"]
                diff = [a - b for a, b in zip(col(reg, "tf"), col(sham, "tf"))]
                line(ax_diff, col(reg, "site"), diff, kind[swap])
                for r, d in zip(reg, diff):
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "series": "registers minus sham (no interval)", "site": r["site"], "tf": d})
        lo_d, hi_d = ax_diff.get_ylim()                                  # never zoom in on noise: show at least -0.005 to 0.02
        ax_diff.set_ylim(min(lo_d, -0.005), max(hi_d, 0.02))
        for swap in SWAPS:
            reg = R["used"][swap]["reg"]["clamp"]
            line(ax_ctrl, col(reg, "site"), col(reg, "tf_final_registers"), kind[swap])
            for r in reg:
                rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "series": "final registers (control)", "site": r["site"], "tf": r["tf_final_registers"]})
        ax_ctrl.set_ylim(-0.04, 1.04)
        if i == 0:
            titles(ax_diff, "registers minus sham", "the donor's own content")
            titles(ax_ctrl, "control", "final registers moved")
        if i == len(runs) - 1:
            for ax in ax_zoom + [ax_diff, ax_ctrl]:
                ax.set_xlabel("site (depth)")
        a0.set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction")
    shared_legend(fig, [(key_line(ORANGE), "registers from the donor"), (key_line(INK2, lw=LW * 0.8, marker=False), "registers of an unrelated image (sham)"),
                        (key_line(GREEN), "animal differs"), (key_line(YELLOW), "scene differs")], y=0.005, ncol=4)
    save(fig, out, "fig4_registers", rows_csv)


def fig_lazy(runs: Dict, out: str):
    sizes = [s for s in SIZE_ORDER if any(k[0] == s for k in runs)]
    if not sizes:
        return
    panels = [("swap_object", "pix_same", "background patches with identical pixels"),
              ("swap_scene", "pix_same", "object patches with identical pixels")]
    width = 2.15 * len(sizes) + 1.75
    fig, axes = plt.subplots(len(panels), len(sizes), figsize=(width, 1.8 * len(panels) + 1.05), squeeze=False)
    rows_csv = []
    variant = {True: (ORANGE, "model with registers"), False: (BLUE, "model without registers")}
    for i, (swap, g, what) in enumerate(panels):
        top = 0.0
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            for reg in (False, True):
                R = runs.get((size, reg))
                if R is None:
                    continue
                rows = R["used"][swap][g]["clamp"]
                line(ax, col(rows, "site"), col(rows, "tf"), variant[reg][0], col(rows, "lo90"), col(rows, "hi90"))
                top = max(top, max(col(rows, "hi90")))
                for r in rows:
                    rows_csv.append({"model": model_label((size, reg)), "pair": SWAPS[swap], "tokens": what, "mode": "clamp", "site": r["site"],
                                     "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "verdict": r["verdict"]})
            titles(ax, f"ViT-{size}/14: {SWAPS[swap]}", what)
            if i == len(panels) - 1:
                ax.set_xlabel("site (depth): held from here on")
        for j in range(len(sizes)):
            last = j == len(sizes) - 1
            axes[i][j].set_ylim(-0.02, max(0.08, top * 1.15))
            reference(axes[i][j], 0.05, "used:\nbeyond 0.05" if last else None)
            reference(axes[i][j], 0.02, "negligible:\nwithin 0.02" if last else None)
        axes[i][0].set_ylabel("transmitted fraction")
    fig.tight_layout(rect=(0, 0.1, 1 - 0.85 / width, 1), h_pad=1.6)
    present = [reg for reg in (True, False) if any((size, reg) in runs for size in sizes)]
    shared_legend(fig, [(key_line(variant[reg][0]), variant[reg][1]) for reg in present], y=0.005)
    save(fig, out, "fig5_lazy", rows_csv)


def fig_heads(runs: Dict, out: str):
    panels = [("swap_object", "tf_species", "animal differs", "read-out: cat/dog log-odds"), ("swap_object", "tf_breed", "animal differs", "read-out: breed logits"),
              ("swap_scene", "tf_scene", "scene differs", "read-out: scene logits")]
    runs = {k: R for k, R in runs.items() if any(has(R["used"][s]["cls"]["clamp"], f) for s, f, _, _ in panels)}
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), len(panels), figsize=(7.2, 1.75 * len(runs) + 1.15), squeeze=False, sharey=True)
    rows_csv = []
    for i, (key, R) in enumerate(runs.items()):
        for j, (swap, field, title, sub) in enumerate(panels):
            ax = axes[i][j]
            drawn = {}
            for g, role in series_of(R["used"], swap).items():
                rows = R["used"][swap][g]["clamp"]
                if not has(rows, field):
                    continue
                sham = role == "reg_sham"
                line(ax, col(rows, "site"), col(rows, field), GROUP_COLOR[role], col(rows, field + "_lo90"), col(rows, field + "_hi90"), marker=not sham,
                     lw=LW * (0.8 if sham else 1.0), zorder=2 if sham else 3)
                if not sham:
                    drawn[role] = (col(rows, "site"), col(rows, field))
                for r in rows:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "read_out": sub.split(": ")[1], "tokens": GROUP_LABEL[role], "site": r["site"],
                                     "tf": r[field], "lo90": r[field + "_lo90"], "hi90": r[field + "_hi90"]})
            if not drawn:
                ax.text(0.5, 0.5, "no such head in this run", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=7)
            ax.set_ylim(-0.1, 1.15)
            if i == 0:
                titles(ax, title, sub)
                if drawn:
                    direct_labels(ax, drawn, GROUP_COLOR, TOKEN_NAMES)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth): held from here on")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction\nof the logits")
    fig.tight_layout(rect=(0, legend_room(len(runs)), 1, 1))
    roles = ["cls", "reg", "object", "background", "reg_sham"]
    present = [r for r in roles if any(r in series_of(R["used"], s).values() for R in runs.values() for s in SWAPS)]
    shared_legend(fig, [(key_line(GROUP_COLOR[r], marker=r != "reg_sham"), GROUP_LABEL[r]) for r in present], y=0.005, ncol=3)
    save(fig, out, "fig6_heads", rows_csv)


def table_used(runs: Dict, out: str):
    """The headline numbers: each token group held at the donor's values from the first site on."""
    if not runs:
        return
    rows = []
    for key, R in runs.items():
        for swap in SWAPS:
            for g, role in series_of(R["used"], swap).items():
                clamp, single = R["used"][swap][g]["clamp"], R["used"][swap][g]["single"]
                first = clamp[0]
                inner = [r for r in single if r is not single[-1]] or single          # the last site is the output itself
                peak = max(inner, key=lambda r: r["tf"])
                row = {"model": model_label(key), "pair": SWAPS[swap], "tokens": GROUP_LABEL[role], "held_from_site": first["site"],
                       "tf": first["tf"], "lo90": first["lo90"], "hi90": first["hi90"], "verdict": first["verdict"], "off_axis": first["off"],
                       "largest_single_site_tf": peak["tf"], "at_site": peak["site"]}
                for k in ("tf_minus_sham", "minus_sham_lo90", "minus_sham_hi90", "tf_final_registers", "tf_species", "tf_breed", "tf_scene",
                          "breed_as_donor", "scene_as_donor"):
                    if k in first:
                        row[k] = first[k]
                rows.append(row)
    write_csv(os.path.join(out, "table_used.csv"), rows)
    lines = []
    for model in dict.fromkeys(r["model"] for r in rows):
        lines += [f"**{model}** (each token group held at the donor's values from the first site on)", "",
                  "| Pair | Tokens | Transmitted fraction [90% interval] | Verdict | Largest single-site value (site) | Minus sham [90% interval] |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in (r for r in rows if r["model"] == model):
            minus = f"{r['tf_minus_sham']:+.3f} [{r['minus_sham_lo90']:+.3f}, {r['minus_sham_hi90']:+.3f}]" if "tf_minus_sham" in r else ""
            lines.append(f"| {r['pair']} | {r['tokens']} | {r['tf']:.3f} [{r['lo90']:.3f}, {r['hi90']:.3f}] | {r['verdict']} | "
                         f"{r['largest_single_site_tf']:.3f} ({r['at_site']}) | {minus} |")
        lines.append("")
    with open(os.path.join(out, "table_used.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.join(out, 'table_used.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders, or folders that contain run folders")
    ap.add_argument("--skip", nargs="*", default=[], help="leave out folders whose path contains one of these words")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = find_runs(args.runs, args.skip)
    for kind, found in runs.items():
        print(f"{kind}: " + (", ".join(f"{model_label(k)} ({R['_folder']})" for k, R in found.items()) or "none"))
    # A pilot run that was cut off keeps the parts it finished; each figure takes the runs that hold what it needs.
    stored = {k: R for k, R in runs["pilot"].items() if "stored" in R}
    swept = {k: R for k, R in runs["pilot"].items() if all(s in R.get("used", {}) for s in SWAPS)}
    for k, R in runs["pilot"].items():
        if R.get("finished", "all") != "all":
            print(f"note: the pilot run for {model_label(k)} is incomplete (finished: {R['finished']})")
    table_baseline(runs["baseline"], args.out)
    fig_baseline(runs["baseline"], args.out)
    fig_stored(stored, args.out)
    fig_probes(runs["probes"], args.out)
    fig_used(swept, args.out)
    fig_registers(swept, args.out)
    fig_lazy(swept, args.out)
    fig_heads(swept, args.out)
    table_used(swept, args.out)


if __name__ == "__main__":
    main()
