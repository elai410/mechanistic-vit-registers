"""Figures and tables for the paper, drawn from the saved results of the runs.

    python figures.py runs/screened --out figures                  # every run found under runs/screened
    python figures.py runs/pilot_S_reg runs/baseline_S_reg --out figures
    python figures.py runs/screened --out figures --format pdf --width 6.75

Each folder is searched for the results files of pilot.py, baseline.py, probes.py, mechanism.py and dense.py.
Folders named routecheck... repeat a run on the other route and are left out. Folders named
control_... hold the control runs of cluster/controls_cell.py. Nothing is recomputed: every
number drawn here was printed by the run that made it, except in main_depth, which draws a
table written by interpret.py (looked for in <folder>/analysis, then in analysis_out).
A figure is skipped when no run holds what it needs.

Figures for the main text, 5.5 in wide (--width), smallest type 7 pt:
    main_design            a drawing of the design: the two kinds of pair, the swap, the transmitted fraction
    main_design_photos     the same with four stimuli in panel a (only with --design-photos; the stimuli are not in this repository)
    main_baseline          accuracy under each replacement of the registers, as change from clean
    main_registers         what the registers pass on: the paired image, an unrelated one, a matched one
    main_two_kinds         each register: its constant share, the scene it passes on, the breed read from it
    main_depth             by block: attention of CLS on the registers, what it reads, what the output owes to it
    main_patches           patches with identical pixels: what is stored in them and what they pass on
    main_remove_replace    breed accuracy when the register part of CLS's attention is removed or replaced
    main_controls          the register result at three sizes of the animal (needs the control runs)
    main_summary           one row for a short report: each register alone against its constant share and against a
                           breed probe on it, and the register swap read on the class token and on the patch outputs

Figures with every depth and every model, a page each (7.2 to 7.9 in wide):
    detail_stored          what each token holds: constant share, object and scene shares
    detail_probes          what can be read from each token: probe accuracy by depth
    detail_used            what the output uses: transmitted fraction for every token group
    detail_registers       registers against the sham, their difference, and the final-register control
    detail_lazy            patches with identical pixels, with and without registers
    detail_heads           the same swaps read through the linear heads

Tables:
    table_registers.tex / .csv      the register result in numbers: paired image, sham and their difference, per model and kind of pair
    table_matched.tex / .csv        the matched image against the paired image and the sham (needs the control runs)
    table_preset_tests.tex / .csv   the tests that were fixed in advance: the largest fraction over the sites tokens are held from
    table_baseline.md / .csv        the baseline: accuracy under each replacement, per model
    table_used.md / .csv            each token group held at the donor's values from the first site on
The .tex files are booktabs tabulars without caption, for \\input in a LaTeX paper.

Next to every figure a .csv holds the values it shows.

Colors mean the same thing in every figure. Token groups: CLS blue, registers orange, object
patches green, background patches yellow, the sham and other references gray. Kind of
information: object green, scene yellow. Model with registers orange, without blue. Model
size: one blue, light to dark. Every color comes with a mark of its own shape.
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
import matplotlib.ticker as mticker
import numpy as np

from tex import write_tex

# ---- one visual system for every figure -------------------------------------------------
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GROUP_COLOR = {"cls": BLUE, "reg": ORANGE, "object": GREEN, "background": YELLOW, "reg_sham": INK2}
GROUP_LABEL = {"cls": "CLS", "reg": "registers", "object": "object patches", "background": "background patches",
               "reg_sham": "registers of an unrelated image (sham)"}
SIZE_COLOR = {"S": "#4c94e6", "B": "#1f66c2", "L": "#0b3a7a", "g": "#061f45"}       # one hue, light to dark; the lightest still reads on white
SIZE_MARK = {"S": "o", "B": "s", "L": "D", "g": "^"}                                 # and one mark per size, so that color is never the only cue
GROUP_MARK = {"cls": "o", "reg": "s", "object": "^", "background": "D", "reg_sham": None}
SIZE_ORDER = ["S", "B", "L", "g"]
LW, MS, RING = 1.5, 4.2, 0.8                                                         # line width, marker size and its surface ring, in points
SWAPS = {"swap_object": "animal differs", "swap_scene": "scene differs"}
W = 5.5                    # width of the main-text figures in inches: the text block of a one-column paper (--width changes it)
SMALL = 7.0                # the smallest type in points
FMT = "png"                # file format of the figures (--format changes it)
STANDARD_BOX = 0.62        # side of the animal's box as a share of the image side, in every main run
NEARLY_CONSTANT = 0.85     # a register whose constant share, one recorded site before the output, is above this is drawn as nearly constant
# In a pair that differs in the animal, the patches that differ are the object's and the patches
# that are identical show background. In a pair that differs in the scene it is the other way round.
PATCH_ROLE = {"swap_object": {"pix_diff": "object", "pix_same": "background"},
              "swap_scene": {"pix_same": "object", "pix_diff": "background"}}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": SMALL,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "pdf.fonttype": 42, "ps.fonttype": 42,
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


def training_note(keys) -> str:
    """One line on how the checkpoints were trained, for a figure that shows ViT-g beside the smaller models.

    The released DINOv2 ViT-S, ViT-B and ViT-L checkpoints are distilled from the ViT-g; the ViT-g is the one
    trained from scratch (model card of facebookresearch/dinov2).
    """
    sizes = [k[0] for k in keys]
    small = [s for s in sizes if s != "g"]
    if "g" not in sizes or not small:
        return ""
    listed = "ViT-" + small[0] if len(small) == 1 else ", ".join("ViT-" + s for s in small[:-1]) + " and ViT-" + small[-1]
    return f"ViT-g is trained from scratch. {listed} {'is a distilled model' if len(small) == 1 else 'are distilled models'}."


def matched_run(key: Tuple[str, bool], run: Dict, controls: Dict) -> Optional[Dict]:
    """The run that measured the matched register source for this model: the control run at the standard
    size of the animal where there is one, else the main run itself if it already holds the measurement."""
    for R in (controls.get((key[0], STANDARD_BOX)), run):
        if R and all("reg_matched" in R.get("used_extras", {}).get(s, {}) for s in SWAPS):
            return R
    return None


def find_runs(paths: Sequence[str], skip: Sequence[str]) -> Dict[str, Dict[Tuple, Dict]]:
    """{'pilot' | 'baseline' | 'probes' | 'mechanism' | 'dense': {(size, registers): results}, 'control': {(size, box): results}}."""
    kinds = {"pilot_results.json": "pilot", "baseline_results.json": "baseline", "probes_results.json": "probes",
             "mechanism_results.json": "mechanism", "dense_results.json": "dense"}
    found: Dict[str, Dict[Tuple, Dict]] = {k: {} for k in list(kinds.values()) + ["control"]}
    where: Dict[Tuple, str] = {}
    for root in paths:
        for folder, _, files in sorted(os.walk(root)):
            base = os.path.basename(os.path.normpath(folder))
            if any(s in folder for s in skip) or base.startswith("routecheck"):
                continue
            for fname, kind in kinds.items():
                if fname in files:
                    with open(os.path.join(folder, fname)) as fh:
                        R = json.load(fh)
                    if R.get("args", {}).get("synthetic"):
                        print(f"note: {folder} is a smoke test on synthetic images")
                    key = model_tag(R["args"]["model"])
                    R["_folder"] = folder
                    if kind == "pilot" and base.startswith("control"):           # a control run: the pilot again, at one size of the animal
                        kind, key = "control", (key[0], round(float(R["args"].get("box_frac", STANDARD_BOX)), 2))
                    if key in found[kind]:
                        raise SystemExit(f"two {kind} runs for {key}: {where[(kind, key)]} and {folder}. "
                                         f"Name the folders you want, or leave one out with --skip.")
                    found[kind][key] = R
                    where[(kind, key)] = folder
    order = lambda kind: (lambda kv: (SIZE_ORDER.index(kv[0][0]), kv[0][1])) if kind == "control" else (lambda kv: sort_key(kv[0]))
    return {kind: dict(sorted(runs.items(), key=order(kind))) for kind, runs in found.items()}


def find_analysis(paths: Sequence[str], given: Optional[str]) -> Optional[str]:
    """The folder that holds the tables of interpret.py, or None."""
    for folder in ([given] if given else []) + [os.path.join(p, "analysis") for p in paths] + ["analysis_out"]:
        if os.path.exists(os.path.join(folder, "reads_by_depth.csv")):
            return folder
    return None


def read_table(folder: str, name: str) -> List[Dict[str, str]]:
    path = os.path.join(folder, name + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------------------
def line(ax, xs, ys, color, lo=None, hi=None, label=None, lw=LW, marker=True, alpha=1.0, zorder=3):
    """A series: 2 px line, markers ringed in the surface color, interval as a light wash."""
    if lo is not None and hi is not None:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=zorder - 1)
    ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, label=label, zorder=zorder,
            marker=("o" if marker is True else marker or None), ms=MS, mfc=color, mec=SURFACE, mew=RING)


def reference(ax, y, text=None, inside=False):
    """A threshold: dashed, in the secondary ink. Its name goes at its right end.

    By default the name sits just outside the plot, where it cannot cover data (leave room
    there). With inside=True it sits on the line, for plots whose right edge is empty.
    """
    ax.axhline(y, color=INK2, lw=1.0, ls=(0, (5, 3.5)), zorder=1.5)
    if text and inside:
        ax.annotate(text, xy=(0.995, y), xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=SMALL, color=INK2, path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    elif text:
        note = ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                           ha="left", va="center", fontsize=SMALL, color=INK2, annotation_clip=False)
        note.set_in_layout(False)                                        # the caller leaves room for it


def titles(ax, main: str, sub: Optional[str] = None):
    """A panel title in the primary ink, with an optional second line in the secondary ink."""
    ax.set_title(main, pad=15 if sub else 5)
    if sub:
        note = ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points", ha="left", va="bottom",
                           fontsize=SMALL, color=INK2, annotation_clip=False)
        note.set_in_layout(False)                                        # a long second line must not squeeze the plot


def shared_legend(fig, handles_labels: Sequence[Tuple[object, str]], y: float = 0.0, ncol: Optional[int] = None):
    handles, labels = zip(*handles_labels)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels), frameon=False,
               handlelength=1.6, columnspacing=1.6, handletextpad=0.5)


def key_line(color, lw=LW, ls="-", marker=True):
    return plt.Line2D([], [], color=color, lw=lw, ls=ls, marker=("o" if marker is True else marker or None), ms=MS, mfc=color, mec=SURFACE, mew=RING)


def key_patch(color, alpha=1.0):
    return plt.Rectangle((0, 0), 1, 1, fc=color, ec="none", alpha=alpha)


BOUNDS_KEY = "preset bounds: negligible below 0.02, used above 0.05"


def bounds_key():
    return plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (5, 3.5)))


def key_mark(color, mark="o", filled=True, lw=LW):
    return plt.Line2D([], [], color=color, lw=lw, marker=mark, ms=MS + 1.0, mfc=color if filled else SURFACE, mec=SURFACE if filled else color,
                      mew=RING if filled else 1.1)


def canvas(height: float):
    """A figure W wide, and a function that places axes on it.

    Layouts are written in inches for a figure 5.5 in wide; another W scales them. Type keeps
    its size in points, so a wider figure only gains room.
    """
    k = W / 5.5
    fig = plt.figure(figsize=(W, height * k))

    def place(left: float, bottom: float, wide: float, tall: float):
        fw, fh = fig.get_size_inches()
        return fig.add_axes([left * k / fw, bottom * k / fh, wide * k / fw, tall * k / fh])

    return fig, place


def estimate(ax, at: float, value: float, lo: Optional[float], hi: Optional[float], color: str, mark: str = "o", filled: bool = True,
             upright: bool = True, zorder: float = 3):
    """One estimate: its interval as a line and its value as a mark, filled or open."""
    if lo is not None and hi is not None:
        ax.plot(*(([at, at], [lo, hi]) if upright else ([lo, hi], [at, at])), color=color, lw=LW, solid_capstyle="butt", zorder=zorder)
    ax.plot(*(([at], [value]) if upright else ([value], [at])), marker=mark, ms=MS + 1.0, ls="none", zorder=zorder + 1,
            mfc=color if filled else SURFACE, mec=SURFACE if filled else color, mew=RING if filled else 1.1)


def left_legend(fig, handles, labels, left: float, title: Optional[str] = None, ncol: int = 1, note: Optional[str] = None):
    """A key at the lower left of the figure, starting `left` inches (at W = 5.5) from its edge, with an optional line of small print under it."""
    inch = (W / 5.5) / fig.get_size_inches()[1]
    lines = note.count("\n") + 1 if note else 0                          # each further line of small print lifts the key by 0.14 in
    if note:
        fig.text(left / 5.5, 0.05 * inch, note, ha="left", va="bottom", fontsize=SMALL, color=INK2, linespacing=1.35)
    leg = fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left / 5.5, (0.22 + 0.14 * (lines - 1) if note else 0.05) * inch), ncol=ncol, frameon=False, title=title,
                     title_fontsize=SMALL, handlelength=1.6, columnspacing=1.6, handletextpad=0.5, borderaxespad=0, borderpad=0)
    leg._legend_box.align = "left"
    return leg


def save(fig, out: str, name: str, rows: List[Dict], note: Optional[str] = None):
    if note:
        fig.text(0.5, 0.004, note, ha="center", va="bottom", fontsize=SMALL, color=INK2)
    path = os.path.join(out, f"{name}.{FMT}")
    fig.savefig(path, dpi=300)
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
    write_csv(os.path.join(out, "table_baseline.csv"), rows)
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
    with open(os.path.join(out, "table_baseline.md"), "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.join(out, 'table_baseline.md')}")


SHORT_CONDITION = {"zero_reg": "zeros", "mean_reg": "their mean", "noise_reg": "noise", "other_reg": "another photo's registers",
                   "mean_cls": "CLS at its mean (reference)", "other_patch": "another photo's patches (control)"}
MINUS = "−"


def fig_baseline(runs: Dict, out: str):
    runs = {k: R for k, R in runs.items() if k[1]}                       # the replacements only exist with registers
    sets = [s for s in ("natural", "composites") if any("conditions" in R["results"].get(s, {}) for R in runs.values())]
    if not runs or not sets:
        return
    conds = ["zero_reg", "mean_reg", "noise_reg", "other_reg", "mean_cls", "other_patch"]
    conds = [c for c in conds if any(c in R["results"][s].get("conditions", {}) for R in runs.values() for s in sets if s in R["results"])]
    heads = [("species", "cat or dog", "balanced accuracy"), ("breed", "breed", "accuracy")]
    span = 0.06                                                          # the axis shows changes within 6 points
    keys = list(runs)
    tall = len(conds) * (0.15 + 0.055 * len(keys))                       # height of one panel, inches
    top, gap, bottom, left, right, mid = 0.42, 0.56, 0.98, 1.82, 0.10, 0.16
    fig, place = canvas(top + len(sets) * tall + (len(sets) - 1) * gap + bottom)
    wide = (5.5 - left - right - mid) / 2
    rows_csv = []
    for i, setname in enumerate(sets):
        n = next(R["results"][setname]["n_images"] for R in runs.values() if "conditions" in R["results"].get(setname, {}))
        for j, (head, title, metric) in enumerate(heads):
            ax = place(left + j * (wide + mid), bottom + (len(sets) - 1 - i) * (tall + gap), wide, tall)
            ax.axvspan(-0.01, 0.01, color=GRID, alpha=0.8, lw=0, zorder=0)
            ax.axvline(0, color=AXIS, lw=0.6, zorder=1)
            beyond: Dict[Tuple[int, float], List[Tuple[float, float]]] = {}
            for ci, cond in enumerate(conds):
                for ki, key in enumerate(keys):
                    r = runs[key]["results"].get(setname, {}).get("conditions", {}).get(cond)
                    if r is None or f"{head}_diff" not in r:
                        continue
                    y = ci + (ki - (len(keys) - 1) / 2) * 0.7 / max(len(keys), 1)
                    d, lo, hi = r[f"{head}_diff"], r[f"{head}_lo90"], r[f"{head}_hi90"]
                    color = SIZE_COLOR[key[0]]
                    rows_csv.append({"set": setname, "n_images": n, "head": head, "condition": cond, "model": model_label(key), "change": d,
                                     "lo90": lo, "hi90": hi, "verdict": r[f"{head}_verdict"]})
                    arrow = dict(arrowstyle="-|>", color=color, lw=LW, mutation_scale=7, shrinkA=0, shrinkB=0)
                    if abs(d) > span:                                    # the estimate itself is off the scale: an arrow, and its value beside it
                        edge = -span if d < 0 else span
                        ax.annotate("", xy=(edge, y), xytext=(edge * 0.80, y), arrowprops=arrow)
                        beyond.setdefault((ci, edge), []).append((y, d))
                        continue
                    ax.plot([max(lo, -span), min(hi, span)], [y, y], color=color, lw=LW, zorder=3)
                    for end, edge in ((lo, -span), (hi, span)):          # an interval that runs off the scale ends in an arrowhead
                        if abs(end) > span:
                            ax.annotate("", xy=(edge, y), xytext=(edge * 0.93, y), arrowprops=arrow)
                    ax.plot([d], [y], SIZE_MARK[key[0]], ms=MS + 0.4, mfc=color, mec=SURFACE, mew=RING, zorder=4)
            for (ci, edge), items in beyond.items():                     # one line of values per condition, in the order of the models
                ax.annotate(" / ".join(f"{d:+.2f}".replace("-", MINUS) for _, d in items), xy=(edge * 0.76, float(np.mean([y for y, _ in items]))),
                            ha="left" if edge < 0 else "right", va="center", fontsize=SMALL, color=INK, zorder=6,
                            path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
            ax.set_xlim(-span, span)
            ax.set_xticks([-0.05, 0.0, 0.05])
            ax.set_xticklabels([MINUS + "0.05", "0", "+0.05"])
            ax.set_ylim(len(conds) - 0.5, -0.5)
            ax.set_yticks(range(len(conds)))
            ax.set_yticklabels([SHORT_CONDITION[c] for c in conds] if j == 0 else [""] * len(conds))
            ax.grid(False)
            titles(ax, f"{SET_LABEL[setname]}: {title}", f"{metric}, {n:,} images")
    fig.text((left + wide + mid / 2) / 5.5, 0.64 * (W / 5.5) / fig.get_size_inches()[1], "change in accuracy from clean, with 90% interval",
             ha="center", va="center", fontsize=8, color=INK2)
    names = " / ".join(k[0] for k in keys)
    inch = (W / 5.5) / fig.get_size_inches()[1]                          # two rows, so that any number of models fits the width
    shared_legend(fig, [(key_mark(SIZE_COLOR[k[0]], SIZE_MARK[k[0]]), f"ViT-{k[0]}/14") for k in keys], y=0.24 * inch)
    shared_legend(fig, [(key_patch(GRID, 0.8), "preset margin: within 1 point of clean"),
                        (plt.Line2D([], [], color=INK2, lw=LW, marker="<", ms=4.5, mfc=INK2, mec=INK2), f"off the scale, with its value ({names})")], y=0.03 * inch)
    save(fig, out, "main_baseline", rows_csv)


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
            pad = max(0.9, 0.5 * width + 0.25)                           # room for the first and the last bar when sites are several blocks apart
            ax.set_xlim(xs[0] - pad, xs[-1] + pad)
            ax.set_xticks([xs[0], xs[len(xs) // 2], xs[-1]])
            if i == 0:
                ax.set_title(STORED_LABEL.get(groups[j], g.replace("reg", "register\n")), fontsize=8)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\nshare")
    fig.tight_layout(rect=(0, 0.19 / (0.45 * len(runs) + 0.55), 1, 1), w_pad=0.6)
    shared_legend(fig, [(key_patch(GREEN), "follows the animal"), (key_patch(YELLOW), "follows the scene"), (key_patch(AXIS), "neither"),
                        (key_line(INK, lw=LW * 0.85), "constant share of the whole token")], y=0.005)
    save(fig, out, "detail_stored", rows_csv)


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
            for g, rows in P.items():
                if g == "bg_patches" and "bg_common" in P:               # the background line is the common positions where a run has them
                    continue
                role = "cls" if g == "cls" else "reg" if g.startswith("reg") else "object" if g == "fg_patches" else "background"
                thin = role == "reg"
                line(ax, col(rows, "site"), col(rows, "acc"), GROUP_COLOR[role], None if thin else col(rows, "lo90"), None if thin else col(rows, "hi90"),
                     lw=LW * (0.7 if thin else 1.0), marker=None if thin else GROUP_MARK[role], alpha=0.85 if thin else 1.0)
                for r in rows:
                    rows_csv.append({"model": model_label(key), "label": task, "token": g, **{k: r[k] for k in r}})
            ax.set_ylim(0, 1.03)
            if i == 0:
                titles(ax, title, f"{sub}, unseen images")
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\nprobe accuracy")
    fig.tight_layout(rect=(0, 0.22 / (0.55 * len(runs) + 0.45), 0.965, 1), w_pad=3.2)
    chance_key = plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (5, 3.5)))
    shared_legend(fig, [(key_line(BLUE, marker=GROUP_MARK["cls"]), "CLS"), (key_line(ORANGE, lw=LW * 0.7, marker=False), "each register"),
                        (key_line(GREEN, marker=GROUP_MARK["object"]), "object patches"), (key_line(YELLOW, marker=GROUP_MARK["background"]), "background patches"), (key_patch(AXIS, 0.5), "shuffled-label controls"), (chance_key, "chance")], y=0.005)
    save(fig, out, "detail_probes", rows_csv)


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
            for g, role in series_of(R["used"], swap).items():
                rows = R["used"][swap][g][mode]
                sham = role == "reg_sham"
                line(ax, col(rows, "site"), col(rows, "tf"), GROUP_COLOR[role], col(rows, "lo90"), col(rows, "hi90"), marker=GROUP_MARK[role],
                     lw=LW * (0.8 if sham else 1.0), zorder=2 if sham else 3)
                for r in rows:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "mode": mode, "tokens": GROUP_LABEL[role], "site": r["site"],
                                     "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "off_axis": r["off"], "verdict": r["verdict"]})
            ax.set_ylim(-0.04, 1.04)
            if i == 0:
                titles(ax, SWAPS[swap], "swapped once, at this site" if mode == "single" else "held from this site on")
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth)")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction")
    fig.tight_layout(rect=(0, legend_room(len(runs)) - 0.02, 1, 1))
    roles = ["cls", "reg", "object", "background", "reg_sham"]
    present = [r for r in roles if any(r in series_of(R["used"], s).values() for R in runs.values() for s in SWAPS)]
    shared_legend(fig, [(key_line(GROUP_COLOR[r], marker=GROUP_MARK[r]), GROUP_LABEL[r]) for r in present], y=0.045 / (0.55 * len(runs) + 0.45), ncol=3)
    save(fig, out, "detail_used", rows_csv,
         note="When the animal differs, the background patches show identical pixels in both images. When the scene differs, the object patches do.")


def fig_registers(runs: Dict, out: str):
    runs = {k: R for k, R in runs.items() if "reg" in R["used"]["swap_object"]}
    if not runs:
        return
    # Two zoomed panels on one scale, a gap that holds the names of the two preset bounds, then two more panels.
    fig = plt.figure(figsize=(7.6, 1.75 * len(runs) + 1.0))
    gs = fig.add_gridspec(len(runs), 6, width_ratios=[1, 1, 0.62, 1, 0.14, 1], wspace=0.2, hspace=0.5,
                          left=0.095, right=0.985, top=1 - 0.42 / (1.75 * len(runs) + 1.0), bottom=legend_room(len(runs)) + 0.075)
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
            reference(ax, 0.05, "0.05" if ax is ax_zoom[1] else None)
            reference(ax, 0.02, "0.02" if ax is ax_zoom[1] else None)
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
            titles(ax_diff, "registers minus sham", "donor-specific lower bound")
            titles(ax_ctrl, "control", "final registers moved")
        if i == len(runs) - 1:
            for ax in ax_zoom + [ax_diff, ax_ctrl]:
                ax.set_xlabel("site (depth)")
        a0.set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction")
    shared_legend(fig, [(key_line(ORANGE), "registers from the donor"), (key_line(INK2, lw=LW * 0.8, marker=False), "registers of an unrelated image (sham)"),
                        (key_line(GREEN), "animal differs"), (key_line(YELLOW), "scene differs"), (bounds_key(), BOUNDS_KEY)], y=0.005, ncol=3)
    save(fig, out, "detail_registers", rows_csv)


def fig_lazy(runs: Dict, out: str):
    sizes = [s for s in SIZE_ORDER if any(k[0] == s for k in runs)]
    if not sizes:
        return
    panels = [("swap_object", "pix_same", "background patches with identical pixels"),
              ("swap_scene", "pix_same", "object patches with identical pixels")]
    width = 2.15 * len(sizes) + 1.1
    fig, axes = plt.subplots(len(panels), len(sizes), figsize=(width, 1.8 * len(panels) + 1.05), squeeze=False)
    rows_csv = []
    variant = {True: (ORANGE, "model with registers", "o"), False: (BLUE, "model without registers", "s")}
    for i, (swap, g, what) in enumerate(panels):
        top = 0.0
        for j, size in enumerate(sizes):
            ax = axes[i][j]
            for reg in (False, True):
                R = runs.get((size, reg))
                if R is None:
                    continue
                rows = R["used"][swap][g]["clamp"]
                line(ax, col(rows, "site"), col(rows, "tf"), variant[reg][0], col(rows, "lo90"), col(rows, "hi90"), marker=variant[reg][2])
                top = max(top, max(col(rows, "hi90")))
                for r in rows:
                    rows_csv.append({"model": model_label((size, reg)), "pair": SWAPS[swap], "tokens": what, "mode": "clamp", "site": r["site"],
                                     "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "verdict": r["verdict"]})
            titles(ax, f"ViT-{size}/14: {SWAPS[swap]}", what)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, integer=True))    # sites are whole numbers
            if i == len(panels) - 1:
                ax.set_xlabel("site (depth): held from here on")
        for j in range(len(sizes)):
            last = j == len(sizes) - 1
            axes[i][j].set_ylim(-0.02, max(0.08, top * 1.15))
            reference(axes[i][j], 0.05, "0.05" if last else None)
            reference(axes[i][j], 0.02, "0.02" if last else None)
        axes[i][0].set_ylabel("transmitted fraction")
    fig.tight_layout(rect=(0, 0.1, 1 - 0.32 / width, 1), h_pad=1.6)
    present = [reg for reg in (True, False) if any((size, reg) in runs for size in sizes)]
    shared_legend(fig, [(key_line(variant[reg][0], marker=variant[reg][2]), variant[reg][1]) for reg in present] + [(bounds_key(), BOUNDS_KEY)], y=0.005)
    save(fig, out, "detail_lazy", rows_csv)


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
                line(ax, col(rows, "site"), col(rows, field), GROUP_COLOR[role], col(rows, field + "_lo90"), col(rows, field + "_hi90"), marker=GROUP_MARK[role],
                     lw=LW * (0.8 if sham else 1.0), zorder=2 if sham else 3)
                if not sham:
                    drawn[role] = (col(rows, "site"), col(rows, field))
                for r in rows:
                    rows_csv.append({"model": model_label(key), "pair": SWAPS[swap], "read_out": sub.split(": ")[1], "tokens": GROUP_LABEL[role], "site": r["site"],
                                     "tf": r[field], "lo90": r[field + "_lo90"], "hi90": r[field + "_hi90"]})
            if not drawn:
                ax.text(0.5, 0.5, "no such head in this run", transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=SMALL)
            ax.set_ylim(-0.1, 1.15)
            if i == 0:
                titles(ax, title, sub)
            if i == len(runs) - 1:
                ax.set_xlabel("site (depth): held from here on")
        axes[i][0].set_ylabel(f"{model_label(key, short=True)}\ntransmitted fraction\nof the logits")
    fig.tight_layout(rect=(0, legend_room(len(runs)), 1, 1))
    roles = ["cls", "reg", "object", "background", "reg_sham"]
    present = [r for r in roles if any(r in series_of(R["used"], s).values() for R in runs.values() for s in SWAPS)]
    shared_legend(fig, [(key_line(GROUP_COLOR[r], marker=GROUP_MARK[r]), GROUP_LABEL[r]) for r in present], y=0.005, ncol=3)
    save(fig, out, "detail_heads", rows_csv)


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


# --------------------------------------------------------------------------------------
# Figures for the main text
# --------------------------------------------------------------------------------------
def fig_main_registers(runs: Dict, controls: Dict, out: str):
    """What the registers pass on when they are held, from the first site on, at another image's values."""
    runs = {k: R for k, R in runs.items() if k[1] and all(g in R["used"][s] for s in SWAPS for g in ("reg", "reg_sham"))}
    if not runs:
        return
    keys = list(runs)
    third = {k: M["used_extras"] for k in keys for M in [matched_run(k, runs[k], controls)] if M is not None}
    series = [("reg", "the paired image", ORANGE, "o", True), ("reg_sham", "an unrelated image (sham)", INK2, "D", False)]
    if third:
        series.append(("reg_matched", "a third image that has the paired image's scene (right) or animal (left)", ORANGE, "s", False))
    step = 0.24 if len(series) == 2 else 0.22
    offsets = [(i - (len(series) - 1) / 2) * step for i in range(len(series))]
    many = len(keys) > 3                                                 # four models: shorter tick labels, and their meaning in the small print
    notes = ["Under each model: the number of image pairs. Lines: 90% intervals." if many else "n: pairs of images. Lines: 90% intervals."]
    notes += [training_note(keys)] if training_note(keys) else []
    bottom, top, left, right, mid, tall = 0.96 + 0.15 * (len(series) - 2) + 0.14 * (len(notes) - 1), 0.30, 0.58, 1.25, 0.14, 1.5
    fig, place = canvas(bottom + tall + top)
    wide = (5.5 - left - right - mid) / 2
    axes = [place(left + j * (wide + mid), bottom, wide, tall) for j in range(2)]
    rows_csv, ceiling, ranges = [], 0.06, []
    for ax, swap in zip(axes, SWAPS):
        shown = []
        for xi, key in enumerate(keys):
            for (g, name, color, mark, filled), dx in zip(series, offsets):
                r = third.get(key, {}).get(swap, {}).get(g) if g == "reg_matched" else runs[key]["used"][swap][g]["clamp"][0]
                if r is None:
                    continue
                estimate(ax, xi + dx, r["tf"], r["lo90"], r["hi90"], color, mark, filled)
                ceiling = max(ceiling, r["hi90"])
                rows_csv.append({"model": model_label(key), "pairs": runs[key]["args"]["pairs"], "pair": SWAPS[swap], "registers_held_at": name,
                                 "held_from_site": r["site"], "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "verdict": r.get("verdict", "")})
                if g == "reg":
                    shown.append((xi + dx, r))
        if all(r["tf"] < 0.02 for _, r in shown):                        # too close to zero to carry numbers: one line gives their range
            ranges.append((ax, min(r["tf"] for _, r in shown), max(r["tf"] for _, r in shown)))
        else:
            for x, r in shown:
                ax.annotate(f"{r['tf']:.2f}", xy=(x, r["hi90"]), xytext=(2, 2), textcoords="offset points", ha="right", va="bottom",
                            fontsize=SMALL, color=INK)
        ax.set_xlim(-0.75, len(keys) - 0.45)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f"ViT-{k[0]}\n{runs[k]['args']['pairs']:,}" if many else f"ViT-{k[0]}/14\nn = {runs[k]['args']['pairs']:,}" for k in keys])
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"pairs that differ in the {'animal' if swap == 'swap_object' else 'scene'}")
    for ax in axes:
        ax.set_ylim(-0.012, ceiling * 1.1)
        reference(ax, 0.05, "used: above 0.05" if ax is axes[-1] else None)
        reference(ax, 0.02, "negligible: below 0.02" if ax is axes[-1] else None)
    for ax, lo, hi in ranges:
        ax.annotate(f"paired image:\n{lo:.3f} to {hi:.3f}", xy=(0.5, 0.52), xycoords="axes fraction", ha="center", va="center", fontsize=SMALL, color=INK)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("transmitted fraction")
    left_legend(fig, [key_mark(c, m, f) for _, _, c, m, f in series], [n for _, n, _, _, _ in series], left, ncol=2 if len(series) == 2 else 1,
                title="The registers are held, from the first site on, at the values of", note="\n".join(notes))
    save(fig, out, "main_registers", rows_csv)


def fig_main_two_kinds(pilot: Dict, probes: Dict, out: str):
    """Each register on three counts: how constant it is, what scene it passes on, what breed can be read from it.

    A model without a probe run is drawn on the first two counts, and the third panel says that no probe was run for it.
    """
    keys = [k for k in pilot if k[1] and "stored" in pilot[k] and "reg0" in pilot[k].get("used_extras", {}).get("swap_scene", {})]
    if not keys:
        return
    rows, y = [], 0.0
    for key in keys:
        R, P = pilot[key], probes.get(key)
        for g in sorted((g for g in R["stored"] if g[:3] == "reg" and g[3:].isdigit()), key=lambda g: int(g[3:])):
            if g not in R["used_extras"]["swap_scene"]:
                continue
            t = R["used_extras"]["swap_scene"][g]
            # The probe is taken at the site of the constant share. Probe runs can record other sites than the pilot does.
            share_site = R["stored"][g][-2]["site"]
            p = next((e for e in P["probes"]["breed"][g] if e["site"] == share_site), None) if P is not None and g in P["probes"]["breed"] else None
            rows.append({"model": model_label(key), "size": key[0], "register": int(g[3:]), "y": y,
                         # The stream after the last block is read by no block, so the share is taken one recorded site earlier.
                         "constant_share_before_last": R["stored"][g][-2]["const_frac"], "constant_share_site": R["stored"][g][-2]["site"],
                         "constant_share_output": R["stored"][g][-1]["const_frac"],
                         "scene_tf_alone": t["tf"], "scene_tf_lo90": t["lo90"], "scene_tf_hi90": t["hi90"],
                         "breed_probe_before_last": p["acc"] if p else None, "breed_probe_lo90": p["lo90"] if p else None,
                         "breed_probe_hi90": p["hi90"] if p else None, "breed_probe_site": p["site"] if p else None,
                         "breed_chance": P["chance"]["breed"] if p else None})
            y += 1
        y += 0.8
    span = rows[-1]["y"]
    specs = [("constant_share_before_last", None, "constant share", "one site before the last", "share of the register", 1.0),
             ("scene_tf_alone", ("scene_tf_lo90", "scene_tf_hi90"), "scene passed on", "register swapped alone", "transmitted fraction", None)]
    probed = any(r["breed_probe_before_last"] is not None for r in rows)
    if probed:
        specs.append(("breed_probe_before_last", ("breed_probe_lo90", "breed_probe_hi90"), "breed read from it", "one site before the last", "probe accuracy", 1.0))
    top, bottom, left, right, mid, tall = 0.58, 0.86 + (0.17 if training_note(keys) else 0.0), 1.08, 0.14, 0.22, 0.175 * (span + 1.4)
    fig, place = canvas(top + tall + bottom)
    wide = (5.5 - left - right - (len(specs) - 1) * mid) / len(specs)
    sizes = list(dict.fromkeys(r["size"] for r in rows))
    middle = {size: float(np.mean([r["y"] for r in rows if r["size"] == size])) for size in sizes}
    for j, (field, iv, main_title, sub, xlabel, xmax) in enumerate(specs):
        ax = place(left + j * (wide + mid), bottom, wide, tall)
        drawn = [r for r in rows if r[field] is not None]
        for r in drawn:
            color, mark = (INK, "s") if r["constant_share_before_last"] > NEARLY_CONSTANT else (ORANGE, "o")
            if iv is None:                                               # a single number: a thin stem from zero
                ax.plot([0, r[field]], [r["y"], r["y"]], color=AXIS, lw=0.9, zorder=2)
            estimate(ax, r["y"], r[field], r[iv[0]] if iv else None, r[iv[1]] if iv else None, color, mark, upright=False)
        reach = xmax or 1.1 * max(r[iv[1]] for r in drawn)
        ax.set_xlim(-0.04 * reach, reach * (1.05 if xmax else 1.0))
        ax.set_ylim(span + 0.7, -0.7)
        ax.set_yticks([r["y"] for r in rows])
        ax.set_yticklabels([f"register {r['register']}" for r in rows] if j == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x")
        if xmax:
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel(xlabel)
        titles(ax, main_title, sub)
        if field == "breed_probe_before_last":
            ax.axvline(drawn[0]["breed_chance"], color=INK2, lw=1.0, ls=(0, (1, 2)), zorder=1.5)
            for size in sizes:                                           # a model that has no probe run
                if all(r[field] is None for r in rows if r["size"] == size):
                    ax.annotate("no probe was run\nfor this model", xy=(0.5, middle[size]), xycoords=("axes fraction", "data"), ha="center", va="center",
                                fontsize=SMALL, color=INK2)
        if j == 0:
            for size in sizes:
                ax.annotate(f"ViT-{size}", xy=(0, middle[size]), xycoords=("axes fraction", "data"),
                            xytext=(-50, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK, annotation_clip=False)
    handles = [key_mark(INK, "s", lw=0), key_mark(ORANGE, "o", lw=0), plt.Line2D([], [], color=INK2, lw=LW)]
    labels = [f"nearly constant register (constant share above {NEARLY_CONSTANT:.2f})", "register that varies with the image", "90% interval"]
    if probed:
        handles.append(plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 2))))
        labels.append("chance")
    left_legend(fig, handles, labels, left, ncol=2, note=training_note(keys) or None)
    save(fig, out, "main_two_kinds", [{k: v for k, v in r.items() if k != "y"} for r in rows])


def fig_main_summary(pilot: Dict, probes: Dict, dense: Dict, out: str):
    """Three analyses in one row, for a report with little room.

    a, b: each register held alone at the paired image's values. The scene it passes on to the class token, against its
    constant share one recorded site before the output, and against the accuracy of a breed probe on it at that site.
    c: all four registers held, read on the class token and on the patch outputs at positions whose pixels are identical
    in the two images of a pair. Panels a and b need the pilot and probe runs, panel c the runs of dense.py.
    """
    keys = [k for k in pilot if k[1] and k in probes and "stored" in pilot[k] and "reg0" in pilot[k].get("used_extras", {}).get("swap_scene", {})]
    dkeys = [k for k in dense if k[1] and all(o in dense[k].get("used", {}).get(s, {}) for s in SWAPS for o in ("cls", "patch_same"))]
    if not keys or not dkeys:
        return
    rows = []
    for key in keys:
        R, P = pilot[key], probes[key]
        for g in sorted((g for g in R["stored"] if g[:3] == "reg" and g[3:].isdigit()), key=lambda g: int(g[3:])):
            t = R["used_extras"]["swap_scene"].get(g)
            site = R["stored"][g][-2]["site"]                            # the last recorded site that a block still reads
            p = next((e for e in P["probes"]["breed"].get(g, []) if e["site"] == site), None)
            if t is None or p is None:
                continue
            rows.append({"panel": "a, b", "model": model_label(key), "size": key[0], "register": int(g[3:]), "site": site,
                         "constant_share": R["stored"][g][-2]["const_frac"], "breed_probe_accuracy": p["acc"],
                         "scene_tf_alone": t["tf"], "lo90": t["lo90"], "hi90": t["hi90"]})
    top, bottom, left, right, tall, wide, mid_ab, mid_bc = 0.30, 0.90, 0.50, 0.30, 1.14, 1.31, 0.12, 0.60
    fig, place = canvas(top + tall + bottom)
    ax_a, ax_b = place(left, bottom, wide, tall), place(left + wide + mid_ab, bottom, wide, tall)
    ax_c = place(left + 2 * wide + mid_ab + mid_bc, bottom, wide, tall)

    def head(ax, letter, text):
        for s, dx, kw in ((letter, 0, dict(fontsize=9, fontweight="bold")), (text, 11, dict(fontsize=8))):
            ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 6), textcoords="offset points", ha="left", va="bottom",
                        color=INK, annotation_clip=False, **kw)

    ceiling = 1.10 * max(r["hi90"] for r in rows)
    for ax, field in ((ax_a, "constant_share"), (ax_b, "breed_probe_accuracy")):
        for r in sorted(rows, key=lambda r: -r["constant_share"]):       # the registers that vary are drawn last, on top
            nearly = r["constant_share"] > NEARLY_CONSTANT
            estimate(ax, r[field], r["scene_tf_alone"], r["lo90"], r["hi90"], INK if nearly else ORANGE, SIZE_MARK[r["size"]], zorder=3 if nearly else 5)
        ax.set_ylim(-0.007, ceiling)
        ax.grid(True, axis="x")
    ax_a.set_xlim(0.45, 1.04); ax_a.set_xticks([0.5, 0.75, 1.0]); ax_a.set_xticklabels(["0.5", "0.75", "1"])
    ax_b.set_xlim(-0.04, 1.0); ax_b.set_xticks([0, 0.5, 1.0]); ax_b.set_xticklabels(["0", "0.5", "1"])
    ax_a.axvline(NEARLY_CONSTANT, color=INK2, lw=1.0, ls=(0, (1, 2)), zorder=1.5)
    ax_a.annotate(f"{NEARLY_CONSTANT:.2f}", xy=(NEARLY_CONSTANT, 1), xycoords=("data", "axes fraction"), xytext=(-2, -2), textcoords="offset points",
                  ha="right", va="top", fontsize=SMALL, color=INK2)
    ax_a.set_xlabel("constant share"); ax_b.set_xlabel("breed probe accuracy")
    ax_a.set_ylabel("scene passed on")
    ax_b.tick_params(labelleft=False)
    head(ax_a, "a", "each register alone"); head(ax_b, "b", "the same registers")

    series = [("cls", "[CLS] embedding", BLUE, "o", True), ("patch_same", "patch outputs, identical pixels", INK, "D", False)]
    step, high = len(dkeys) + 0.9, 0.06
    for gi, swap in enumerate(SWAPS):
        for xi, key in enumerate(dkeys):
            for (o, name, color, mark, filled), dx in zip(series, (-0.18, 0.18)):
                r = dense[key]["used"][swap][o]["paired"]
                estimate(ax_c, gi * step + xi + dx, r["tf"], r["lo90"], r["hi90"], color, mark, filled)
                high = max(high, r["hi90"])
                rows.append({"panel": "c", "model": model_label(key), "size": key[0], "pair": SWAPS[swap], "read_on": name,
                             "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"]})
        ax_c.annotate("animal pairs" if swap == "swap_object" else "scene pairs", xy=(gi * step + (len(dkeys) - 1) / 2, 0), xycoords=("data", "axes fraction"),
                      xytext=(0, -19), textcoords="offset points", ha="center", va="top", fontsize=SMALL, color=INK2, annotation_clip=False)
    ax_c.set_xlim(-0.7, step + len(dkeys) - 0.3)
    ax_c.set_xticks([gi * step + xi for gi in range(len(SWAPS)) for xi in range(len(dkeys))])
    ax_c.set_xticklabels([k[0] for _ in SWAPS for k in dkeys])
    ax_c.tick_params(axis="x", length=0)
    ax_c.set_ylim(-0.012, high * 1.08)
    ax_c.set_ylabel("transmitted fraction")
    reference(ax_c, 0.05, "0.05"); reference(ax_c, 0.02, "0.02")
    head(ax_c, "c", "all four registers")

    gray = "#8a8a8a"
    sizes = list(dict.fromkeys(r["size"] for r in rows if r["panel"] == "a, b"))
    inch = (W / 5.5) / fig.get_size_inches()[1]
    for handles, labels, y in (([plt.Line2D([], [], color=gray, lw=0, marker=SIZE_MARK[s], ms=MS + 1.0, mfc=gray, mec=SURFACE, mew=RING) for s in sizes],
                                [f"ViT-{s}" for s in sizes], 0.21),
                               ([key_patch(INK), key_patch(ORANGE)], ["nearly constant register", "varying register"], 0.05)):
        leg = fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left / 5.5, y * inch), ncol=len(labels), frameon=False, handlelength=1.2,
                         columnspacing=1.2, handletextpad=0.4, borderaxespad=0, borderpad=0)
        leg._legend_box.align = "left"
    leg = fig.legend([key_mark(c, m, f, lw=0) for _, _, c, m, f in series] + [bounds_key()], [n for _, n, _, _, _ in series] + ["preset bounds"], loc="lower left",
                     bbox_to_anchor=((left + 2 * wide + mid_ab + mid_bc - 0.30) / 5.5, 0.05 * inch), ncol=1, frameon=False, handlelength=1.4, handletextpad=0.5,
                     borderaxespad=0, borderpad=0, labelspacing=0.3)
    leg._legend_box.align = "left"
    save(fig, out, "main_summary", rows)


def fig_main_design(out: str, photos: Optional[Sequence[str]] = None):
    """The design in one picture: the two kinds of image pair, the swap of one token group, and the transmitted fraction.

    Without photos, panel a draws the four images as icons and the figure is saved as main_design. With photos
    (four image files: the image that is run and its paired image for an animal pair, then the same for a scene
    pair), panel a shows those stimuli and the figure is saved as main_design_photos."""
    from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
    H = 2.42
    fig = plt.figure(figsize=(W, H * W / 5.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 5.5); ax.set_ylim(0, H); ax.axis("off"); ax.grid(False)
    scene_x, scene_y, animal = "#fbe7a8", "#f2c14e", "#0a8f73"

    def head(x, letter, text):
        ax.text(x, H - 0.13, letter, fontsize=9, fontweight="bold", color=INK, ha="left", va="center")
        ax.text(x + 0.16, H - 0.13, text, fontsize=8, color=INK, ha="left", va="center")

    shown = iter([plt.imread(f) for f in photos]) if photos else None

    def image(x, y, scene, shape, side=0.56):
        if shown is not None:                                           # a stimulus in place of the icon
            inset = fig.add_axes([x / 5.5, y / H, side / 5.5, side / H])
            inset.imshow(next(shown)); inset.set_xticks([]); inset.set_yticks([]); inset.grid(False)
            for spine in inset.spines.values():
                spine.set_visible(True); spine.set_color(AXIS); spine.set_linewidth(0.6)
            return
        ax.add_patch(Rectangle((x, y), side, side, fc=scene_x if scene == "x" else scene_y, ec=AXIS, lw=0.6, zorder=2))
        for i in range(1, 4):                                           # a coarse grid stands for the patches
            ax.plot([x + i * side / 4, x + i * side / 4], [y, y + side], color=SURFACE, lw=0.5, zorder=3)
            ax.plot([x, x + side], [y + i * side / 4, y + i * side / 4], color=SURFACE, lw=0.5, zorder=3)
        cx, cy, r = x + side / 2, y + side / 2, side * 0.21
        if shape == "a":
            ax.add_patch(Circle((cx, cy), r, fc=animal, ec=SURFACE, lw=0.6, zorder=4))
        else:
            ax.add_patch(Polygon([(cx - r * 1.1, cy - r * 0.9), (cx + r * 1.1, cy - r * 0.9), (cx, cy + r * 1.05)], closed=True, fc=animal, ec=SURFACE, lw=0.6, zorder=4))

    # a: the two kinds of pair
    head(0.08, "a", "Two kinds of image pair")
    ax.text(0.58, 2.03, "image that is run", fontsize=SMALL, color=INK2, ha="center", va="center")
    ax.text(1.46, 2.03, "paired image", fontsize=SMALL, color=INK2, ha="center", va="center")
    for y, shapes, scenes, name, what in ((1.36, "ab", "xx", "animal pair", "same scene, other animal"), (0.42, "aa", "xy", "scene pair", "same animal, other scene")):
        image(0.30, y, scenes[0], shapes[0]); image(1.18, y, scenes[1], shapes[1])
        ax.annotate("", xy=(1.14, y + 0.28), xytext=(0.90, y + 0.28), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(1.02, y - 0.11, name, fontsize=SMALL, color=INK, ha="center", va="center")
        ax.text(1.02, y - 0.25, what, fontsize=SMALL, color=INK2, ha="center", va="center")

    # b: the swap of one token group
    head(2.02, "b", "Swap one token group")
    size, gap = 0.125, 0.026
    colors = [BLUE] + [ORANGE] * 4 + [GREEN] * 2 + [YELLOW] * 3

    def tokens(x, y):
        xs = []
        for i, c in enumerate(colors):
            xi = x + i * (size + gap) + (0.05 if i >= 1 else 0) + (0.05 if i >= 5 else 0)
            ax.add_patch(Rectangle((xi, y), size, size, fc=c, ec=SURFACE, lw=0.5, zorder=3)); xs.append(xi + size / 2)
        ax.text(xs[-1] + 0.11, y + size / 2, "...", fontsize=8, color=INK2, ha="left", va="center")
        return xs

    top, bottom = 1.70, 1.04
    xr = tokens(2.12, top); tokens(2.12, bottom)
    ax.text(2.12, top + size + 0.11, "image that is run", fontsize=SMALL, color=INK2, ha="left", va="center")
    ax.text(2.12, bottom - 0.12, "paired image", fontsize=SMALL, color=INK2, ha="left", va="center")
    mid = (xr[1] + xr[4]) / 2
    for y in (top, bottom):
        ax.add_patch(Rectangle((xr[1] - size / 2 - 0.02, y - 0.02), xr[4] - xr[1] + size + 0.04, size + 0.04, fc="none", ec=ORANGE, lw=0.9, zorder=4))
    ax.add_patch(FancyArrowPatch((mid, bottom + size + 0.03), (mid, top - 0.03), arrowstyle="-|>", mutation_scale=8, color=ORANGE, lw=1.2, zorder=5))
    ax.text(mid + 0.13, (top + bottom + size) / 2, "copied in at the input of\nevery block from a site on", fontsize=SMALL, color=INK, ha="left", va="center", linespacing=1.25)
    for i, (c, label) in enumerate(((BLUE, "CLS"), (ORANGE, "registers"), (GREEN, "animal patches"), (YELLOW, "scene patches"))):
        x0, y0 = 2.12 + (i % 2) * 0.93, 0.62 - (i // 2) * 0.17
        ax.add_patch(Rectangle((x0, y0 - 0.045), 0.09, 0.09, fc=c, ec="none", zorder=3))
        ax.text(x0 + 0.13, y0, label, fontsize=SMALL, color=INK, ha="left", va="center")
    ax.text(2.12, 0.20, "Read-out: CLS after the last block", fontsize=SMALL, color=INK2, ha="left", va="center")

    # c: the transmitted fraction
    head(4.02, "c", "Transmitted fraction")
    zr, zd, zs = (4.36, 1.10), (5.30, 1.10), (4.62, 1.62)
    ax.plot([zr[0], zd[0]], [zr[1], zd[1]], color=AXIS, lw=1.2, zorder=2)
    ax.plot([zs[0], zs[0]], [zr[1], zs[1]], color=INK2, lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.plot([zr[0], zs[0]], [zr[1], zr[1]], color=ORANGE, lw=3.0, solid_capstyle="butt", zorder=3)
    ax.add_patch(FancyArrowPatch(zr, zs, arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.9, shrinkA=3, shrinkB=3, zorder=4))
    for (x, y), c in ((zr, INK), (zd, INK), (zs, ORANGE)):
        ax.plot([x], [y], "o", ms=5, mfc=c, mec=SURFACE, mew=0.8, zorder=5)
    ax.text(zs[0] + 0.08, zs[1] + 0.03, "after the swap", fontsize=SMALL, color=INK, ha="left", va="center")
    ax.text(zs[0] + 0.07, (zr[1] + zs[1]) / 2 + 0.02, "off the axis", fontsize=SMALL, color=INK2, ha="left", va="center")
    ax.text(zr[0], zr[1] - 0.20, "image that\nis run", fontsize=SMALL, color=INK, ha="center", va="center", linespacing=1.2)
    ax.text(zd[0] + 0.14, zd[1] - 0.20, "paired\nimage", fontsize=SMALL, color=INK, ha="right", va="center", linespacing=1.2)
    ax.text((zr[0] + zs[0]) / 2, zr[1] + 0.10, "a", fontsize=SMALL, fontstyle="italic", color=ORANGE, ha="center", va="center")
    ax.annotate("", xy=(zd[0], 0.62), xytext=(zr[0], 0.62), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text((zr[0] + zd[0]) / 2, 0.53, "d", fontsize=SMALL, fontstyle="italic", color=INK2, ha="center", va="center")
    ax.text((zr[0] + zd[0]) / 2, 0.27, "transmitted fraction\n= a / d", fontsize=SMALL, color=INK, ha="center", va="center", linespacing=1.25)
    for x in (1.92, 3.94):                                             # thin rules between the panels
        ax.plot([x, x], [0.10, H - 0.28], color=GRID, lw=0.8, zorder=1)
    save(fig, out, "main_design_photos" if photos else "main_design", [{"panel": "a", "shows": "the two kinds of image pair"}, {"panel": "b", "shows": "the swap of one token group"},
                                   {"panel": "c", "shows": "the transmitted fraction"}])


DEPTH_ROWS = [("share of CLS attention on registers", "share of the attention of CLS that goes to the registers", "bar"),
              ("norm of its image-specific part", "norm of the image-specific part of what CLS reads from the registers (log scale)", "line"),
              ("scene transfer owed to reads in these blocks", "scene transfer that the output owes to this read (transmitted fraction)", "bar")]
RHO = "Spearman rho with the scene transfer owed to the step"


def fig_main_depth(analysis: Optional[str], out: str):
    """By block: how much CLS attends to the registers, how large the image-specific part of what it reads is, and what the output owes to the read."""
    table = read_table(analysis, "reads_by_depth") if analysis else []
    if not table:
        return
    rho = {(r["size"], r["quantity"]): float(r[RHO]) for r in read_table(analysis, "reads_by_depth_rank_correlations")}
    sizes = [s for s in SIZE_ORDER if any(r["size"] == s for r in table)]
    # The figure splits a transfer over the blocks, so it shows the models that have one to split: those whose
    # registers pass on at least the preset 0.05 of the scene in total. The rows of the others stay in the table.
    total = {s: sum(float(r["scene transfer owed to reads in these blocks"]) for r in table if r["size"] == s) for s in sizes}
    for s in [s for s in sizes if total[s] < 0.05]:
        print(f"note: main_depth leaves out ViT-{s}/14, whose registers pass on {total[s]:.3f} of the scene in total (below 0.05)")
    sizes = [s for s in sizes if total[s] >= 0.05]
    if not sizes:
        return
    data = {}
    for s in sizes:
        sub = [r for r in table if r["size"] == s]
        spans = [[float(v) for v in str(r["blocks"]).split("-")] for r in sub]
        data[s] = (np.array([np.mean(b) for b in spans]), np.array([0.8 * len(b) for b in spans]), sub, max(len(b) for b in spans))
    shared = {name: np.array([float(r[name]) for s in sizes for r in data[s][2]]) for name, _, _ in DEPTH_ROWS}
    top, bottom, left, right, mid, vgap, tall = 0.66, 0.66, 0.46, 0.08, 0.40, 0.34, 0.78
    fig, place = canvas(top + 3 * tall + 2 * vgap + bottom)
    wide = (5.5 - left - right - (len(sizes) - 1) * mid) / len(sizes)
    rows_csv = []
    for j, s in enumerate(sizes):
        xs, widths, sub, per_step = data[s]
        for i, (name, header, kind) in enumerate(DEPTH_ROWS):
            ax = place(left + j * (wide + mid), bottom + (2 - i) * (tall + vgap), wide, tall)
            ys = np.array([float(r[name]) for r in sub])
            if kind == "bar":
                ax.bar(xs, ys, widths, color=ORANGE, ec=SURFACE, lw=0.4, zorder=2)
            else:
                ax.plot(xs, ys, color=ORANGE, lw=LW, marker="o", ms=MS - 0.6, mfc=ORANGE, mec=SURFACE, mew=RING, zorder=3)
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(mticker.FixedLocator([0.01, 0.1, 1, 10, 100]))
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_locator(mticker.NullLocator())
            if i == 0:                                                   # the same scale in every column, with room for the note
                ax.set_ylim(0, shared[name].max() * 1.4)
            elif i == 1:
                ax.set_ylim(shared[name].min() / 1.6, shared[name].max() * 2.2)
            else:                                                        # each column its own scale, and its own tick labels
                ax.set_ylim(min(0.0, ys.min()) - 0.04 * ys.max(), ys.max() * 1.12)
            ax.set_xlim(xs[0] - widths[0] / 2 - 0.6, xs[-1] + widths[-1] / 2 + 0.6)
            ax.set_xticks([0, 5, 10] if xs[-1] < 13 else [0, 10, 20])
            ax.tick_params(labelbottom=i == 2, labelleft=(j == 0 or i == 2))
            if j == 0:                                                   # one header over the whole row
                ax.annotate(header, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontsize=8,
                            color=INK, annotation_clip=False)
            if i == 0:
                step = "one block per step" if per_step == 1 else f"{per_step} blocks per step"
                ax.annotate(f"ViT-{s}/14", xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 32), textcoords="offset points", ha="center", va="bottom",
                            fontsize=8, color=INK, annotation_clip=False)
                ax.annotate(step, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 22), textcoords="offset points", ha="center", va="bottom",
                            fontsize=SMALL, color=INK2, annotation_clip=False)
            if i == 2:
                ax.set_xlabel("block")
            if i < 2 and (s, name) in rho:
                ax.annotate(f"ρ = {rho[(s, name)]:+.2f}".replace("-", MINUS), xy=(0.05 if i == 1 else 0.96, 0.94), xycoords="axes fraction",
                            ha="left" if i == 1 else "right", va="top", fontsize=SMALL, color=INK)
        for r in sub:
            rows_csv.append({"model": f"ViT-{s}/14", "blocks": r["blocks"], **{name: float(r[name]) for name, _, _ in DEPTH_ROWS}})
    fig.text(left / 5.5, 0.10 * (W / 5.5) / fig.get_size_inches()[1], "ρ: rank correlation across the steps with the bottom row", ha="left", va="bottom",
             fontsize=SMALL, color=INK2)
    save(fig, out, "main_depth", rows_csv)


def fig_main_patches(pilot: Dict, probes: Dict, out: str):
    """Patches whose pixels are the same in both images of a pair: what is stored in them, and what they pass on."""
    sizes = [s for s in SIZE_ORDER if all((s, reg) in pilot and "pix_same" in pilot[(s, reg)]["used"]["swap_object"] for reg in (True, False))]
    if not sizes:
        return
    variant = {True: (ORANGE, "o", "model with registers"), False: (BLUE, "s", "model without registers")}
    specs = [("probe", "stored: breed read from\nbackground patches", "probe accuracy, last site"),
             ("swap_object", "used: animal passed on\nby background patches", "transmitted fraction"),
             ("swap_scene", "used: scene passed on\nby object patches", "transmitted fraction")]

    def value(kind, key):
        if kind == "probe":
            P = probes.get(key, {}).get("probes", {}).get("breed", {})
            rows = P.get("bg_common") or P.get("bg_patches")
            return None if not rows else (rows[-1]["acc"], rows[-1]["lo90"], rows[-1]["hi90"], rows[-1]["site"])
        r = pilot[key]["used"][kind]["pix_same"]["clamp"][0]
        return r["tf"], r["lo90"], r["hi90"], r["site"]

    top, bottom, left, right, mid, tall = 0.52, 0.86, 0.68, 0.14, 0.22, 0.34 * len(sizes) + 0.1
    fig, place = canvas(top + tall + bottom)
    wide = (5.5 - left - right - 2 * mid) / 3
    axes, rows_csv, reach = [], [], {}
    for j, (kind, title, xlabel) in enumerate(specs):
        ax = place(left + j * (wide + mid), bottom, wide, tall)
        axes.append(ax)
        for yi, s in enumerate(sizes):
            for reg, dy in ((True, -0.17), (False, 0.17)):
                got = value(kind, (s, reg))
                if got is None:
                    continue
                v, lo, hi, site = got
                estimate(ax, yi + dy, v, lo, hi, variant[reg][0], variant[reg][1], upright=False)
                reach[j] = max(reach.get(j, 0.0), hi)
                rows_csv.append({"model": model_label((s, reg)), "panel": title.replace("\n", " "), "site": site, "value": v, "lo90": lo, "hi90": hi})
        ax.set_ylim(len(sizes) - 0.5, -0.5)
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([f"ViT-{s}/14" for s in sizes] if j == 0 else [""] * len(sizes))
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    handles = [key_mark(variant[reg][0], variant[reg][1]) for reg in (True, False)] + [bounds_key()]
    labels = [variant[reg][2] for reg in (True, False)] + [BOUNDS_KEY]
    if 0 in reach:
        chance = next(probes[k]["chance"]["breed"] for k in probes if "breed" in probes[k].get("chance", {}))
        axes[0].set_xlim(-0.03 * reach[0], reach[0] * 1.08)
        axes[0].axvline(chance, color=INK2, lw=1.0, ls=(0, (1, 2)), zorder=1.5)
        handles.append(plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 2))))
        labels.append("chance")
    far = 1.08 * max(reach.get(1, 0.05), reach.get(2, 0.05))
    for ax in axes[1:]:                                                  # the same quantity on the same scale
        ax.set_xlim(-0.03 * far, far)
        for bound in (0.02, 0.05):
            ax.axvline(bound, color=INK2, lw=1.0, ls=(0, (5, 3.5)), zorder=1.5)
    left_legend(fig, handles, labels, left, ncol=2)
    save(fig, out, "main_patches", rows_csv)


EDITS = {"zero": ("removed", INK, "o", "-"), "renorm": ("removed, attention renormalized", INK2, "^", (0, (4, 2))),
         "mean": ("replaced by its mean", BLUE, "s", "-"), "donor": ("replaced by the paired image's", ORANGE, "D", "-")}


def fig_main_remove_replace(runs: Dict, out: str):
    """Breed accuracy when the part of CLS's attention update that comes from the registers is removed or replaced."""
    runs = {k: R for k, R in runs.items() if "rows" in R.get("results", {}).get("swap_object", {})}
    if not runs:
        return
    keys = list(runs)
    counts = sorted({R["args"]["pairs"] for R in runs.values()})
    notes = ([f"{counts[0]:,} images per model."] if len(counts) == 1 else []) + ([training_note(keys)] if training_note(keys) else [])
    top, bottom, left, right, mid, tall = 0.46, 1.16 + (0.17 + 0.14 * (len(notes) - 1) if notes else 0.0), 0.58, 0.10, 0.16, 1.35
    fig, place = canvas(top + tall + bottom)
    wide = (5.5 - left - right - (len(keys) - 1) * mid) / len(keys)
    rows_csv = []
    for j, key in enumerate(keys):
        R = runs[key]
        res, depth = R["results"]["swap_object"], R["model"]["blocks"]
        ax = place(left + j * (wide + mid), bottom, wide, tall)
        steps = sorted({r["blocks"] for r in res["rows"]})
        ax.axhline(res["clean"]["breed_acc"], color=INK2, lw=1.0, ls=(0, (5, 3.5)), zorder=1.5)
        for op, (name, color, mark, ls) in EDITS.items():
            pts = sorted((r for r in res["rows"] if r["operation"] == op), key=lambda r: r["blocks"])
            if not pts:
                continue
            ax.plot([steps.index(r["blocks"]) for r in pts], [r["breed_acc"] for r in pts], color=color, lw=LW, ls=ls, marker=mark, ms=MS + 0.6,
                    mfc=color, mec=SURFACE, mew=RING, zorder=3 if op in ("zero", "renorm") else 4)
            rows_csv += [{"model": model_label(key), "images": R["args"]["pairs"], "edit": name, "last_blocks_edited": r["blocks"], "breed_acc": r["breed_acc"],
                          "clean_breed_acc": res["clean"]["breed_acc"]} for r in pts]
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlim(-0.4, len(steps) - 0.6)
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(["all" if b == depth else f"{b}" for b in steps])
        ax.tick_params(labelleft=j == 0)
        titles(ax, f"ViT-{key[0]}/14", f"{depth} blocks" + ("" if len(counts) == 1 else f", {R['args']['pairs']:,} images"))
        if j == 0:
            ax.set_ylabel("breed accuracy")
    fig.text((left + (5.5 - left - right) / 2) / 5.5, (bottom - 0.34) * (W / 5.5) / fig.get_size_inches()[1], "number of last blocks in which the edit is made",
             ha="center", va="center", fontsize=8, color=INK2)
    left_legend(fig, [key_line(c, ls=ls, marker=m) for _, c, m, ls in EDITS.values()] + [bounds_key()], [n for n, _, _, _ in EDITS.values()] + ["unedited model"],
                left, ncol=2, title="The part of CLS's attention update that comes from the registers is", note="\n".join(notes) or None)
    save(fig, out, "main_remove_replace", rows_csv)


def fig_main_controls(controls: Dict, out: str):
    """The register result at several sizes of the animal."""
    boxes = sorted({box for _, box in controls})
    sizes = [s for s in SIZE_ORDER if any(k[0] == s for k in controls)]
    if len(boxes) < 2:
        return
    top, bottom, left, right, mid, tall = 0.30, 1.12, 0.58, 1.25, 0.14, 1.4
    fig, place = canvas(top + tall + bottom)
    wide = (5.5 - left - right - mid) / 2
    axes = [place(left + j * (wide + mid), bottom, wide, tall) for j in range(2)]
    rows_csv, ceiling = [], 0.06
    gap = min(np.diff(boxes))
    for ax, swap in zip(axes, SWAPS):
        for si, s in enumerate(sizes):
            pts = [(box + (si - (len(sizes) - 1) / 2) * 0.09 * gap, controls[(s, box)]) for box in boxes if "reg" in controls.get((s, box), {}).get("used", {}).get(swap, {})]
            rows = [R["used"][swap]["reg"]["clamp"][0] for _, R in pts]
            ax.plot([x for x, _ in pts], [r["tf"] for r in rows], color=SIZE_COLOR[s], lw=LW * 0.8, zorder=2)
            for (x, R), r in zip(pts, rows):
                estimate(ax, x, r["tf"], r["lo90"], r["hi90"], SIZE_COLOR[s], SIZE_MARK[s])
                ceiling = max(ceiling, r["hi90"])
                rows_csv.append({"model": f"ViT-{s}/14 with registers", "box": round(float(R["args"].get("box_frac", STANDARD_BOX)), 2), "pairs": R["args"]["pairs"],
                                 "pair": SWAPS[swap], "tf": r["tf"], "lo90": r["lo90"], "hi90": r["hi90"], "verdict": r.get("verdict", "")})
        ax.set_xticks(boxes)
        ax.set_xticklabels([f"{b:.2f}" for b in boxes])
        ax.set_xlim(boxes[0] - 0.4 * gap, boxes[-1] + 0.4 * gap)
        ax.set_title(f"pairs that differ in the {'animal' if swap == 'swap_object' else 'scene'}")
    for ax in axes:
        ax.set_ylim(-0.012, ceiling * 1.1)
        reference(ax, 0.05, "used: above 0.05" if ax is axes[-1] else None)
        reference(ax, 0.02, "negligible: below 0.02" if ax is axes[-1] else None)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("transmitted fraction")
    fig.text((left + wide + mid / 2) / 5.5, (bottom - 0.40) * (W / 5.5) / fig.get_size_inches()[1], "side of the animal's box, as a share of the image side",
             ha="center", va="center", fontsize=8, color=INK2)
    count = {s: next(R["args"]["pairs"] for k, R in controls.items() if k[0] == s) for s in sizes}
    left_legend(fig, [key_mark(SIZE_COLOR[s], SIZE_MARK[s]) for s in sizes], [f"ViT-{s}/14, n = {count[s]:,}" for s in sizes], left, ncol=len(sizes),
                title="Registers held, from the first site on, at the paired image's values", note="n: pairs of images. Lines: 90% intervals.")
    save(fig, out, "main_controls", rows_csv)


def table_registers(runs: Dict, controls: Dict, out: str):
    """The register result in numbers: the four registers held, from the first site on, at another image's values."""
    runs = {k: R for k, R in runs.items() if k[1] and all(g in R["used"][s] for s in SWAPS for g in ("reg", "reg_sham"))}
    if not runs:
        return
    span = lambda r, v="tf", lo="lo90", hi="hi90", sign="": f"{r[v]:{sign}.3f} [{r[lo]:{sign}.3f}, {r[hi]:{sign}.3f}]"
    rows, matched = [], []
    for key, R in runs.items():
        for swap in SWAPS:
            r, s = R["used"][swap]["reg"]["clamp"][0], R["used"][swap]["reg_sham"]["clamp"][0]
            head = {"Model": f"ViT-{key[0]}/14", "Pairs": "animal" if swap == "swap_object" else "scene", "n": R["args"]["pairs"]}
            row = {**head, "Paired image": span(r), "Verdict": r["verdict"], "Sham": span(s)}
            if "tf_minus_sham" in r:
                row["Paired minus sham"] = span(r, "tf_minus_sham", "minus_sham_lo90", "minus_sham_hi90", "+")
            rows.append(row)
            C = matched_run(key, R, controls)
            if C is not None:                                            # that run measured all three on the same pairs
                m = C["used_extras"][swap]["reg_matched"]
                matched.append({**head, "n": C["args"]["pairs"], "Paired image": span(C["used"][swap]["reg"]["clamp"][0]), "Matched image": span(m),
                                "Matched minus paired": span(m, "tf_minus_donor_swap", "minus_donor_swap_lo90", "minus_donor_swap_hi90", "+"),
                                "Matched minus sham": span(m, "tf_minus_sham", "minus_sham_lo90", "minus_sham_hi90", "+")})
    note = "Registers held from the first site on at another image's values: transmitted fraction with 90% interval. n: pairs of images."
    for name, table in (("table_registers", rows), ("table_matched", matched)):
        if table:
            write_csv(os.path.join(out, name + ".csv"), table)
            write_tex(os.path.join(out, name + ".tex"), table, note=note)
            print(f"wrote {os.path.join(out, name + '.tex')}")


def table_preset_tests(runs: Dict, out: str):
    """The tests fixed in advance: registers on animal pairs and on scene pairs, and the patches with identical pixels on animal pairs.

    Each row is the site with the largest fraction when the tokens are held from that site on, with the interval and the
    verdict that the run printed for that site. The last site is the output itself and is left out.
    """
    rows = []
    for key, R in runs.items():
        for group, swap in (("reg", "swap_object"), ("reg", "swap_scene"), ("pix_same", "swap_object")):
            series = R["used"][swap].get(group, {}).get("clamp")
            if not series:
                continue
            best = max(series[:-1] or series, key=lambda r: r["tf"])
            rows.append({"Model": f"ViT-{key[0]}/14", "Registers": "with" if key[1] else "without",
                         "Tokens held": "registers" if group == "reg" else "unchanged patches", "Pairs": "animal" if swap == "swap_object" else "scene",
                         "Largest fraction": f"{best['tf']:.3f} [{best['lo90']:.3f}, {best['hi90']:.3f}]", "From site": best["site"], "Verdict": best["verdict"]})
    if rows:
        write_csv(os.path.join(out, "table_preset_tests.csv"), rows)
        write_tex(os.path.join(out, "table_preset_tests.tex"), rows,
                  note="The preset tests: tokens held at the paired image's values from a site on; the largest transmitted fraction over sites, with 90% interval.")
        print(f"wrote {os.path.join(out, 'table_preset_tests.tex')}")


def main():
    global W, FMT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders, or folders that contain run folders")
    ap.add_argument("--skip", nargs="*", default=[], help="leave out folders whose path contains one of these words")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--analysis", default=None, help="folder with the tables of interpret.py (default: analysis inside a given folder, then analysis_out)")
    ap.add_argument("--width", type=float, default=W, help="width of the main-text figures in inches (default 5.5)")
    ap.add_argument("--format", default=FMT, choices=("png", "pdf", "svg"), help="file format of the figures (default png)")
    ap.add_argument("--design-photos", nargs=4, default=None, metavar="IMAGE",
                    help="also draw main_design_photos, the design figure with four stimuli in panel a: the image that is run "
                         "and its paired image for an animal pair, then the same for a scene pair")
    args = ap.parse_args()
    W, FMT = args.width, args.format
    os.makedirs(args.out, exist_ok=True)
    runs = find_runs(args.runs, args.skip)
    for kind, found in runs.items():
        names = [(f"ViT-{k[0]}/14 at box {k[1]:.2f}" if kind == "control" else model_label(k)) + f" ({R['_folder']})" for k, R in found.items()]
        print(f"{kind}: " + (", ".join(names) or "none"))
    analysis = find_analysis(args.runs, args.analysis)
    print("analysis tables: " + (analysis or "none found, so main_depth is skipped (interpret.py writes them)"))
    # A pilot run that was cut off keeps the parts it finished; each figure takes the runs that hold what it needs.
    stored = {k: R for k, R in runs["pilot"].items() if "stored" in R}
    swept = {k: R for k, R in runs["pilot"].items() if all(s in R.get("used", {}) for s in SWAPS)}
    for k, R in runs["pilot"].items():
        if R.get("finished", "all") != "all":
            print(f"note: the pilot run for {model_label(k)} is incomplete (finished: {R['finished']})")
    controls = {k: R for k, R in runs["control"].items() if all(s in R.get("used", {}) for s in SWAPS)}
    table_baseline(runs["baseline"], args.out)
    table_used(swept, args.out)
    table_registers(swept, controls, args.out)
    table_preset_tests(swept, args.out)
    fig_main_design(args.out)
    if args.design_photos:
        fig_main_design(args.out, args.design_photos)
    fig_baseline(runs["baseline"], args.out)
    fig_main_registers(swept, controls, args.out)
    fig_main_two_kinds(swept, runs["probes"], args.out)
    fig_main_depth(analysis, args.out)
    fig_main_patches(swept, runs["probes"], args.out)
    fig_main_remove_replace(runs["mechanism"], args.out)
    fig_main_controls(controls, args.out)
    fig_main_summary(swept, runs["probes"], runs["dense"], args.out)
    fig_stored(stored, args.out)
    fig_probes(runs["probes"], args.out)
    fig_used(swept, args.out)
    fig_registers(swept, args.out)
    fig_lazy(swept, args.out)
    fig_heads(swept, args.out)


if __name__ == "__main__":
    main()
