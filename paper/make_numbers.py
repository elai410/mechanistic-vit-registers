"""Write numbers.tex: every result number the paper quotes, read from the saved results.

    python make_numbers.py runs/screened [folder for numbers.tex]

Each number is a key such as reg.scene.L and is used in the text as \\V{reg.scene.L}.
An interval is the same key with .ci, a verdict with .v. Nothing here runs a model.
The folder is runs/screened of the repository (https://github.com/elai410/mechanistic-vit-registers).
"""
import csv
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = sys.argv[1] if len(sys.argv) > 1 else "runs/screened"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
SIZES = ["S", "B", "L", "g"]
FOLDER = {"S": "S", "B": "B", "L": "L", "g": "G"}
V = {}


def J(*parts):
    path = os.path.join(ROOT, *parts)
    return json.load(open(path)) if os.path.exists(path) else None


def table(name):
    path = os.path.join(ROOT, "analysis", name)
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def neg(text):
    """A minus sign that is right in text and in math mode."""
    return text.replace("-", "\\ensuremath{-}")


def f(x, nd=3, sign=False):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if float(s) == 0 and s.startswith(("-", "+")) and not sign:
        s = s[1:]
    if s.startswith("-") and float(s) == 0:
        s = ("+" if sign else "") + s[1:]
    return neg(s)


def ci(lo, hi, nd=3, sign=False):
    return f"[{f(lo, nd, sign)}, {f(hi, nd, sign)}]"


def put(key, value):
    V[key] = value if isinstance(value, str) else str(value)


def est(key, row, v="tf", lo="lo90", hi="hi90", nd=3, sign=False):
    put(key, f(row[v], nd, sign))
    if lo in row and hi in row:
        put(key + ".ci", ci(row[lo], row[hi], nd, sign))


def parsed(cell):
    """'+0.101 [+0.058, +0.159]' -> (0.101, 0.058, 0.159)."""
    m = re.match(r"\s*([+-]?\d*\.?\d+)\s*\[\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*\]", cell)
    return tuple(float(x) for x in m.groups()) if m else None


def at(entries, site):
    """The entry of a by-site list at one site."""
    return next(e for e in entries if e["site"] == site)


def from_cell(key, cell, nd=3, sign=False):
    p = parsed(cell)
    if p:
        put(key, f(p[0], nd, sign))
        put(key + ".ci", ci(p[1], p[2], nd, sign))


def points(x, nd=1, sign=True):
    return f(100 * x, nd, sign)


def span(values, nd=2):
    return f"{f(min(values), nd)} to {f(max(values), nd)}"


pilot = {s: J(f"pilot_{FOLDER[s]}_reg", "pilot_results.json") for s in SIZES}
noreg = {s: J(f"pilot_{FOLDER[s]}_noreg", "pilot_results.json") for s in SIZES}
probes = {s: J(f"probes_{FOLDER[s]}_reg", "probes_results.json") for s in SIZES}
probes_no = {s: J(f"probes_{FOLDER[s]}_noreg", "probes_results.json") for s in SIZES}
base = {s: J(f"baseline_{FOLDER[s]}_reg", "baseline_results.json") for s in SIZES}
mech = {s: J(f"mechanism_{FOLDER[s]}_reg", "mechanism_results.json") for s in SIZES}

# ---------------------------------------------------------------- the image set and the models
R = pilot["S"]
breeds = {u.rsplit("_", 1)[0] for u in R["fbx"]["fg_uid"]}
put("n.cutouts", R["fbx"]["F"]); put("n.cats", R["fbx"]["cats"]); put("n.dogs", R["fbx"]["dogs"]); put("n.plates", R["fbx"]["B"])
put("n.images", f"{R['fbx']['F'] * R['fbx']['B']:,}"); put("n.breeds", len(breeds))
put("patch.animal", f(R["fbx"]["fg_interior_patches_mean"], 1)); put("patch.common", R["fbx"]["bg_common_patches"])
put("patch.animal.share", f(100 * R["fbx"]["fg_interior_patches_mean"] / 256, 0))
if probes["S"]:
    n = probes["S"]["n"]
    put("n.train.images", f"{n['train_images']:,}"); put("n.train.cutouts", n["train_cutouts"]); put("n.train.plates", n["train_plates"])
    put("chance.breed", f(probes["S"]["chance"]["breed"], 3)); put("chance.scene", f(probes["S"]["chance"]["scene"], 2))
for s in SIZES:
    R = pilot[s]
    if not R:
        continue
    put(f"pairs.{s}", f"{R['args']['pairs']:,}"); put(f"blocks.{s}", len(R["readout"])); put(f"step.{s}", R["args"]["site_step"])
    put(f"acc.species.{s}", f(R["heads"]["grid_species_acc"])); put(f"acc.breed.{s}", f(R["heads"]["grid_breed_acc"])); put(f"acc.scene.{s}", f(R["scene_head"]["grid_scene_acc"]))
    put(f"minutes.pilot.{s}", f(R["minutes"], 0))

# ---------------------------------------------------------------- baseline: register tokens replaced at every block
VERD = {"negligible": "flat", "present": "changed", "used": "changed", "inconclusive": "inconclusive"}
COND = {"mean": "mean_reg", "noise": "noise_reg", "other": "other_reg", "zero": "zero_reg", "patch": "other_patch", "cls": "mean_cls"}
for s in SIZES:
    B = base[s]
    if not B:
        continue
    for setname, tag in (("natural", "nat"), ("composites", "comp")):
        res = B["results"][setname]; c = res["conditions"]
        put(f"base.{tag}.n", f"{res['n_images']:,}")
        put(f"base.{tag}.clean.{s}", f(c["clean"]["breed_acc"]))
        for name, cond in COND.items():
            r = c[cond]
            put(f"base.{tag}.breed.{name}.{s}", points(r["breed_diff"])); put(f"base.{tag}.breed.{name}.{s}.ci", f"[{points(r['breed_lo90'])}, {points(r['breed_hi90'])}]")
            put(f"base.{tag}.breed.{name}.{s}.v", r["breed_verdict"]); put(f"base.{tag}.species.{name}.{s}.v", r["species_verdict"])
            put(f"base.{tag}.breedacc.{name}.{s}", f(r["breed_acc"])); put(f"base.{tag}.speciesacc.{name}.{s}", f(r["species_bal_acc"]))
            put(f"base.{tag}.cos.{name}.{s}", f(r["cos_to_clean"], 2))
        est(f"base.{tag}.toward.{s}", c["other_reg"], "tf_toward_donor", "tf_lo90", "tf_hi90")
    worst = max(abs(100 * base[s]["results"]["natural"]["conditions"][COND[k]]["breed_diff"]) for k in ("mean", "noise", "other"))
    put(f"base.nat.breed.worst.{s}", f(worst, 1))
done = [s for s in SIZES if base[s]]
put("base.nat.breed.worst", f(max(abs(100 * base[s]["results"]["natural"]["conditions"][COND[k]]["breed_diff"]) for s in done for k in ("mean", "noise", "other")), 1))
put("base.comp.breed.worst", f(max(abs(100 * base[s]["results"]["composites"]["conditions"][COND[k]]["breed_diff"]) for s in done for k in ("mean", "noise", "other")), 1))

# ---------------------------------------------------------------- remove against replace: CLS's own read of the registers
for s in SIZES:
    M = mech[s]
    if not M:
        continue
    for kind, tag in (("swap_object", "animal"), ("swap_scene", "scene")):
        res = M["results"][kind]; rows = {(r["operation"], r["span"]): r for r in res["rows"]}
        put(f"mech.clean.{tag}.{s}", f(res["clean"]["breed_acc" if tag == "animal" else "scene_acc"]))
        for op in ("zero", "renorm", "mean", "donor"):
            for sp, short in (("all", "all"), ("last 1", "last")):
                r = rows[(op, sp)]
                put(f"mech.{op}.{short}.{tag}.{s}", f(r["breed_acc" if tag == "animal" else "scene_acc"]))
                put(f"mech.{op}.{short}.cos.{tag}.{s}", f(r["cosine"]))
                put(f"mech.{op}.{short}.moved.{tag}.{s}", f(r["moved"])); put(f"mech.{op}.{short}.moved.{tag}.{s}.ci", ci(r["moved_lo90"], r["moved_hi90"]))
        est(f"mech.donor.tf.{tag}.{s}", rows[("donor", "all")], "tf", "tf_lo90", "tf_hi90")
        est(f"mech.mean.tf.{tag}.{s}", rows[("mean", "all")], "tf", "tf_lo90", "tf_hi90")
    put(f"mech.n.{s}", M["args"]["pairs"])
    rs = {(r["operation"], r["span"]): r for r in M["results"]["swap_scene"]["rows"]}
    put(f"mech.meanratio.scene.{s}", f(rs[("mean", "all")]["tf"] / rs[("donor", "all")]["tf"], 2))
    if pilot[s]:
        put(f"mech.direct.share.{s}", f(rs[("donor", "all")]["tf"] / pilot[s]["used"]["swap_scene"]["reg"]["clamp"][0]["tf"], 2))
    drop = 100 * (M["results"]["swap_object"]["clean"]["breed_acc"] - {(r["operation"], r["span"]): r for r in M["results"]["swap_object"]["rows"]}[("zero", "all")]["breed_acc"])
    put(f"mech.zero.drop.{s}", f(drop, 1))
for s in "SBL":
    G = J(f"gate_{s}_reg", "gate_results.json")
    if G and pilot[s]:
        Rr = G["readers"]["cls"]; ce = Rr["closed_error_on_training_images"]
        row = min(Rr["rows"], key=lambda e: abs(e["lambda"] / ce - 1.0))                      # penalty at 1 times the error of closing everything
        gates = np.array(row["gates"]) > 0.5
        en = [pilot[s]["stored"][f"reg{k}"][-2]["mean_energy"] for k in range(4)]; big = int(np.argmax(en))
        nearly = [k for k in range(4) if pilot[s]["stored"][f"reg{k}"][-2]["const_frac"] > 0.85]
        put(f"gate.open.{s}", int(gates.sum())); put(f"gate.total.{s}", gates.size); put(f"gate.open.big.{s}", int(gates[:, big].sum()))
        put(f"gate.open.nearly.{s}", int(gates[:, nearly].sum()))
        put(f"gate.learned.{s}", f(row["learned_binary"]["breed_acc"])); put(f"gate.random.{s}", f(row["random_same_size"]["breed_acc"]))
    if G:
        put(f"gate.clean.{s}", f(G["clean"]["breed_acc"])); put(f"gate.cls.{s}", f(G["readers"]["cls"]["all_closed"]["breed_acc"]))
        put(f"gate.all.{s}", f(G["readers"]["cls+patches"]["all_closed"]["breed_acc"]))

# ---------------------------------------------------------------- the register result
NAME = {"swap_object": "animal", "swap_scene": "scene"}
REACH = []
for s in SIZES:
    R = pilot[s]
    if not R:
        continue
    C = J(f"control_box62_{s}_reg", "pilot_results.json") or R            # the run that measured the matched source
    for swap, tag in NAME.items():
        r, sh = R["used"][swap]["reg"]["clamp"][0], R["used"][swap]["reg_sham"]["clamp"][0]
        est(f"reg.{tag}.{s}", r); put(f"reg.{tag}.{s}.v", r["verdict"]); put(f"reg.{tag}.{s}.pct", f(100 * r["tf"], 1))
        est(f"sham.{tag}.{s}", sh)
        est(f"minus.{tag}.{s}", r, "tf_minus_sham", "minus_sham_lo90", "minus_sham_hi90", sign=True)
        put(f"moved.{tag}.{s}", f(r["tf_final_registers"], 2))
        best = max(R["used"][swap]["reg"]["clamp"][:-1], key=lambda e: e["tf"])
        est(f"reg.best.{tag}.{s}", best); put(f"reg.best.{tag}.{s}.site", best["site"]); put(f"reg.best.{tag}.{s}.v", best["verdict"])
        # The note under the main table: the largest fraction over start sites differs from the one held from the first site
        # by at most 0.001 and has the same verdict (registers on both kinds of pair, unchanged patches on animal pairs).
        rows = [("registers", best, r)] + ([("unchanged patches", max(R["used"][swap]["pix_same"]["clamp"][:-1], key=lambda e: e["tf"]),
                                             R["used"][swap]["pix_same"]["clamp"][0])] if tag == "animal" else [])
        for what, top, first in rows:
            assert abs(top["tf"] - first["tf"]) <= 0.001 and top["verdict"] == first["verdict"], \
                f"the note under the main table no longer holds: {what}, {tag} pairs, ViT-{s}: {top['tf']:.4f} ({top['verdict']}) against {first['tf']:.4f} ({first['verdict']})"
        for head in ("species", "breed", "scene"):
            if f"tf_{head}" in r:
                est(f"head.{head}.{tag}.{s}", r, f"tf_{head}", f"tf_{head}_lo90", f"tf_{head}_hi90")
        cl = R.get("used_clean", {}).get(swap, {})
        for k in ("scene_as_donor", "scene_acc", "breed_acc"):
            if k in cl:
                put(f"ans.clean.{k}.{tag}.{s}", f(100 * cl[k], 1))
            if k in r:
                put(f"ans.{k}.{tag}.{s}", f(100 * r[k], 1)); put(f"ans.sham.{k}.{tag}.{s}", f(100 * sh[k], 1))
        if "scene_as_donor" in cl and "scene_as_donor" in r:
            put(f"ans.gain.scene_as_donor.{tag}.{s}", f(100 * (r["scene_as_donor"] - cl["scene_as_donor"]), 1, sign=True))
        for k in ("scene_changed", "breed_changed"):
            if k in r:
                put(f"ans.{k}.{tag}.{s}", f(100 * r[k], 1)); put(f"ans.sham.{k}.{tag}.{s}", f(100 * sh[k], 1))
        m = C["used_extras"][swap].get("reg_matched")
        if m:
            est(f"matched.{tag}.{s}", m)
            est(f"mmp.{tag}.{s}", m, "tf_minus_donor_swap", "minus_donor_swap_lo90", "minus_donor_swap_hi90", sign=True)
            est(f"mms.{tag}.{s}", m, "tf_minus_sham", "minus_sham_lo90", "minus_sham_hi90", sign=True)
            if tag == "scene" and s != "g":                              # the widest interval limit of the three distilled models
                REACH.append(max(abs(m["minus_donor_swap_lo90"]), abs(m["minus_donor_swap_hi90"])))
                put("mmp.scene.bound", f(max(REACH)))
        four = R["used_extras"][swap]["four_same_patches"]; est(f"four.{tag}.{s}", four)
        for g, short in (("cls", "cls"), ("pix_same", "same"), ("pix_diff", "diff")):
            est(f"{short}.{tag}.{s}", R["used"][swap][g]["clamp"][0]); put(f"{short}.{tag}.{s}.v", R["used"][swap][g]["clamp"][0]["verdict"])
        if noreg[s] and noreg[s].get("sanity_pass", True) or (noreg[s] and J(f"routecheck_{FOLDER[s]}_noreg_full", "pilot_results.json")):
            est(f"same.noreg.{tag}.{s}", noreg[s]["used"][swap]["pix_same"]["clamp"][0]); put(f"same.noreg.{tag}.{s}.v", noreg[s]["used"][swap]["pix_same"]["clamp"][0]["verdict"])
            est(f"cls.noreg.{tag}.{s}", noreg[s]["used"][swap]["cls"]["clamp"][0])
    ratio = R["used"]["swap_scene"]["reg_sham"]["clamp"][0]["tf"] / R["used"]["swap_scene"]["reg"]["clamp"][0]["tf"]
    put(f"sham.ratio.{s}", f(ratio, 2))
    put(f"sqrt.scene.{s}", f(np.sqrt(max(R["used"]["swap_scene"]["reg"]["clamp"][0]["tf"], 0)), 2))
for r in table("registers_size_differences.csv"):
    hi_, lo_ = r["difference"].split(" minus ")
    from_cell(f"diff.{ {'object': 'animal', 'scene': 'scene'}[r['pairs']] }.{ {'raw': 'reg', 'sham': 'sham', 'raw minus sham': 'minus'}[r['quantity']] }.{hi_}{lo_}".replace(" ", ""), r["value"], sign=True)
for r in table("registers_by_size.csv"):
    tag = {"object": "animal", "scene": "scene"}[r["pairs"]]
    from_cell(f"twice.{tag}.{r['size']}", r["donor swap minus twice the sham"], sign=True)
    from_cell(f"sumsingle.{tag}.{r['size']}", r["four single registers summed minus joint"], sign=True)
    from_cell(f"regminusfour.{tag}.{r['size']}", r["registers minus four unchanged patches"], sign=True)
for r in table("register_geometry.csv"):
    if r["swap"] == "reg":
        tag = {"object": "animal", "scene": "scene"}[r["pairs"]]
        put(f"geo.len.{tag}.{r['size']}", f(float(r["change / distance"]), 2)); put(f"geo.cos.{tag}.{r['size']}", f(float(r["median cosine, change against the rest"]), 2, sign=True))
        put(f"geo.dist.{tag}.{r['size']}", f(float(r["rms distance donor to recipient"]), 1)); put(f"geo.change.{tag}.{r['size']}", f(float(r["rms change caused by the swap"]), 1))
        from_cell(f"geo.share.{tag}.{r['size']}", r["share of squared distance"])
# absolute sizes: scene pairs against animal pairs
geo = {(r["size"], r["pairs"]): r for r in table("register_geometry.csv") if r["swap"] == "reg"}
for s in SIZES:
    if (s, "scene") in geo and (s, "object") in geo:
        put(f"geo.ratio.{s}", f(float(geo[(s, "scene")]["rms change caused by the swap"]) / float(geo[(s, "object")]["rms change caused by the swap"]), 1))
        put(f"geo.distratio.{s}", f(float(geo[(s, "object")]["rms distance donor to recipient"]) / float(geo[(s, "scene")]["rms distance donor to recipient"]), 1))
for r in table("register_scene_share_robustness.csv"):
    s = r["size"]
    put(f"rob.plate.min.{s}", f(float(r["smallest recipient plate"]))); put(f"rob.plate.max.{s}", f(float(r["largest recipient plate"])))
    put(f"rob.plates.above.{s}", r["recipient plates above 0.02"]); put(f"rob.plates.{s}", r["recipient plates"])
    put(f"rob.loo.plate.{s}", f"{f(float(r['leave one plate out, smallest']))} to {f(float(r['leave one plate out, largest']))}")
    put(f"rob.pairs.above.{s}", f(100 * float(r["share of pairs above zero"]), 0))
    dirs = [float(r[k]) for k in ("indoor to indoor", "outdoor to outdoor", "indoor to outdoor", "outdoor to indoor")]
    put(f"rob.dir.{s}", f"{f(min(dirs))} to {f(max(dirs))}")

# ---------------------------------------------------------------- each register on its own
rows = []
for s in SIZES:
    R = pilot[s]
    if not R:
        continue
    st = R["stored"]; tot = sum(st[f"reg{k}"][-2]["mean_energy"] for k in range(4))                 # one recorded site before the output
    put(f"site.pre.{s}", st["reg0"][-2]["site"]); put(f"site.last.{s}", st["reg0"][-1]["site"])
    for k in range(4):
        g = st[f"reg{k}"]; sc = R["used_extras"]["swap_scene"][f"reg{k}"]; ob = R["used_extras"]["swap_object"][f"reg{k}"]
        rows.append((s, k, g[-2]["const_frac"], g[-1]["const_frac"], sc["tf"], ob["tf"]))
        put(f"r.const.{s}.{k}", f(g[-2]["const_frac"])); put(f"r.constout.{s}.{k}", f(g[-1]["const_frac"]))
        est(f"r.scene.{s}.{k}", sc); put(f"r.animal.{s}.{k}", f(ob["tf"]))
        put(f"r.energy.{s}.{k}", f(100 * g[-2]["mean_energy"] / tot, 0))
        put(f"r.animalshare.pre.{s}.{k}", f(g[-2]["fg"], 2)); put(f"r.animalshare.out.{s}.{k}", f(g[-1]["fg"], 2)); put(f"r.sceneshare.pre.{s}.{k}", f(g[-2]["bg"], 2))
        if probes[s]:
            for task in ("breed", "scene"):
                e = probes[s]["probes"][task][f"reg{k}"]; e_pre = at(e, g[-2]["site"])        # the probe at the site of the constant share
                put(f"r.{task}.pre.{s}.{k}", f(e_pre["acc"], 2)); put(f"r.{task}.out.{s}.{k}", f(e[-1]["acc"], 2)); put(f"r.{task}.ctrl.{s}.{k}", f(e_pre["control"], 2))
    cs = [st[f"reg{k}"][-2]["const_frac"] for k in range(4)]
    put(f"r.nconst.{s}", sum(c > 0.85 for c in cs)); put(f"r.constmin.{s}", f(min(min(e["const_frac"] for e in st[f"reg{k}"][1:]) for k in range(4))))
    put(f"r.animal.max.{s}", f(max(R["used_extras"]["swap_object"][f"reg{k}"]["tf"] for k in range(4))))
    put(f"r.scene.max.{s}", f(max(R["used_extras"]["swap_scene"][f"reg{k}"]["tf"] for k in range(4))))
    put(f"r.energy.max.{s}", f(100 * max(st[f"reg{k}"][-2]["mean_energy"] for k in range(4)) / tot, 0))
    e = np.array([st[f"reg{k}"][-1]["mean_energy"] for k in range(4)]); c = np.array([st[f"reg{k}"][-1]["const_frac"] for k in range(4)])
    put(f"r.specific.energy.{s}", f(1 - (c * e).sum() / e.sum(), 3))
    put(f"r.sceneshare.pre.range.{s}", span([st[f"reg{k}"][-2]["bg"] for k in range(4)]))
    put(f"r.animalshare.pre.range.{s}", span([st[f"reg{k}"][-2]["fg"] for k in range(4)])); put(f"r.animalshare.out.range.{s}", span([st[f"reg{k}"][-1]["fg"] for k in range(4)]))
    put(f"r.constout.range.{s}", span([st[f"reg{k}"][-1]["const_frac"] for k in range(4)], 3)); put(f"r.const.range.{s}", span(cs, 3))
    put(f"r.animalshare.pre.mean.{s}", f(np.mean([st[f"reg{k}"][-2]["fg"] for k in range(4)]), 2)); put(f"r.animalshare.out.mean.{s}", f(np.mean([st[f"reg{k}"][-1]["fg"] for k in range(4)]), 2))
    put(f"r.animalshare.rises.{s}", sum(st[f"reg{k}"][-1]["fg"] > st[f"reg{k}"][-2]["fg"] for k in range(4)))
for s in SIZES:                                                         # the register with most of the energy, and the best-probed one
    R = pilot[s]
    if not R:
        continue
    st = R["stored"]; en = [st[f"reg{k}"][-2]["mean_energy"] for k in range(4)]; big = int(np.argmax(en))
    put(f"r.big.{s}", big); put(f"r.big.const.{s}", f(st[f"reg{big}"][-2]["const_frac"])); put(f"r.big.scene.{s}", f(R["used_extras"]["swap_scene"][f"reg{big}"]["tf"]))
    if probes[s]:
        acc = [at(probes[s]["probes"]["breed"][f"reg{k}"], st[f"reg{k}"][-2]["site"])["acc"] for k in range(4)]; best = int(np.argmax(acc))
        put(f"r.bestprobe.{s}", best); put(f"r.bestprobe.acc.{s}", f(acc[best], 2)); put(f"r.bestprobe.const.{s}", f(st[f"reg{best}"][-2]["const_frac"]))
        put(f"r.bestprobe.scene.{s}", f(R["used_extras"]["swap_scene"][f"reg{best}"]["tf"])); put(f"r.bestprobe.animal.{s}", f(R["used_extras"]["swap_object"][f"reg{best}"]["tf"]))
        put(f"r.bestprobe.nearly.{s}", "yes" if st[f"reg{best}"][-2]["const_frac"] > 0.85 else "no")
        put("n.probe.common", probes[s]["n"]["bg_common_patches"])
sc = [pilot[s]["stored"][f"reg{k}"][-2]["bg"] for s in "SBL" for k in range(4)]
put("time.scene.n", sum(v > 0.5 for v in sc)); put("time.scene.range", span([v for v in sc if v > 0.5])); put("time.scene.low", f(min(sc), 2))
for tag in ("nat", "comp"):
    setname = {"nat": "natural", "comp": "composites"}[tag]
    flat = [base[s]["results"][setname]["conditions"][COND[k]][f"{h}_verdict"] in ("negligible", "flat") for s in SIZES if base[s] for k in ("mean", "noise", "other") for h in ("breed", "species")]
    put(f"base.{tag}.nflat", sum(flat)); put(f"base.{tag}.ntests", len(flat))
    for s in SIZES:
        if base[s]:
            fl = [base[s]["results"][setname]["conditions"][COND[k]][f"{h}_verdict"] in ("negligible", "flat") for k in ("mean", "noise", "other") for h in ("breed", "species")]
            put(f"base.{tag}.nflat.{s}", sum(fl))
    if all(base[s] for s in SIZES):
        put(f"base.{tag}.species.worst", f(max(abs(100 * (base[s]["results"][setname]["conditions"][COND[k]]["species_bal_acc"] - base[s]["results"][setname]["conditions"]["clean"]["species_bal_acc"])) for s in SIZES for k in ("mean", "noise", "other")), 1))
for s in SIZES:
    if base[s]:
        for tag, setname in (("nat", "natural"), ("comp", "composites")):
            c = base[s]["results"][setname]["conditions"]
            put(f"base.{tag}.cleanspecies.{s}", f(c["clean"]["species_bal_acc"]))
            for name, cond in COND.items():
                put(f"base.{tag}.breed.{name}.{s}.verdict", VERD.get(c[cond]["breed_verdict"], c[cond]["breed_verdict"]))
c_pre = np.array([r[2] for r in rows]); c_out = np.array([r[3] for r in rows]); tf = np.array([r[4] for r in rows])
put("two.n", len(rows)); put("two.rho", f(spearmanr(c_pre, tf)[0], 2)); put("two.rho.out", f(spearmanr(c_out, tf)[0], 2))
sbl = np.array([r[0] != "g" for r in rows]); put("two.rho.sbl", f(spearmanr(c_pre[sbl], tf[sbl])[0], 2))
hi = c_pre > 0.85
put("two.nconst", int(hi.sum())); put("two.nvar", int((~hi).sum())); put("two.const.max", f(tf[hi].max())); put("two.const.min", f(tf[hi].min()))
put("two.var.min", f(tf[~hi].min())); put("two.var.max", f(tf[~hi].max()))
rng = np.random.default_rng(0); obs = spearmanr(c_pre, tf)[0]; idx = [np.arange(4) + 4 * m for m in range(len(rows) // 4)]
count = sum(spearmanr(c_pre[np.concatenate([rng.permutation(i) for i in idx])], tf)[0] <= obs for _ in range(20000))
put("two.perm.p", f"{count / 20000:.4f}")
loo = [spearmanr(c_pre[np.array([r[0] != s for r in rows])], tf[np.array([r[0] != s for r in rows])])[0] for s in SIZES if pilot[s]]
put("two.loo", f"{f(max(loo), 2)} to {f(min(loo), 2)}")
# Rival predictors of the scene a register passes on, asked for in review: its share of the norm of the four registers,
# its image-specific energy in absolute terms (that share times 1 - constant share), and the part of it that follows the scene.
share = np.array([pilot[r[0]]["stored"][f"reg{r[1]}"][-2]["mean_energy"] / sum(pilot[r[0]]["stored"][f"reg{k}"][-2]["mean_energy"] for k in range(4)) for r in rows])
scene_share = np.array([pilot[r[0]]["stored"][f"reg{r[1]}"][-2]["bg"] for r in rows])
put("two.rho.within.const", f(spearmanr(c_pre[hi], tf[hi])[0], 2, sign=True)); put("two.rho.within.var", f(spearmanr(c_pre[~hi], tf[~hi])[0], 2, sign=True))
put("two.rho.norm", f(spearmanr(share, tf)[0], 2, sign=True)); put("two.rho.constnorm", f(spearmanr(share, c_pre)[0], 2, sign=True))
put("two.rho.abs", f(spearmanr(share * (1 - c_pre), tf)[0], 2, sign=True))
put("two.rho.rel", f(spearmanr(1 - c_pre, tf)[0], 2, sign=True)); put("two.rho.relscene", f(spearmanr((1 - c_pre) * scene_share, tf)[0], 2, sign=True))
pos = tf >= 0.001                                                       # a slope in logarithms needs a positive fraction
fit = np.polyfit(np.log((1 - c_pre[pos]) * scene_share[pos]), np.log(tf[pos]), 1)
put("two.slope", f(fit[0], 2)); put("two.slope.n", int(pos.sum())); put("two.slope.r", f(np.corrcoef(np.log((1 - c_pre[pos]) * scene_share[pos]), np.log(tf[pos]))[0, 1], 2))
for r, sh, c in zip(rows, share, c_pre):
    put(f"r.specenergy.{r[0]}.{r[1]}", f(100 * sh * (1 - c), 1))        # per cent of the squared norm of the four registers
big = [(r, sh * (1 - c)) for r, sh, c in zip(rows, share, c_pre) if r[0] == "B"]
top_abs = max(big, key=lambda t: t[1])[0]                               # Section 4.4: in ViT-B the register with the most image-specific energy is not the one that passes on the most
put("two.abs.B.reg", top_abs[1]); put("two.abs.B.scene", f(top_abs[4])); put("two.abs.B.best", f(max(r[4] for r, _ in big)))
best_b = max(big, key=lambda t: t[0][4])
put("two.abs.B.energy", f(100 * max(e for _, e in big), 1)); put("two.abs.B.bestenergy", f(100 * best_b[1], 1))
assert top_abs[4] < 0.5 * max(r[4] for r, _ in big), "the text says the register of ViT-B with the most image-specific energy passes on far less than another"

# ---------------------------------------------------------------- probes on the registers and on the background positions
for s in SIZES:
    P = probes[s]
    if not P:
        continue
    pr = P["probes"]; site = pilot[s]["stored"]["reg0"][-2]["site"]; put(f"probe.site.pre.{s}", site)
    put(f"probe.site.lastin.{s}", pr["breed"]["reg0"][-2]["site"])                  # the last site of the probe run before the output
    for task in ("breed", "scene"):
        pre = [at(pr[task][f"reg{k}"], site) for k in range(4)]; out = [pr[task][f"reg{k}"][-1] for k in range(4)]
        put(f"probe.{task}.lastin.{s}", span([pr[task][f"reg{k}"][-2]["acc"] for k in range(4)]))
        first = [next((e["site"] for e in pr[task][f"reg{k}"] if e["site"] > 0 and e["acc"] - e["control"] > 0.10), None) for k in range(4)]
        put(f"probe.{task}.firstsite.{s}", max(v for v in first if v is not None) if all(v is not None for v in first) else "none")
        for mid in (24, 30):
            if any(e["site"] == mid for e in pr[task]["reg0"]) and mid < site:
                put(f"probe.{task}.at{mid}.{s}", span([at(pr[task][f"reg{k}"], mid)["acc"] for k in range(4)]))
        put(f"probe.{task}.pre.{s}", span([e["acc"] for e in pre])); put(f"probe.{task}.out.{s}", span([e["acc"] for e in out]))
        put(f"probe.{task}.pre.max.{s}", f(max(e["acc"] for e in pre), 2)); put(f"probe.{task}.pre.min.{s}", f(min(e["acc"] for e in pre), 2))
        put(f"probe.{task}.out.max.{s}", f(max(e["acc"] for e in out), 2)); put(f"probe.{task}.out.min.{s}", f(min(e["acc"] for e in out), 2))
        put(f"probe.{task}.ctrl.{s}", f(max(e["control"] for e in pre + out), 2))
        put(f"probe.{task}.cls.pre.{s}", f(at(pr[task]["cls"], site)["acc"], 2)); put(f"probe.{task}.cls.out.{s}", f(pr[task]["cls"][-1]["acc"], 2))
        put(f"probe.{task}.mingap.{s}", f(min(e["acc"] - e["control"] for e in pre), 2))
    bg = pr["breed"]["bg_common"]
    put(f"bg.probe.out.{s}", f(bg[-1]["acc"], 2)); put(f"bg.probe.pre.max.{s}", f(max(e["acc"] for e in bg[:-1]), 2)); put(f"bg.probe.ctrl.{s}", f(bg[-1]["control"], 2))
    est(f"bg.probe.pre.{s}", at(bg, site), "acc", nd=2); est(f"bg.probe.lastin.{s}", bg[-2], "acc", nd=2); est(f"bg.probe.outci.{s}", bg[-1], "acc", nd=2)
    if probes_no[s]:
        bn = probes_no[s]["probes"]["breed"]["bg_common"]
        put(f"bg.probe.noreg.out.{s}", f(bn[-1]["acc"], 2)); put(f"bg.probe.noreg.pre.max.{s}", f(max(e["acc"] for e in bn[:-1]), 2))
        est(f"bg.probe.noreg.pre.{s}", at(bn, site), "acc", nd=2); est(f"bg.probe.noreg.lastin.{s}", bn[-2], "acc", nd=2); est(f"bg.probe.noreg.outci.{s}", bn[-1], "acc", nd=2)
for r in table("patches_and_cls_with_without_registers.csv"):
    tag = {"object": "animal", "scene": "scene"}[r["pairs"]]
    if r["quantity"].startswith("unchanged patches"):
        from_cell(f"same.with.{tag}.{r['size']}", r["with registers"]); from_cell(f"same.without.{tag}.{r['size']}", r["without registers"])
        from_cell(f"same.gap.{tag}.{r['size']}", r["with minus without"], sign=True)
        put(f"same.with.{tag}.{r['size']}.v", r["verdict with"]); put(f"same.without.{tag}.{r['size']}.v", r["verdict without"])
        if tag == "animal":
            for kind, cell in (("with", r["with registers"]), ("without", r["without registers"])):
                put(f"same.{kind}.animal.{r['size']}.hi", f(parsed(cell)[2]))

# What the heads make of the same swap: the cat-versus-dog log-odds, the breed logits and how many answers change.
FLIPS = []
for s in SIZES:
    for kind, R in (("with", pilot[s]), ("without", noreg[s])):
        row = R["used"]["swap_object"]["pix_same"]["clamp"][0] if R and "pix_same" in R.get("used", {}).get("swap_object", {}) else None
        if row and "tf_species" in row:
            est(f"same.head.species.{kind}.{s}", row, "tf_species", "tf_species_lo90", "tf_species_hi90")
            est(f"same.head.breed.{kind}.{s}", row, "tf_breed", "tf_breed_lo90", "tf_breed_hi90")
            put(f"same.flip.species.{kind}.{s}", f(100 * row["species_changed"], 1)); put(f"same.flip.breed.{kind}.{s}", f(100 * row["breed_changed"], 1))
            FLIPS.append((abs(row["tf_species"]), abs(row["tf_breed"]), 100 * row["species_changed"], 100 * row["breed_changed"]))
if FLIPS:
    put("same.head.n", len(FLIPS)); put("same.head.species.max", f(max(x[0] for x in FLIPS))); put("same.head.breed.max", f(max(x[1] for x in FLIPS)))
    put("same.flip.species.max", f(max(x[2] for x in FLIPS), 1)); put("same.flip.breed.max", f(max(x[3] for x in FLIPS), 1))

# The sentences of the text about these patches name counts and one exception; they are checked here so that
# a change in the results stops this script instead of leaving a sentence that is no longer true.
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
both = [s for s in SIZES if f"same.without.animal.{s}" in V]
if both:
    verdicts = {(s, kind): V[f"same.{kind}.animal.{s}.v"] for s in both for kind in ("with", "without")}
    other = [k for k, v in verdicts.items() if v != "negligible"]
    assert other == [("L", "with")] and verdicts[("L", "with")] == "inconclusive", f"the text names ViT-L with registers as the one exception, found {other}"
    put("same.animal.count", WORDS[len(verdicts)]); put("same.animal.nneg", WORDS[len(verdicts) - len(other)])
    gaps = [parsed(r["with minus without"]) for r in table("patches_and_cls_with_without_registers.csv")
            if r["pairs"] == "object" and r["quantity"].startswith("unchanged patches")]
    put("same.gap.animal.bound", f(max(max(abs(g[1]), abs(g[2])) for g in gaps)))
    put("same.gap.animal.lo", f(min(g[0] for g in gaps), sign=True)); put("same.gap.animal.hi", f(max(g[0] for g in gaps), sign=True))
    below = [s for s in both if parsed(next(r["with minus without"] for r in table("patches_and_cls_with_without_registers.csv")
                                            if r["size"] == s and r["pairs"] == "scene" and r["quantity"].startswith("unchanged patches")))[2] < 0]
    assert below == [s for s in both if s != "g"], f"the text says the scene difference is below zero in the distilled models only, found {below}"
    if all(probes[s] and probes_no[s] for s in both):                    # the text says where background positions hold the breed best
        out = {(s, kind): P[s]["probes"]["breed"]["bg_common"][-1]["acc"] for s in both for kind, P in (("with", probes), ("without", probes_no))}
        assert max(out, key=out.get) == ("g", "without"), f"the text names ViT-g without registers as the best background probe, found {max(out, key=out.get)}"

# ---------------------------------------------------------------- the check of the fast route, and the reruns through both routes
def sci(x):
    """0.0492 -> 4.9e-2"""
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant}e{int(exp)}"


def fractions(x, path=()):
    """Every transmitted fraction (estimates, not interval limits) in a results file, by its place in the file."""
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, (dict, list)):
                yield from fractions(v, path + (k,))
            elif str(k).startswith("tf") and not str(k).endswith(("lo90", "hi90")) and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
                yield path + (k,), float(v)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from fractions(v, path + (i,))


def result_file(folder):
    names = [n for n in os.listdir(os.path.join(ROOT, folder)) if n.endswith("_results.json")] if os.path.isdir(os.path.join(ROOT, folder)) else []
    return json.load(open(os.path.join(ROOT, folder, names[0]))) if names else None


failed, route_gap = {}, {}
for folder in sorted(os.listdir(ROOT)):
    D = result_file(folder)
    if D is None:
        continue
    if folder.startswith("routecheck"):
        if folder.endswith("_fast") and result_file(folder[:-5] + "_full"):
            a, b = dict(fractions(D)), dict(fractions(result_file(folder[:-5] + "_full")))
            assert set(a) == set(b) and a, f"{folder}: the two routes do not report the same fractions"
            route_gap[folder[len("routecheck_"):-5]] = max(abs(a[k] - b[k]) for k in a)
    elif D.get("fast_route_ok") is False or (D.get("sanity_pass") is False and D.get("fast_route_max_abs_diff", 0.0) > 1e-3):
        failed[folder] = D["fast_route_max_abs_diff"]
if failed:
    name = lambda folder: folder[len("pilot_"):] if folder.startswith("pilot_") else folder      # route checks of the pilot carry no script name
    assert all(name(k) in route_gap for k in failed), f"a run failed the built-in comparison and has no route check: {sorted(failed)}"
    assert max(route_gap.values()) <= 0.002, f"a route check disagrees: {route_gap}"
    assert all("noreg" in k for k in failed), f"the text says all of these are models without registers: {sorted(failed)}"
    small = {k: v for k, v in failed.items() if v < 1e-2}; wide = {k: v for k, v in failed.items() if v >= 1e-2}
    put("check.n", WORDS[len(failed)]); put("check.small.n", WORDS[len(small)])
    if small:
        put("check.small.lo", sci(min(small.values()))); put("check.small.hi", sci(max(small.values())))
    if wide:
        assert list(wide) == ["pilot_G_noreg"], f"the text names the interchange run of ViT-g without registers, found {sorted(wide)}"
        put("check.wide.g", sci(wide["pilot_G_noreg"]))
    put("route.n", WORDS[len(route_gap)]); put("route.diff.max", sci(max(route_gap.values())))
    G = J("routecheck_G_noreg_full", "pilot_results.json")
    if G:
        put("route.pairs", G["args"]["pairs"])
        for swap, tag in (("swap_object", "animal"), ("swap_scene", "scene")):
            est(f"route.full.same.{tag}.g", G["used"][swap]["pix_same"]["clamp"][0]); put(f"route.full.same.{tag}.g.v", G["used"][swap]["pix_same"]["clamp"][0]["verdict"])
if noreg["g"]:
    put("pairs.noreg.g", noreg["g"]["args"]["pairs"])
    assert noreg["g"]["args"]["pairs"] == pilot["g"]["args"]["pairs"], "the text gives one number of pairs for ViT-g with and without registers"

# ---------------------------------------------------------------- what CLS reads from the registers, by block
for s in SIZES:
    R = pilot[s]
    if not R:
        continue
    ro = R["readout"]
    put(f"att.mean.{s}", f(np.mean([e["mass_reg"] for e in ro]), 2)); put(f"att.last.{s}", f(ro[-1]["mass_reg"], 2))
    put(f"att.range.{s}", f"{f(100 * min(e['mass_reg'] for e in ro), 0)}\\% to {f(100 * max(e['mass_reg'] for e in ro), 0)}\\%")
    put(f"read.const.range.{s}", f"{f(100 * min(e['const_reg'] for e in ro), 0)}\\% to {f(100 * max(e['const_reg'] for e in ro), 0)}\\%")
    last = ro[-1]
    put(f"read.ratio.last.{s}", f(last["norm_reg"] * np.sqrt(1 - last["const_reg"]) / (last["norm_patch"] * np.sqrt(1 - last["const_patch"])), 2))
for r in table("reads_by_depth_rank_correlations.csv"):
    key = {"share of CLS attention on registers": "att", "norm of the register term": "norm", "norm of its image-specific part": "spec"}[r["quantity"]]
    put(f"rho.{key}.{r['size']}", f(float(r["Spearman rho with the scene transfer owed to the step"]), 2, sign=True)); put(f"rho.steps.{r['size']}", r["depth steps"])
depth = {}
for r in table("reads_by_depth.csv"):
    depth.setdefault(r["size"], []).append((r["blocks"], float(r["scene transfer owed to reads in these blocks"])))
for s, steps in depth.items():
    top = max(steps, key=lambda t: t[1]); put(f"depth.top.{s}", f(top[1])); put(f"depth.top.blocks.{s}", top[0].replace("-", " to "))
    put(f"depth.lasttwo.{s}", f(sum(v for _, v in steps[-2:])))
    half = len(steps) // 2; put(f"depth.firsthalf.{s}", f(sum(v for _, v in steps[:half])))
    put(f"rho.depth.{s}", f(spearmanr(np.arange(len(steps)), [v for _, v in steps])[0], 2, sign=True))   # the transfer owed to a step against its depth

# ---------------------------------------------------------------- unread or redundant, the shortcut head, the controls, single tokens, steering
for s in "SBL":
    U = J(f"unread_{s}_reg", "unread_results.json")
    if U:
        e = U["erasure"]["embedding"]; first, last = e[0], e[-1]
        est(f"unread.tf.{s}", last); put(f"unread.minus.{s}", f(last["minus_sham"], sign=True)); put(f"unread.minus.{s}.ci", ci(last["minus_sham_lo90"], last["minus_sham_hi90"], sign=True))
        put(f"unread.breed.clean.{s}", f(first["clean_breed_acc"], 2)); put(f"unread.breed.erased.{s}", f(last["clean_breed_acc"], 2)); put(f"unread.share.{s}", f(100 * last["erased_share"], 0))
        put(f"unread.verdict.{s}", U["verdict"]["embedding"]); put(f"unread.allbut.{s}", f(U["joint"]["embedding"]["all_but_reg"]["value"], 4))
        put(f"unread.n.{s}", U["args"]["pairs"]); put(f"unread.tf0.{s}", f(first["tf"]))
for r in table("shortcut_register_share.csv"):
    if r["head"] == "bias_1":
        s = r["size"]
        put(f"short.share.{s}", f(float(r["register share of the route"]))); put(f"short.share.{s}.ci", ci(float(r["lo90"]), float(r["hi90"])))
        put(f"short.fall.{s}", f(float(r["fall of the pull as a share of itself"]), 2)); put(f"short.pull.{s}", f(float(r["pull, clean"]), 2))
        put(f"short.worst.{s}", f(float(r["worst group, clean"]))); put(f"short.worst.mean.{s}", f(float(r["worst group, mean registers"])))
TOKDOSE = []                                                             # every set of background tokens swapped at one site
for s in "SBL":
    for box in ("45", "62", "80"):
        C = J(f"control_box{box}_{s}_reg", "pilot_results.json")
        if C:
            for swap, tag in NAME.items():
                est(f"box.{tag}.{box}.{s}", C["used"][swap]["reg"]["clamp"][0]); put(f"box.{tag}.{box}.{s}.v", C["used"][swap]["reg"]["clamp"][0]["verdict"])
            put(f"box.patches.{box}", f(C["fbx"]["fg_interior_patches_mean"], 1)); put(f"box.acc.{box}.{s}", f(C["heads"]["grid_breed_acc"]))
    T = J(f"tokens_{s}_reg", "tokens_results.json")
    if T:
        site = sorted(T["sites"], key=int)[-1]; m = T["sites"][site]
        put(f"tok.largest.{s}", f(m["map"]["largest"], 4)); put(f"tok.positions.{s}", T["positions"]["count"]); put(f"tok.site.{s}", site)
        put(f"tok.highnorm.{s}", f(100 * m["outliers"]["share_of_tokens"], 2))
    for kind in ("reg", "noreg"):                                        # high-norm background tokens, with and without registers
        T2 = J(f"tokens_{s}_{kind}", "tokens_results.json")
        if not T2:
            continue
        m2 = T2["sites"][sorted(T2["sites"], key=int)[-1]]; o = m2["outliers"]      # the input of the last block
        put(f"tok.out.share.{kind}.{s}", f(100 * o["share_of_tokens"], 1)); put(f"tok.out.pairs.{kind}.{s}", o["pairs_with_any"])
        put("tok.pairs", T2["args"]["pairs"]); put("tok.outlier.z", f(T2["args"]["outlier_z"], 0))
        assert T2["args"]["pairs"] == int(V["tok.pairs"]), "the text gives one number of pairs for the single-token runs"
        if "mean_tf_outlier" in o:
            put(f"tok.out.tf.{kind}.{s}", f(o["mean_tf_outlier"], 4)); put(f"tok.other.tf.{kind}.{s}", f(o["mean_tf_other"], 4))
        est(f"tok.dose.norm16.{kind}.{s}", m2["dose"]["norm"]["16"], "value", nd=4); est(f"tok.dose.random16.{kind}.{s}", m2["dose"]["random"]["16"], "value", nd=4)
        TOKDOSE.extend(e for site_ in T2["sites"].values() for rule in site_["dose"].values() for e in rule.values())
    D = J(f"dream_{s}_reg", "dream_results.json")
    if D:
        row = next(r for r in D["results"]["swap_object"]["rows"] if (r["region"], r["eps_255"], r["version"]) == ("background", 4.0, "pinned"))
        est(f"dream.reg.{s}", row["registers_toward_donor"], "value"); est(f"dream.cls.{s}", row["cls_toward_donor"], "value")
        free = next(r for r in D["results"]["swap_object"]["rows"] if (r["region"], r["eps_255"], r["version"]) == ("background", 4.0, "free"))
        est(f"dream.free.reg.{s}", free["registers_toward_donor"], "value"); est(f"dream.free.cls.{s}", free["cls_toward_donor"], "value")
        put(f"dream.free.breed.{s}", f(100 * free["breed_changed"], 0)); put(f"dream.cls.moved.{s}", f(row["cls_moved"], 2)); put(f"dream.n.{s}", D["args"]["pairs"])
        put(f"dream.breed.{s}", f(100 * row["breed_changed"], 0))

if TOKDOSE:                                                              # Section 4.6: no set of background tokens swapped at one site carries the animal
    put("tok.dose.max", f(max(e["value"] for e in TOKDOSE), 3)); put("tok.dose.hi.max", f(max(e["hi90"] for e in TOKDOSE), 3))
    assert max(e["hi90"] for e in TOKDOSE) < 0.02, "the text says every such set stays below the bound for a negligible fraction"
    assert all(float(V[f"tok.out.share.noreg.{s}"]) > 3 * float(V[f"tok.out.share.reg.{s}"]) for s in "SBL"), "the text says registers remove most high-norm background tokens"

# ---------------------------------------------------------------- compute
total = 0.0
for folder in sorted(os.listdir(ROOT)):
    for name in (os.listdir(os.path.join(ROOT, folder)) if os.path.isdir(os.path.join(ROOT, folder)) else []):
        if name.endswith("_results.json"):
            total += float(json.load(open(os.path.join(ROOT, folder, name))).get("minutes", 0.0) or 0.0)
put("compute.hours", f(total / 60, 1)); put("compute.gpu", pilot["S"]["run"]["device"].replace("NVIDIA ", ""))
put("soft.torch", pilot["S"]["run"]["torch"].split("+")[0]); put("soft.timm", pilot["S"]["run"]["timm"])

# ---------------------------------------------------------------- sentences of the final draft that the numbers must bear out
def triple(key):
    """A number with its interval, read back from the strings that go into the paper."""
    clean = lambda t: t.replace("\\ensuremath{-}", "-")
    lo, hi = clean(V[key + ".ci"]).strip("[]").split(",")
    return float(clean(V[key])), float(lo), float(hi)


distilled = [s for s in SIZES if s != "g"]
if all(f"mmp.scene.{s}.ci" in V for s in SIZES) and "g" in SIZES:
    bound = float(V["mmp.scene.bound"])
    for s in SIZES:                                                      # the controls table and Section 4.3
        _, lo, hi = triple(f"mmp.scene.{s}")
        assert max(abs(lo), abs(hi)) <= bound + 1e-9, f"the text says the matched image differs from the paired image by at most {bound} in every model, found {lo}, {hi} for {s}"
        _, lo, hi = triple(f"twice.scene.{s}")
        assert lo <= 0 <= hi, f"the text says the paired value minus twice the unrelated value includes zero in every model, found {lo}, {hi} for {s}"
        for key, what in (("minus.scene", "an unrelated image"), ("regminusfour.scene", "four ordinary tokens")):
            _, lo, hi = triple(f"{key}.{s}")
            if s in distilled:
                assert lo > 0, f"the text says the registers exceed {what} in the distilled models, found {lo}, {hi} for {s}"
            else:
                assert lo <= 0 <= hi, f"the text says the registers do not exceed {what} in ViT-g, found {lo}, {hi}"
    # Section 4.3: under the additive account an unrelated image removes the scene of the base image without supplying
    # the paired one, so twice (paired - unrelated) is the scene-specific share and (2 x unrelated - paired) is what is left.
    kept = []
    for s in SIZES:
        v, lo, hi = triple(f"minus.scene.{s}")
        put(f"spec.scene.{s}", f(2 * v)); put(f"spec.scene.{s}.ci", ci(2 * lo, 2 * hi))
        verdict = "used" if 2 * lo > 0.05 else "present" if 2 * lo > 0.02 else "negligible" if max(abs(2 * lo), abs(2 * hi)) < 0.02 else "inconclusive"
        put(f"spec.scene.{s}.v", verdict); kept.append((s, verdict, 2 * lo))
        v, lo, hi = triple(f"twice.scene.{s}")
        put(f"nonspec.scene.{s}", f(-v)); put(f"nonspec.scene.{s}.ci", ci(-hi, -lo))
    assert [s for s, verdict, _ in kept if verdict == "used"] == ["L"], f"the text says the corrected fraction clears 0.05 with its whole interval in ViT-L only, found {kept}"
    assert all(lo > 0 for s, _, lo in kept if s in distilled) and dict((s, v) for s, v, _ in kept)["g"] != "used", "the text says the corrected fraction is above zero in the three smaller models"
    put("spec.scene.lo.min", f(min(float(V[f"spec.scene.{s}"]) for s in distilled))); put("spec.scene.hi.max", f(max(float(V[f"spec.scene.{s}"]) for s in distilled)))
    # Section 4.1: the calibration set, the read in the last block alone, removal in ViT-g, and the rise of the scene head
    calib = {base[s]["args"]["calib"] for s in SIZES if base[s]}
    assert len(calib) == 1, f"the text gives one size of the calibration set, found {calib}"
    put("base.calib", f"{calib.pop():,}".replace(",", "{,}"))
    last_drop = [100 * (float(V[f"mech.clean.animal.{s}"]) - float(V[f"mech.zero.last.animal.{s}"])) for s in SIZES]
    put("mech.zero.last.drop.max", f(max(last_drop), 0))
    assert max(last_drop) <= float(V["mech.zero.last.drop.max"]) + 0.05, "the text says removing the read in the last block costs at most this many points"
    assert 0.5 <= 100 * (float(V["mech.clean.animal.g"]) - float(V["mech.zero.all.animal.g"])) <= 1.5, "the text says removal costs one point in ViT-g"
    assert float(V["mech.renorm.all.animal.g"]) < float(V["mech.zero.all.animal.g"]), "the text says forbidding the attention costs more than deleting the read in ViT-g"
    rise = [100 * (float(V[f"mech.mean.all.scene.{s}"]) - float(V[f"mech.clean.scene.{s}"])) for s in distilled]
    assert all(2.5 <= r <= 4.5 for r in rise), f"the text says the scene head rises by three to four points, found {rise}"
    # Section 4.2: an unrelated image moves the embedding as far or further on animal pairs in the three smaller models
    assert all(float(V[f"sham.animal.{s}"]) >= float(V[f"reg.animal.{s}"]) for s in distilled)
    # Section 4.4: the two groups of registers touch
    assert float(V["r.scene.S.0"]) <= float(V["r.scene.max.g"]), "the text says the most variable register of ViT-S passes on no more than one of ViT-g"
    # the contribution list says about 0.01 for the background patches
    assert all(0.004 <= float(V[f"same.{kind}.animal.{s}"]) <= 0.015 for s in SIZES for kind in ("with", "without")), "the text says about 0.01"
    # Section 4.5: the last block writes most of the animal in the two small models, and little in ViT-g
    assert all(triple(f"cls.animal.{s}")[2] < 0.5 for s in ("S", "B")), "the text says the last block writes most of the animal into the output in ViT-S and ViT-B"
    assert triple("cls.animal.g")[1] > 0.85 and float(V["cls.noreg.animal.g"]) > 0.85, "the text says the class token of ViT-g is nearly final before its last block"
    # the contribution list and Limitations give ranges that run from ViT-S to ViT-L
    for key in ("reg.scene", "geo.len.scene", "base.nat.toward"):
        vals = [float(V[f"{key}.{s}"]) for s in distilled]
        assert vals[0] == min(vals) and vals[-1] == max(vals), f"the text gives {key} as a range from ViT-S to ViT-L, found {vals}"
    assert float(V["reg.animal.L"]) == max(float(V[f"reg.animal.{s}"]) for s in SIZES), "the text gives the animal fraction of ViT-L as the largest of the four"
    assert float(V["base.nat.toward.g"]) < float(V["base.nat.toward.S"]), "the text gives the value of ViT-g apart from the others, below them"
    assert all(float(V[f"unread.tf.{s}"]) < 0.02 for s in distilled), "the text says the register fraction stays small when most of the animal is erased"

# ---------------------------------------------------------------------- the optional runs
# dense.py (the register swap read on the patch outputs and by a patch head), reads.py and normalized.py.
# Their keys exist only once the runs are stored under runs/screened (python extras.py store ...), so
# without them this script writes the same numbers as before.
for s in SIZES:
    D = J(f"dense_{FOLDER[s]}_reg", "dense_results.json")
    if D:
        refc = D.get("reference", {})
        assert refc.get("same_number_of_pairs") and refc.get("largest_difference", 1.0) <= 0.001, \
            f"the dense run of ViT-{s} does not repeat the class-token fractions of the stored run: {refc}"
        put(f"dense.pairs.{s}", f"{D['args']['pairs']:,}".replace(",", "{,}")); put(f"dense.check.{s}", f"{refc['largest_difference']:.4f}")
        for kind, kn in (("swap_object", "animal"), ("swap_scene", "scene")):
            for out, on in (("cls", "cls"), ("patch_same", "same"), ("patch_diff", "diff"), ("patch_all", "all")):
                rows = D["used"][kind][out]
                paired = rows["paired"]
                est(f"dense.{on}.{kn}.{s}", paired); put(f"dense.{on}.{kn}.{s}.v", paired["verdict"])
                put(f"dense.{on}.{kn}.spec.{s}", f(2 * paired["tf_minus_unrelated"])); put(f"dense.{on}.{kn}.spec.{s}.ci", ci(2 * paired["minus_unrelated_lo90"], 2 * paired["minus_unrelated_hi90"]))
                for src in ("unrelated", "mean", "zero"):
                    est(f"dense.{on}.{kn}.{src}.{s}", rows[src])
                for src in ("paired", "unrelated", "mean", "zero"):
                    put(f"dense.{on}.{kn}.{src}.cos.{s}", f(rows[src]["cos"], 3)); put(f"dense.{on}.{kn}.{src}.rel.{s}", f(rows[src]["rel"], 3)); put(f"dense.{on}.{kn}.{src}.moved.{s}", f(rows[src]["moved"], 3))
            assert abs(D["used"][kind]["cls"]["paired"]["tf"] - float(pilot[s]["used"][kind]["reg"]["clamp"][0]["tf"])) <= 0.001, f"ViT-{s} {kind}: the class-token fraction of the dense run differs from the stored one"
    for reg, D2 in (("reg", D), ("noreg", J(f"dense_{FOLDER[s]}_noreg", "dense_results.json"))):
        if not D2:
            continue
        c = D2["clean"]["swap_scene"]
        put(f"dense.clean.score.animal.{reg}.{s}", f(c["score_animal"], 2)); put(f"dense.clean.score.background.{reg}.{s}", f(c["score_background"], 2))
        put(f"dense.clean.top.{reg}.{s}", f(100 * c["top_inside"], 0)); put(f"dense.clean.outlier.{reg}.{s}", f(100 * c["outlier_background"], 2)); put(f"dense.clean.cover.{reg}.{s}", f(100 * c["share_animal"], 0))
        H = D2.get("head_readout", {}).get("swap_scene", {})
        if H and "error" not in D2.get("patch_head", {}):
            put(f"dense.head.train.{reg}.{s}", f(D2["patch_head"]["train_accuracy"], 3)); put(f"dense.head.images.{reg}.{s}", D2["patch_head"]["images"])
            for cnd, row in H.items():
                for what, short in (("animal", "animal"), ("background", "background"), ("same_as_clean", "same"), ("miou", "miou")):
                    put(f"dense.head.{short}.{cnd}.{reg}.{s}", f(row[what], 3))
                for what in ("animal", "background"):
                    if what + "_minus_clean" in row:
                        put(f"dense.head.{what}.{cnd}.diff.{reg}.{s}", points(row[what + "_minus_clean"]))
                        put(f"dense.head.{what}.{cnd}.diff.{reg}.{s}.ci", f"[{points(row[what + '_minus_clean_lo90'])}, {points(row[what + '_minus_clean_hi90'])}]")
    Rd = J(f"reads_{FOLDER[s]}_reg", "reads_results.json")
    if Rd:
        last = max(e["block"] for e in Rd["reads"]["reg0"])
        put(f"reads.block.{s}", last + 1)
        for source in list(Rd["reads"]):
            rows = Rd["reads"][source]
            e = next(e for e in rows if e["block"] == last)
            put(f"reads.const.last.{s}.{source}", f(e["const"], 3)); put(f"reads.const.range.{s}.{source}", span([x["const"] for x in rows], 2))
            put(f"reads.specific.last.{s}.{source}", f(e["rms_specific"], 2)); put(f"reads.mass.last.{s}.{source}", f(e["mass"], 2)); put(f"reads.scene.last.{s}.{source}", f(e["scene"], 2))
    Nm = J(f"normalized_{FOLDER[s]}_reg", "normalized_results.json")
    if Nm:
        site = pilot[s]["stored"]["reg0"][-2]["site"]                    # the pre-output site, where the paper takes the constant share
        for k in range(4):
            e = next(e for e in Nm["tokens"]["measures"][f"reg{k}"] if e["site"] == site)
            assert abs(e["stream"]["const"] - pilot[s]["stored"][f"reg{k}"][-2]["const_frac"]) < 0.002, \
                f"ViT-{s} register {k}: the constant share on the stream differs between normalized.py and the stored run"
            put(f"norm.stream.{s}.{k}", f(e["stream"]["const"])); put(f"norm.after.{s}.{k}", f(e["normalized"]["const"])); put(f"norm.trimmed.{s}.{k}", f(e["trimmed"]["const"]))
            put(f"norm.topshare.{s}.{k}", f(100 * e["top_share"], 0)); put(f"norm.weight.top.{s}.{k}", f(e["ln_weight_top"], 2)); put(f"norm.weight.all.{s}.{k}", f(e["ln_weight_all"], 2))
            put(f"norm.specific.after.{s}.{k}", f(e["normalized"]["rms_specific"], 2)); put(f"norm.specific.stream.{s}.{k}", f(e["stream"]["rms_specific"], 2))

with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
    fh.write("% Written by make_numbers.py from the saved results. Do not edit by hand: run the script again.\n")
    fh.write("\\makeatletter\n")
    for key in sorted(V):
        fh.write(f"\\@namedef{{V@{key}}}{{{V[key]}}}\n")
    fh.write("\\makeatother\n")
json.dump(V, open(os.path.join(OUT, "numbers.json"), "w"), indent=0, sort_keys=True)
print(f"wrote {len(V)} numbers to {os.path.join(OUT, 'numbers.tex')}")
