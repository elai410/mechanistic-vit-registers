"""Tables behind the interpretation of the results.

Reads the result files of finished runs (default: runs/screened) and writes one CSV per
table. Nothing here runs a model. Every number is computed from what the experiment
scripts saved: the results JSON and the per-pair arrays.

The intervals use the same pigeonhole bootstrap as the experiment scripts (stats.py):
identities (animals, plates) are resampled, never pairs. Here the resampling weights are
kept as a matrix, so that two statistics, and their difference, share the same resamples.

Preset and exploratory
    The preset tests of the project are the largest held-from-site transmitted fraction
    over sites of (1) the registers on object pairs, (2) the registers on scene pairs and
    (3) the unchanged patches on object pairs, against the bounds 0.02 and 0.05. They are
    in confirmatory.csv. Every other table here was designed after the results were seen
    and is exploratory. ViT-g/14 was run after the results of the three smaller models
    were known: the same three tests and bounds are applied to it, and no prediction for
    it was written down beforehand.

Typical use
    python interpret.py                      # reads runs/screened, writes ./analysis_out
    python interpret.py --runs runs --out my_tables
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from stats import equivalence

SIZES = ("S", "B", "L", "g")


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/screened", help="folder that holds the run folders, named <script>_<size>_<reg|noreg>")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


class Runs:
    def __init__(self, root):
        self.root = root

    def folder(self, script, size, kind="reg"):
        for name in (size, size.upper()):                    # the cell for ViT-g names its folders with a capital G
            path = os.path.join(self.root, f"{script}_{name}_{kind}")
            if os.path.isdir(path):
                return path
        return os.path.join(self.root, f"{script}_{size}_{kind}")

    def has(self, script, size, kind="reg"):
        return bool(glob.glob(os.path.join(self.folder(script, size, kind), "*_results.json")))

    def res(self, script, size, kind="reg"):
        with open(glob.glob(os.path.join(self.folder(script, size, kind), "*_results.json"))[0]) as fh:
            return json.load(fh)

    def arr(self, script, size, kind="reg"):
        return np.load(glob.glob(os.path.join(self.folder(script, size, kind), "*.npz"))[0], allow_pickle=False)


def pair_ids(a, donor, sham=False):
    """The identities each pair touches, as in pilot.py."""
    p = f"swap_{donor}/"
    ids = ([("fg", a[p + "f_rec"]), ("fg", a[p + "f_don"]), ("bg", a[p + "b_rec"])] if donor == "object"
           else [("fg", a[p + "f_rec"]), ("bg", a[p + "b_rec"]), ("bg", a[p + "b_don"])])
    if sham:
        ids = ids + [("fg", a[p + "f_sham"]), ("bg", a[p + "b_sham"])]
    return ids


def weights(ids, sizes, n_boot, seed):
    """Resampling weights (n_boot, n_pairs): a pair's weight is the product of the counts
    of the identities it touches. ``sizes`` fixes how many animals and plates exist, so the
    draws are the same for every model that used the same image set."""
    n = len(ids[0][1])
    rng = np.random.default_rng(seed)
    W = np.ones((n_boot, n))
    for b in range(n_boot):
        counts = {name: rng.multinomial(size, np.full(size, 1.0 / size)) for name, size in sizes.items()}
        for name, arr in ids:
            W[b] *= counts[name][np.asarray(arr)]
    return W


def ratio(W, num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    d = W @ den
    return np.where(d > 0, (W @ num) / np.where(d > 0, d, 1.0), np.nan)


def ci(draws, level=0.90):
    d = draws[~np.isnan(draws)]
    return float(np.quantile(d, (1 - level) / 2)), float(np.quantile(d, 1 - (1 - level) / 2))


def fmt(est, draws, nd=3):
    lo, hi = ci(draws)
    return f"{est:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def plate_scenes(a, n_plates):
    """Scene category of every plate, read from the scene labels the pilot saved."""
    out = {}
    for donor in ("scene", "object"):
        p = f"swap_{donor}/"
        for u in np.unique(a[p + "b_rec"]):
            out.setdefault(int(u), int(a[p + "label_sc"][a[p + "b_rec"] == u][0]))
    return np.array([out.get(i, -1) for i in range(n_plates)])


def main():
    args = get_args()
    R = Runs(args.runs)
    os.makedirs(args.out, exist_ok=True)
    sizes_done = [s for s in SIZES if R.has("pilot", s)]
    save = lambda name, rows: pd.DataFrame(rows).to_csv(os.path.join(args.out, name), index=False)
    A = {s: R.arr("pilot", s) for s in sizes_done}
    J = {s: R.res("pilot", s) for s in sizes_done}
    SZ = {s: {"fg": int(J[s]["fbx"]["F"]), "bg": int(J[s]["fbx"]["B"])} for s in sizes_done}
    Wsham = {(s, d): weights(pair_ids(A[s], d, sham=True), SZ[s], args.boot, args.seed) for s in sizes_done for d in ("object", "scene")}

    # 1. Registers held from the first site: donor swap, sham, and how the two relate.
    rows, draws, est = [], {}, {}
    for s in sizes_done:
        a = A[s]
        for donor in ("object", "scene"):
            p, W = f"swap_{donor}/", Wsham[(s, donor)]
            den, raw, sham = a[p + "den"], a[p + "reg/clamp/num"][0], a[p + "reg_sham/clamp/num"][0]
            d_raw, d_sham = ratio(W, raw, den), ratio(W, sham, den)
            e_raw, e_sham = raw.sum() / den.sum(), sham.sum() / den.sum()
            draws[(s, donor)] = {"raw": d_raw, "sham": d_sham, "raw minus sham": d_raw - d_sham}
            est[(s, donor)] = {"raw": e_raw, "sham": e_sham, "raw minus sham": e_raw - e_sham}
            singles = sum(a[p + f"extras/reg{k}/num"] for k in range(4))
            four = a[p + "extras/four_same_patches/num"]
            e, es = J[s]["used"][f"swap_{donor}"]["reg"]["clamp"][0], J[s]["used"][f"swap_{donor}"]["reg_sham"]["clamp"][0]
            # The donor swap alone does not depend on the sham image, so its interval is the run's own (pair identities only).
            # Every quantity that involves the sham is resampled over the sham image's identities too.
            rows.append({"size": s, "pairs": donor, "n_pairs": len(den), "donor swap": f"{e['tf']:+.3f} [{e['lo90']:+.3f}, {e['hi90']:+.3f}]", "sham": fmt(e_sham, d_sham),
                         "donor swap minus sham": fmt(e_raw - e_sham, d_raw - d_sham), "donor swap minus twice the sham": fmt(e_raw - 2 * e_sham, d_raw - 2 * d_sham),
                         "sham / donor swap": round(e_sham / e_raw, 2), "off-axis: donor swap": round(e["off"], 3), "off-axis: sham": round(es["off"], 3),
                         "four single registers summed minus joint": fmt(singles.sum() / den.sum() - e_raw, ratio(W, singles, den) - d_raw),
                         "registers minus four unchanged patches": fmt(e_raw - four.sum() / den.sum(), d_raw - ratio(W, four, den)),
                         "species head": f"{e['tf_species']:+.3f} [{e['tf_species_lo90']:+.3f}, {e['tf_species_hi90']:+.3f}]",
                         "breed head": f"{e['tf_breed']:+.3f} [{e['tf_breed_lo90']:+.3f}, {e['tf_breed_hi90']:+.3f}]",
                         "scene head": f"{e['tf_scene']:+.3f} [{e['tf_scene_lo90']:+.3f}, {e['tf_scene_hi90']:+.3f}]",
                         "final registers toward donor": round(e["tf_final_registers"], 3)})
    save("registers_by_size.csv", rows)
    rows = []
    for donor in ("object", "scene"):
        for kind in ("raw", "sham", "raw minus sham"):
            for hi_, lo_ in (("B", "S"), ("L", "S"), ("L", "B"), ("g", "S"), ("g", "B"), ("g", "L")):
                if hi_ in sizes_done and lo_ in sizes_done:
                    dd = draws[(hi_, donor)][kind] - draws[(lo_, donor)][kind]
                    rows.append({"pairs": donor, "quantity": kind, "difference": f"{hi_} minus {lo_}", "value": fmt(est[(hi_, donor)][kind] - est[(lo_, donor)][kind], dd),
                                 "share of resamples at or below zero": round(float(np.mean(dd <= 0)), 3)})
    save("registers_size_differences.csv", rows)

    # 2. Geometry: how large is the change a register swap causes, and where does it point.
    rows = []
    for s in sizes_done:
        a = A[s]
        for donor in ("object", "scene"):
            p = f"swap_{donor}/"
            den = a[p + "den"].astype(float)
            W = Wsham[(s, donor)][: min(args.boot, 1000)]
            for g in ("reg", "reg_sham"):
                num, off = a[p + f"{g}/clamp/num"][0].astype(float), a[p + f"{g}/clamp/off"][0].astype(float)
                r2 = num ** 2 / den + off ** 2 * den           # squared length of the change caused by the swap
                p2 = den - 2 * num + r2                         # squared length of the rest of the donor-recipient difference
                rows.append({"size": s, "pairs": donor, "swap": g, "rms distance donor to recipient": round(float(np.sqrt(den.mean())), 2),
                             "rms change caused by the swap": round(float(np.sqrt(r2.mean())), 2), "change / distance": round(float(np.sqrt(r2.mean() / den.mean())), 3),
                             "share of squared distance": fmt(r2.sum() / den.sum(), ratio(W, r2, den))[1:], "transmitted fraction": round(float(num.sum() / den.sum()), 3),
                             "median cosine, change against the rest": round(float(np.median((num - r2) / np.sqrt(r2 * p2))), 3),
                             "median cosine, change against the axis": round(float(np.median(num / np.sqrt(r2 * den))), 3)})
    save("register_geometry.csv", rows)

    # 3. The sham by its relation to the donor: third scene category, donor's category, donor's plate.
    rows, p = [], "swap_scene/"
    for s in sizes_done:
        a, W = A[s], Wsham[(s, "scene")]
        sc = plate_scenes(a, SZ[s]["bg"])
        den, raw, sham = a[p + "den"].astype(float), a[p + "reg/clamp/num"][0].astype(float), a[p + "reg_sham/clamp/num"][0].astype(float)
        bs, bd = a[p + "b_sham"], a[p + "b_don"]
        strata = {"third scene category": sc[bs] != sc[bd], "donor's scene category, other plate": (sc[bs] == sc[bd]) & (bs != bd), "donor's plate, other animal": bs == bd}
        base = None
        for name, m in strata.items():
            es, er = sham[m].sum() / den[m].sum(), raw[m].sum() / den[m].sum()
            ds, dr = ratio(W[:, m], sham[m], den[m]), ratio(W[:, m], raw[m], den[m])
            row = {"size": s, "sham image": name, "n_pairs": int(m.sum()), "sham": fmt(es, ds), "donor swap in the same pairs": fmt(er, dr),
                   "sham / donor swap": f"{es / er:.2f} [{np.nanquantile(ds / dr, 0.05):.2f}, {np.nanquantile(ds / dr, 0.95):.2f}]"}
            if base is None:
                base = (es, ds)
            else:
                row["sham minus the sham from a third category"] = fmt(es - base[0], ds - base[1])
            rows.append(row)
    save("sham_by_relation_to_donor.csv", rows)

    # 4. Patches and CLS, with and without registers (same pairs in both models).
    rows = []
    for s in sizes_done:
        if not R.has("pilot", s, "noreg"):
            continue
        a, n = A[s], R.arr("pilot", s, "noreg")
        last = len(a["sites"]) - 2
        for donor in ("object", "scene"):
            p = f"swap_{donor}/"
            W = weights(pair_ids(a, donor), SZ[s], args.boot, args.seed)
            for g, i, label in (("pix_same", 0, "unchanged patches, held from the first site"), ("cls", last, f"CLS stream, held from site {int(a['sites'][last])}"),
                                ("pix_diff", last, f"changed patches, held from site {int(a['sites'][last])}")):
                na, da, nn, dn = a[p + f"{g}/clamp/num"][i], a[p + "den"], n[p + f"{g}/clamp/num"][i], n[p + "den"]
                ea, en, xa, xn = na.sum() / da.sum(), nn.sum() / dn.sum(), ratio(W, na, da), ratio(W, nn, dn)
                rows.append({"size": s, "pairs": donor, "quantity": label, "with registers": fmt(ea, xa), "verdict with": equivalence(*ci(xa), 0.02, 0.05),
                             "without registers": fmt(en, xn), "verdict without": equivalence(*ci(xn), 0.02, 0.05), "with minus without": fmt(ea - en, xa - xn)})
    save("patches_and_cls_with_without_registers.csv", rows)

    # 5. One row per register.
    rows = []
    for s in sizes_done:
        a, r = A[s], J[s]
        last, pre = int(a["sites"][-1]), int(a["sites"][-2])
        pr = R.res("probes", s) if R.has("probes", s) else None
        gates = None
        if R.has("gate", s):
            strict = sorted(R.res("gate", s)["readers"]["cls"]["rows"], key=lambda x: x["lambda"])[-1]
            gates = np.array(strict["gates"])
        for k in range(4):
            st = {e["site"]: e for e in r["stored"][f"reg{k}"]}
            row = {"size": s, "register": k, "constant share, last site": round(st[last]["const_frac"], 3), f"constant share, site before the end": round(st[pre]["const_frac"], 3),
                   "of what varies before the end: animal": round(st[pre]["fg"], 2), "scene": round(st[pre]["bg"], 2), "interaction": round(st[pre]["inter"], 2)}
            for donor in ("scene", "object"):
                p, W = f"swap_{donor}/", Wsham[(s, donor)]
                den, n1, sh = a[p + "den"], a[p + f"extras/reg{k}/num"], a[p + f"extras/reg{k}_sham/num"]
                own = r["used_extras"][f"swap_{donor}"][f"reg{k}"]                       # the run's own value and interval
                row[f"{donor} pairs: this register alone"] = f"{own['tf']:+.3f} [{own['lo90']:+.3f}, {own['hi90']:+.3f}]"
                row[f"{donor} pairs: alone minus its sham"] = fmt((n1 - sh).sum() / den.sum(), ratio(W, n1 - sh, den))
            if pr is not None:
                for lab in ("breed", "scene"):
                    pe = {e["site"]: e for e in pr["probes"][lab][f"reg{k}"]}
                    row[f"{lab} probe, site before the end"] = round(pe[pre]["acc"], 3)
                    row[f"{lab} probe, last site"] = round(pe[last]["acc"], 3)
                    row[f"{lab} probe control, last site"] = round(pe[last]["control"], 3)
            if gates is not None:
                row["blocks whose read gate stays open at the strictest penalty"] = " ".join(str(b) for b in np.where(gates[:, k] > 0.5)[0])
            rows.append(row)
    save("per_register.csv", rows)

    # 6. Reads by depth: what CLS receives from the registers in each block, next to how much of
    #    the scene transfer is lost when the hold on the registers starts one step later.
    rows, rows_rho = [], []
    from scipy.stats import spearmanr
    for s in sizes_done:
        r = J[s]
        ro = {e["block"]: e for e in r["readout"]}
        cl = {e["site"]: e["tf"] for e in r["used"]["swap_scene"]["reg"]["clamp"]}
        sites = sorted(cl)
        cols = {"reads": [], "mass": [], "norm": [], "vary": []}
        for i in range(len(sites) - 1):
            blocks = list(range(sites[i], sites[i + 1]))
            mass = float(np.mean([ro[b]["mass_reg"] for b in blocks]))
            norm = float(np.mean([ro[b]["norm_reg"] for b in blocks]))
            vary = float(np.mean([ro[b]["norm_reg"] * np.sqrt(max(0.0, 1 - ro[b]["const_reg"])) for b in blocks]))
            vary_p = float(np.mean([ro[b]["norm_patch"] * np.sqrt(max(0.0, 1 - ro[b]["const_patch"])) for b in blocks]))
            read = cl[sites[i]] - cl[sites[i + 1]]
            for kk, v in (("reads", read), ("mass", mass), ("norm", norm), ("vary", vary)):
                cols[kk].append(v)
            rows.append({"size": s, "blocks": f"{blocks[0]}" if len(blocks) == 1 else f"{blocks[0]}-{blocks[-1]}", "scene transfer owed to reads in these blocks": round(read, 4),
                         "share of CLS attention on registers": round(mass, 3), "constant share of the register term": round(float(np.mean([ro[b]["const_reg"] for b in blocks])), 3),
                         "norm of the register term": round(norm, 2), "norm of its image-specific part": round(vary, 2), "norm of the image-specific part of the patch term": round(vary_p, 2)})
        for kk, name in (("mass", "share of CLS attention on registers"), ("norm", "norm of the register term"), ("vary", "norm of its image-specific part")):
            rho, pv = spearmanr(cols[kk], cols["reads"])
            rows_rho.append({"size": s, "depth steps": len(cols["reads"]), "quantity": name, "Spearman rho with the scene transfer owed to the step": round(float(rho), 2), "p": round(float(pv), 4)})
    save("reads_by_depth.csv", rows)
    save("reads_by_depth_rank_correlations.csv", rows_rho)

    # 7. Is the register share of the scene transfer carried by a few plates, animals or directions?
    rows, p = [], "swap_scene/"
    for s in sizes_done:
        a = A[s]
        sc = plate_scenes(a, SZ[s]["bg"])
        den, raw, sham = a[p + "den"].astype(float), a[p + "reg/clamp/num"][0].astype(float), a[p + "reg_sham/clamp/num"][0].astype(float)
        br, bd, fr = a[p + "b_rec"], a[p + "b_don"], a[p + "f_rec"]
        ind_r, ind_d = sc[br] < 5, sc[bd] < 5
        row = {"size": s, "all pairs": round(raw.sum() / den.sum(), 3)}
        for name, m in (("indoor to indoor", ind_r & ind_d), ("outdoor to outdoor", ~ind_r & ~ind_d), ("indoor to outdoor", ind_r & ~ind_d), ("outdoor to indoor", ~ind_r & ind_d)):
            row[name] = round(raw[m].sum() / den[m].sum(), 3)
            row[name + ", minus sham"] = round((raw[m] - sham[m]).sum() / den[m].sum(), 3)
            row[name + ", pairs"] = int(m.sum())
        lop = [raw[(br != b) & (bd != b)].sum() / den[(br != b) & (bd != b)].sum() for b in range(SZ[s]["bg"])]
        los = [raw[(sc[br] != c) & (sc[bd] != c)].sum() / den[(sc[br] != c) & (sc[bd] != c)].sum() for c in range(10)]
        per_plate = np.array([raw[br == b].sum() / den[br == b].sum() for b in np.unique(br)])
        per_animal = np.array([raw[fr == f].sum() / den[fr == f].sum() for f in np.unique(fr)])
        row.update({"leave one plate out, smallest": round(min(lop), 3), "leave one plate out, largest": round(max(lop), 3), "leave one scene out, smallest": round(min(los), 3),
                    "leave one scene out, largest": round(max(los), 3), "recipient plates": len(per_plate), "recipient plates above 0.02": int((per_plate > 0.02).sum()),
                    "smallest recipient plate": round(per_plate.min(), 3), "largest recipient plate": round(per_plate.max(), 3), "animals": len(per_animal),
                    "animals above zero": int((per_animal > 0).sum()), "share of pairs above zero": round(float(np.mean(raw > 0)), 3)})
        rows.append(row)
    save("register_scene_share_robustness.csv", rows)

    # 8. The preset tests: the largest fraction over sites, held from a site on, with its verdict.
    rows = []
    for s in sizes_done:
        for kind in ("reg", "noreg"):
            if not R.has("pilot", s, kind):
                continue
            r = J[s] if kind == "reg" else R.res("pilot", s, kind)
            for donor, g in (("swap_object", "reg"), ("swap_scene", "reg"), ("swap_object", "pix_same"), ("swap_scene", "pix_same")):
                if g not in r["used"][donor]:
                    continue
                for mode in ("clamp", "single"):
                    es = r["used"][donor][g][mode][:-1]
                    e = max(es, key=lambda x: x["tf"])
                    rows.append({"size": s, "registers": kind == "reg", "pairs": donor[5:], "group": g, "mode": mode, "preset test": mode == "clamp" and (g == "reg" or donor == "swap_object"),
                                 "site of the largest": e["site"], "largest": round(e["tf"], 4), "lo90": round(e["lo90"], 4), "hi90": round(e["hi90"], 4), "verdict": e["verdict"],
                                 "sites called used": " ".join(str(x["site"]) for x in es if x["verdict"] == "used"), "sites called negligible": sum(x["verdict"] == "negligible" for x in es), "sites": len(es)})
    save("confirmatory.csv", rows)

    # 9. Shortcut: the fall of the pull under mean registers next to the register share of the route.
    rows = []
    for s in sizes_done:
        if not R.has("shortcut", s):
            continue
        sc_ = R.res("shortcut", s)
        for b in [k.split("/")[1] for k in sc_["grid"] if k.startswith("mean_registers/") and "balanced" not in k]:
            clean, mean = sc_["grid"][f"clean/{b}/cls"]["pull"]["value"], sc_["grid"][f"mean_registers/{b}/cls"]["pull"]["value"]
            e, sh = sc_["route"]["reg"]["clamp"][0][f"{b}/cls"], sc_["route"]["reg_sham"]["clamp"][0][f"{b}/cls"]
            rows.append({"size": s, "head": b, "pull, clean": round(clean, 3), "pull, mean registers": round(mean, 3), "fall of the pull as a share of itself": round((clean - mean) / clean, 3),
                         "register share of the route": round(e["tf"], 3), "lo90": round(e["lo90"], 3), "hi90": round(e["hi90"], 3), "sham": round(sh["tf"], 3), "twice the sham": round(2 * sh["tf"], 3),
                         "worst group, clean": round(sc_["grid"][f"clean/{b}/cls"]["worst"]["value"], 3), "worst group, mean registers": round(sc_["grid"][f"mean_registers/{b}/cls"]["worst"]["value"], 3)})
    save("shortcut_register_share.csv", rows)

    # 10. Remove versus replace, as one flat table.
    rows = []
    for s in sizes_done:
        if not R.has("mechanism", s):
            continue
        m = R.res("mechanism", s)
        for donor in m["results"]:
            cl = m["results"][donor]["clean"]
            for e in m["results"][donor]["rows"]:
                rows.append({"size": s, "pairs": donor[5:], "edit": e["operation"], "blocks": e["span"], "moved": round(e["moved"], 3), "moved lo90": round(e["moved_lo90"], 3), "moved hi90": round(e["moved_hi90"], 3),
                             "toward donor": round(e["tf"], 3), "toward donor lo90": round(e["tf_lo90"], 3), "toward donor hi90": round(e["tf_hi90"], 3), "off axis": round(e["off"], 3), "cosine to clean": round(e["cosine"], 4),
                             "species acc": round(e["species_acc"], 3), "breed acc": round(e["breed_acc"], 3), "scene acc": round(e["scene_acc"], 3), "clean species acc": round(cl["species_acc"], 3),
                             "clean breed acc": round(cl["breed_acc"], 3), "clean scene acc": round(cl["scene_acc"], 3), "breed changed": round(e["breed_changed"], 3), "scene changed": round(e["scene_changed"], 3)})
    save("remove_versus_replace.csv", rows)
    print(f"wrote {len(os.listdir(args.out))} tables to {args.out} for sizes {', '.join(sizes_done)}")


if __name__ == "__main__":
    main()
