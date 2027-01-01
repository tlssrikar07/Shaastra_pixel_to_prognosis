import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from losses_metrics import _dice, _hd95_3d, postprocess_probs
from oof_eval_lab import CACHE_DIR_NAME

STRUCT = np.ones((3, 3, 3), dtype=np.uint8)
EPS_F = 1e-4


def load_fold_cases(dirs, fold):
    cases = []
    nbytes = 0
    for mf in dirs:
        meta = json.loads(mf.read_text())
        cdir = mf.parent
        probs = {k: np.load(cdir / f"{k}.npy") for k in meta["keys"]}
        assert "mednext" in probs and "segresnet" in probs, f"{meta['case_id']}: missing arch"
        if fold == 0:
            assert "res_main" in probs and "res_fresh" in probs, f"{meta['case_id']}: F0 keys"
        elif fold in (1, 2):
            assert "res_ft" in probs and "res_fresh" in probs, f"{meta['case_id']}: F{fold} keys"
        else:
            assert "res_main" in probs, f"{meta['case_id']}: F{fold} keys"

        gt = np.load(cdir / "gt.npy")
        g_wt = gt > 0
        g_tc = (gt == 1) | (gt == 3) | (gt == 4)
        g_et = (gt == 3) | (gt == 4)
        gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
        gt_objs = [(cid, sl) for cid, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]

        nbytes += sum(v.nbytes for v in probs.values()) + gt.nbytes + gt_cc.nbytes
        cases.append({
            "case_id": meta["case_id"],
            "fold": fold,
            "probs": probs,
            "g_wt": g_wt,
            "g_tc": g_tc,
            "g_et": g_et,
            "gt_cc": gt_cc,
            "n_gt": n_gt,
            "gt_objs": gt_objs,
        })
    return cases, nbytes


def get_res_f32(probs, fold, variant):
    if fold == 0:
        ft, fr = probs["res_main"], probs["res_fresh"]
    elif fold in (1, 2):
        ft, fr = probs["res_ft"], probs["res_fresh"]
    else:
        return probs["res_main"].astype(np.float32) * (1.0 / 255.0)

    if variant == "ft":
        return ft.astype(np.float32) * (1.0 / 255.0)
    if variant == "fresh":
        return fr.astype(np.float32) * (1.0 / 255.0)
    if variant == "hyb":
        # Fold 0 fresh (+0.0077 comp), Fold 1 ft, Fold 2 fresh (+0.0052 ens boost)
        return (ft if fold == 1 else fr).astype(np.float32) * (1.0 / 255.0)
    return (ft.astype(np.float32) + fr.astype(np.float32)) * (0.5 / 255.0)


def blend_probs(probs, fold, spec):
    w_res, w_mn, w_seg = spec["w_wt"], spec["w_tc"], spec["w_et"]
    # Per-region weights: each entry is (res_w, mn_w, seg_w) for WT, TC, ET
    need_r = (w_res[0] + w_mn[0] + w_seg[0]) > 0
    arr_r = get_res_f32(probs, fold, spec["res_var"]) if any(x[0] > 0 for x in (w_res, w_mn, w_seg)) else None
    arr_m = probs["mednext"].astype(np.float32) * (1.0 / 255.0) if any(x[1] > 0 for x in (w_res, w_mn, w_seg)) else None
    arr_s = probs["segresnet"].astype(np.float32) * (1.0 / 255.0) if any(x[2] > 0 for x in (w_res, w_mn, w_seg)) else None
    assert all(sum(w) > 0 for w in (w_res, w_mn, w_seg))

    same_w = (w_res == w_mn == w_seg)
    agg = spec.get("agg", "prob")
    eps = spec.get("eps", EPS_F)

    def combine_pair(items, w_tup):
        den = w_tup[0] + w_tup[1] + w_tup[2]
        if agg == "logit":
            acc = None
            for w, a in zip(w_tup, items):
                if w <= 0:
                    continue
                pc = np.clip(a, eps, 1.0 - eps)
                lg = np.log(pc / (1.0 - pc))
                acc = lg * (w / den) if acc is None else (acc + lg * (w / den))
            return 1.0 / (1.0 + np.exp(-np.clip(acc, -20.0, 20.0)))
        acc = None
        for w, a in zip(w_tup, items):
            if w <= 0:
                continue
            acc = a * (w / den) if acc is None else (acc + a * (w / den))
        return acc

    if same_w:
        return combine_pair((arr_r, arr_m, arr_s), w_res)

    out = np.empty((3,) + (arr_r if arr_r is not None else (arr_m if arr_m is not None else arr_s)).shape[1:], dtype=np.float32)
    for ch, wtup in enumerate((w_res, w_mn, w_seg)):
        ch_items = (
            arr_r[ch] if arr_r is not None else None,
            arr_m[ch] if arr_m is not None else None,
            arr_s[ch] if arr_s is not None else None,
        )
        out[ch] = combine_pair(ch_items, wtup)
    return out


def filter_cc_hyst(mask, prob, seed_thr=0.0, min_keep=1, mean_thr=0.0):
    if seed_thr <= 0.0 and min_keep <= 1 and mean_thr <= 0.0:
        return mask
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    if n == 0:
        return out
    for cid, sl in enumerate(find_objects(lbl), 1):
        if sl is None:
            continue
        comp = lbl[sl] == cid
        vol = int(comp.sum())
        if vol < min_keep:
            continue
        if seed_thr > 0.0 or mean_thr > 0.0:
            vals = prob[sl][comp]
            if seed_thr > 0.0 and float(vals.max()) < seed_thr:
                continue
            if mean_thr > 0.0 and float(vals.mean()) < mean_thr:
                continue
        out[sl] |= comp
    return out


def apply_pp_v2(probs, spec):
    if spec["mode"] == "orig":
        return postprocess_probs(probs, **spec["pp"])

    p = spec["pp"]
    wt_p, tc_p, et_p = probs[0], probs[1], probs[2]
    wt_clean = filter_cc_hyst(wt_p > p["wt_thr"], wt_p, p["wt_seed"], p["wk"], p.get("wt_meanp", 0.0))
    tc_clean = filter_cc_hyst((tc_p > p["tc_thr"]) & wt_clean, tc_p, p["tc_seed"], p["tk"], 0.0)

    et_raw = (et_p > p["et_thr"]) & tc_clean
    et_mode = p.get("et_mode", "hyst")
    if et_mode == "none":
        et_mask = et_raw
    elif et_mode == "global_gate":
        et_mask = et_raw.copy()
        vol = int(et_mask.sum())
        if 0 < vol < p.get("et_gvol", 100) and float(et_p[et_mask].max()) < p.get("et_gconf", 0.85):
            et_mask[:] = False
    else:
        et_mask = filter_cc_hyst(et_raw, et_p, p["et_seed"], p["ek"], 0.0)

    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    return seg


def eval_case_pts85(c, seg):
    p_wt = seg > 0
    p_tc = (seg == 1) | (seg == 3)
    p_et = seg == 3
    g_wt, g_tc, g_et = c["g_wt"], c["g_tc"], c["g_et"]

    wt_d = _dice(p_wt, g_wt)
    tc_d = _dice(p_tc, g_tc)
    et_d = _dice(p_et, g_et)

    wt_h = _hd95_3d(p_wt, g_wt)
    tc_h = _hd95_3d(p_tc, g_tc)
    et_h = _hd95_3d(p_et, g_et)

    wt_hc, tc_hc, et_hc = min(wt_h, 100.0), min(tc_h, 100.0), min(et_h, 100.0)
    s_wt = 0.7 * wt_d * 100.0 + 0.3 * (100.0 - wt_hc)
    s_tc = 0.7 * tc_d * 100.0 + 0.3 * (100.0 - tc_hc)
    s_et = 0.7 * et_d * 100.0 + 0.3 * (100.0 - et_hc)
    pts_65 = 0.20 * s_wt + 0.20 * s_tc + 0.25 * s_et

    gt_cc, n_gt = c["gt_cc"], c["n_gt"]
    if n_gt == 0:
        hits, ls = 0, 1.0
    else:
        hits = sum(1 for cid, sl in c["gt_objs"] if np.any(p_wt[sl] & (gt_cc[sl] == cid)))
        ls = hits / n_gt

    pr_cc, _ = cc_label(p_wt, structure=STRUCT)
    fp_vol = 0
    for cid, sl in enumerate(find_objects(pr_cc), 1):
        if sl is None:
            continue
        comp = pr_cc[sl] == cid
        if not np.any(g_wt[sl] & comp):
            fp_vol += int(comp.sum())
    fp_cm3 = fp_vol / 1000.0
    fp_pts = 10.0 * max(0.0, 1.0 - fp_cm3 / 10.0)
    sens_pts = 10.0 * ls

    return {
        "case_id": c["case_id"],
        "fold": c["fold"],
        "pts_85": pts_65 + sens_pts + fp_pts,
        "pts_65": pts_65,
        "sens_pts": sens_pts,
        "fp_pts": fp_pts,
        "wt_dice": wt_d,
        "tc_dice": tc_d,
        "et_dice": et_d,
        "wt_hd95": wt_hc,
        "tc_hd95": tc_hc,
        "et_hd95": et_hc,
        "wt_hd95_raw": wt_h,
        "tc_hd95_raw": tc_h,
        "et_hd95_raw": et_h,
        "hits": hits,
        "n_gt": n_gt,
        "fp_cm3": fp_cm3,
        "et_fp": int((not g_et.any()) and p_et.any()),
        "et_fn": int(g_et.any() and (not p_et.any())),
    }


def eval_one(item):
    c, spec = item
    p = blend_probs(c["probs"], c["fold"], spec)
    seg = apply_pp_v2(p, spec)
    return eval_case_pts85(c, seg)


def run_pass(fold_dirs, specs, tag, max_workers=4):
    t0 = time.time()
    all_rows = {s["name"]: [] for s in specs}
    for fold in range(5):
        tf = time.time()
        cases, nb = load_fold_cases(fold_dirs[fold], fold)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for s in specs:
                rows = list(ex.map(eval_one, ((c, s) for c in cases)))
                all_rows[s["name"]].extend(rows)
        print(f"[{tag}] Fold {fold} ({len(cases)} cases, {nb/1e6:.0f} MB): {len(specs)} cfgs in {(time.time()-tf):.1f}s (tot {(time.time()-t0)/60:.1f}m)", flush=True)
        del cases
        gc.collect()
    return all_rows


def summarize(name, rows):
    n = len(rows)
    m = lambda k: float(np.mean([r[k] for r in rows]))
    s = lambda k: int(np.sum([r[k] for r in rows]))
    return {
        "name": name,
        "pts_85": m("pts_85"),
        "pts_65": m("pts_65"),
        "sens_pts": m("sens_pts"),
        "fp_pts": m("fp_pts"),
        "hits": s("hits"),
        "n_gt": s("n_gt"),
        "fp_tot_cm3": float(np.sum([r["fp_cm3"] for r in rows])),
        "wt_dice": m("wt_dice"),
        "tc_dice": m("tc_dice"),
        "et_dice": m("et_dice"),
        "mean_dice": (m("wt_dice") + m("tc_dice") + m("et_dice")) / 3.0,
        "wt_hd95": m("wt_hd95"),
        "tc_hd95": m("tc_hd95"),
        "et_hd95": m("et_hd95"),
        "et_fp": s("et_fp"),
        "et_fn": s("et_fn"),
        "n": n,
    }


def print_row(st):
    print(
        f"{st['name']:34s} | 85={st['pts_85']:6.3f} (r={st['pts_65']:6.3f} s={st['sens_pts']:5.3f} [{st['hits']}/{st['n_gt']}] "
        f"fp={st['fp_pts']:5.3f} [{st['fp_tot_cm3']:5.1f}]) | "
        f"D={st['wt_dice']:.4f}/{st['tc_dice']:.4f}/{st['et_dice']:.4f} | "
        f"Hc={st['wt_hd95']:4.2f}/{st['tc_hd95']:4.2f}/{st['et_hd95']:4.2f} | "
        f"FP={st['et_fp']:2d} FN={st['et_fn']:2d}",
        flush=True,
    )


def make_spec(name, res_var, w, mode="hyst", pp=None, agg="prob", eps=EPS_F, w_tc=None, w_et=None):
    return {
        "name": name,
        "res_var": res_var,
        "w_wt": w,
        "w_tc": w if w_tc is None else w_tc,
        "w_et": w if w_et is None else w_et,
        "agg": agg,
        "eps": eps,
        "mode": mode,
        "pp": pp,
    }


def hp(wt_t=0.50, tc_t=0.50, et_t=0.50, wt_s=0.85, tc_s=0.85, et_s=0.80, wk=20, tk=15, ek=20, wt_meanp=0.0, et_mode="hyst", et_gvol=100, et_gconf=0.85):
    return {
        "wt_thr": wt_t, "tc_thr": tc_t, "et_thr": et_t,
        "wt_seed": wt_s, "tc_seed": tc_s, "et_seed": et_s,
        "wk": wk, "tk": tk, "ek": ek,
        "wt_meanp": wt_meanp,
        "et_mode": et_mode,
        "et_gvol": et_gvol,
        "et_gconf": et_gconf,
    }


def main():
    t0 = time.time()
    cfg = Config()
    cache_root = cfg.work_dir / CACHE_DIR_NAME
    assert cache_root.is_dir(), f"Missing cache: {cache_root}"

    fold_dirs = {f: [] for f in range(5)}
    for mf in sorted(cache_root.glob("*/meta.json")):
        meta = json.loads(mf.read_text())
        fold_dirs[int(meta["fold"])].append(mf)
    total = sum(len(v) for v in fold_dirs.values())
    print(f"[INIT] {total} cases indexed from {cache_root} | per fold: {[len(fold_dirs[f]) for f in range(5)]}", flush=True)
    assert total == 457

    orig_pp = {
        "wt_thr": 0.50, "tc_thr": 0.50, "et_thr": 0.45,
        "min_wt_cc": 260, "min_tc_cc": 120, "min_et_vol": 100,
        "cc_conf_thr": 0.82, "et_conf_thr": 0.80,
    }
    std_h = hp()

    sec1 = [
        make_spec("BASE FT+MN 1:0.5 ORIG", "ft", (1.0, 0.5, 0.0), mode="orig", pp=orig_pp),
        make_spec("1A ResUNet(FT) H(85/85/80)", "ft", (1.0, 0.0, 0.0), pp=std_h),
        make_spec("1A ResUNet(FRESH) H(85/85/80)", "fresh", (1.0, 0.0, 0.0), pp=std_h),
        make_spec("1A MedNeXt H(85/85/80)", "ft", (0.0, 1.0, 0.0), pp=std_h),
        make_spec("1A SegResNet H(85/85/80)", "ft", (0.0, 0.0, 1.0), pp=std_h),
        make_spec("2A FT+MN 60:40 ORIG", "ft", (0.6, 0.4, 0.0), mode="orig", pp=orig_pp),
        make_spec("2A FT+MN 60:40 H(85/85/80)", "ft", (0.6, 0.4, 0.0), pp=std_h),
    ]

    sec2 = [
        make_spec("3A FT (45/30/25)", "ft", (0.45, 0.30, 0.25), pp=std_h),
        make_spec("3A FRESH (45/30/25)", "fresh", (0.45, 0.30, 0.25), pp=std_h),
        make_spec("3A HYB (45/30/25)", "hyb", (0.45, 0.30, 0.25), pp=std_h),
        make_spec("3A BLEND (45/30/25)", "blend", (0.45, 0.30, 0.25), pp=std_h),
        make_spec("3A BLEND (50/30/20)", "blend", (0.50, 0.30, 0.20), pp=std_h),
        make_spec("3A BLEND (40/30/30)", "blend", (0.40, 0.30, 0.30), pp=std_h),
        make_spec("3A BLEND (34/33/33)", "blend", (0.34, 0.33, 0.33), pp=std_h),
        make_spec("3A BLEND (50/25/25)", "blend", (0.50, 0.25, 0.25), pp=std_h),
        make_spec("3A BLEND (40/25/35)", "blend", (0.40, 0.25, 0.35), pp=std_h),
        make_spec("3A BLEND (35/35/30)", "blend", (0.35, 0.35, 0.30), pp=std_h),
        make_spec("3A BLEND PERREG_A", "blend", (0.35, 0.30, 0.35), w_tc=(0.40, 0.30, 0.30), w_et=(0.50, 0.35, 0.15), pp=std_h),
        make_spec("3A BLEND PERREG_B", "blend", (0.35, 0.25, 0.40), w_tc=(0.40, 0.30, 0.30), w_et=(0.45, 0.40, 0.15), pp=std_h),
        make_spec("3A BLEND (40/30/30) LOGIT 1e-3", "blend", (0.40, 0.30, 0.30), pp=std_h, agg="logit", eps=1e-3),
        make_spec("3A BLEND (40/30/30) LOGIT 1e-4", "blend", (0.40, 0.30, 0.30), pp=std_h, agg="logit", eps=1e-4),
    ]

    pass_a_specs = sec1 + sec2
    rows_a = run_pass(fold_dirs, pass_a_specs, tag="PASS-A", max_workers=4)
    summaries = {}

    print("\n=== SECTION 1: BASELINES & SINGLE ARCHS (n=457, pts_85) ===", flush=True)
    for s in sec1:
        st = summarize(s["name"], rows_a[s["name"]])
        summaries[s["name"]] = st
        print_row(st)

    print("\n=== SECTION 2: 3-ARCH MIX, WEIGHTS, PER-REGION & LOGIT (n=457, H 85/85/80) ===", flush=True)
    for s in sec2:
        st = summarize(s["name"], rows_a[s["name"]])
        summaries[s["name"]] = st
        print_row(st)

    best_s2_spec = max(sec2, key=lambda s: summaries[s["name"]]["pts_85"])
    print(f"\n[PICKED FOR SEC 3] {best_s2_spec['name']} (pts_85={summaries[best_s2_spec['name']]['pts_85']:.3f})", flush=True)

    def bs(name, pp_dict):
        return make_spec(
            name,
            best_s2_spec["res_var"],
            best_s2_spec["w_wt"],
            mode="hyst",
            pp=pp_dict,
            agg=best_s2_spec.get("agg", "prob"),
            eps=best_s2_spec.get("eps", EPS_F),
            w_tc=best_s2_spec["w_tc"],
            w_et=best_s2_spec["w_et"],
        )

    sec3 = [
        bs("PP RAW 50/50/50 (no CC)", hp(wt_s=0.0, tc_s=0.0, et_s=0.0, wk=1, tk=1, ek=1, et_mode="none")),
        bs("PP WT45 s=0.0 wk=10", hp(wt_t=0.45, wt_s=0.0, wk=10)),
        bs("PP WT45 s=0.65 wk=10", hp(wt_t=0.45, wt_s=0.65, wk=10)),
        bs("PP WT45 s=0.75 wk=10", hp(wt_t=0.45, wt_s=0.75, wk=10)),
        bs("PP WT50 s=0.65 wk=10", hp(wt_s=0.65, wk=10)),
        bs("PP WT50 s=0.70 wk=10", hp(wt_s=0.70, wk=10)),
        bs("PP WT50 s=0.75 wk=10", hp(wt_s=0.75, wk=10)),
        bs("PP WT50 s=0.75 wk=20", hp(wt_s=0.75, wk=20)),
        bs("PP WT50 s=0.80 wk=10", hp(wt_s=0.80, wk=10)),
        bs("PP WT50 s=0.80 wk=20", hp(wt_s=0.80, wk=20)),
        bs("PP WT50 s=0.85 wk=20 TC=0.0", hp(wt_s=0.85, tc_s=0.0, wk=20)),
        bs("PP WT50 s=0.80 mp=0.62", hp(wt_s=0.80, wk=20, wt_meanp=0.62)),
        bs("PP WT50 s=0.80 mp=0.66", hp(wt_s=0.80, wk=20, wt_meanp=0.66)),
        bs("PP WT50 s=0.80 ET=s0.85 ek20", hp(wt_s=0.80, wk=20, et_s=0.85, ek=20)),
        bs("PP WT50 s=0.80 ET=s0.85 ek50", hp(wt_s=0.80, wk=20, et_s=0.85, ek=50)),
        bs("PP WT50 s=0.80 ET=g100/0.85", hp(wt_s=0.80, wk=20, et_mode="global_gate", et_gvol=100, et_gconf=0.85)),
    ]

    rows_b = run_pass(fold_dirs, sec3, tag="PASS-B", max_workers=4)
    print(f"\n=== SECTION 3: pts_85 POST-PROCESSING ON [{best_s2_spec['name']}] ===", flush=True)
    for s in sec3:
        st = summarize(s["name"], rows_b[s["name"]])
        summaries[s["name"]] = st
        print_row(st)

    all_specs = {s["name"]: s for s in (pass_a_specs + sec3)}
    all_rows = {**rows_a, **rows_b}
    best_name = max(summaries, key=lambda k: summaries[k]["pts_85"])
    best_spec = all_specs[best_name]
    print(f"\n=== WINNER: {best_name} | pts_85={summaries[best_name]['pts_85']:.3f} ===", flush=True)

    for ref_name in ("BASE FT+MN 1:0.5 ORIG", "2A FT+MN 60:40 H(85/85/80)"):
        ra_all, rb_all = all_rows[ref_name], all_rows[best_name]
        print(f"\n--- 5-FOLD DELTA: [{best_name}] minus [{ref_name}] ---", flush=True)
        for f in range(5):
            ra = [r for r in ra_all if r["fold"] == f]
            rb = [r for r in rb_all if r["fold"] == f]
            d85 = np.mean([r["pts_85"] for r in rb]) - np.mean([r["pts_85"] for r in ra])
            dr = np.mean([r["pts_65"] for r in rb]) - np.mean([r["pts_65"] for r in ra])
            ds = np.mean([r["sens_pts"] for r in rb]) - np.mean([r["sens_pts"] for r in ra])
            dfp = np.mean([r["fp_pts"] for r in rb]) - np.mean([r["fp_pts"] for r in ra])
            efp = sum(r["et_fp"] for r in rb) - sum(r["et_fp"] for r in ra)
            efn = sum(r["et_fn"] for r in rb) - sum(r["et_fn"] for r in ra)
            print(f"  Fold {f} (n={len(ra)}): d85={d85:+.3f} (reg={dr:+.3f} sens={ds:+.3f} fp={dfp:+.3f}) | dET_FP={efp:+d} dET_FN={efn:+d}", flush=True)

    pd.DataFrame(sorted(summaries.values(), key=lambda x: -x["pts_85"])).to_csv("oof_pts85_summary.csv", index=False)
    pd.DataFrame(all_rows[best_name]).to_csv("oof_pts85_best_per_case.csv", index=False)
    Path("oof_pts85_winner.json").write_text(json.dumps({"summary": summaries[best_name], "spec": best_spec}, indent=2))
    print(f"\n[SAVED] oof_pts85_summary.csv | oof_pts85_winner.json | oof_pts85_best_per_case.csv | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
