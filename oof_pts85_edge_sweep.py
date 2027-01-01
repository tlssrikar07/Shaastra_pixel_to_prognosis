import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from oof_pts85_sweep import (
    CACHE_DIR_NAME,
    STRUCT,
    blend_probs,
    eval_case_pts85,
    filter_cc_hyst,
    load_fold_cases,
    make_spec,
)


def filter_wt_edge(wt_p, g_wt, p):
    det_thr = p["det_thr"]
    wk = p.get("wk", 10)
    wt_seed = p.get("wt_seed", 0.0)
    lg_min_vol = p.get("lg_min_vol", 0)
    lg_stat = p.get("lg_stat", "mean")
    lg_thr = p.get("lg_thr", 0.0)
    trim_core = p.get("trim_core", 0.0)
    trim_min_vol = p.get("trim_min_vol", 500)
    keep_top = p.get("keep_top_if_empty", False)

    mask = wt_p > det_thr
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    gt_drop, fp_drop = 0, 0
    best_sc, best_cid = -1.0, None

    if n > 0:
        for cid, sl in enumerate(find_objects(lbl), 1):
            if sl is None:
                continue
            comp = lbl[sl] == cid
            vol = int(comp.sum())
            if vol < wk:
                continue
            vals = wt_p[sl][comp]
            if wt_seed > 0.0 and float(vals.max()) < wt_seed:
                continue

            sc = 1.0
            if lg_thr > 0.0 and vol >= lg_min_vol:
                if lg_stat == "mean":
                    sc = float(vals.mean())
                elif lg_stat == "mean_core":
                    cv = vals[vals > 0.50]
                    sc = float(cv.mean()) if cv.size else 0.0
                elif lg_stat == "p75":
                    sc = float(np.percentile(vals, 75))
                elif lg_stat == "frac50":
                    sc = float((vals > 0.50).mean())
                else:
                    raise ValueError(lg_stat)
                if sc > best_sc:
                    best_sc, best_cid = sc, cid
                if sc < lg_thr:
                    if np.any(g_wt[sl] & comp):
                        gt_drop += 1
                    else:
                        fp_drop += 1
                    continue

            if trim_core > det_thr and vol >= trim_min_vol:
                sub = comp & (wt_p[sl] > trim_core)
                out[sl] |= sub if sub.any() else comp
            else:
                out[sl] |= comp

    if keep_top and (not out.any()) and (best_cid is not None):
        out = lbl == best_cid
    return out, gt_drop, fp_drop


def eval_edge_one(item):
    c, p = item
    wt_clean, gt_drop, fp_drop = filter_wt_edge(c["blend"][0], c["g_wt"], p)
    tc_clean = filter_cc_hyst((c["blend"][1] > 0.50) & wt_clean, c["blend"][1], 0.85, 15, 0.0)
    et_mask = filter_cc_hyst((c["blend"][2] > 0.50) & tc_clean, c["blend"][2], 0.80, 20, 0.0)
    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    r = eval_case_pts85(c, seg)
    r["gt_drop"] = gt_drop
    r["fp_drop"] = fp_drop
    r["wt_fn"] = int(c["g_wt"].any() and (not wt_clean.any()))
    return r


def ep(
    name,
    det_thr=0.40,
    wk=10,
    wt_seed=0.0,
    lg_min_vol=500,
    lg_stat="mean",
    lg_thr=0.65,
    trim_core=0.0,
    trim_min_vol=500,
    keep_top=True,
):
    return {
        "name": name,
        "det_thr": det_thr,
        "wk": wk,
        "wt_seed": wt_seed,
        "lg_min_vol": lg_min_vol,
        "lg_stat": lg_stat,
        "lg_thr": lg_thr,
        "trim_core": trim_core,
        "trim_min_vol": trim_min_vol,
        "keep_top_if_empty": keep_top,
    }


def summarize_edge(name, rows):
    m = lambda k: float(np.mean([r[k] for r in rows]))
    s = lambda k: int(np.sum([r[k] for r in rows]))
    pts_85, fp_pts = m("pts_85"), m("fp_pts")
    return {
        "name": name,
        "pts_85": pts_85,
        "pts_65": m("pts_65"),
        "sens_pts": m("sens_pts"),
        "fp_pts": fp_pts,
        "fp_15x": pts_85 - 0.5 * (10.0 - fp_pts),
        "fp_20x": pts_85 - 1.0 * (10.0 - fp_pts),
        "hits": s("hits"),
        "n_gt": s("n_gt"),
        "fp_tot_cm3": float(np.sum([r["fp_cm3"] for r in rows])),
        "wt_dice": m("wt_dice"),
        "tc_dice": m("tc_dice"),
        "et_dice": m("et_dice"),
        "wt_hd95": m("wt_hd95"),
        "tc_hd95": m("tc_hd95"),
        "et_hd95": m("et_hd95"),
        "et_fp": s("et_fp"),
        "et_fn": s("et_fn"),
        "wt_fn": s("wt_fn"),
        "gt_drop": s("gt_drop"),
        "fp_drop": s("fp_drop"),
    }


def main():
    t0 = time.time()
    cfg = Config()
    cache_root = cfg.work_dir / CACHE_DIR_NAME
    fold_dirs = {f: [] for f in range(5)}
    for mf in sorted(cache_root.glob("*/meta.json")):
        fold_dirs[int(json.loads(mf.read_text())["fold"])].append(mf)
    assert sum(len(v) for v in fold_dirs.values()) == 457

    base_spec = make_spec("FT15_40_25_35", "ft", (0.40, 0.25, 0.35), pp=None)
    cfgs = [
        # Anchors from refine run
        ep("ANC W50 s85 wk20", det_thr=0.50, wk=20, wt_seed=0.85, lg_thr=0.0, keep_top=False),
        ep("REF W40 wk10 lg500 mp65", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.65, keep_top=False),
        ep("W40 wk10 lg500 mp65 safe", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.65, keep_top=True),
        # Lower det_thr & wk edge
        ep("W40 wk5  lg500 mp65", det_thr=0.40, wk=5,  lg_min_vol=500, lg_thr=0.65),
        ep("W40 wk1  lg500 mp65", det_thr=0.40, wk=1,  lg_min_vol=500, lg_thr=0.65),
        ep("W35 wk10 lg500 mp65", det_thr=0.35, wk=10, lg_min_vol=500, lg_thr=0.65),
        ep("W35 wk5  lg500 mp65", det_thr=0.35, wk=5,  lg_min_vol=500, lg_thr=0.65),
        ep("W35 wk1  lg500 mp65", det_thr=0.35, wk=1,  lg_min_vol=500, lg_thr=0.65),
        ep("W30 wk10 lg500 mp65", det_thr=0.30, wk=10, lg_min_vol=500, lg_thr=0.65),
        ep("W30 wk5  lg500 mp65", det_thr=0.30, wk=5,  lg_min_vol=500, lg_thr=0.65),
        ep("W25 wk10 lg500 mp65", det_thr=0.25, wk=10, lg_min_vol=500, lg_thr=0.65),
        # Higher lg_thr & lg_min_vol edge (at W40 and W35)
        ep("W40 wk10 lg500 mp68", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.68),
        ep("W40 wk10 lg500 mp70", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.70),
        ep("W40 wk10 lg500 mp72", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.72),
        ep("W40 wk10 lg500 mp75", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.75),
        ep("W40 wk10 lg300 mp68", det_thr=0.40, wk=10, lg_min_vol=300, lg_thr=0.68),
        ep("W40 wk10 lg300 mp70", det_thr=0.40, wk=10, lg_min_vol=300, lg_thr=0.70),
        ep("W40 wk10 lg800 mp68", det_thr=0.40, wk=10, lg_min_vol=800, lg_thr=0.68),
        ep("W40 wk10 lg1000 mp68", det_thr=0.40, wk=10, lg_min_vol=1000, lg_thr=0.68),
        ep("W35 wk5  lg500 mp68", det_thr=0.35, wk=5,  lg_min_vol=500, lg_thr=0.68),
        ep("W35 wk5  lg500 mp70", det_thr=0.35, wk=5,  lg_min_vol=500, lg_thr=0.70),
        # Alternative large-blob statistics (robust to border dilution)
        ep("W40 wk10 lg500 mcore75", det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="mean_core", lg_thr=0.75),
        ep("W40 wk10 lg500 mcore78", det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="mean_core", lg_thr=0.78),
        ep("W40 wk10 lg500 p75_80",  det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="p75", lg_thr=0.80),
        ep("W40 wk10 lg500 f50_75",  det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="frac50", lg_thr=0.75),
        # Decoupled detection + tight p>0.50 boundary trim on large tumors
        ep("W40 wk10 lg500 mp65 TRIM50", det_thr=0.40, wk=10, lg_min_vol=500, lg_thr=0.65, trim_core=0.50, trim_min_vol=500),
        ep("W40 wk5  lg500 mp68 TRIM50", det_thr=0.40, wk=5,  lg_min_vol=500, lg_thr=0.68, trim_core=0.50, trim_min_vol=500),
        ep("W35 wk5  lg500 mp65 TRIM50", det_thr=0.35, wk=5,  lg_min_vol=500, lg_thr=0.65, trim_core=0.50, trim_min_vol=500),
        ep("W35 wk5  lg500 mp68 TRIM50", det_thr=0.35, wk=5,  lg_min_vol=500, lg_thr=0.68, trim_core=0.50, trim_min_vol=500),
        ep("W35 wk5  lg300 mp68 TRIM50", det_thr=0.35, wk=5,  lg_min_vol=300, lg_thr=0.68, trim_core=0.50, trim_min_vol=300),
        ep("W30 wk5  lg500 mp68 TRIM50", det_thr=0.30, wk=5,  lg_min_vol=500, lg_thr=0.68, trim_core=0.50, trim_min_vol=500),
    ]

    all_rows = {p["name"]: [] for p in cfgs}
    for fold in range(5):
        tf = time.time()
        cases, _ = load_fold_cases(fold_dirs[fold], fold)
        for c in cases:
            c["blend"] = blend_probs(c.pop("probs"), fold, base_spec)
        with ThreadPoolExecutor(max_workers=4) as ex:
            for p in cfgs:
                all_rows[p["name"]].extend(list(ex.map(eval_edge_one, ((c, p) for c in cases))))
        print(f"[EDGE] Fold {fold} ({len(cases)} cases): {len(cfgs)} cfgs in {(time.time()-tf):.1f}s (tot {(time.time()-t0)/60:.1f}m)", flush=True)
        del cases
        gc.collect()

    sums = [summarize_edge(p["name"], all_rows[p["name"]]) for p in cfgs]
    print("\n=== EDGE SWEEP RESULTS (FT15m 40/25/35, n=457, pts_85) ===", flush=True)
    for st in sums:
        print(
            f"{st['name']:28s} | 85={st['pts_85']:6.3f} (r={st['pts_65']:6.3f} s={st['sens_pts']:5.3f}[{st['hits']:3d}] "
            f"fp={st['fp_pts']:5.3f}[{st['fp_tot_cm3']:5.1f}]) | "
            f"WD={st['wt_dice']:.4f} WH={st['wt_hd95']:4.2f} | "
            f"drop(FP/GT)={st['fp_drop']:3d}/{st['gt_drop']:2d} WTFN={st['wt_fn']:2d} ET={st['et_fp']}/{st['et_fn']}",
            flush=True,
        )

    print("\n=== TOP 10 BY pts_85 (STRESS & 5-FOLD STABILITY vs REF W40 wk10 lg500 mp65) ===", flush=True)
    ref_rows = all_rows["REF W40 wk10 lg500 mp65"]
    top10 = sorted(sums, key=lambda x: -x["pts_85"])[:10]
    for st in top10:
        rr = all_rows[st["name"]]
        fd = [
            float(np.mean([r["pts_85"] for r in rr if r["fold"] == f]) - np.mean([r["pts_85"] for r in ref_rows if r["fold"] == f]))
            for f in range(5)
        ]
        wins = sum(1 for d in fd if d > 0)
        print(
            f"{st['name']:28s} | 1.0x={st['pts_85']:6.3f} 1.5x={st['fp_15x']:6.3f} 2.0x={st['fp_20x']:6.3f} | "
            f"vsREF wins={wins}/5 ({', '.join(f'{d:+.2f}' for d in fd)})",
            flush=True,
        )

    best = max(sums, key=lambda x: x["pts_85"])
    best_cfg = next(p for p in cfgs if p["name"] == best["name"])
    pd.DataFrame(sorted(sums, key=lambda x: -x["pts_85"])).to_csv("oof_pts85_edge_summary.csv", index=False)
    Path("oof_pts85_edge_winner.json").write_text(json.dumps({"summary": best, "pp": best_cfg, "weights": [0.40, 0.25, 0.35], "res_variant": "ft"}, indent=2))
    print(f"\n[WINNER] {best['name']} | pts_85={best['pts_85']:.3f} | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
