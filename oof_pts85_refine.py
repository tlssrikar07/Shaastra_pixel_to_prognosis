import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, find_objects, label as cc_label

from config import Config
from oof_pts85_sweep import (
    CACHE_DIR_NAME,
    EPS_F,
    STRUCT,
    blend_probs,
    eval_case_pts85,
    filter_cc_hyst,
    load_fold_cases,
    make_spec,
    print_row,
    summarize,
)


def filter_wt_refined(wt_p, p):
    wt_thr = p["wt_thr"]
    wk = p.get("wk", 10)
    wt_seed = p.get("wt_seed", 0.0)
    lg_min_vol = p.get("lg_min_vol", 0)
    lg_meanp = p.get("lg_meanp", 0.0)

    mask = wt_p > wt_thr
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    if n > 0:
        for cid, sl in enumerate(find_objects(lbl), 1):
            if sl is None:
                continue
            comp = lbl[sl] == cid
            vol = int(comp.sum())
            if vol < wk:
                continue
            if wt_seed > 0.0 or lg_meanp > 0.0:
                vals = wt_p[sl][comp]
                if wt_seed > 0.0 and float(vals.max()) < wt_seed:
                    continue
                if lg_meanp > 0.0 and vol >= lg_min_vol and float(vals.mean()) < lg_meanp:
                    continue
            out[sl] |= comp

    sat_thr = p.get("sat_thr", None)
    if sat_thr is not None:
        sat_min = p.get("sat_min", 10)
        sat_max = p.get("sat_max", 150)
        sat_seed = p.get("sat_seed", 0.0)
        sat_max_dist = p.get("sat_max_dist", 0.0)
        dt = distance_transform_edt(~out) if (sat_max_dist > 0.0 and out.any()) else None
        clbl, cn = cc_label(wt_p > sat_thr, structure=STRUCT)
        if cn > 0:
            for cid, sl in enumerate(find_objects(clbl), 1):
                if sl is None:
                    continue
                comp = clbl[sl] == cid
                if np.any(out[sl] & comp):
                    continue
                vol = int(comp.sum())
                if vol < sat_min or vol > sat_max:
                    continue
                if sat_seed > 0.0 and float(wt_p[sl][comp].max()) < sat_seed:
                    continue
                if dt is not None and float(dt[sl][comp].min()) > sat_max_dist:
                    continue
                out[sl] |= comp
    return out


def apply_pp_refine(probs, p):
    wt_clean = filter_wt_refined(probs[0], p)
    tc_clean = filter_cc_hyst((probs[1] > p["tc_thr"]) & wt_clean, probs[1], p["tc_seed"], p["tk"], 0.0)
    et_mask = filter_cc_hyst((probs[2] > p["et_thr"]) & tc_clean, probs[2], p["et_seed"], p["ek"], 0.0)
    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    return seg


def eval_ref(item):
    c, spec = item
    p = blend_probs(c["probs"], c["fold"], spec)
    seg = apply_pp_refine(p, spec["pp"])
    return eval_case_pts85(c, seg)


def run_pass_ref(fold_dirs, specs, tag, max_workers=4):
    t0 = time.time()
    all_rows = {s["name"]: [] for s in specs}
    for fold in range(5):
        tf = time.time()
        cases, nb = load_fold_cases(fold_dirs[fold], fold)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for s in specs:
                all_rows[s["name"]].extend(list(ex.map(eval_ref, ((c, s) for c in cases))))
        print(f"[{tag}] Fold {fold} ({len(cases)} cases, {nb/1e6:.0f} MB): {len(specs)} cfgs in {(time.time()-tf):.1f}s (tot {(time.time()-t0)/60:.1f}m)", flush=True)
        del cases
        gc.collect()
    return all_rows


def rp(
    wt_t=0.50, tc_t=0.50, et_t=0.50,
    wt_s=0.0, tc_s=0.85, et_s=0.80,
    wk=10, tk=15, ek=20,
    lg_min_vol=0, lg_meanp=0.0,
    sat_thr=None, sat_min=10, sat_max=150, sat_seed=0.0, sat_max_dist=0.0,
):
    return {
        "wt_thr": wt_t, "tc_thr": tc_t, "et_thr": et_t,
        "wt_seed": wt_s, "tc_seed": tc_s, "et_seed": et_s,
        "wk": wk, "tk": tk, "ek": ek,
        "lg_min_vol": lg_min_vol, "lg_meanp": lg_meanp,
        "sat_thr": sat_thr, "sat_min": sat_min, "sat_max": sat_max,
        "sat_seed": sat_seed, "sat_max_dist": sat_max_dist,
    }


def fp_stress(st, mult):
    return st["pts_85"] - (mult - 1.0) * (10.0 - st["fp_pts"])


def main():
    t0 = time.time()
    cfg = Config()
    cache_root = cfg.work_dir / CACHE_DIR_NAME
    fold_dirs = {f: [] for f in range(5)}
    for mf in sorted(cache_root.glob("*/meta.json")):
        meta = json.loads(mf.read_text())
        fold_dirs[int(meta["fold"])].append(mf)
    assert sum(len(v) for v in fold_dirs.values()) == 457
    print(f"[INIT] 457 cases indexed | per fold: {[len(fold_dirs[f]) for f in range(5)]}", flush=True)

    anchor_pp = rp(wt_t=0.50, wt_s=0.85, wk=20)
    sec1 = [
        make_spec("FT(15m) 40/25/35", "ft", (0.40, 0.25, 0.35), pp=anchor_pp),
        make_spec("HYB(15m) 40/25/35", "hyb", (0.40, 0.25, 0.35), pp=anchor_pp),
        make_spec("BLEND(18m) 40/25/35", "blend", (0.40, 0.25, 0.35), pp=anchor_pp),
        make_spec("FT(15m) 35/25/40", "ft", (0.35, 0.25, 0.40), pp=anchor_pp),
        make_spec("HYB(15m) 35/25/40", "hyb", (0.35, 0.25, 0.40), pp=anchor_pp),
        make_spec("BLEND(18m) 35/25/40", "blend", (0.35, 0.25, 0.40), pp=anchor_pp),
        make_spec("BLEND(18m) 40/20/40", "blend", (0.40, 0.20, 0.40), pp=anchor_pp),
        make_spec("BLEND(18m) 35/20/45", "blend", (0.35, 0.20, 0.45), pp=anchor_pp),
        make_spec("BLEND(18m) 30/25/45", "blend", (0.30, 0.25, 0.45), pp=anchor_pp),
        make_spec("BLEND(18m) 45/20/35", "blend", (0.45, 0.20, 0.35), pp=anchor_pp),
        make_spec("BLEND(18m) 35/30/35", "blend", (0.35, 0.30, 0.35), pp=anchor_pp),
        make_spec("FT(15m) 40/20/40", "ft", (0.40, 0.20, 0.40), pp=anchor_pp),
        make_spec("FT(15m) 35/20/45", "ft", (0.35, 0.20, 0.45), pp=anchor_pp),
    ]

    rows_a = run_pass_ref(fold_dirs, sec1, tag="REF-A", max_workers=4)
    summaries = {}
    print("\n=== SEC 1: 15m (FT/HYB) vs 18m (BLEND) & HIGH SEGRESNET WEIGHTS (H 85/85/80) ===", flush=True)
    for s in sec1:
        st = summarize(s["name"], rows_a[s["name"]])
        summaries[s["name"]] = st
        print_row(st)

    best_s1 = max(sec1, key=lambda s: summaries[s["name"]]["pts_85"])
    print(f"\n[PICKED FOR SEC 2] {best_s1['name']} (pts_85={summaries[best_s1['name']]['pts_85']:.3f})", flush=True)

    def bs(name, pp_dict):
        return make_spec(
            name, best_s1["res_var"], best_s1["w_wt"], mode="hyst", pp=pp_dict,
            agg=best_s1.get("agg", "prob"), eps=best_s1.get("eps", EPS_F),
            w_tc=best_s1["w_tc"], w_et=best_s1["w_et"],
        )

    sec2 = [
        bs("ANC W50 s85 wk20", rp(wt_t=0.50, wt_s=0.85, wk=20)),
        bs("W50 s80 wk20 mp62(all)", rp(wt_t=0.50, wt_s=0.80, wk=20, lg_min_vol=1, lg_meanp=0.62)),
        bs("W50 s80 wk20 lg200 mp65", rp(wt_t=0.50, wt_s=0.80, wk=20, lg_min_vol=200, lg_meanp=0.65)),
        bs("W50 s0 wk10", rp(wt_t=0.50, wt_s=0.0, wk=10)),
        bs("W48 s0 wk10", rp(wt_t=0.48, wt_s=0.0, wk=10)),
        bs("W45 s0 wk10", rp(wt_t=0.45, wt_s=0.0, wk=10)),
        bs("W45 s0 wk1", rp(wt_t=0.45, wt_s=0.0, wk=1)),
        bs("W45 s0 wk25", rp(wt_t=0.45, wt_s=0.0, wk=25)),
        bs("W45 s0 wk10 lg200 mp62", rp(wt_t=0.45, wt_s=0.0, wk=10, lg_min_vol=200, lg_meanp=0.62)),
        bs("W45 s0 wk10 lg200 mp65", rp(wt_t=0.45, wt_s=0.0, wk=10, lg_min_vol=200, lg_meanp=0.65)),
        bs("W45 s0 wk10 lg500 mp65", rp(wt_t=0.45, wt_s=0.0, wk=10, lg_min_vol=500, lg_meanp=0.65)),
        bs("W42 s0 wk10", rp(wt_t=0.42, wt_s=0.0, wk=10)),
        bs("W40 s0 wk10", rp(wt_t=0.40, wt_s=0.0, wk=10)),
        bs("W40 s0 wk10 lg500 mp65", rp(wt_t=0.40, wt_s=0.0, wk=10, lg_min_vol=500, lg_meanp=0.65)),
        bs("DUAL W50/s0 + S42<=150 wk10", rp(wt_t=0.50, wt_s=0.0, wk=10, sat_thr=0.42, sat_min=10, sat_max=150)),
        bs("DUAL W50/s0 + S40<=150 wk10", rp(wt_t=0.50, wt_s=0.0, wk=10, sat_thr=0.40, sat_min=10, sat_max=150)),
        bs("DUAL W50/s0 + S35<=150 wk10", rp(wt_t=0.50, wt_s=0.0, wk=10, sat_thr=0.35, sat_min=10, sat_max=150)),
        bs("DUAL W50/s0 + S40<=150 d<=30", rp(wt_t=0.50, wt_s=0.0, wk=10, sat_thr=0.40, sat_min=10, sat_max=150, sat_max_dist=30.0)),
        bs("DUAL W50/s80 lg500mp65+S40<=150", rp(wt_t=0.50, wt_s=0.80, wk=10, lg_min_vol=500, lg_meanp=0.65, sat_thr=0.40, sat_min=10, sat_max=150)),
        bs("DUAL W52/s0 lg500mp65+S42<=150", rp(wt_t=0.52, wt_s=0.0, wk=10, lg_min_vol=500, lg_meanp=0.65, sat_thr=0.42, sat_min=10, sat_max=150)),
        bs("DUAL W50/s0 lg500mp65+S40<=150d30", rp(wt_t=0.50, wt_s=0.0, wk=10, lg_min_vol=500, lg_meanp=0.65, sat_thr=0.40, sat_min=10, sat_max=150, sat_max_dist=30.0)),
        bs("W45 s0 wk10 TC45 ET45", rp(wt_t=0.45, tc_t=0.45, et_t=0.45, wt_s=0.0, wk=10)),
        bs("W45 s0 wk10 TC50 ET45", rp(wt_t=0.45, tc_t=0.50, et_t=0.45, wt_s=0.0, wk=10)),
        bs("W45 s0 wk10 TC50 ET55", rp(wt_t=0.45, tc_t=0.50, et_t=0.55, wt_s=0.0, wk=10)),
        bs("W45 s0 wk10 TC55 ET50", rp(wt_t=0.45, tc_t=0.55, et_t=0.50, wt_s=0.0, wk=10)),
    ]

    rows_b = run_pass_ref(fold_dirs, sec2, tag="REF-B", max_workers=4)
    print(f"\n=== SEC 2: DECOUPLED WT, SIZE-AWARE MEANP & TC/ET THR ON [{best_s1['name']}] ===", flush=True)
    for s in sec2:
        st = summarize(s["name"], rows_b[s["name"]])
        summaries[s["name"]] = st
        print_row(st)

    print("\n=== TOP 8 ROBUSTNESS CHECK (1.0x vs 1.5x vs 2.0x FP PENALTY & FOLD WINS vs ANC) ===", flush=True)
    anc_rows = rows_b["ANC W50 s85 wk20"]
    top8 = sorted(sec2, key=lambda s: summaries[s["name"]]["pts_85"], reverse=True)[:8]
    for s in top8:
        st = summaries[s["name"]]
        rr = rows_b[s["name"]]
        wins = 0
        fdeltas = []
        for f in range(5):
            a = np.mean([r["pts_85"] for r in anc_rows if r["fold"] == f])
            b = np.mean([r["pts_85"] for r in rr if r["fold"] == f])
            d = b - a
            fdeltas.append(d)
            wins += int(d > 0)
        print(
            f"{st['name']:34s} | 1.0x={st['pts_85']:6.3f} | 1.5x={fp_stress(st, 1.5):6.3f} | 2.0x={fp_stress(st, 2.0):6.3f} | "
            f"wins={wins}/5 | min_d={min(fdeltas):+.3f} "
            f"({', '.join(f'{d:+.2f}' for d in fdeltas)})",
            flush=True,
        )

    best_name = max(sec2, key=lambda s: summaries[s["name"]]["pts_85"])["name"]
    best_spec = next(s for s in sec2 if s["name"] == best_name)
    pd.DataFrame(sorted(summaries.values(), key=lambda x: -x["pts_85"])).to_csv("oof_pts85_refine_summary.csv", index=False)
    pd.DataFrame(rows_b[best_name]).to_csv("oof_pts85_refine_best_per_case.csv", index=False)
    Path("oof_pts85_refine_winner.json").write_text(json.dumps({"summary": summaries[best_name], "spec": best_spec}, indent=2))
    print(f"\n[WINNER] {best_name} | pts_85={summaries[best_name]['pts_85']:.3f} | saved oof_pts85_refine_*.{{csv,json}} | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
