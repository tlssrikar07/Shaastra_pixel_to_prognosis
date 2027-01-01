import time
import numpy as np

from config import Config
from oof_eval_lab import CACHE_DIR_NAME, apply_pp, eval_case_full, get_res_prob, load_all_cases


def hspec(wt_t=0.50, tc_t=0.50, et_t=0.50, wt_s=0.85, tc_s=0.0, et_s=0.80, wk=20, tk=15, ek=20):
    return {
        "mode": "hyst",
        "pp": {
            "wt_thr": wt_t, "tc_thr": tc_t, "et_thr": et_t,
            "min_wt_cc": 260, "min_tc_cc": 120, "min_et_vol": 100,
            "cc_conf_thr": 0.82, "et_conf_thr": 0.80,
            "wt_seed": wt_s, "tc_seed": tc_s, "et_seed": et_s,
            "wt_min_keep": wk, "tc_min_keep": tk, "et_min_keep": ek,
        },
    }


def eval_set(label, cases, f1, f2, wr, wm, spec, return_rows=False):
    den = wr + wm
    rows = []
    for c in cases:
        rp = get_res_prob(c["probs"], c["fold"], f1, f2)
        mp = c["probs"]["mednext"].astype(np.float32) / 255.0
        p = (wr * rp + wm * mp) / den
        r = eval_case_full(apply_pp(p, spec), c["gt"])
        r["fold"] = c["fold"]
        rows.append(r)

    avg = lambda k: float(np.mean([r[k] for r in rows]))
    tot = lambda k: int(np.sum([r[k] for r in rows]))
    print(
        f"{label:32s} | comp={avg('comp'):.4f} | dice={avg('mean_dice'):.4f} "
        f"(W {avg('wt_dice'):.4f} T {avg('tc_dice'):.4f} E {avg('et_dice'):.4f}) | "
        f"hd95={avg('mean_hd95'):5.2f} (W {avg('wt_hd95'):5.2f} T {avg('tc_hd95'):4.2f} E {avg('et_hd95'):4.2f}) | "
        f"LS={avg('ls'):.3f} fpV={avg('fp_vol'):5.1f} | FP={tot('et_fp'):2d} FN={tot('et_fn'):2d}",
        flush=True,
    )
    return rows if return_rows else (avg("comp"), avg("mean_dice"), avg("mean_hd95"))


def fold_compare(name_a, rows_a, name_b, rows_b):
    print(f"\n=== 5-FOLD STABILITY: {name_b} minus {name_a} ===", flush=True)
    for f in range(5):
        ra = [r for r in rows_a if r["fold"] == f]
        rb = [r for r in rows_b if r["fold"] == f]
        dc = np.mean([r["comp"] for r in rb]) - np.mean([r["comp"] for r in ra])
        dd = np.mean([r["mean_dice"] for r in rb]) - np.mean([r["mean_dice"] for r in ra])
        dh = np.mean([r["mean_hd95"] for r in rb]) - np.mean([r["mean_hd95"] for r in ra])
        dl = np.mean([r["ls"] for r in rb]) - np.mean([r["ls"] for r in ra])
        dfp = sum(r["et_fp"] for r in rb) - sum(r["et_fp"] for r in ra)
        dfn = sum(r["et_fn"] for r in rb) - sum(r["et_fn"] for r in ra)
        print(f"  Fold {f} (n={len(ra)}): d_comp={dc:+.4f} | d_dice={dd:+.4f} | d_hd95={dh:+.2f} | d_LS={dl:+.3f} | d_ET_FP={dfp:+.0f} d_ET_FN={dfn:+.0f}", flush=True)


def main():
    t0 = time.time()
    cfg = Config()
    cases = load_all_cases(cfg.work_dir / CACHE_DIR_NAME)
    orig = {
        "mode": "orig",
        "pp": {
            "wt_thr": 0.50, "tc_thr": 0.50, "et_thr": 0.45,
            "min_wt_cc": 260, "min_tc_cc": 120, "min_et_vol": 100,
            "cc_conf_thr": 0.82, "et_conf_thr": 0.80,
        },
    }
    base_h = hspec(wt_s=0.85, tc_s=0.0, et_s=0.80)

    print("\n=== 1) EXACT FT+FRESH & BLEND+FRESH vs ORIG/HYST (ALL 457) ===", flush=True)
    rows_base = eval_set("ORIG FT+FT w=1.0:0.5", cases, "ft", "ft", 1.0, 0.5, orig, return_rows=True)
    for tag, f1, f2 in [("FT+FT", "ft", "ft"), ("FT+FRESH", "ft", "fresh"), ("BLEND+FRESH", "blend", "fresh")]:
        for wr, wm in [(1.0, 0.5), (0.6, 0.4), (0.5, 0.5)]:
            eval_set(f"{tag} H(85/0/80) {wr}:{wm}", cases, f1, f2, wr, wm, base_h)

    print("\n=== 2) WT SEED CEILING (FT+FRESH, w=0.5:0.5, tc_s=0, et=0.50/0.80) ===", flush=True)
    for ws in (0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97):
        eval_set(f"WT_s={ws:.2f} wk=20", cases, "ft", "fresh", 0.5, 0.5, hspec(wt_s=ws, tc_s=0.0, et_s=0.80))
    for wk in (50, 100, 150):
        eval_set(f"WT_s=0.90 wk={wk}", cases, "ft", "fresh", 0.5, 0.5, hspec(wt_s=0.90, tc_s=0.0, et_s=0.80, wk=wk))

    print("\n=== 3) ET & TC HYSTERESIS (FT+FRESH, w=0.5:0.5, wt_s=0.90 wk=20) ===", flush=True)
    for et_t in (0.45, 0.50, 0.55):
        for es in (0.80, 0.85, 0.90):
            eval_set(f"ET low={et_t:.2f} seed={es:.2f} ek=20", cases, "ft", "fresh", 0.5, 0.5, hspec(wt_s=0.90, tc_s=0.0, et_t=et_t, et_s=es))
    for ek in (35, 50, 75):
        eval_set(f"ET low=0.50 seed=0.85 ek={ek}", cases, "ft", "fresh", 0.5, 0.5, hspec(wt_s=0.90, tc_s=0.0, et_t=0.50, et_s=0.85, ek=ek))
    for ts in (0.75, 0.80, 0.85, 0.90):
        eval_set(f"TC_s={ts:.2f} (W.90 E.50/.85)", cases, "ft", "fresh", 0.5, 0.5, hspec(wt_s=0.90, tc_s=ts, et_t=0.50, et_s=0.85))

    best_spec = hspec(wt_s=0.90, tc_s=0.80, et_t=0.50, et_s=0.85)
    rows_best = eval_set("CHECK FT+FRESH .5:.5 H(90/80/85)", cases, "ft", "fresh", 0.5, 0.5, best_spec, return_rows=True)
    fold_compare("ORIG FT+FT 1:0.5", rows_base, "FT+FRESH .5:.5 H(90/80/85)", rows_best)
    print(f"\n[DONE] {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
