import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from eval_r2_ft15m import WEIGHTS, apply_pp, score_seg
from oof_pts85_sweep import STRUCT


def load_timing(dirs):
    out = {}
    for k, d in dirs.items():
        tf = d / "timing.json"
        if tf.is_file():
            out[k] = json.loads(tf.read_text())
    return out


def est_finals_min(combo, timings):
    t2 = timings["2x"]
    t4 = timings.get("4x")
    t8 = timings.get("8x")
    overhead = max(0.0, t2["mean_sec_per_case"] - sum(t2["arch_mean_sec"].values()))
    sec = overhead
    for arch, tta in zip(("res5", "mn5", "seg5"), combo):
        if tta == "2x":
            sec += t2["arch_mean_sec"][arch]
        elif tta == "4x":
            sec += t4["arch_mean_sec"][arch] if t4 else 2.0 * t2["arch_mean_sec"][arch]
        elif tta == "8x":
            if t4 and t8 and t8.get("comp4_arch_mean_sec", {}).get(arch, 0) > 0:
                sec += t4["arch_mean_sec"][arch] + t8["comp4_arch_mean_sec"][arch]
            else:
                sec += 4.0 * t2["arch_mean_sec"][arch]
    return sec * 115.0 / 60.0


def main():
    t0 = time.time()
    cfg = Config()
    dirs = {
        "2x": Path("/mnt/win_data/p2p_r2_ft15m_2x"),
        "4x": Path("/mnt/win_data/p2p_r2_ft15m_4x"),
        "8x": Path("/mnt/win_data/p2p_r2_ft15m_8x"),
    }
    avail = {k: d for k, d in dirs.items() if (d / "timing.json").is_file()}
    assert "2x" in avail, "Missing 2x probs dir"
    timings = load_timing(avail)

    gt_map = {
        re.search(r"(R2-\d+)", str(p), re.I).group(1).upper(): p
        for p in sorted((Path.home() / "p2p_round2/test_labels").rglob("*.nii*"))
        if re.search(r"(R2-\d+)", str(p), re.I)
    }
    cids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    assert len(cids) == 115

    lock_pp = dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)
    anc_pp = dict(det_thr=0.50, wk=20, wt_seed=0.85, lg_min_vol=0, lg_thr=0.0, keep_top_if_empty=False)

    combos = [("2x", "2x", "2x")]
    if "4x" in avail:
        combos += [("4x", "2x", "4x"), ("4x", "4x", "4x")]
    if "4x" in avail and "8x" in avail:
        combos += [
            ("8x", "2x", "4x"),
            ("4x", "2x", "8x"),
            ("8x", "4x", "4x"),
            ("8x", "2x", "8x"),
            ("8x", "4x", "8x"),
            ("8x", "8x", "8x"),
        ]
    est_map = {c: est_finals_min(c, timings) for c in combos}

    def run_case(cid):
        gt = nib.load(str(gt_map[cid])).get_fdata()
        g_wt = gt > 0
        g_tc = (gt == 1) | (gt == 3) | (gt == 4)
        g_et = (gt == 3) | (gt == 4)
        gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
        gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]

        loaded = {}
        for t in avail:
            loaded[t] = {
                a: np.load(avail[t] / a / f"{cid}.npy").astype(np.float32)
                for a in ("res5", "mn5", "seg5")
            }

        out = {}
        for c in combos:
            r_t, m_t, s_t = c
            b = WEIGHTS[0] * loaded[r_t]["res5"] + WEIGHTS[1] * loaded[m_t]["mn5"] + WEIGHTS[2] * loaded[s_t]["seg5"]
            seg, _, _ = apply_pp(b, g_wt, lock_pp)
            out[f"LOCK_{r_t}_{m_t}_{s_t}"] = score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
            if r_t == m_t == s_t:
                seg_a, _, _ = apply_pp(b, g_wt, anc_pp)
                out[f"ANC_{r_t}"] = score_seg(seg_a, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
        return n_gt, out

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_case, cids))
    tot_gt = sum(x[0] for x in results)

    print(f"\n=== MIXED-TTA FINALS BUDGET MATRIX (FT15m 40/25/35, W40 wk1 lg500 mp65, n=115, GT={tot_gt}) ===", flush=True)
    summary_rows = []
    for c in combos:
        k = f"LOCK_{c[0]}_{c[1]}_{c[2]}"
        rows = [x[1][k] for x in results]
        m = lambda f: float(np.mean([r[f] for r in rows]))
        sm = lambda f: int(np.sum([r[f] for r in rows]))
        emin = est_map[c]
        fit = "OK (<240m)" if emin <= 240 else ("TIGHT" if emin <= 275 else "OVER 5h")
        rec = {
            "combo_res_mn_seg": "/".join(c),
            "est_min_115": round(emin, 1),
            "finals_fit": fit,
            "pts_85": round(m("pts_85"), 4),
            "pts_65": round(m("pts_65"), 4),
            "sens_pts": round(m("sens_pts"), 4),
            "hits": sm("hits"),
            "fp_pts": round(m("fp_pts"), 4),
            "fp_cm3": round(sum(r["fp_cm3"] for r in rows), 2),
            "wt_dice": round(m("wt_dice"), 4),
            "tc_dice": round(m("tc_dice"), 4),
            "et_dice": round(m("et_dice"), 4),
            "wt_hd95": round(m("wt_hd95"), 2),
            "tc_hd95": round(m("tc_hd95"), 2),
            "et_hd95": round(m("et_hd95"), 2),
            "et_fp": sm("et_fp"),
            "et_fn": sm("et_fn"),
        }
        summary_rows.append(rec)
        print(
            f"{rec['combo_res_mn_seg']:10s} | ~{emin:5.1f}m [{fit:10s}] | 85={rec['pts_85']:6.3f} "
            f"(r={rec['pts_65']:6.3f} s={rec['sens_pts']:5.3f}[{rec['hits']:3d}] fp={rec['fp_pts']:5.3f}[{rec['fp_cm3']:5.2f}]) | "
            f"D={rec['wt_dice']:.4f}/{rec['tc_dice']:.4f}/{rec['et_dice']:.4f} | "
            f"Hc={rec['wt_hd95']:4.2f}/{rec['tc_hd95']:4.2f}/{rec['et_hd95']:4.2f} | ET={rec['et_fp']}/{rec['et_fn']}",
            flush=True,
        )

    print("\n--- ANCHOR PP (W50 s85 wk20) REFERENCE ACROSS PURE TTA ---", flush=True)
    for t in ("2x", "4x", "8x"):
        k = f"ANC_{t}"
        if k in results[0][1]:
            rows = [x[1][k] for x in results]
            print(
                f"ANC {t:2s} | 85={np.mean([r['pts_85'] for r in rows]):6.3f} "
                f"(r={np.mean([r['pts_65'] for r in rows]):6.3f} s={np.mean([r['sens_pts'] for r in rows]):5.3f} "
                f"fp={np.mean([r['fp_pts'] for r in rows]):5.3f})",
                flush=True,
            )

    pd.DataFrame(summary_rows).to_csv(cfg.work_dir / "mixed_tta_r2_summary.csv", index=False)
    print(f"\n[SAVED] mixed_tta_r2_summary.csv | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
