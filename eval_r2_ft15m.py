import argparse
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from losses_metrics import _dice, _hd95_3d
from oof_pts85_edge_sweep import filter_wt_edge
from oof_pts85_sweep import STRUCT, filter_cc_hyst
from run import find_case_files

WEIGHTS = (0.40, 0.25, 0.35)  # (res5, mn5, seg5)


def apply_pp(probs, g_wt, p):
    wt_clean, gt_drop, fp_drop = filter_wt_edge(probs[0], g_wt, p)
    tc_clean = filter_cc_hyst((probs[1] > 0.50) & wt_clean, probs[1], 0.85, 15, 0.0)
    et_mask = filter_cc_hyst((probs[2] > 0.50) & tc_clean, probs[2], 0.80, 20, 0.0)
    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    return seg, gt_drop, fp_drop


def score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs):
    p_wt = seg > 0
    p_tc = (seg == 1) | (seg == 3)
    p_et = seg == 3

    wt_d, tc_d, et_d = _dice(p_wt, g_wt), _dice(p_tc, g_tc), _dice(p_et, g_et)
    wt_hc = min(_hd95_3d(p_wt, g_wt), 100.0)
    tc_hc = min(_hd95_3d(p_tc, g_tc), 100.0)
    et_hc = min(_hd95_3d(p_et, g_et), 100.0)
    pts_65 = (
        0.20 * (0.7 * wt_d * 100.0 + 0.3 * (100.0 - wt_hc))
        + 0.20 * (0.7 * tc_d * 100.0 + 0.3 * (100.0 - tc_hc))
        + 0.25 * (0.7 * et_d * 100.0 + 0.3 * (100.0 - et_hc))
    )

    if n_gt == 0:
        hits, ls = 0, 1.0
    else:
        hits = sum(1 for k, sl in gt_objs if np.any(p_wt[sl] & (gt_cc[sl] == k)))
        ls = hits / n_gt

    pr_cc, _ = cc_label(p_wt, structure=STRUCT)
    fp_vol, fp_cc = 0, 0
    for k, sl in enumerate(find_objects(pr_cc), 1):
        if sl is None:
            continue
        comp = pr_cc[sl] == k
        if not np.any(g_wt[sl] & comp):
            fp_vol += int(comp.sum())
            fp_cc += 1
    fp_cm3 = fp_vol / 1000.0
    return {
        "pts_85": pts_65 + 10.0 * ls + 10.0 * max(0.0, 1.0 - fp_cm3 / 10.0),
        "pts_65": pts_65,
        "sens_pts": 10.0 * ls,
        "fp_pts": 10.0 * max(0.0, 1.0 - fp_cm3 / 10.0),
        "wt_dice": wt_d, "tc_dice": tc_d, "et_dice": et_d,
        "wt_hd95": wt_hc, "tc_hd95": tc_hc, "et_hd95": et_hc,
        "hits": hits, "n_gt": n_gt,
        "fp_cm3": fp_cm3, "fp_cc": fp_cc, "zero_fp": int(fp_cc == 0),
        "et_fp": int((not g_et.any()) and p_et.any()),
        "et_fn": int(g_et.any() and (not p_et.any())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-dir", type=str, default="/mnt/win_data/p2p_r2_ft15m_2x")
    ap.add_argument("--tag", type=str, default="ft15m_2x")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Config()
    probs_dir = Path(args.probs_dir)
    gt_map = {
        re.search(r"(R2-\d+)", str(p), re.I).group(1).upper(): p
        for p in sorted((Path.home() / "p2p_round2/test_labels").rglob("*.nii*"))
        if re.search(r"(R2-\d+)", str(p), re.I)
    }
    cids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    assert len(cids) == 115 and all(c in gt_map for c in cids), f"GT mismatch: cids={len(cids)} gt={len(gt_map)}"

    pp_cfgs = [
        ("ANC_W50_s85_wk20", dict(det_thr=0.50, wk=20, wt_seed=0.85, lg_min_vol=0, lg_thr=0.0, keep_top_if_empty=False)),
        ("LOCK_W40_wk1_lg500_mp65", dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("CHK_W40_wk5_lg500_mp65", dict(det_thr=0.40, wk=5, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("CHK_W40_wk10_lg500_mp65", dict(det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("DIAG_W35_wk1_lg500_mp65", dict(det_thr=0.35, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("DIAG_W40_wk1_lg0", dict(det_thr=0.40, wk=1, lg_min_vol=0, lg_thr=0.0, keep_top_if_empty=True)),
    ]
    lock_pp = pp_cfgs[1][1]
    save_dir = cfg.work_dir / f"tmp_r2_preds_{args.tag}"
    if not args.no_csv:
        shutil.rmtree(save_dir, ignore_errors=True)
        save_dir.mkdir(parents=True, exist_ok=True)
    test_root = cfg.data_root / "test_inputs"
    focus = {"R2-0482", "R2-0546", "R2-0042", "R2-0096", "R2-0353", "R2-0040", "R2-0137"}

    def run_case(cid):
        gt = nib.load(str(gt_map[cid])).get_fdata()
        g_wt = gt > 0
        g_tc = (gt == 1) | (gt == 3) | (gt == 4)
        g_et = (gt == 3) | (gt == 4)
        gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
        gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]

        r = np.load(probs_dir / "res5" / f"{cid}.npy").astype(np.float32)
        m = np.load(probs_dir / "mn5" / f"{cid}.npy").astype(np.float32)
        s = np.load(probs_dir / "seg5" / f"{cid}.npy").astype(np.float32)
        b = WEIGHTS[0] * r + WEIGHTS[1] * m + WEIGHTS[2] * s

        out = {}
        for name, p in pp_cfgs:
            seg, gd, fd = apply_pp(b, g_wt, p)
            sc = score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
            sc["case_id"] = cid
            sc["gt_drop"] = gd
            sc["fp_drop"] = fd
            out[name] = sc
            if name == "LOCK_W40_wk1_lg500_mp65" and not args.no_csv:
                ref_nii = nib.load(find_case_files(test_root / cid, require_seg=False)["t1c"])
                nib.save(nib.Nifti1Image(seg, ref_nii.affine, ref_nii.header), str(save_dir / f"{cid}.nii.gz"))

        for arch, arr in (("ARCH_res5", r), ("ARCH_mn5", m), ("ARCH_seg5", s)):
            seg, gd, fd = apply_pp(arr, g_wt, lock_pp)
            sc = score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
            sc["case_id"] = cid
            sc["gt_drop"] = gd
            sc["fp_drop"] = fd
            out[arch] = sc

        diag = None
        if cid in focus:
            rm, mm, sm = r[0] > 0.40, m[0] > 0.40, s[0] > 0.40
            diag = {
                "cid": cid,
                "dis_rm": round(_dice(rm, mm), 3),
                "dis_rs": round(_dice(rm, sm), 3),
                "dis_ms": round(_dice(mm, sm), 3),
                "anc_fp": round(out["ANC_W50_s85_wk20"]["fp_cm3"], 2),
                "lg0_fp": round(out["DIAG_W40_wk1_lg0"]["fp_cm3"], 2),
                "lock_fp": round(out["LOCK_W40_wk1_lg500_mp65"]["fp_cm3"], 2),
                "res_fp": round(out["ARCH_res5"]["fp_cm3"], 2),
                "mn_fp": round(out["ARCH_mn5"]["fp_cm3"], 2),
                "seg_fp": round(out["ARCH_seg5"]["fp_cm3"], 2),
                "lock_et_fp": out["LOCK_W40_wk1_lg500_mp65"]["et_fp"],
                "lock_wt_d": round(out["LOCK_W40_wk1_lg500_mp65"]["wt_dice"], 3),
                "lock_wt_h": round(out["LOCK_W40_wk1_lg500_mp65"]["wt_hd95"], 1),
                "lock_hit": f"{out['LOCK_W40_wk1_lg500_mp65']['hits']}/{n_gt}",
            }
        return n_gt, out, diag

    with ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_case, cids))

    tot_gt = sum(x[0] for x in results)
    print(f"\n=== R2 HOLDOUT ({args.tag}) | n={len(cids)} | GT 26-CC lesions={tot_gt} (ref: 354) ===", flush=True)
    keys = [n for n, _ in pp_cfgs] + ["ARCH_res5", "ARCH_mn5", "ARCH_seg5"]
    for k in keys:
        rows = [x[1][k] for x in results]
        m = lambda f: float(np.mean([r[f] for r in rows]))
        sm = lambda f: int(np.sum([r[f] for r in rows]))
        print(
            f"{k:24s} | 85={m('pts_85'):6.3f} (r={m('pts_65'):6.3f} s={m('sens_pts'):5.3f}[{sm('hits'):3d}/{tot_gt}] "
            f"fp={m('fp_pts'):5.3f}[{sum(r['fp_cm3'] for r in rows):5.2f}cm3/{sm('fp_cc'):2d}c z={sm('zero_fp'):3d}]) | "
            f"D={m('wt_dice'):.4f}/{m('tc_dice'):.4f}/{m('et_dice'):.4f} | "
            f"Hc={m('wt_hd95'):4.2f}/{m('tc_hd95'):4.2f}/{m('et_hd95'):4.2f} | "
            f"ET={sm('et_fp')}/{sm('et_fn')} drop={sm('fp_drop')}/{sm('gt_drop')}",
            flush=True,
        )

    lock_rows = [x[1]["LOCK_W40_wk1_lg500_mp65"] for x in results]
    pd.DataFrame(lock_rows).to_csv(cfg.work_dir / f"per_case_{args.tag}_LOCK.csv", index=False)

    print("\n=== TOP 8 FP CASES (LOCK_W40_wk1_lg500_mp65) ===", flush=True)
    for r in sorted(lock_rows, key=lambda x: -x["fp_cm3"])[:8]:
        print(f"  {r['case_id']}: FP={r['fp_cm3']:6.2f} cm3 ({r['fp_cc']}c) | WD={r['wt_dice']:.3f} WH={r['wt_hd95']:.1f} hit={r['hits']}/{r['n_gt']}", flush=True)

    print("\n=== FOCUS CASE FORENSICS (cross-arch WT@0.40 Dice & FP cm3) ===", flush=True)
    for d in sorted((x[2] for x in results if x[2] is not None), key=lambda z: z["cid"]):
        print(
            f"  {d['cid']} | dis(r-m/r-s/m-s)={d['dis_rm']:.2f}/{d['dis_rs']:.2f}/{d['dis_ms']:.2f} "
            f"| FP anc={d['anc_fp']:5.2f} lg0={d['lg0_fp']:5.2f} LOCK={d['lock_fp']:5.2f} "
            f"[r={d['res_fp']:.2f} m={d['mn_fp']:.2f} s={d['seg_fp']:.2f}] "
            f"| WD={d['lock_wt_d']:.3f} WH={d['lock_wt_h']:4.1f} hit={d['lock_hit']} etFP={d['lock_et_fp']}",
            flush=True,
        )

    if not args.no_csv:
        sub_path = cfg.work_dir / f"submission_{args.tag}_W40_wk1_lg500_mp65.csv"
        cmd = [sys.executable, str(cfg.encode_script), str(save_dir), str(cfg.data_root / "test_case_ids.csv"), str(sub_path)]
        subprocess.run(cmd, check=True)
        sub = pd.read_csv(sub_path)
        assert len(sub) == 115 and sub.isna().sum().sum() == 0, "Invalid submission CSV"
        shutil.rmtree(save_dir, ignore_errors=True)
        print(f"\n[SAVED] {sub_path.name} ({len(sub)} rows, 0 nulls) & per_case_{args.tag}_LOCK.csv | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
