import gc
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from dataset import build_dataset_and_folds
from eval_r2_ft15m import apply_pp, score_seg
from oof_eval_lab import CACHE_DIR_NAME
from oof_pts85_edge_sweep import filter_wt_edge
from oof_pts85_sweep import STRUCT, eval_case_pts85, filter_cc_hyst

cfg = Config()
items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
ref_root = cfg.work_dir / CACHE_DIR_NAME
oof_ta = Path("/mnt/win_data/p2p_oof_transattn_2x")
pp_lock = dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)

# Format: (w_res, w_mn, w_seg, w_ta) per channel (WT, TC, ET)
W_BASE    = (0.40, 0.25,   0.35,   0.00)
W_U20     = (0.32, 0.20,   0.28,   0.20)
W_U25     = (0.30, 0.1875, 0.2625, 0.25)
W_U30     = (0.28, 0.175,  0.245,  0.30)
W_S15     = (0.34, 0.2125, 0.2975, 0.15)
W_S05     = (0.38, 0.2375, 0.3325, 0.05)
W_LOWMN   = (0.35, 0.15,   0.30,   0.20)
W_LOWMN25 = (0.33, 0.14,   0.28,   0.25)

CANDS = [
    ("FT15m_BASE",  (W_BASE,    W_BASE,    W_BASE)),
    ("UNI_20",      (W_U20,     W_U20,     W_U20)),
    ("CH_20_15_00", (W_U20,     W_S15,     W_BASE)),
    ("CH_25_15_00", (W_U25,     W_S15,     W_BASE)),
    ("CH_30_20_00", (W_U30,     W_U20,     W_BASE)),
    ("CH_20_20_05", (W_U20,     W_U20,     W_S05)),
    ("CH_25_20_05", (W_U25,     W_U20,     W_S05)),
    ("LOWMN20_UNI", (W_LOWMN,   W_LOWMN,   W_LOWMN)),
    ("LOWMN20_ET0", (W_LOWMN,   W_LOWMN,   W_BASE)),
    ("LOWMN25_ET0", (W_LOWMN25, W_LOWMN25, W_BASE)),
]


def blend_3ch(r, m, s, t, ch_w):
    out = np.empty_like(r)
    for c in range(3):
        wr, wm, ws, wt = ch_w[c]
        out[c] = wr * r[c] + wm * m[c] + ws * s[c] + wt * t[c]
    return out


rows_by_name = {name: [] for name, _ in CANDS}

for fold in range(5):
    cases = []
    for it in items:
        if fold_map[it["case_id"]] != fold:
            continue
        cid = it["case_id"]
        rdir = ref_root / cid
        gt = np.load(rdir / "gt.npy")
        g_wt = gt > 0
        g_tc = (gt == 1) | (gt == 3) | (gt == 4)
        g_et = (gt == 3) | (gt == 4)
        gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
        gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]
        rk2 = "res_ft" if fold in (1, 2) else "res_main"
        s255 = 1.0 / 255.0
        cases.append({
            "case_id": cid, "fold": fold,
            "g_wt": g_wt, "g_tc": g_tc, "g_et": g_et,
            "gt_cc": gt_cc, "n_gt": n_gt, "gt_objs": gt_objs,
            "r": np.load(rdir / f"{rk2}.npy").astype(np.float32) * s255,
            "m": np.load(rdir / "mednext.npy").astype(np.float32) * s255,
            "s": np.load(rdir / "segresnet.npy").astype(np.float32) * s255,
            "t": np.load(oof_ta / cid / "transattn.npy").astype(np.float32) * s255,
        })

    def run_one(tup):
        c, ch_w = tup
        b = blend_3ch(c["r"], c["m"], c["s"], c["t"], ch_w)
        wt_c, _, _ = filter_wt_edge(b[0], c["g_wt"], pp_lock)
        tc_c = filter_cc_hyst((b[1] > 0.50) & wt_c, b[1], 0.85, 15, 0.0)
        et_m = filter_cc_hyst((b[2] > 0.50) & tc_c, b[2], 0.80, 20, 0.0)
        seg = np.zeros(wt_c.shape, dtype=np.uint8)
        seg[wt_c] = 2
        seg[tc_c] = 1
        seg[et_m] = 3
        res = eval_case_pts85(c, seg)
        res["case_id"] = c["case_id"]
        res["fold"] = c["fold"]
        return res

    with ThreadPoolExecutor(max_workers=4) as ex:
        for name, ch_w in CANDS:
            rows_by_name[name].extend(list(ex.map(run_one, ((c, ch_w) for c in cases))))
    del cases
    gc.collect()

print("\n=== 1) OOF PER-CHANNEL & SIMPLEX 4-FAMILY SWEEP (n=457) ===", flush=True)
base_rows = rows_by_name["FT15m_BASE"]
base_85 = float(np.mean([r["pts_85"] for r in base_rows]))
best_name, best_85 = "FT15m_BASE", base_85
for name, _ in CANDS:
    rows = rows_by_name[name]
    m = lambda k: float(np.mean([r[k] for r in rows]))
    sm = lambda k: int(np.sum([r[k] for r in rows]))
    fd = [
        float(np.mean([r["pts_85"] for r in rows if r["fold"] == f]) - np.mean([r["pts_85"] for r in base_rows if r["fold"] == f]))
        for f in range(5)
    ]
    wins = sum(1 for d in fd if d > 0)
    fstr = " ".join(f"{d:+.2f}" for d in fd)
    print(
        f"  {name:14s} | 85={m('pts_85'):6.3f} ({m('pts_85')-base_85:+.4f}, {wins}/5 [{fstr}]) | "
        f"r={m('pts_65'):6.3f} s={m('sens_pts'):5.3f}[{sm('hits'):3d}] fp={m('fp_pts'):5.3f}[{sum(r['fp_cm3'] for r in rows):5.1f}] | "
        f"WD={m('wt_dice'):.4f} WH={m('wt_hd95'):4.2f} ET={sm('et_fp')}/{sm('et_fn')}",
        flush=True,
    )
    if name != "FT15m_BASE" and m("pts_85") > best_85:
        best_name, best_85 = name, m("pts_85")

print("\n=== 2) TOP 8 OOF REGRESSIONS & GAINS (FT15m_BASE -> UNI_20) ===", flush=True)
u20_map = {r["case_id"]: r for r in rows_by_name["UNI_20"]}
diffs = sorted([(u20_map[r["case_id"]]["pts_85"] - r["pts_85"], r, u20_map[r["case_id"]]) for r in base_rows], key=lambda x: x[0])
print("  -- Worst regressions --")
for d, a, b in diffs[:8]:
    print(
        f"    {a['case_id']} (F{a['fold']}) | d85={d:+6.2f} | "
        f"WD:{a['wt_dice']:.3f}->{b['wt_dice']:.3f} | WH:{a['wt_hd95']:5.1f}->{b['wt_hd95']:5.1f} | "
        f"hit:{a['hits']}->{b['hits']} | FP:{a['fp_cm3']:.2f}->{b['fp_cm3']:.2f} | "
        f"ETfp:{a['et_fp']}->{b['et_fp']} ETfn:{a['et_fn']}->{b['et_fn']}"
    )
print("  -- Best gains --")
for d, a, b in diffs[-8:][::-1]:
    print(
        f"    {a['case_id']} (F{a['fold']}) | d85={d:+6.2f} | "
        f"WD:{a['wt_dice']:.3f}->{b['wt_dice']:.3f} | WH:{a['wt_hd95']:5.1f}->{b['wt_hd95']:5.1f} | "
        f"hit:{a['hits']}->{b['hits']} | FP:{a['fp_cm3']:.2f}->{b['fp_cm3']:.2f} | "
        f"ETfp:{a['et_fp']}->{b['et_fp']} ETfn:{a['et_fn']}->{b['et_fn']}"
    )

print(f"\n=== 3) R2 HOLDOUT CHECK (n=115) | OOF best={best_name} ===", flush=True)
r2_ft = Path("/mnt/win_data/p2p_r2_ft15m_2x")
r2_ta = Path("/mnt/win_data/p2p_r2_transattn_2x")
test_ids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
gt_map = {
    re.search(r"(R2-\d+)", str(p), re.I).group(1).upper(): p
    for p in sorted((Path.home() / "p2p_round2/test_labels").rglob("*.nii*"))
    if re.search(r"(R2-\d+)", str(p), re.I)
}
r2_cands = [x for x in CANDS if x[0] in {"FT15m_BASE", "UNI_20", "CH_20_15_00", "CH_25_15_00", "LOWMN20_UNI", "LOWMN20_ET0", best_name}]


def run_r2_case(cid):
    gt = nib.load(str(gt_map[cid])).get_fdata()
    g_wt = gt > 0
    g_tc = (gt == 1) | (gt == 3) | (gt == 4)
    g_et = (gt == 3) | (gt == 4)
    gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
    gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]
    r = np.load(r2_ft / "res5" / f"{cid}.npy").astype(np.float32)
    m = np.load(r2_ft / "mn5" / f"{cid}.npy").astype(np.float32)
    s = np.load(r2_ft / "seg5" / f"{cid}.npy").astype(np.float32)
    t = np.load(r2_ta / f"{cid}.npy").astype(np.float32)
    out = {}
    for name, ch_w in r2_cands:
        b = blend_3ch(r, m, s, t, ch_w)
        seg, _, _ = apply_pp(b, g_wt, pp_lock)
        sc = score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
        sc["case_id"] = cid
        sc["n_gt"] = n_gt
        out[name] = sc
    return out


with ThreadPoolExecutor(max_workers=2) as ex:
    r2_res = list(ex.map(run_r2_case, test_ids))

for name, _ in r2_cands:
    rows = [x[name] for x in r2_res]
    m = lambda k: float(np.mean([r[k] for r in rows]))
    sm = lambda k: int(np.sum([r[k] for r in rows]))
    mark = " <-- OOF BEST" if (name == best_name and name != "FT15m_BASE") else ""
    print(
        f"  {name:14s} | 85={m('pts_85'):6.3f} (r={m('pts_65'):6.3f} s={m('sens_pts'):5.3f}[{sm('hits'):3d}/354] "
        f"fp={m('fp_pts'):5.3f}[{sum(r['fp_cm3'] for r in rows):5.2f}cm3]) | "
        f"D={m('wt_dice'):.4f}/{m('tc_dice'):.4f}/{m('et_dice'):.4f} | "
        f"Hc={m('wt_hd95'):4.2f}/{m('tc_hd95'):4.2f}/{m('et_hd95'):4.2f} | ET={sm('et_fp')}/{sm('et_fn')}{mark}",
        flush=True,
    )

cmp_key = best_name if best_name != "FT15m_BASE" else "UNI_20"
focus = {"R2-0040", "R2-0042", "R2-0096", "R2-0137", "R2-0353", "R2-0482", "R2-0546"}
print(f"\n--- FOCUS CASES (FT15m_BASE -> {cmp_key}) ---", flush=True)
for x in r2_res:
    cid = x["FT15m_BASE"]["case_id"]
    if cid in focus:
        a, b = x["FT15m_BASE"], x[cmp_key]
        print(
            f"  {cid} | 85: {a['pts_85']:5.2f}->{b['pts_85']:5.2f} | hit: {a['hits']:2d}->{b['hits']:2d}/{a['n_gt']:2d} | "
            f"FP: {a['fp_cm3']:5.2f}->{b['fp_cm3']:5.2f} | WH: {a['wt_hd95']:4.1f}->{b['wt_hd95']:4.1f}",
            flush=True,
        )
