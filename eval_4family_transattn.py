import gc
import json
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
import torch
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from dataset import build_dataset_and_folds
from eval_r2_ft15m import apply_pp, score_seg
from fast_data import prepare_npy_cache
from finals_pipeline import apply_lock_pp, save_npy_atomic
from oof_eval_lab import CACHE_DIR_NAME
from oof_pts85_edge_sweep import filter_wt_edge
from oof_pts85_sweep import STRUCT, eval_case_pts85, filter_cc_hyst
from run import find_case_files, load_modalities, predict_volume
from transattn_unet3d import TransAttnUNet3D


def load_transattn(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = TransAttnUNet3D(deep_supervision=False)
    m.load_state_dict(ck["state_dict"], strict=False)
    m.to(device).eval()
    return ck, m


def build_oof_cache_2x(cfg: Config, ckpt_dir: Path, oof_out: Path, items: list, fold_map: dict, device: torch.device):
    ref_root = cfg.work_dir / CACHE_DIR_NAME
    oof_out.mkdir(parents=True, exist_ok=True)
    fold_items = {f: [it for it in items if fold_map[it["case_id"]] == f] for f in range(5)}
    t0 = time.time()
    outside_35 = []

    for f in range(5):
        todo = [it for it in fold_items[f] if not (oof_out / it["case_id"] / "transattn.npy").is_file()]
        if not todo:
            print(f"[OOF2x TA] Fold {f}: all {len(fold_items[f])} cached, skipping.", flush=True)
            continue
        ck, model = load_transattn(ckpt_dir / f"transattn_fold{f}_best.pt", device)
        print(f"[OOF2x TA] Fold {f}: {len(todo)}/{len(fold_items[f])} todo (ckpt pts85={ck.get('pts_85', 0):.3f})", flush=True)
        for idx, it in enumerate(todo, 1):
            cid = it["case_id"]
            rdir = ref_root / cid
            odir = oof_out / cid
            odir.mkdir(parents=True, exist_ok=True)
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt_full = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            gt_crop = np.load(rdir / "gt.npy")

            p = predict_volume(model, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="2x")
            pu8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
            del p
            fg_full, fg_crop = gt_full > 0, gt_crop > 0
            if bool(fg_full.any()):
                fmin = np.argwhere(fg_full).min(axis=0)
                cmin = np.argwhere(fg_crop).min(axis=0)
                z0, y0, x0 = (fmin - cmin).tolist()
                dz, dy, dx = gt_crop.shape
                z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx
                assert np.array_equal(gt_full[z0:z1, y0:y1, x0:x1], gt_crop)
                np.save(odir / "transattn.npy", np.ascontiguousarray(pu8[:, z0:z1, y0:y1, x0:x1]))
                pu8[:, z0:z1, y0:y1, x0:x1] = 0
                v35 = int((pu8.max(axis=0) >= 89).sum())
                if v35 > 0:
                    outside_35.append((cid, f, int(pu8.max()), v35))
            else:
                np.save(odir / "transattn.npy", np.zeros((3,) + gt_crop.shape, dtype=np.uint8))
            del pu8, img_np, gt_full, gt_crop
            if idx % 30 == 0 or idx == len(todo):
                gc.collect()
                print(f"  Fold {f}: {idx}/{len(todo)} ({(time.time()-t0)/60:.1f}m)", flush=True)
        del model
        torch.cuda.empty_cache()

    print(f"[OOF2x TA DONE] {(time.time()-t0)/60:.1f}m | outside>=0.35 alerts={len(outside_35)}", flush=True)
    return fold_items


def infer_r2_2x(cfg: Config, ckpt_dir: Path, r2_out: Path, device: torch.device):
    r2_out.mkdir(parents=True, exist_ok=True)
    test_ids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    test_root = cfg.data_root / "test_inputs"
    todo = [c for c in test_ids if not (r2_out / f"{c}.npy").is_file()]
    if not todo and (r2_out / "timing.json").is_file():
        print(f"[R2 2x TA] All {len(test_ids)} cached, skipping.", flush=True)
        return test_ids, json.loads((r2_out / "timing.json").read_text())

    models = []
    for f in range(5):
        _, m = load_transattn(ckpt_dir / f"transattn_fold{f}_best.pt", device)
        m.to("cpu")
        models.append(m)
    torch.cuda.empty_cache()

    t0 = time.time()
    ctimes = []
    print(f"\n[R2 2x TA] Inferring {len(todo)}/{len(test_ids)} cases -> {r2_out}", flush=True)
    for idx, cid in enumerate(test_ids, 1):
        out_p = r2_out / f"{cid}.npy"
        if out_p.is_file():
            continue
        tc = time.time()
        img_np = load_modalities(find_case_files(test_root / cid, require_seg=False))
        acc = None
        for m in models:
            m.to(device)
            p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="2x")
            m.to("cpu")
            acc = p if acc is None else (acc + p)
            del p
        arr = np.clip(acc * 0.2, 0.0, 1.0).astype(np.float16)
        save_npy_atomic(out_p, arr)
        del acc, arr, img_np
        ctimes.append(time.time() - tc)
        if len(ctimes) == 1 or len(ctimes) % 15 == 0 or idx == len(test_ids):
            gc.collect()
            avg = float(np.mean(ctimes))
            print(f"  [{idx:3d}/{len(test_ids)}] {cid} ({ctimes[-1]:.1f}s) | avg={avg:.1f}s | ETA={(len(test_ids)-idx)*avg/60:.1f}m", flush=True)

    del models
    gc.collect()
    torch.cuda.empty_cache()
    timing = {
        "tta": "2x",
        "cases": len(test_ids),
        "mean_sec_per_case": float(np.mean(ctimes)) if ctimes else 0.0,
        "est_115_min": float(np.mean(ctimes) * 115 / 60.0) if ctimes else 0.0,
    }
    (r2_out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(f"[R2 2x TA DONE] {timing}", flush=True)
    return test_ids, timing


def eval_oof_4family(cfg: Config, oof_ta_dir: Path, fold_items: dict):
    ref_root = cfg.work_dir / CACHE_DIR_NAME
    pp_lock = dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)
    weights_grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 1.00]
    rows_by_w = {w: [] for w in weights_grid}

    for fold in range(5):
        cases = []
        for it in fold_items[fold]:
            cid = it["case_id"]
            rdir = ref_root / cid
            gt = np.load(rdir / "gt.npy")
            g_wt = gt > 0
            g_tc = (gt == 1) | (gt == 3) | (gt == 4)
            g_et = (gt == 3) | (gt == 4)
            gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
            gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]
            rk2 = "res_ft" if fold in (1, 2) else "res_main"
            b15 = (
                0.40 * np.load(rdir / f"{rk2}.npy").astype(np.float32)
                + 0.25 * np.load(rdir / "mednext.npy").astype(np.float32)
                + 0.35 * np.load(rdir / "segresnet.npy").astype(np.float32)
            ) * (1.0 / 255.0)
            bta = np.load(oof_ta_dir / cid / "transattn.npy").astype(np.float32) * (1.0 / 255.0)
            cases.append({
                "case_id": cid, "fold": fold,
                "g_wt": g_wt, "g_tc": g_tc, "g_et": g_et,
                "gt_cc": gt_cc, "n_gt": n_gt, "gt_objs": gt_objs,
                "b15": b15, "bta": bta,
            })

        def run_one(pair):
            c, w = pair
            b = c["b15"] if w == 0.0 else (c["bta"] if w == 1.0 else ((1.0 - w) * c["b15"] + w * c["bta"]))
            wt_clean, _, _ = filter_wt_edge(b[0], c["g_wt"], pp_lock)
            tc_clean = filter_cc_hyst((b[1] > 0.50) & wt_clean, b[1], 0.85, 15, 0.0)
            et_mask = filter_cc_hyst((b[2] > 0.50) & tc_clean, b[2], 0.80, 20, 0.0)
            seg = np.zeros(wt_clean.shape, dtype=np.uint8)
            seg[wt_clean] = 2
            seg[tc_clean] = 1
            seg[et_mask] = 3
            return eval_case_pts85(c, seg)

        with ThreadPoolExecutor(max_workers=4) as ex:
            for w in weights_grid:
                rows_by_w[w].extend(list(ex.map(run_one, ((c, w) for c in cases))))
        del cases
        gc.collect()

    print("\n=== OOF 4-FAMILY BLEND SWEEP (FT15m + TransAttnUNet3D, W40 wk1 lg500 mp65, n=457) ===", flush=True)
    base_rows = rows_by_w[0.0]
    base_85 = float(np.mean([r["pts_85"] for r in base_rows]))
    best_w, best_85, best_wins = 0.0, base_85, 0
    summary = []
    for w in weights_grid:
        rows = rows_by_w[w]
        m = lambda k: float(np.mean([r[k] for r in rows]))
        sm = lambda k: int(np.sum([r[k] for r in rows]))
        fd = [
            float(np.mean([r["pts_85"] for r in rows if r["fold"] == f]) - np.mean([r["pts_85"] for r in base_rows if r["fold"] == f]))
            for f in range(5)
        ]
        wins = sum(1 for d in fd if d > 0)
        d85 = m("pts_85") - base_85
        tag = "FT15m_BASE" if w == 0.0 else ("TA_ONLY" if w == 1.0 else f"FT20m_w={w:.2f}")
        print(
            f"  {tag:12s} | 85={m('pts_85'):6.3f} ({d85:+.4f}, {wins}/5) | "
            f"r={m('pts_65'):6.3f} s={m('sens_pts'):5.3f}[{sm('hits'):3d}] fp={m('fp_pts'):5.3f}[{sum(r['fp_cm3'] for r in rows):5.1f}] | "
            f"WD={m('wt_dice'):.4f} WH={m('wt_hd95'):4.2f} ET={sm('et_fp')}/{sm('et_fn')}",
            flush=True,
        )
        summary.append({"tag": tag, "w_ta": w, "pts_85": round(m("pts_85"), 4), "d85": round(d85, 4), "fold_wins": wins, "hits": sm("hits"), "fp_cm3": round(sum(r["fp_cm3"] for r in rows), 1), "wt_hd95": round(m("wt_hd95"), 2)})
        if 0.0 < w < 1.0 and m("pts_85") > best_85:
            best_w, best_85, best_wins = w, m("pts_85"), wins

    pd.DataFrame(summary).to_csv(cfg.work_dir / "oof_4family_transattn_summary.csv", index=False)
    print(f"\n[OOF WINNER] best w_ta={best_w:.2f} | OOF pts_85={best_85:.4f} (delta={best_85-base_85:+.4f}, fold_wins={best_wins}/5)", flush=True)
    return best_w, best_85, best_85 - base_85, best_wins


def eval_r2_4family(cfg: Config, r2_ta_dir: Path, test_ids: list, best_w: float, ta_timing: dict):
    r2_ft_dir = Path("/mnt/win_data/p2p_r2_ft15m_2x")
    ft_timing = json.loads((r2_ft_dir / "timing.json").read_text())
    gt_map = {
        re.search(r"(R2-\d+)", str(p), re.I).group(1).upper(): p
        for p in sorted((Path.home() / "p2p_round2/test_labels").rglob("*.nii*"))
        if re.search(r"(R2-\d+)", str(p), re.I)
    }
    pp_lock = dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)
    eval_ws = sorted(set([0.0, best_w, 0.15, 0.20, 0.25, 1.0]))
    focus = {"R2-0040", "R2-0042", "R2-0096", "R2-0137", "R2-0353", "R2-0482", "R2-0546"}

    def run_case(cid):
        gt = nib.load(str(gt_map[cid])).get_fdata()
        g_wt = gt > 0
        g_tc = (gt == 1) | (gt == 3) | (gt == 4)
        g_et = (gt == 3) | (gt == 4)
        gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
        gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]
        b15 = (
            0.40 * np.load(r2_ft_dir / "res5" / f"{cid}.npy").astype(np.float32)
            + 0.25 * np.load(r2_ft_dir / "mn5" / f"{cid}.npy").astype(np.float32)
            + 0.35 * np.load(r2_ft_dir / "seg5" / f"{cid}.npy").astype(np.float32)
        )
        bta = np.load(r2_ta_dir / f"{cid}.npy").astype(np.float32)
        out = {}
        for w in eval_ws:
            b = b15 if w == 0.0 else (bta if w == 1.0 else ((1.0 - w) * b15 + w * bta))
            seg, _, _ = apply_pp(b, g_wt, pp_lock)
            r = score_seg(seg, g_wt, g_tc, g_et, gt_cc, n_gt, gt_objs)
            r["case_id"] = cid
            r["n_gt"] = n_gt
            out[w] = r
        return out

    with ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_case, test_ids))

    est_20m = ft_timing["est_115_cases_min"] + ta_timing["est_115_min"]
    print(f"\n=== R2 HOLDOUT (n=115) | FT15m (~{ft_timing['est_115_cases_min']:.1f}m) vs FT20m (~{est_20m:.1f}m) ===", flush=True)
    for w in eval_ws:
        rows = [x[w] for x in results]
        m = lambda k: float(np.mean([r[k] for r in rows]))
        sm = lambda k: int(np.sum([r[k] for r in rows]))
        mark = " <-- OOF WINNER" if (w == best_w and w > 0) else ""
        tag = "FT15m_BASE" if w == 0.0 else ("TA_ONLY" if w == 1.0 else f"FT20m_w={w:.2f}")
        print(
            f"  {tag:12s} | 85={m('pts_85'):6.3f} (r={m('pts_65'):6.3f} s={m('sens_pts'):5.3f}[{sm('hits'):3d}/354] "
            f"fp={m('fp_pts'):5.3f}[{sum(r['fp_cm3'] for r in rows):5.2f}cm3]) | "
            f"D={m('wt_dice'):.4f}/{m('tc_dice'):.4f}/{m('et_dice'):.4f} | "
            f"Hc={m('wt_hd95'):4.2f}/{m('tc_hd95'):4.2f}/{m('et_hd95'):4.2f} | ET={sm('et_fp')}/{sm('et_fn')}{mark}",
            flush=True,
        )

    print(f"\n--- FOCUS CASES (FT15m -> FT20m w={best_w:.2f}) ---", flush=True)
    for x in results:
        cid = x[0.0]["case_id"]
        if cid in focus:
            a, b = x[0.0], x[best_w]
            print(
                f"  {cid} | 85: {a['pts_85']:5.2f}->{b['pts_85']:5.2f} | hit: {a['hits']:2d}->{b['hits']:2d}/{a['n_gt']:2d} | "
                f"FP: {a['fp_cm3']:5.2f}->{b['fp_cm3']:5.2f} | WH: {a['wt_hd95']:4.1f}->{b['wt_hd95']:4.1f}",
                flush=True,
            )


def main():
    t0 = time.time()
    cfg = Config()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = cfg.work_dir / "checkpoints_transattn"
    for f in range(5):
        assert (ckpt_dir / f"transattn_fold{f}_best.pt").is_file(), f"Missing fold {f} checkpoint!"

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)

    oof_ta_dir = Path("/mnt/win_data/p2p_oof_transattn_2x")
    r2_ta_dir = Path("/mnt/win_data/p2p_r2_transattn_2x")
    fold_items = build_oof_cache_2x(cfg, ckpt_dir, oof_ta_dir, items, fold_map, device)
    test_ids, ta_timing = infer_r2_2x(cfg, ckpt_dir, r2_ta_dir, device)
    best_w, _, _, _ = eval_oof_4family(cfg, oof_ta_dir, fold_items)
    eval_r2_4family(cfg, r2_ta_dir, test_ids, best_w, ta_timing)
    print(f"\n[ALL 4-FAMILY EVAL DONE] total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
