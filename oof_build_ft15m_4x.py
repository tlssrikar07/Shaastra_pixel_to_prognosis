import gc
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from dataset import build_dataset_and_folds
from fast_data import prepare_npy_cache
from oof_eval_lab import CACHE_DIR_NAME
from oof_pts85_edge_sweep import filter_wt_edge
from oof_pts85_sweep import STRUCT, eval_case_pts85, filter_cc_hyst
from run import load_checkpoint, predict_volume


def build_oof_plan(cfg: Config):
    return {
        0: {
            "res_ft": cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold0_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold0_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold0_best.pt",
        },
        1: {
            "res_ft": cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold1_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold1_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold1_best.pt",
        },
        2: {
            "res_ft": cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold2_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold2_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold2_best.pt",
        },
        3: {
            "res_ft": cfg.ckpt_dir / "resunet_fold3_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold3_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold3_best.pt",
        },
        4: {
            "res_ft": cfg.ckpt_dir / "resunet_fold4_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold4_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold4_best.pt",
        },
    }


def eval_pp_configs(ref_root: Path, out_root: Path, fold_items):
    cfgs = [
        ("ANC W50 s85 wk20", dict(det_thr=0.50, wk=20, wt_seed=0.85, lg_min_vol=0, lg_thr=0.0, keep_top_if_empty=False)),
        ("LOCK W40 wk1 lg500 mp65", dict(det_thr=0.40, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("W40 wk5 lg500 mp65", dict(det_thr=0.40, wk=5, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("W40 wk10 lg500 mp65", dict(det_thr=0.40, wk=10, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
        ("W35 wk1 lg500 mp65", dict(det_thr=0.35, wk=1, lg_min_vol=500, lg_stat="mean", lg_thr=0.65, keep_top_if_empty=True)),
    ]
    rows_by_tag = {f"{t}|{p[0]}": [] for t in ("2x", "4x") for p in cfgs}

    for fold in range(5):
        cases = []
        for it in fold_items[fold]:
            cid = it["case_id"]
            rdir = ref_root / cid
            odir = out_root / cid
            gt = np.load(rdir / "gt.npy")
            g_wt = gt > 0
            g_tc = (gt == 1) | (gt == 3) | (gt == 4)
            g_et = (gt == 3) | (gt == 4)
            gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
            gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]

            rk2 = "res_ft" if fold in (1, 2) else "res_main"
            b2 = (
                0.40 * np.load(rdir / f"{rk2}.npy").astype(np.float32)
                + 0.25 * np.load(rdir / "mednext.npy").astype(np.float32)
                + 0.35 * np.load(rdir / "segresnet.npy").astype(np.float32)
            ) * (1.0 / 255.0)
            b4 = (
                0.40 * np.load(odir / "res_ft.npy").astype(np.float32)
                + 0.25 * np.load(odir / "mednext.npy").astype(np.float32)
                + 0.35 * np.load(odir / "segresnet.npy").astype(np.float32)
            ) * (1.0 / 255.0)

            cases.append({
                "case_id": cid, "fold": fold,
                "g_wt": g_wt, "g_tc": g_tc, "g_et": g_et,
                "gt_cc": gt_cc, "n_gt": n_gt, "gt_objs": gt_objs,
                "b2": b2, "b4": b4,
            })

        def run_one(item):
            c, t, p = item
            b = c["b2"] if t == "2x" else c["b4"]
            wt_clean, gd, fd = filter_wt_edge(b[0], c["g_wt"], p)
            tc_clean = filter_cc_hyst((b[1] > 0.50) & wt_clean, b[1], 0.85, 15, 0.0)
            et_mask = filter_cc_hyst((b[2] > 0.50) & tc_clean, b[2], 0.80, 20, 0.0)
            seg = np.zeros(wt_clean.shape, dtype=np.uint8)
            seg[wt_clean] = 2
            seg[tc_clean] = 1
            seg[et_mask] = 3
            r = eval_case_pts85(c, seg)
            r["gt_drop"] = gd
            r["fp_drop"] = fd
            return r

        with ThreadPoolExecutor(max_workers=4) as ex:
            for t in ("2x", "4x"):
                for name, p in cfgs:
                    rows_by_tag[f"{t}|{name}"].extend(list(ex.map(run_one, ((c, t, p) for c in cases))))
        del cases
        gc.collect()

    print("\n=== OOF 2x vs 4x TTA COMPARISON (FT15m 40/25/35, n=457) ===", flush=True)
    summary = []
    for name, _ in cfgs:
        for t in ("2x", "4x"):
            rows = rows_by_tag[f"{t}|{name}"]
            m = lambda f: float(np.mean([r[f] for r in rows]))
            sm = lambda f: int(np.sum([r[f] for r in rows]))
            rec = {
                "tta": t, "cfg": name,
                "pts_85": round(m("pts_85"), 4), "pts_65": round(m("pts_65"), 4),
                "sens_pts": round(m("sens_pts"), 4), "hits": sm("hits"),
                "fp_pts": round(m("fp_pts"), 4), "fp_cm3": round(sum(r["fp_cm3"] for r in rows), 1),
                "wt_dice": round(m("wt_dice"), 4), "wt_hd95": round(m("wt_hd95"), 2),
                "tc_dice": round(m("tc_dice"), 4), "et_dice": round(m("et_dice"), 4),
                "et_fp": sm("et_fp"), "et_fn": sm("et_fn"),
                "fp_drop": sm("fp_drop"), "gt_drop": sm("gt_drop"),
            }
            summary.append(rec)
            print(
                f"{t} | {name:24s} | 85={rec['pts_85']:6.3f} (r={rec['pts_65']:6.3f} s={rec['sens_pts']:5.3f}[{rec['hits']:3d}] "
                f"fp={rec['fp_pts']:5.3f}[{rec['fp_cm3']:5.1f}]) | WD={rec['wt_dice']:.4f} WH={rec['wt_hd95']:4.2f} "
                f"| ET={rec['et_fp']}/{rec['et_fn']} drop={rec['fp_drop']}/{rec['gt_drop']}",
                flush=True,
            )

    r2 = rows_by_tag["2x|LOCK W40 wk1 lg500 mp65"]
    r4 = rows_by_tag["4x|LOCK W40 wk1 lg500 mp65"]
    fd = [
        float(np.mean([x["pts_85"] for x in r4 if x["fold"] == f]) - np.mean([x["pts_85"] for x in r2 if x["fold"] == f]))
        for f in range(5)
    ]
    print(f"\n[4x minus 2x | LOCK] d85={np.mean([x['pts_85'] for x in r4]) - np.mean([x['pts_85'] for x in r2]):+.4f} | fold wins={sum(1 for d in fd if d > 0)}/5 ({', '.join(f'{d:+.3f}' for d in fd)})", flush=True)
    pd.DataFrame(summary).to_csv("oof_4x_vs_2x_summary.csv", index=False)


def main():
    tta_mode = "4x"
    cfg = Config()
    ref_root = cfg.work_dir / CACHE_DIR_NAME
    out_root = Path("/mnt/win_data/p2p_oof_ft15m_4x")
    assert ref_root.is_dir(), f"Missing reference OOF cache: {ref_root}"
    out_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_root).free / 1e9
    print(f"[DISK] {out_root} free={free_gb:.1f} GB (needs ~5.5 GB)", flush=True)
    assert free_gb >= 8.0, f"Low disk space on {out_root}: {free_gb:.1f} GB free"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)
    plan = build_oof_plan(cfg)
    for f, d in plan.items():
        for k, cp in d.items():
            assert cp.is_file(), f"Missing Fold {f} {k}: {cp}"

    fold_items = {f: [it for it in items if fold_map[it["case_id"]] == f] for f in range(5)}
    t0 = time.time()
    outside_alerts_35 = []

    for fold in range(5):
        val_items = fold_items[fold]
        keys = ["res_ft", "mednext", "segresnet"]
        todo = [it for it in val_items if not (out_root / it["case_id"] / "meta.json").is_file()]
        if not todo:
            print(f"[OOF4x] Fold {fold}: all {len(val_items)} cached, skipping.", flush=True)
            continue

        models = {}
        for k, cp in plan[fold].items():
            _, m = load_checkpoint(cp, cfg, device)
            m.to("cpu")
            models[k] = m
        torch.cuda.empty_cache()
        print(f"[OOF4x] Fold {fold}: {len(todo)}/{len(val_items)} todo | TTA={tta_mode}", flush=True)

        for idx, it in enumerate(todo, 1):
            cid = it["case_id"]
            rdir = ref_root / cid
            odir = out_root / cid
            odir.mkdir(parents=True, exist_ok=True)
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt_full = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            gt_crop = np.load(rdir / "gt.npy")

            fg_full, fg_crop = gt_full > 0, gt_crop > 0
            assert bool(fg_full.any()) == bool(fg_crop.any())
            has_fg = bool(fg_full.any())
            if has_fg:
                fmin = np.argwhere(fg_full).min(axis=0)
                cmin = np.argwhere(fg_crop).min(axis=0)
                z0, y0, x0 = (fmin - cmin).tolist()
                dz, dy, dx = gt_crop.shape
                z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx
                assert np.array_equal(gt_full[z0:z1, y0:y1, x0:x1], gt_crop)

            alerts = {}
            for k in keys:
                m = models[k]
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=tta_mode)
                m.to("cpu")
                pu8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
                del p
                if has_fg:
                    crop = np.ascontiguousarray(pu8[:, z0:z1, y0:y1, x0:x1])
                    np.save(odir / f"{k}.npy", crop)
                    pu8[:, z0:z1, y0:y1, x0:x1] = 0
                    max_ch = pu8.max(axis=0)
                    out_max = int(max_ch.max())
                    v35 = int((max_ch >= 89).sum())
                    v40 = int((max_ch >= 102).sum())
                    v50 = int((max_ch >= 128).sum())
                    del max_ch, crop
                    if v35 > 0:
                        alerts[k] = {"max_u8": out_max, "v35": v35, "v40": v40, "v50": v50}
                        outside_alerts_35.append((cid, fold, k, out_max, v35, v40, v50))
                else:
                    np.save(odir / f"{k}.npy", np.zeros((3,) + gt_crop.shape, dtype=np.uint8))
                del pu8

            meta = {"case_id": cid, "fold": fold, "keys": keys, "tta": tta_mode}
            if alerts:
                meta["outside_alerts"] = alerts
            (odir / "meta.json").write_text(json.dumps(meta))
            del img_np, gt_full, gt_crop

            if idx % 20 == 0 or idx == len(todo):
                gc.collect()
                print(f"  Fold {fold}: {idx}/{len(todo)} ({(time.time()-t0)/60:.1f}m)", flush=True)

        del models
        gc.collect()
        torch.cuda.empty_cache()

    total_mb = sum(p.stat().st_size for p in out_root.rglob("*.npy")) / 1e6
    print(f"[OOF4x DONE] {out_root} | total={total_mb:.0f} MB | {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"[OUTSIDE ALERTS >= 0.35]: {len(outside_alerts_35)}", flush=True)
    for row in sorted(outside_alerts_35, key=lambda x: -x[4])[:15]:
        print(f"  {row[0]} F{row[1]} {row[2]:9s} max={row[3]/255:.3f} v>=0.35:{row[4]} v>=0.40:{row[5]} v>=0.50:{row[6]}", flush=True)

    eval_pp_configs(ref_root, out_root, fold_items)
    print(f"[ALL OOF4x DONE] total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
