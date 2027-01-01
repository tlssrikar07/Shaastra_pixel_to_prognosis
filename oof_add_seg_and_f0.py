import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import Config
from dataset import build_dataset_and_folds
from fast_data import prepare_npy_cache
from oof_eval_lab import CACHE_DIR_NAME
from run import load_checkpoint, predict_volume


def main():
    tta_mode = "2x"
    cfg = Config()
    out_root = cfg.work_dir / CACHE_DIR_NAME
    assert out_root.is_dir(), f"Missing base cache: {out_root}"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)

    add_plan = {
        0: {
            "res_fresh": cfg.work_dir / "checkpoints_resunet_fresh_bak/resunet_fold0_best.pt",
            "segresnet": cfg.ckpt_dir / "segresnet_fold0_best.pt",
        },
        1: {"segresnet": cfg.ckpt_dir / "segresnet_fold1_best.pt"},
        2: {"segresnet": cfg.ckpt_dir / "segresnet_fold2_best.pt"},
        3: {"segresnet": cfg.ckpt_dir / "segresnet_fold3_best.pt"},
        4: {"segresnet": cfg.ckpt_dir / "segresnet_fold4_best.pt"},
    }
    for f, d in add_plan.items():
        for k, cp in d.items():
            assert cp.is_file(), f"Missing Fold {f} {k}: {cp}"

    t0 = time.time()
    outside_alerts = []
    empty_gt_cases = []

    for fold in range(cfg.n_splits):
        val_items = [it for it in items if fold_map[it["case_id"]] == fold]
        needed_keys = list(add_plan[fold].keys())
        todo = []
        for it in val_items:
            cdir = out_root / it["case_id"]
            mf = cdir / "meta.json"
            assert mf.is_file(), f"Missing meta.json for {it['case_id']}"
            meta = json.loads(mf.read_text())
            miss = [k for k in needed_keys if not ((cdir / f"{k}.npy").is_file() and k in meta["keys"])]
            if miss:
                todo.append((it, meta, miss))

        if not todo:
            print(f"[ADD] Fold {fold}: all {len(val_items)} already have {needed_keys}, skipping.", flush=True)
            continue

        models = {}
        for k, cp in add_plan[fold].items():
            _, m = load_checkpoint(cp, cfg, device)
            m.to("cpu")
            models[k] = m
        torch.cuda.empty_cache()
        print(f"[ADD] Fold {fold}: {len(todo)}/{len(val_items)} todo | add={needed_keys} | TTA={tta_mode}", flush=True)

        for idx, (it, meta, miss) in enumerate(todo, 1):
            cid = it["case_id"]
            cdir = out_root / cid
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt_full = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            gt_crop = np.load(cdir / "gt.npy")

            fg_full = gt_full > 0
            fg_crop = gt_crop > 0
            assert bool(fg_full.any()) == bool(fg_crop.any()), f"{cid}: empty-GT mismatch"

            has_fg = bool(fg_full.any())
            if has_fg:
                fmin = np.argwhere(fg_full).min(axis=0)
                cmin = np.argwhere(fg_crop).min(axis=0)
                z0, y0, x0 = (fmin - cmin).tolist()
                dz, dy, dx = gt_crop.shape
                z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx
                assert z0 >= 0 and y0 >= 0 and x0 >= 0
                assert z1 <= gt_full.shape[0] and y1 <= gt_full.shape[1] and x1 <= gt_full.shape[2]
                assert np.array_equal(gt_full[z0:z1, y0:y1, x0:x1], gt_crop), f"{cid}: gt bbox mismatch"
            else:
                empty_gt_cases.append(cid)

            keys = list(meta["keys"])
            alerts = meta.get("outside_alerts", {})
            for k in miss:
                m = models[k]
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=tta_mode)
                m.to("cpu")
                pu8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
                del p

                if has_fg:
                    crop = np.ascontiguousarray(pu8[:, z0:z1, y0:y1, x0:x1])
                    np.save(cdir / f"{k}.npy", crop)
                    pu8[:, z0:z1, y0:y1, x0:x1] = 0
                    max_ch = pu8.max(axis=0)
                    out_max = int(max_ch.max())
                    out_ge102 = int((max_ch >= 102).sum())  # >= 0.40
                    out_ge128 = int((max_ch >= 128).sum())  # >= 0.50
                    del max_ch, crop
                    if out_ge102 > 0:
                        info = {"max_u8": out_max, "vox_ge_040": out_ge102, "vox_ge_050": out_ge128}
                        alerts[k] = info
                        outside_alerts.append((cid, fold, k, out_max, out_ge102, out_ge128))
                else:
                    np.save(cdir / f"{k}.npy", np.zeros((3,) + gt_crop.shape, dtype=np.uint8))

                del pu8
                if k not in keys:
                    keys.append(k)

            del img_np, gt_full, gt_crop
            meta["keys"] = keys
            if alerts:
                meta["outside_alerts"] = alerts
            (cdir / "meta.json").write_text(json.dumps(meta))

            if idx % 20 == 0 or idx == len(todo):
                gc.collect()
                print(f"  Fold {fold}: {idx}/{len(todo)} ({(time.time()-t0)/60:.1f}m)", flush=True)

        del models
        gc.collect()
        torch.cuda.empty_cache()

    total_mb = sum(p.stat().st_size for p in out_root.rglob("*.npy")) / 1e6
    print(f"[ADD DONE] {out_root} | total={total_mb:.0f} MB | {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"[OUTSIDE ALERTS >= 0.40]: {len(outside_alerts)} | empty_gt={empty_gt_cases}", flush=True)
    for row in sorted(outside_alerts, key=lambda x: -x[5])[:20]:
        print(f"  {row[0]} F{row[1]} {row[2]:9s} max={row[3]/255:.3f} vox>=0.40:{row[4]} vox>=0.50:{row[5]}", flush=True)


if __name__ == "__main__":
    main()
