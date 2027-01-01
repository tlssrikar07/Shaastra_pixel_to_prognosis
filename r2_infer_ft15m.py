import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import Config
from oof_eval_lab import CACHE_DIR_NAME
from run import find_case_files, load_checkpoint, load_modalities, predict_volume


def build_ckpt_plan(cfg: Config):
    plan = {
        "res5": [
            cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold0_best.pt",
            cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold1_best.pt",
            cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold2_best.pt",
            cfg.ckpt_dir / "resunet_fold3_best.pt",
            cfg.ckpt_dir / "resunet_fold4_best.pt",
        ],
        "mn5": [cfg.ckpt_dir / f"mednext_fold{f}_best.pt" for f in range(5)],
        "seg5": [cfg.ckpt_dir / f"segresnet_fold{f}_best.pt" for f in range(5)],
    }
    for arch, paths in plan.items():
        for p in paths:
            assert p.is_file(), f"Missing {arch} checkpoint: {p}"
    return plan


def print_ckpt_table(plan):
    print("=== ACTIVE 15-MODEL PLAN (FT15m) ===", flush=True)
    for arch, paths in plan.items():
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            print(
                f"  {arch:4s} | {p.parent.name}/{p.name:24s} "
                f"| comp={ck['comp']:.4f} dice={ck['mean_dice']:.4f} hd95={ck['hd95']:.2f}",
                flush=True,
            )


def verify_f0_match(cfg: Config, ft_f0_path: Path, device: torch.device):
    oof_root = cfg.work_dir / CACHE_DIR_NAME
    f0_cid = None
    for mf in sorted(oof_root.glob("*/meta.json")):
        meta = json.loads(mf.read_text())
        if int(meta["fold"]) == 0:
            f0_cid = meta["case_id"]
            break
    assert f0_cid is not None, "No Fold 0 case in OOF cache"

    cdir = oof_root / f0_cid
    img_np = np.load(cfg.cache_dir / f"{f0_cid}_img.npy").astype(np.float32)
    gt_full = np.load(cfg.cache_dir / f"{f0_cid}_lbl.npy").astype(np.uint8)
    gt_crop = np.load(cdir / "gt.npy")
    fmin = np.argwhere(gt_full > 0).min(axis=0)
    cmin = np.argwhere(gt_crop > 0).min(axis=0)
    z0, y0, x0 = (fmin - cmin).tolist()
    dz, dy, dx = gt_crop.shape
    assert np.array_equal(gt_full[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx], gt_crop)

    ref_main = np.load(cdir / "res_main.npy")
    ref_fresh = np.load(cdir / "res_fresh.npy")

    def diff_stats(ckpt_path: Path):
        _, m = load_checkpoint(ckpt_path, cfg, device)
        p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="2x")
        del m
        torch.cuda.empty_cache()
        pu8 = np.clip(np.rint(p[:, z0:z0 + dz, y0:y0 + dy, x0:x0 + dx] * 255.0), 0, 255).astype(np.uint8)
        dm = float(np.abs(pu8.astype(np.float32) - ref_main.astype(np.float32)).mean())
        dmm = int(np.abs(pu8.astype(np.int32) - ref_main.astype(np.int32)).max())
        df = float(np.abs(pu8.astype(np.float32) - ref_fresh.astype(np.float32)).mean())
        return dm, dmm, df

    dm, dmm, df = diff_stats(ft_f0_path)
    print(f"[F0 CHECK] {f0_cid} | {ft_f0_path.parent.name}/{ft_f0_path.name} vs res_main: mean={dm:.4f} max={dmm} | vs res_fresh: mean={df:.4f}", flush=True)
    if dm < 2.0:
        print("[F0 CHECK] MATCH CONFIRMED -> FT Fold 0 matches cached res_main.npy", flush=True)
        return

    print("[F0 CHECK] WARNING: ft_bak did NOT match res_main.npy! Checking alternatives...", flush=True)
    for alt in (
        cfg.work_dir / "checkpoints_backup_7731/resunet_fold0_best.pt",
        cfg.work_dir / "checkpoints/resunet_fold0_best.pt",
    ):
        if alt.is_file():
            adm, admm, adf = diff_stats(alt)
            print(f"  ALT {alt.parent.name}/{alt.name}: vs res_main mean={adm:.4f} max={admm} | vs res_fresh mean={adf:.4f}", flush=True)
    raise SystemExit("Aborting before inference so we confirm the exact Fold 0 checkpoint first.")


def save_npy_atomic(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tta", choices=["none", "2x", "4x", "8x"], default="2x")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-f0-check", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"/mnt/win_data/p2p_r2_ft15m_{args.tta}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ("res5", "mn5", "seg5"):
        (out_dir / arch).mkdir(exist_ok=True)

    free_gb = shutil.disk_usage(out_dir).free / 1e9
    print(f"[DISK] {out_dir} free={free_gb:.1f} GB (needs ~18.5 GB for 115x3 float16 maps)", flush=True)
    assert free_gb >= 22.0, f"Low disk space on {out_dir}: {free_gb:.1f} GB free"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    plan = build_ckpt_plan(cfg)
    print_ckpt_table(plan)

    if args.tta == "2x" and not args.skip_f0_check:
        verify_f0_match(cfg, plan["res5"][0], device)

    # Load all 15 models on CPU; stream 1 model to GPU at a time (VRAM safe)
    models = {}
    for arch, paths in plan.items():
        lst = []
        for p in paths:
            _, m = load_checkpoint(p, cfg, device)
            m.to("cpu")
            lst.append(m)
        models[arch] = lst
    torch.cuda.empty_cache()

    test_ids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    if args.limit > 0:
        test_ids = test_ids[:args.limit]
    test_root = cfg.data_root / "test_inputs"

    arch_time = {"res5": [], "mn5": [], "seg5": []}
    case_time = []
    skipped = 0
    t0 = time.time()
    print(f"\n[INFER] {len(test_ids)} cases | 15 models (5+5+5) | TTA={args.tta} | out={out_dir}", flush=True)

    for idx, cid in enumerate(test_ids, 1):
        missing = [a for a in ("res5", "mn5", "seg5") if not (out_dir / a / f"{cid}.npy").is_file()]
        if not missing:
            skipped += 1
            continue

        tc = time.time()
        fdict = find_case_files(test_root / cid, require_seg=False)
        img_np = load_modalities(fdict)

        for arch in missing:
            ta = time.time()
            acc = None
            for m in models[arch]:
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=args.tta)
                m.to("cpu")
                acc = p if acc is None else (acc + p)
                del p
            arr = np.clip(acc * (1.0 / len(models[arch])), 0.0, 1.0).astype(np.float16)
            del acc
            save_npy_atomic(out_dir / arch / f"{cid}.npy", arr)
            del arr
            arch_time[arch].append(time.time() - ta)

        del img_np
        dt_c = time.time() - tc
        case_time.append(dt_c)
        if idx == 1 or len(case_time) % 5 == 0 or idx == len(test_ids):
            gc.collect()
            avg_c = float(np.mean(case_time))
            rem = len(test_ids) - idx
            eta_m = (rem * avg_c) / 60.0
            print(
                f"  [{idx:3d}/{len(test_ids)}] {cid} ({dt_c:.1f}s) | avg={avg_c:.1f}s/case "
                f"| elapsed={(time.time()-t0)/60:.1f}m | ETA={eta_m:.1f}m | skipped={skipped}",
                flush=True,
            )

    summary = {
        "tta": args.tta,
        "cases_total": len(test_ids),
        "cases_run": len(case_time),
        "cases_skipped": skipped,
        "elapsed_min": (time.time() - t0) / 60.0,
        "mean_sec_per_case": float(np.mean(case_time)) if case_time else 0.0,
        "est_115_cases_min": (float(np.mean(case_time)) * 115 / 60.0) if case_time else 0.0,
        "arch_mean_sec": {a: (float(np.mean(v)) if v else 0.0) for a, v in arch_time.items()},
    }
    (out_dir / "timing.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
