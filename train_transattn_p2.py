import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from dataset import build_dataset_and_folds
from fast_data import prepare_npy_cache
from run import get_amp_dtype, seed_everything
from train_transattn import (
    LesionBalancedDataset,
    SimpleEMA,
    build_lesion_index,
    compute_ds_loss,
    save_ckpt_atomic,
    validate_fold_pts85,
)
from transattn_unet3d import TransAttnUNet3D


class CooldownLesionDataset(LesionBalancedDataset):
    """Phase-2 sampler: 35% uniform 26-CC lesion, 25% small/ET, 40% random brain (crushes background FP)."""
    def _pick_center(self, meta: dict):
        lesions = meta["lesions"]
        small = meta["small"]
        et_c = meta["et_c"]
        r = np.random.rand()

        if lesions and r < 0.35:
            c = lesions[np.random.randint(len(lesions))]["c"]
            jitter = np.random.randint(-28, 29, size=3)
            return [c[i] + int(jitter[i]) for i in range(3)]
        if r < 0.60:
            if small:
                c = small[np.random.randint(len(small))]
                jitter = np.random.randint(-24, 25, size=3)
                return [c[i] + int(jitter[i]) for i in range(3)]
            if et_c is not None:
                jitter = np.random.randint(-28, 29, size=3)
                return [et_c[i] + int(jitter[i]) for i in range(3)]
            if lesions:
                c = lesions[np.random.randint(len(lesions))]["c"]
                jitter = np.random.randint(-28, 29, size=3)
                return [c[i] + int(jitter[i]) for i in range(3)]
        bmin, bmax = meta["bmin"], meta["bmax"]
        return [np.random.randint(bmin[i], max(bmin[i] + 1, bmax[i] + 1)) for i in range(3)]


def train_fold_p2(fold: int, items: list, fold_map: dict, lesion_index: dict, cfg: Config, ckpt_dir: Path, bak_dir: Path, device: torch.device, args):
    p2_done = ckpt_dir / f"transattn_fold{fold}_P2_DONE.json"
    ckpt_path = ckpt_dir / f"transattn_fold{fold}_best.pt"
    bak_path = bak_dir / f"transattn_fold{fold}_best.pt"

    if p2_done.is_file() and ckpt_path.is_file() and not args.force:
        print(f"[SKIP P2] Fold {fold} already finished: {p2_done.read_text().strip()}", flush=True)
        return

    assert ckpt_path.is_file() or bak_path.is_file(), f"Missing Phase-1 checkpoint for fold {fold}"
    bak_dir.mkdir(parents=True, exist_ok=True)
    if not bak_path.is_file():
        shutil.copy2(ckpt_path, bak_path)
        print(f"[BACKUP] Saved Phase-1 fold {fold} -> {bak_path}", flush=True)
    else:
        shutil.copy2(bak_path, ckpt_path)

    ck = torch.load(bak_path, map_location="cpu", weights_only=False)
    prev_ep = int(ck.get("epoch", 51))
    best_pts85 = float(ck.get("pts_85", -1.0))
    best_metrics = {"epoch": prev_ep, "pts_85": best_pts85, "source": "phase1_ep51"}

    seed_everything(cfg.seed + 200 + fold)
    amp_dtype = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    bs, grad_accum = 1, 4

    tr_items = [it for it in items if fold_map[it["case_id"]] != fold]
    va_items = [it for it in items if fold_map[it["case_id"]] == fold]

    ds = CooldownLesionDataset(tr_items, cfg.cache_dir, lesion_index, patch_size=cfg.patch_size)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=cfg.num_workers, pin_memory=True, drop_last=True, persistent_workers=True)

    model = TransAttnUNet3D(deep_supervision=True).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    ema = SimpleEMA(model, decay=0.995)
    ema.updates = 500

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-5)

    def lr_lambda(ep: int):
        if ep < args.warmup:
            return float(ep + 1) / float(max(1, args.warmup))
        prog = float(ep - args.warmup) / float(max(1, args.epochs - args.warmup))
        return max(args.min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    t_fold = time.time()

    print(
        f"\n=== PHASE-2 COOLDOWN TRANSATTN Fold {fold} | start_ep={prev_ep} prev_85={best_pts85:.3f} | "
        f"BS={bs}x{grad_accum} | +{args.epochs}ep | LR={args.lr:.1e}->{args.lr*args.min_lr_ratio:.1e} | cap={args.max_min_per_fold:.0f}m ===",
        flush=True,
    )

    for rel_ep in range(1, args.epochs + 1):
        tot_ep = prev_ep + rel_ep
        model.train()
        t_ep = time.time()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps = 0

        for step, (imgs, lbls) in enumerate(loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(imgs)
                loss = compute_ds_loss(out, lbls) / grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.item()) * grad_accum
            n_steps += 1

            if step % grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

        scheduler.step()
        ep_sec = time.time() - t_ep
        el_min = (time.time() - t_fold) / 60.0
        avg_loss = run_loss / max(1, n_steps)
        cur_lr = optimizer.param_groups[0]["lr"]

        hit_cap = el_min >= args.max_min_per_fold
        should_val = (
            (rel_ep % args.val_interval == 0)
            or (rel_ep in (args.epochs - 3, args.epochs))
            or hit_cap
        )

        if should_val:
            tv = time.time()
            m = validate_fold_pts85(ema.ema, va_items, cfg, device)
            vsec = time.time() - tv
            star = ""
            if m["pts_85"] > best_pts85:
                best_pts85 = m["pts_85"]
                best_metrics = {**m, "epoch": tot_ep, "source": "phase2"}
                save_ckpt_atomic({
                    "arch": "transattn",
                    "fold": fold,
                    "epoch": tot_ep,
                    "state_dict": ema.ema.state_dict(),
                    "pts_85": m["pts_85"],
                    "pts_65": m["pts_65"],
                    "sens_pts": m["sens_pts"],
                    "fp_pts": m["fp_pts"],
                    "mean_dice": float((m["wt_dice"] + m["tc_dice"] + m["et_dice"]) / 3.0),
                    "hd95": m["wt_hd95"],
                }, ckpt_path)
                star = " *BEST*"
            print(
                f"F{fold} Ep {tot_ep:03d} (+{rel_ep:02d}, {ep_sec:.0f}s+{vsec:.0f}s) | L={avg_loss:.4f} | LR={cur_lr:.2e} | "
                f"85={m['pts_85']:.3f} (r={m['pts_65']:.2f} s={m['sens_pts']:.3f}[{m['hits']}] fp={m['fp_pts']:.3f}[{m['fp_cm3']:.1f}]) | "
                f"D={m['wt_dice']:.3f}/{m['tc_dice']:.3f}/{m['et_dice']:.3f} WH={m['wt_hd95']:.1f} ET={m['et_fp']}/{m['et_fn']} | "
                f"{el_min:.1f}m{star}",
                flush=True,
            )
        elif rel_ep <= 2 or rel_ep % 5 == 0:
            print(f"F{fold} Ep {tot_ep:03d} (+{rel_ep:02d}, {ep_sec:.0f}s) | L={avg_loss:.4f} | LR={cur_lr:.2e} | {el_min:.1f}m", flush=True)

        if hit_cap:
            print(f"[TIME CAP] Fold {fold} reached {el_min:.1f}m cap at ep {tot_ep}; moving on.", flush=True)
            break

    done_payload = {
        "fold": fold,
        "prev_pts_85": round(float(ck.get("pts_85", -1.0)), 4),
        "best_pts_85": round(best_pts85, 4),
        "best_epoch": best_metrics.get("epoch", -1),
        "source": best_metrics.get("source", "unknown"),
        "elapsed_min": round((time.time() - t_fold) / 60.0, 2),
        "metrics": best_metrics,
    }
    p2_done.write_text(json.dumps(done_payload, indent=2))
    print(f"[FOLD {fold} P2 DONE] {done_payload['prev_pts_85']:.3f} -> {best_pts85:.3f} (ep {best_metrics.get('epoch')}) in {(time.time()-t_fold)/60:.1f}m", flush=True)

    del loader, ds, model, ema, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.025)
    ap.add_argument("--val-interval", type=int, default=9)
    ap.add_argument("--max-min-per-fold", type=float, default=82.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = cfg.work_dir / "checkpoints_transattn"
    bak_dir = Path("/mnt/win_data/checkpoints_transattn_ep51_bak")

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)
    lesion_index = build_lesion_index(items, cfg.cache_dir, cfg.work_dir / "lesion_index_457.json")

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    t_all = time.time()
    for f in folds:
        train_fold_p2(f, items, fold_map, lesion_index, cfg, ckpt_dir, bak_dir, device, args)

    print(f"\n=== ALL PHASE-2 COOLDOWN FOLDS COMPLETE in {(time.time()-t_all)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
