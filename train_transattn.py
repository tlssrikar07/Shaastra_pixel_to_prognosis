import argparse
import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import find_objects, label as cc_label
from torch.utils.data import DataLoader, Dataset

from config import Config
from dataset import build_dataset_and_folds
from fast_data import prepare_npy_cache
from finals_pipeline import apply_lock_pp
from oof_pts85_sweep import STRUCT, eval_case_pts85
from run import get_amp_dtype, predict_volume, seed_everything
from transattn_unet3d import TransAttnUNet3D


class SimpleEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_lesion_index(items: list, cache_dir: Path, index_path: Path) -> dict:
    if index_path.is_file():
        data = json.loads(index_path.read_text())
        if len(data) == len(items) and all(it["case_id"] in data for it in items):
            print(f"[INDEX] Loaded cached lesion index ({len(data)} cases): {index_path.name}", flush=True)
            return data

    t0 = time.time()
    print(f"[INDEX] Building full-res 26-CC lesion index for {len(items)} cases...", flush=True)
    index = {}
    tot_cc = 0
    tot_small = 0
    for idx, it in enumerate(items, 1):
        cid = it["case_id"]
        lbl = np.load(cache_dir / f"{cid}_lbl.npy")
        img = np.load(cache_dir / f"{cid}_img.npy", mmap_mode="r")
        shape = list(lbl.shape)
        # Brain bbox (fast 2x stride)
        br = np.argwhere(np.any(img[:, ::2, ::2, ::2] != 0, axis=0))
        if len(br) > 0:
            bmin = (br.min(axis=0) * 2).tolist()
            bmax = np.minimum(br.max(axis=0) * 2 + 2, np.array(shape) - 1).tolist()
        else:
            bmin, bmax = [0, 0, 0], [s - 1 for s in shape]

        wt = lbl > 0
        cc, n = cc_label(wt, structure=STRUCT)
        lesions = []
        small_lesions = []
        for k, sl in enumerate(find_objects(cc), 1):
            if sl is None:
                continue
            comp = cc[sl] == k
            vol = int(comp.sum())
            coords = np.argwhere(comp)
            cent = [int(round(coords[:, i].mean() + sl[i].start)) for i in range(3)]
            lesions.append({"c": cent, "v": vol})
            tot_cc += 1
            if vol < 600:
                small_lesions.append(cent)
                tot_small += 1

        et_pts = np.argwhere((lbl == 3) | (lbl == 4))
        et_cent = [int(round(et_pts[:, i].mean())) for i in range(3)] if len(et_pts) > 0 else None
        index[cid] = {
            "shape": shape,
            "bmin": bmin,
            "bmax": bmax,
            "lesions": lesions,
            "small": small_lesions,
            "et_c": et_cent,
        }
        if idx % 100 == 0 or idx == len(items):
            print(f"  indexed {idx}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    index_path.write_text(json.dumps(index))
    print(f"[INDEX DONE] {len(index)} cases | total 26-CC lesions={tot_cc} | small(<600v)={tot_small} | {time.time()-t0:.1f}s", flush=True)
    return index


class LesionBalancedDataset(Dataset):
    """Equal-per-lesion 26-CC balanced crop sampler with mmap reads + BraTS 3D augs."""
    def __init__(self, items: list, cache_dir: Path, lesion_index: dict, patch_size=(112, 112, 112)):
        self.items = items
        self.cache_dir = cache_dir
        self.index = lesion_index
        self.patch_size = patch_size

    def __len__(self):
        return len(self.items)

    def _pick_center(self, meta: dict):
        lesions = meta["lesions"]
        small = meta["small"]
        et_c = meta["et_c"]
        r = np.random.rand()

        if lesions and r < 0.50:
            # Uniform across connected components (tiny met == huge tumor!)
            c = lesions[np.random.randint(len(lesions))]["c"]
            jitter = np.random.randint(-28, 29, size=3)
            return [c[i] + int(jitter[i]) for i in range(3)]
        if r < 0.80:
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
        # 20% random brain-bounded crop for low FP
        bmin, bmax = meta["bmin"], meta["bmax"]
        return [np.random.randint(bmin[i], max(bmin[i] + 1, bmax[i] + 1)) for i in range(3)]

    def _augment(self, img: np.ndarray, lbl: np.ndarray):
        for axis in (1, 2, 3):
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=axis)
                lbl = np.flip(lbl, axis=axis)
        if np.random.rand() < 0.5:
            k = np.random.randint(1, 4)
            img = np.rot90(img, k=k, axes=(1, 2))
            lbl = np.rot90(lbl, k=k, axes=(1, 2))
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.88, 1.12, size=(4, 1, 1, 1)).astype(np.float32)
            shift = np.random.uniform(-0.12, 0.12, size=(4, 1, 1, 1)).astype(np.float32)
            nz = img != 0
            img = np.where(nz, img * scale + shift, 0.0).astype(np.float32)
        if np.random.rand() < 0.30:
            # Mild contrast gamma on brain voxels per modality
            for c in range(4):
                m = img[c] != 0
                if m.any():
                    vc = img[c, m]
                    lo, hi = float(vc.min()), float(vc.max())
                    if hi > lo + 1e-4:
                        gamma = float(np.random.uniform(0.80, 1.25))
                        normed = np.clip((vc - lo) / (hi - lo), 0.0, 1.0)
                        img[c, m] = (normed ** gamma) * (hi - lo) + lo
        if np.random.rand() < 0.30:
            # Noise immunity (protects against DRY-06 style Finals scans)
            sigma = float(np.random.uniform(0.02, 0.10))
            nz = img != 0
            img = np.where(nz, img + np.random.normal(0.0, sigma, img.shape).astype(np.float32), 0.0)
        return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(lbl, dtype=np.float32)

    def __getitem__(self, idx):
        cid = self.items[idx]["case_id"]
        meta = self.index[cid]
        H, W, D = meta["shape"]
        ph, pw, pd_ = self.patch_size
        ch, cw, cd = self._pick_center(meta)
        sh = int(np.clip(ch - ph // 2, 0, H - ph))
        sw = int(np.clip(cw - pw // 2, 0, W - pw))
        sd = int(np.clip(cd - pd_ // 2, 0, D - pd_))

        img_mm = np.load(self.cache_dir / f"{cid}_img.npy", mmap_mode="r")
        lbl_mm = np.load(self.cache_dir / f"{cid}_lbl.npy", mmap_mode="r")
        img = np.array(img_mm[:, sh:sh+ph, sw:sw+pw, sd:sd+pd_], dtype=np.float32, copy=True)
        seg = np.array(lbl_mm[sh:sh+ph, sw:sw+pw, sd:sd+pd_], dtype=np.uint8, copy=True)

        wt = (seg > 0).astype(np.float32)
        tc = ((seg == 1) | (seg == 3) | (seg == 4)).astype(np.float32)
        et = ((seg == 3) | (seg == 4)).astype(np.float32)
        lbl = np.stack([wt, tc, et], axis=0)
        img, lbl = self._augment(img, lbl)
        return torch.from_numpy(img), torch.from_numpy(lbl)


def hybrid_lesion_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """50/50 Batch + Per-Sample Soft Dice (boosts tiny mets) + Boundary Top-K Focal BCE."""
    logits_f = logits.float()
    targets_f = targets.float()
    probs = torch.sigmoid(logits_f)
    ch_w = torch.tensor([1.0, 1.2, 1.4], device=logits.device, dtype=torch.float32)

    # 1a. Batch-level Soft Dice
    inter_b = (probs * targets_f).sum(dim=(0, 2, 3, 4))
    denom_b = probs.sum(dim=(0, 2, 3, 4)) + targets_f.sum(dim=(0, 2, 3, 4))
    dice_batch = ((1.0 - (2.0 * inter_b + eps) / (denom_b + eps)) * ch_w).sum() / ch_w.sum()

    # 1b. Per-sample Soft Dice (equal gradient for small-lesion patches)
    inter_s = (probs * targets_f).sum(dim=(2, 3, 4))
    denom_s = probs.sum(dim=(2, 3, 4)) + targets_f.sum(dim=(2, 3, 4))
    dice_s = 1.0 - (2.0 * inter_s + eps) / (denom_s + eps)
    # Mask out empty sample/channel pairs so pure background crops don't distort Dice
    has_fg = (targets_f.sum(dim=(2, 3, 4)) > 0).float()
    w_s = has_fg * ch_w.unsqueeze(0)
    if float(w_s.sum().item()) > 0.0:
        dice_sample = (dice_s * w_s).sum() / w_s.sum()
        dice_loss = 0.5 * dice_batch + 0.5 * dice_sample
    else:
        dice_loss = dice_batch

    # 2. 3D Boundary-weighted Top-15% OHEM Focal BCE
    dil = F.max_pool3d(targets_f, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool3d(-targets_f, kernel_size=3, stride=1, padding=1)
    boundary = (dil - ero).clamp(0.0, 1.0)
    voxel_w = 1.0 + 3.0 * boundary

    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** 2.0) * bce * voxel_w

    flat = focal.reshape(-1)
    k = max(1, int(0.15 * flat.numel()))
    topk_loss = torch.topk(flat, k, sorted=False).values.mean()
    cls_loss = 0.5 * flat.mean() + 0.5 * topk_loss
    return dice_loss + cls_loss


def compute_ds_loss(out, targets: torch.Tensor) -> torch.Tensor:
    if isinstance(out, dict):
        loss = hybrid_lesion_loss(out["logits"], targets)
        w, tot_w = 0.5, 1.0
        for aux in out.get("ds", []):
            t_ds = F.interpolate(targets, size=aux.shape[2:], mode="nearest") if aux.shape[2:] != targets.shape[2:] else targets
            loss = loss + w * hybrid_lesion_loss(aux, t_ds)
            tot_w += w
            w *= 0.5
        return loss / tot_w
    return hybrid_lesion_loss(out, targets)


def save_ckpt_atomic(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def validate_fold_pts85(model: torch.nn.Module, val_items: list, cfg: Config, device: torch.device):
    model.eval()
    rows = []
    with torch.no_grad():
        for it in val_items:
            cid = it["case_id"]
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            p = predict_volume(model, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="none")
            seg, _ = apply_lock_pp(p)
            g_wt = gt > 0
            g_tc = (gt == 1) | (gt == 3) | (gt == 4)
            g_et = (gt == 3) | (gt == 4)
            gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
            gt_objs = [(k, sl) for k, sl in enumerate(find_objects(gt_cc), 1) if sl is not None]
            case = {
                "case_id": cid, "fold": -1,
                "g_wt": g_wt, "g_tc": g_tc, "g_et": g_et,
                "gt_cc": gt_cc, "n_gt": n_gt, "gt_objs": gt_objs,
            }
            rows.append(eval_case_pts85(case, seg))
            del img_np, gt, p, seg
    m = lambda k: float(np.mean([r[k] for r in rows]))
    sm = lambda k: int(np.sum([r[k] for r in rows]))
    return {
        "pts_85": m("pts_85"),
        "pts_65": m("pts_65"),
        "sens_pts": m("sens_pts"),
        "hits": sm("hits"),
        "fp_pts": m("fp_pts"),
        "fp_cm3": float(np.sum([r["fp_cm3"] for r in rows])),
        "wt_dice": m("wt_dice"),
        "tc_dice": m("tc_dice"),
        "et_dice": m("et_dice"),
        "wt_hd95": m("wt_hd95"),
        "et_fp": sm("et_fp"),
        "et_fn": sm("et_fn"),
    }


def probe_vram_and_bs(cfg: Config, device: torch.device, amp_dtype):
    print("[PROBE] Testing TransAttnUNet3D VRAM & forward/backward speed...", flush=True)
    for bs, ga in ((2, 2), (1, 4)):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            m = TransAttnUNet3D(deep_supervision=True).to(device)
            n_params = sum(p.numel() for p in m.parameters()) / 1e6
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
            x = torch.randn((bs, 4, *cfg.patch_size), device=device)
            y = (torch.rand((bs, 3, *cfg.patch_size), device=device) > 0.9).float()
            t0 = time.time()
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = m(x)
                loss = compute_ds_loss(out, y)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            dt = time.time() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
            # Test eval mode raw tensor output
            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ev = m(x[:1])
            assert isinstance(ev, torch.Tensor) and ev.shape == (1, 3, *cfg.patch_size)
            del m, opt, x, y, out, loss, ev
            torch.cuda.empty_cache()
            print(f"[PROBE OK] params={n_params:.2f}M | BS={bs}x{ga} | peak_VRAM={peak_gb:.2f} GB | step={dt:.2f}s", flush=True)
            if peak_gb <= 6.8:
                return bs, ga
        except RuntimeError as e:
            print(f"[PROBE] BS={bs} failed ({e}); trying smaller...", flush=True)
            torch.cuda.empty_cache()
    raise RuntimeError("TransAttnUNet3D did not fit in GPU VRAM!")


def train_fold(fold: int, items: list, fold_map: dict, lesion_index: dict, cfg: Config, ckpt_dir: Path, device: torch.device, bs: int, grad_accum: int, args):
    done_flag = ckpt_dir / f"transattn_fold{fold}_DONE.json"
    ckpt_path = ckpt_dir / f"transattn_fold{fold}_best.pt"
    if done_flag.is_file() and ckpt_path.is_file() and not args.force:
        print(f"[SKIP] Fold {fold} already finished: {done_flag.read_text().strip()}", flush=True)
        return

    seed_everything(cfg.seed + 100 + fold)
    amp_dtype = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    tr_items = [it for it in items if fold_map[it["case_id"]] != fold]
    va_items = [it for it in items if fold_map[it["case_id"]] == fold]

    ds = LesionBalancedDataset(tr_items, cfg.cache_dir, lesion_index, patch_size=cfg.patch_size)
    loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=cfg.num_workers, pin_memory=True, drop_last=True, persistent_workers=True)

    model = TransAttnUNet3D(deep_supervision=True).to(device)
    ema = SimpleEMA(model, decay=0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-5)

    def lr_lambda(ep: int):
        if ep < args.warmup:
            return float(ep + 1) / float(max(1, args.warmup))
        prog = float(ep - args.warmup) / float(max(1, args.epochs - args.warmup))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    best_pts85 = -1.0
    best_metrics = {}
    t_fold = time.time()

    print(
        f"\n=== TRAIN TRANSATTN Fold {fold} | tr={len(tr_items)} va={len(va_items)} | "
        f"{amp_dtype} | BS={bs}x{grad_accum} | Ep={args.epochs} | cap={args.max_min_per_fold:.0f}m ===",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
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
            (epoch >= 30 and epoch % args.val_interval == 0)
            or (epoch in (args.epochs - 5, args.epochs))
            or hit_cap
        )

        if should_val:
            tv = time.time()
            m = validate_fold_pts85(ema.ema, va_items, cfg, device)
            vsec = time.time() - tv
            star = ""
            if m["pts_85"] > best_pts85:
                best_pts85 = m["pts_85"]
                best_metrics = {**m, "epoch": epoch}
                save_ckpt_atomic({
                    "arch": "transattn",
                    "fold": fold,
                    "epoch": epoch,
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
                f"F{fold} Ep {epoch:03d} ({ep_sec:.0f}s+{vsec:.0f}s) | L={avg_loss:.4f} | LR={cur_lr:.2e} | "
                f"85={m['pts_85']:.3f} (r={m['pts_65']:.2f} s={m['sens_pts']:.3f}[{m['hits']}] fp={m['fp_pts']:.3f}[{m['fp_cm3']:.1f}]) | "
                f"D={m['wt_dice']:.3f}/{m['tc_dice']:.3f}/{m['et_dice']:.3f} WH={m['wt_hd95']:.1f} ET={m['et_fp']}/{m['et_fn']} | "
                f"{el_min:.1f}m{star}",
                flush=True,
            )
        elif epoch <= 3 or epoch % 5 == 0:
            print(f"F{fold} Ep {epoch:03d} ({ep_sec:.0f}s) | L={avg_loss:.4f} | LR={cur_lr:.2e} | {el_min:.1f}m", flush=True)

        if hit_cap:
            print(f"[TIME CAP] Fold {fold} reached {el_min:.1f}m cap at ep {epoch}; moving on.", flush=True)
            break

    done_payload = {"fold": fold, "best_pts_85": round(best_pts85, 4), "best_epoch": best_metrics.get("epoch", -1), "elapsed_min": round((time.time() - t_fold) / 60.0, 2), "metrics": best_metrics}
    done_flag.write_text(json.dumps(done_payload, indent=2))
    print(f"[FOLD {fold} DONE] best pts_85={best_pts85:.3f} (ep {best_metrics.get('epoch')}) in {(time.time()-t_fold)/60:.1f}m", flush=True)

    del loader, ds, model, ema, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--val-interval", type=int, default=10)
    ap.add_argument("--max-min-per-fold", type=float, default=76.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(device)
    ckpt_dir = cfg.work_dir / "checkpoints_transattn"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)
    lesion_index = build_lesion_index(items, cfg.cache_dir, cfg.work_dir / "lesion_index_457.json")
    bs, grad_accum = probe_vram_and_bs(cfg, device, amp_dtype)

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    t_all = time.time()
    for f in folds:
        train_fold(f, items, fold_map, lesion_index, cfg, ckpt_dir, device, bs, grad_accum, args)

    print(f"\n=== ALL TRANSATTN FOLDS COMPLETE in {(time.time()-t_all)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
