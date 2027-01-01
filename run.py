import argparse, copy, json, shutil, subprocess, sys, time
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from config import Config
from model import SegResNet3D
from unet3d import ResUNet3D
from mednext3d import MedNeXt3D
from dataset import build_dataset_and_folds, find_case_files, load_modalities
from fast_data import FastBrainTumorDataset, clean_modalities, crop_to_brain, prepare_npy_cache
from losses_metrics import compute_loss, postprocess_probs, score_case


def get_amp_dtype(device: torch.device):
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float16


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def build_model(arch: str, cfg: Config, deep_supervision: bool = True):
    if arch == "segresnet":
        return SegResNet3D(cfg.in_channels, cfg.out_channels, cfg.init_filters, cfg.dropout, deep_supervision)
    if arch == "resunet":
        return ResUNet3D(cfg.in_channels, cfg.out_channels, base=32, dropout=0.1, deep_supervision=deep_supervision)
    if arch == "mednext":
        return MedNeXt3D(cfg.in_channels, cfg.out_channels, base=32, kernel_size=5, dropout=0.1, deep_supervision=deep_supervision)
    raise ValueError(f"Unknown arch: {arch}")


class ModelEMA:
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


@torch.no_grad()
def _sw_tensor(model, x, patch_size, overlap, device, sw_batch_size=4):
    _, _, H, W, D = x.shape
    ph, pw, pd_ = patch_size
    sh, sw, sd = int(ph * (1 - overlap)), int(pw * (1 - overlap)), int(pd_ * (1 - overlap))

    hs = sorted(set(list(range(0, H - ph, sh)) + [H - ph]))
    ws = sorted(set(list(range(0, W - pw, sw)) + [W - pw]))
    ds = sorted(set(list(range(0, D - pd_, sd)) + [D - pd_]))
    coords = [(h, w, d) for h in hs for w in ws for d in ds]

    gh = torch.linspace(-1, 1, ph, device=device).pow(2)
    gw = torch.linspace(-1, 1, pw, device=device).pow(2)
    gd = torch.linspace(-1, 1, pd_, device=device).pow(2)
    gauss = torch.exp(-2.0 * (gh[:, None, None] + gw[None, :, None] + gd[None, None, :]))[None, None]

    out = torch.zeros((1, 3, H, W, D), device=device, dtype=torch.float32)
    cnt = torch.zeros((1, 1, H, W, D), device=device, dtype=torch.float32)
    amp_dtype = get_amp_dtype(device)

    for i in range(0, len(coords), sw_batch_size):
        batch_coords = coords[i:i + sw_batch_size]
        patches = torch.cat([x[:, :, h:h + ph, w:w + pw, d:d + pd_] for (h, w, d) in batch_coords], dim=0)
        with autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            raw = model(patches)
            logits = raw["logits"] if isinstance(raw, dict) else raw
            preds = torch.sigmoid(logits).float()
        for b, (h, w, d) in enumerate(batch_coords):
            out[:, :, h:h + ph, w:w + pw, d:d + pd_] += preds[b:b + 1] * gauss
            cnt[:, :, h:h + ph, w:w + pw, d:d + pd_] += gauss

    return out / cnt


@torch.no_grad()
def predict_volume(model, img_np, patch_size, overlap, device, sw_batch_size=4, tta_mode="none"):
    img_np = clean_modalities(img_np)
    _, H, W, D = img_np.shape
    crop_img, (h0, h1, w0, w1, d0, d1) = crop_to_brain(img_np, pad=4)
    _, ch, cw, cd = crop_img.shape
    ph, pw, pd_ = patch_size
    pad_h, pad_w, pad_d = max(0, ph - ch), max(0, pw - cw), max(0, pd_ - cd)
    if pad_h or pad_w or pad_d:
        crop_img = np.pad(crop_img, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")

    x = torch.from_numpy(np.ascontiguousarray(crop_img, dtype=np.float32)).unsqueeze(0).to(device)
    if tta_mode == "8x":
        flips = [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]
    elif tta_mode == "4x":
        flips = [(), (2,), (3,), (4,)]
    elif tta_mode == "2x":
        flips = [(), (2, 3, 4)]
    else:
        flips = [()]

    prob_c = None
    for dims in flips:
        inp = torch.flip(x, dims=list(dims)) if dims else x
        p = _sw_tensor(model, inp, patch_size, overlap, device, sw_batch_size)
        if dims:
            p = torch.flip(p, dims=list(dims))
        prob_c = p if prob_c is None else prob_c + p
    prob_c = prob_c / len(flips)

    full = np.zeros((3, H, W, D), dtype=np.float32)
    full[:, h0:h1, w0:w1, d0:d1] = prob_c[0, :, :ch, :cw, :cd].cpu().numpy()
    return full


def get_batch_config(arch: str):
    # Tuned for 8 GB RTX 4070 Mobile (effective batch size = 4 across all arches)
    if arch == "resunet":
        return 2, 2   # ~3.8 GB VRAM
    return 1, 4       # ~3.6 GB (SegResNet) / ~4.4 GB (MedNeXt)


def run_sanity_check(cfg: Config, arch: str, device: torch.device):
    bs, ga = get_batch_config(arch)
    amp_dtype = get_amp_dtype(device)
    print(f"=== LOCAL SANITY ({arch}) | {torch.cuda.get_device_name(0)} | dtype={amp_dtype} | BS={bs}x{ga} ===", flush=True)
    items, _ = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items[:4], cfg.cache_dir)
    ds = FastBrainTumorDataset(items[:4], cfg.cache_dir, cfg.patch_size)
    xs, ys = zip(*[ds[i % 4] for i in range(bs)])
    x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
    model = build_model(arch, cfg, deep_supervision=True).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    with autocast("cuda", dtype=amp_dtype):
        out = model(x)
        loss = compute_loss(out, y)
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"PASS ({arch})! Loss={loss.item():.4f} | Peak VRAM={peak_gb:.2f} GB / 8.0 GB", flush=True)


def train_fold(cfg: Config, arch: str, fold: int, device: torch.device, resume: bool = False):
    assert device.type == "cuda", "CUDA GPU not detected!"
    arch_offset = {"segresnet": 0, "resunet": 100, "mednext": 200}[arch]
    seed_everything(cfg.seed + fold + arch_offset + (500 if resume else 0))
    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)

    train_items = [it for it in items if fold_map[it["case_id"]] != fold]
    val_items = [it for it in items if fold_map[it["case_id"]] == fold]

    bs, grad_accum = get_batch_config(arch)
    amp_dtype = get_amp_dtype(device)
    use_scaler = (amp_dtype == torch.float16)

    train_loader = DataLoader(
        FastBrainTumorDataset(train_items, cfg.cache_dir, cfg.patch_size, fg_prob=0.85),
        batch_size=bs, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=True, persistent_workers=(cfg.num_workers > 0), drop_last=True,
    )

    model = build_model(arch, cfg, deep_supervision=True).to(device)
    ckpt_path = cfg.ckpt_dir / f"{arch}_fold{fold}_best.pt"
    best_score = -1.0
    base_lr = cfg.lr
    warmup_ep = cfg.warmup_epochs
    val_int = cfg.val_interval

    if resume and ckpt_path.exists():
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        model.load_state_dict(sd, strict=False)
        best_score = float(raw.get("comp", -1.0)) if isinstance(raw, dict) else -1.0
        base_lr = cfg.lr * 0.5
        warmup_ep = 2
        val_int = 10
        print(f"Resumed {ckpt_path.name} (prev best Comp={best_score:.4f}) | LR={base_lr:.1e}", flush=True)

    ema = ModelEMA(model, decay=0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=cfg.weight_decay)

    def lr_lambda(ep: int):
        if ep < warmup_ep:
            return float(ep + 1) / float(max(1, warmup_ep))
        progress = (ep - warmup_ep) / max(1, cfg.epochs - warmup_ep)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = GradScaler("cuda", enabled=use_scaler)

    log_path = cfg.work_dir / f"train_log_{arch}_fold{fold}{'_ft' if resume else ''}.csv"
    logs = []
    t0 = time.time()
    tag = f"[{arch[:3].upper()}-F{fold}{'-FT' if resume else ''}]"

    print(f"\n=== TRAIN {arch.upper()} Fold {fold} ({'RESUME' if resume else 'FRESH'}) | {amp_dtype} | BS={bs}x{grad_accum} | Ep={cfg.epochs} ===", flush=True)
    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, lbls) in enumerate(train_loader, start=1):
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            with autocast("cuda", dtype=amp_dtype):
                out = model(imgs)
                loss = compute_loss(out, lbls) / grad_accum
            scaler.scale(loss).backward()
            total_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        ep_sec = time.time() - ep_t0
        elapsed_h = (time.time() - t0) / 3600.0
        cur_lr = optimizer.param_groups[0]["lr"]
        row = {"arch": arch, "fold": fold, "epoch": epoch, "loss": round(avg_loss, 4), "lr": round(cur_lr, 6), "ep_sec": round(ep_sec, 1), "hrs": round(elapsed_h, 3)}

        hit_budget = elapsed_h >= cfg.max_hours_per_fold
        should_val = (epoch >= 15 and epoch % val_int == 0) or (epoch == cfg.epochs) or hit_budget
        if should_val:
            eval_model = ema.ema.eval()
            metrics = []
            for it in val_items:
                cid = it["case_id"]
                img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
                gt = np.load(cfg.cache_dir / f"{cid}_lbl.npy")
                probs = predict_volume(eval_model, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="none")
                pred_seg = postprocess_probs(probs, cfg.min_wt_cc, cfg.min_tc_cc, cfg.min_et_vol)
                metrics.append(score_case(pred_seg, gt, compute_hd95=True))

            wt = float(np.mean([m["wt_dice"] for m in metrics]))
            tc = float(np.mean([m["tc_dice"] for m in metrics]))
            et = float(np.mean([m["et_dice"] for m in metrics]))
            mean_d = float(np.mean([m["mean_dice"] for m in metrics]))
            hd95 = float(np.mean([m["mean_hd95"] for m in metrics]))
            ls = float(np.mean([m["lesion_sens"] for m in metrics]))
            fp = float(np.mean([m["fp_score"] for m in metrics]))
            comp = float(np.mean([m["comp"] for m in metrics]))
            row.update({"wt": round(wt, 4), "tc": round(tc, 4), "et": round(et, 4), "mean": round(mean_d, 4), "hd95": round(hd95, 2), "ls": round(ls, 4), "fp": round(fp, 4), "comp": round(comp, 4)})
            print(f"{tag} Ep {epoch:03d} ({ep_sec:.0f}s) | Loss {avg_loss:.4f} | WT {wt:.4f} TC {tc:.4f} ET {et:.4f} Mean {mean_d:.4f} | HD95 {hd95:.1f} | LS {ls*10:.2f}/10 FP {fp*10:.2f}/10 | {elapsed_h:.2f}h", flush=True)

            if comp > best_score:
                best_score = comp
                torch.save({"arch": arch, "fold": fold, "state_dict": eval_model.state_dict(), "comp": comp, "mean_dice": mean_d, "hd95": hd95}, ckpt_path)
                print(f"  {tag} --> Saved best EMA checkpoint (Mean {mean_d:.4f} | HD95 {hd95:.1f} | Comp {comp:.4f})", flush=True)
        elif epoch % 5 == 0 or epoch == 1:
            print(f"{tag} Ep {epoch:03d} ({ep_sec:.0f}s) | Loss {avg_loss:.4f} | LR {cur_lr:.2e} | {elapsed_h:.2f}h", flush=True)

        logs.append(row)
        pd.DataFrame(logs).to_csv(log_path, index=False)

        if hit_budget:
            break

    del train_loader, model, ema, optimizer, scheduler, scaler
    torch.cuda.empty_cache()


def run_job_list(cfg: Config, jobs: list, device: torch.device):
    t_all = time.time()
    for spec in jobs:
        parts = spec.split(":")
        arch, fold = parts[0], int(parts[1])
        cfg.epochs = int(parts[2]) if len(parts) > 2 else cfg.epochs
        resume = (len(parts) > 3 and parts[3] == "resume")
        cfg.max_hours_per_fold = float(parts[4]) if len(parts) > 4 else cfg.max_hours_per_fold
        train_fold(cfg, arch, fold, device, resume=resume)
    print(f"All jobs finished in {(time.time() - t_all)/3600:.2f} hours.", flush=True)


def load_checkpoint(ckpt_path, cfg: Config, device: torch.device):
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        arch, sd = raw["arch"], raw["state_dict"]
    else:
        name = ckpt_path.name.lower()
        arch = "mednext" if "mednext" in name else ("resunet" if "resunet" in name else "segresnet")
        sd = raw
    m = build_model(arch, cfg, deep_supervision=False).to(device)
    m.load_state_dict(sd, strict=False)
    m.eval()
    return arch, m


def tune_oof(cfg: Config, folds: list, device: torch.device, tta_mode: str = "2x"):
    import gc

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)

    cached_cases = []
    arches_found = set()
    t0 = time.time()
    use_bbox_crop = True
    checked_equiv = False
    oof_tmp = cfg.work_dir / "oof_tmp"
    if oof_tmp.exists():
        shutil.rmtree(oof_tmp, ignore_errors=True)
    oof_tmp.mkdir(parents=True, exist_ok=True)

    default_pp = {
        "wt_thr": 0.55, "tc_thr": 0.55, "et_thr": 0.55,
        "min_wt_cc": 200, "min_tc_cc": 80, "min_et_vol": 100,
        "cc_conf_thr": 0.88, "et_conf_thr": 0.80,
    }
    total_bytes = 0
    for fold in folds:
        ckpts = sorted(cfg.ckpt_dir.glob(f"*_fold{fold}_best.pt"))
        if not ckpts:
            continue
        models_by_arch = {}
        for c in ckpts:
            arch, m = load_checkpoint(c, cfg, device)
            m.to("cpu")
            models_by_arch[arch] = m
            arches_found.add(arch)
        torch.cuda.empty_cache()

        val_items = [it for it in items if fold_map[it["case_id"]] == fold]
        print(f"Collecting OOF ({tta_mode} TTA) Fold {fold} ({len(val_items)} scans) | Arches: {sorted(models_by_arch)}", flush=True)
        for idx, it in enumerate(val_items, 1):
            cid = it["case_id"]
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            arch_probs = {}
            fg_mask = gt > 0
            for arch, m in models_by_arch.items():
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=tta_mode)
                m.to("cpu")
                pu8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
                arch_probs[arch] = pu8
                fg_mask |= (pu8.max(axis=0) >= 26)  # ~0.10 prob, well below candidate thresholds >= 0.45
                del p
            del img_np

            if not checked_equiv and use_bbox_crop and (gt > 0).any():
                checked_equiv = True
                coords = np.argwhere(fg_mask)
                pad = 4
                z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
                z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, gt.shape)
                avg_full = np.mean([a.astype(np.float32) / 255.0 for a in arch_probs.values()], axis=0)
                avg_crop = avg_full[:, z0:z1, y0:y1, x0:x1]
                gt_crop = gt[z0:z1, y0:y1, x0:x1]
                s_full = score_case(postprocess_probs(avg_full, **default_pp), gt, compute_hd95=True)["comp"]
                s_crop = score_case(postprocess_probs(avg_crop, **default_pp), gt_crop, compute_hd95=True)["comp"]
                s_full_z = score_case(np.zeros_like(gt), gt, compute_hd95=True)["comp"]
                s_crop_z = score_case(np.zeros_like(gt_crop), gt_crop, compute_hd95=True)["comp"]
                del avg_full, avg_crop, gt_crop
                if abs(s_full - s_crop) > 1e-4 or abs(s_full_z - s_crop_z) > 1e-4:
                    print(f"[TUNE] BBox mismatch ({s_full:.4f}/{s_crop:.4f}, empty={s_full_z:.4f}/{s_crop_z:.4f}); using disk cache.", flush=True)
                    use_bbox_crop = False
                else:
                    print(f"[TUNE] BBox crop verified exact ({s_full:.4f} == {s_crop:.4f})", flush=True)

            if use_bbox_crop:
                if fg_mask.any():
                    coords = np.argwhere(fg_mask)
                    pad = 4
                    z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
                    z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, gt.shape)
                    ap_store = {a: np.ascontiguousarray(v[:, z0:z1, y0:y1, x0:x1]) for a, v in arch_probs.items()}
                    gt_store = np.ascontiguousarray(gt[z0:z1, y0:y1, x0:x1])
                else:
                    ap_store = {a: np.zeros((3, 2, 2, 2), dtype=np.uint8) for a in arch_probs}
                    gt_store = np.zeros((2, 2, 2), dtype=np.uint8)
                total_bytes += sum(v.nbytes for v in ap_store.values()) + gt_store.nbytes
                cached_cases.append((ap_store, gt_store))
            else:
                case_dir = oof_tmp / cid
                case_dir.mkdir(exist_ok=True)
                paths = {}
                for a, v in arch_probs.items():
                    fp = case_dir / f"{a}.npy"
                    np.save(fp, v)
                    paths[a] = fp
                gt_fp = case_dir / "gt.npy"
                np.save(gt_fp, gt)
                cached_cases.append((paths, gt_fp))

            del arch_probs, gt, fg_mask
            if idx % 20 == 0:
                gc.collect()
                print(f"  Fold {fold}: {idx}/{len(val_items)} | cached RAM {total_bytes/1e6:.0f} MB", flush=True)

        del models_by_arch
        gc.collect()
        torch.cuda.empty_cache()

    print(f"OOF cache ready: {len(cached_cases)} scans | bbox_ram={use_bbox_crop} | RAM {total_bytes/1e6:.0f} MB | {(time.time()-t0)/60:.1f}m", flush=True)
    assert len(cached_cases) > 0, "No matching fold checkpoints found for OOF tuning!"
    arches = sorted(arches_found)
    best_weights = {a: 1.0 for a in arches}
    best_pp = dict(default_pp)

    def _iter_cases():
        if use_bbox_crop:
            yield from cached_cases
        else:
            for paths, gt_fp in cached_cases:
                yield {a: np.load(fp) for a, fp in paths.items()}, np.load(gt_fp)

    def eval_cfg(weights, pp, compute_hd95=False):
        if sum(weights.values()) <= 0:
            return -1.0
        scores = []
        for arch_probs, gt in _iter_cases():
            num, den = None, 0.0
            for a, p_u8 in arch_probs.items():
                w = weights.get(a, 1.0)
                if w <= 0:
                    continue
                pf = p_u8.astype(np.float32) * (w / 255.0)
                num = pf if num is None else num + pf
                den += w
            if num is None or den <= 0:
                return -1.0
            seg = postprocess_probs(num / den, **pp)
            scores.append(score_case(seg, gt, compute_hd95=compute_hd95)["comp"])
        return float(np.mean(scores))

    best_s = eval_cfg(best_weights, best_pp, compute_hd95=False)
    if len(arches) > 1:
        for _r in range(2):
            for a in arches:
                for cand_w in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    if cand_w == best_weights[a]:
                        continue
                    w_try = dict(best_weights, **{a: cand_w})
                    s = eval_cfg(w_try, best_pp, compute_hd95=False)
                    if s > best_s:
                        best_s, best_weights = s, w_try

    fast_space = [
        ("wt_thr", [0.45, 0.50, 0.55, 0.60, 0.65]),
        ("tc_thr", [0.45, 0.50, 0.55, 0.60, 0.65]),
        ("et_thr", [0.45, 0.50, 0.55, 0.60, 0.65]),
        ("min_wt_cc", [120, 180, 240]),
        ("cc_conf_thr", [0.82, 0.88, 0.94]),
        ("min_tc_cc", [40, 80, 120]),
        ("min_et_vol", [60, 100, 150]),
        ("et_conf_thr", [0.75, 0.82, 0.88]),
    ]
    for key, vals in fast_space:
        for v in vals:
            if v == best_pp[key]:
                continue
            pp_try = dict(best_pp, **{key: v})
            s = eval_cfg(best_weights, pp_try, compute_hd95=False)
            if s > best_s:
                best_s, best_pp = s, pp_try

    best_s = eval_cfg(best_weights, best_pp, compute_hd95=True)
    if len(arches) > 1:
        for a in arches:
            for cand_w in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                if cand_w == best_weights[a]:
                    continue
                w_try = dict(best_weights, **{a: cand_w})
                s = eval_cfg(w_try, best_pp, compute_hd95=True)
                if s > best_s:
                    best_s, best_weights = s, w_try

    hd_space = [
        ("wt_thr", [0.50, 0.55, 0.60, 0.65]),
        ("tc_thr", [0.50, 0.55, 0.60]),
        ("et_thr", [0.50, 0.55, 0.60]),
        ("min_wt_cc", [150, 200, 260]),
    ]
    for key, vals in hd_space:
        for v in vals:
            if v == best_pp[key]:
                continue
            pp_try = dict(best_pp, **{key: v})
            s = eval_cfg(best_weights, pp_try, compute_hd95=True)
            if s > best_s:
                best_s, best_pp = s, pp_try

    shutil.rmtree(oof_tmp, ignore_errors=True)
    payload = {"arch_weights": best_weights, "pp": best_pp, "oof_comp": round(best_s, 4), "oof_cases": len(cached_cases)}
    (cfg.work_dir / "best_pp.json").write_text(json.dumps(payload, indent=2))
    print(f"Best OOF Config ({len(cached_cases)} scans | Comp {best_s:.4f} | {(time.time() - t0)/60:.1f}m): {json.dumps(payload)}", flush=True)


def run_inference(cfg: Config, device: torch.device, tta_mode: str = "8x"):
    import gc

    ckpts = sorted(cfg.ckpt_dir.glob("*_fold*_best.pt"))
    assert len(ckpts) > 0, f"No checkpoints found in {cfg.ckpt_dir}"
    shutil.rmtree(cfg.pred_dir, ignore_errors=True)
    cfg.pred_dir.mkdir(parents=True, exist_ok=True)

    pp_path = cfg.work_dir / "best_pp.json"
    if pp_path.exists():
        saved = json.loads(pp_path.read_text())
        arch_weights = saved.get("arch_weights", {})
        pp_kwargs = saved.get("pp", saved)
    else:
        arch_weights = {}
        pp_kwargs = {"min_wt_cc": cfg.min_wt_cc, "min_tc_cc": cfg.min_tc_cc, "min_et_vol": cfg.min_et_vol}

    # Keep only active models (weight > 0) and park them on CPU; stream 1 model to GPU at a time
    loaded = []
    for c in ckpts:
        arch, m = load_checkpoint(c, cfg, device)
        if arch_weights.get(arch, 1.0) > 0:
            m.to("cpu")
            loaded.append((arch, m))
        else:
            del m
    torch.cuda.empty_cache()

    arch_counts = {}
    for arch, _ in loaded:
        arch_counts[arch] = arch_counts.get(arch, 0) + 1
    model_weights = [arch_weights.get(arch, 1.0) / arch_counts[arch] for arch, _ in loaded]
    total_w = sum(model_weights)

    test_ids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    test_root = cfg.data_root / "test_inputs"
    print(f"Predicting {len(test_ids)} scans | {len(loaded)} active models (1-at-a-time VRAM safe) | {tta_mode} TTA | Weights: {arch_weights}", flush=True)
    t0 = time.time()

    for i, cid in enumerate(test_ids, start=1):
        fdict = find_case_files(test_root / cid, require_seg=False)
        ref_nii = nib.load(fdict["t1c"])
        img_np = load_modalities(fdict)

        prob_sum = None
        for (_, m), w in zip(loaded, model_weights):
            m.to(device)
            p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=tta_mode) * w
            m.to("cpu")
            prob_sum = p if prob_sum is None else prob_sum + p
            del p

        pred_seg = postprocess_probs(prob_sum / total_w, **pp_kwargs)
        nib.save(nib.Nifti1Image(pred_seg, ref_nii.affine, ref_nii.header), str(cfg.pred_dir / f"{cid}.nii.gz"))
        del img_np, prob_sum, pred_seg, ref_nii
        if i % 15 == 0 or i == len(test_ids):
            gc.collect()
            print(f"  {i}/{len(test_ids)} done ({time.time() - t0:.0f}s)", flush=True)

    del loaded
    gc.collect()
    torch.cuda.empty_cache()

    sub_path = cfg.work_dir / "submission.csv"
    cmd = [sys.executable, str(cfg.encode_script), str(cfg.pred_dir), str(cfg.data_root / "test_case_ids.csv"), str(sub_path)]
    subprocess.run(cmd, check=True)
    sub = pd.read_csv(sub_path)
    assert len(sub) == len(test_ids) and sub.isna().sum().sum() == 0, "Invalid submission.csv!"
    shutil.rmtree(cfg.pred_dir, ignore_errors=True)
    print(f"submission.csv ready! Rows: {len(sub)} | Nulls: 0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "train", "jobs", "tune", "infer"], required=True)
    parser.add_argument("--arch", choices=["segresnet", "resunet", "mednext"], default="segresnet")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--jobs", type=str, nargs="+", default=[])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tta", choices=["none", "2x", "4x", "8x"], default="8x")
    args = parser.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "sanity":
        run_sanity_check(cfg, args.arch, device)
    elif args.mode == "train":
        for f in args.folds:
            train_fold(cfg, args.arch, f, device, resume=args.resume)
    elif args.mode == "jobs":
        run_job_list(cfg, args.jobs, device)
    elif args.mode == "tune":
        tune_oof(cfg, args.folds, device, tta_mode=args.tta)
    elif args.mode == "infer":
        run_inference(cfg, device, tta_mode=args.tta)
