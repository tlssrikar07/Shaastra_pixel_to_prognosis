import copy
import json
import shutil
import sys
import time
import torch
from torch.amp import autocast

from config import Config
from losses_metrics import compute_loss
from run import build_model, get_amp_dtype, run_inference, train_fold, tune_oof


def probe_mednext_vram(cfg: Config, device: torch.device) -> int:
    amp_dtype = get_amp_dtype(device)
    torch.cuda.empty_cache()

    print("[PROBE] Checking MedNeXt3D training VRAM (BS=1 + EMA + AdamW)...", flush=True)
    model = build_model("mednext", cfg, deep_supervision=True).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x = torch.randn((1, cfg.in_channels, *cfg.patch_size), device=device)
    y = torch.zeros((1, cfg.out_channels, *cfg.patch_size), device=device)
    y[:, :, 40:60, 40:60, 40:60] = 1.0

    torch.cuda.reset_peak_memory_stats(device)
    with autocast("cuda", dtype=amp_dtype):
        out = model(x)
        loss = compute_loss(out, y)
    loss.backward()
    opt.step()
    train_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[PROBE] Train peak VRAM (BS=1 + EMA + AdamW): {train_gb:.2f} GB / 8.0 GB", flush=True)
    del model, ema, opt, x, y, out, loss
    torch.cuda.empty_cache()

    chosen_sw = 1
    for cand_sw in (4, 2, 1):
        try:
            m = build_model("mednext", cfg, deep_supervision=False).to(device).eval()
            x = torch.randn((cand_sw, cfg.in_channels, *cfg.patch_size), device=device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), autocast("cuda", dtype=amp_dtype):
                out = m(x)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            del m, x, out
            torch.cuda.empty_cache()
            print(f"[PROBE] sw_batch_size={cand_sw} -> Peak VRAM {peak_gb:.2f} GB", flush=True)
            if peak_gb < 5.8:
                chosen_sw = cand_sw
                break
        except RuntimeError as e:
            torch.cuda.empty_cache()
            if "out of memory" in str(e).lower():
                print(f"[PROBE] sw_batch_size={cand_sw} OOM, trying smaller...", flush=True)
                continue
            raise
    return chosen_sw


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    t_start = time.time()
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU not detected!"

    cache_count = len(list(cfg.cache_dir.glob("*_img.npy")))
    print(f"[STAGE 2 | phase={phase}] Cache check: {cache_count} *_img.npy files", flush=True)
    assert cache_count >= 400, f"Cache missing or unmounted ({cache_count} files)!"

    cfg.sw_batch_size = probe_mednext_vram(cfg, device)
    print(f"[STAGE 2] Using sw_batch_size={cfg.sw_batch_size}", flush=True)

    cfg.epochs = 75
    cfg.max_hours_per_fold = 4.5

    if phase in ("core", "all"):
        for fold in (0, 1, 2):
            ckpt = cfg.ckpt_dir / f"mednext_fold{fold}_best.pt"
            if ckpt.exists():
                print(f"[STAGE 2] Skipping mednext fold {fold}: {ckpt.name} already exists.", flush=True)
                continue
            train_fold(cfg, "mednext", fold, device, resume=False)

        print("\n[STAGE 2] OOF tune on folds [0, 1, 2] (2x TTA)...", flush=True)
        tune_oof(cfg, [0, 1, 2], device, tta_mode="2x")
        if (cfg.work_dir / "best_pp.json").exists():
            shutil.copy2(cfg.work_dir / "best_pp.json", cfg.work_dir / "best_pp_stage2.json")

        print("\n[STAGE 2] Running 8x TTA test inference...", flush=True)
        run_inference(cfg, device, tta_mode="8x")
        if (cfg.work_dir / "submission.csv").exists():
            shutil.copy2(cfg.work_dir / "submission.csv", cfg.work_dir / "submission_stage2.csv")
            print("[STAGE 2] Saved submission_stage2.csv", flush=True)

        print(f"[STAGE 2] Core finished in {(time.time() - t_start)/3600:.2f}h.", flush=True)

    if phase in ("bonus", "all"):
        for fold in (3, 4):
            ckpt = cfg.ckpt_dir / f"mednext_fold{fold}_best.pt"
            if ckpt.exists():
                print(f"[BONUS] Skipping mednext fold {fold}: already exists.", flush=True)
                continue
            print(f"\n[BONUS] Training MedNeXt3D Fold {fold} (fresh, 75 ep)...", flush=True)
            train_fold(cfg, "mednext", fold, device, resume=False)

        # If MedNeXt contributed to Stage 2, run final 8x TTA with all 5 MedNeXt + 5 ResUNet folds
        pp2 = cfg.work_dir / "best_pp_stage2.json"
        if pp2.exists():
            w2 = json.loads(pp2.read_text()).get("arch_weights", {})
            if w2.get("mednext", 0.0) > 0:
                shutil.copy2(pp2, cfg.work_dir / "best_pp.json")
                print("\n[STAGE 3] Running final 5-fold MedNeXt + 5-fold ResUNet 8x TTA inference...", flush=True)
                run_inference(cfg, device, tta_mode="8x")
                if (cfg.work_dir / "submission.csv").exists():
                    shutil.copy2(cfg.work_dir / "submission.csv", cfg.work_dir / "submission_stage3_5fold.csv")
                    print("[STAGE 3] Saved submission_stage3_5fold.csv", flush=True)

        print(f"[BONUS/STAGE 3 DONE] Elapsed: {(time.time() - t_start)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
