import time
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from config import Config
from finals_pipeline import apply_lock_pp, build_ft15m_plan, safe_find_case_files, safe_load_modalities
from run import load_checkpoint, predict_volume


def dice_bin(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    return 1.0 if (sa == 0 and sb == 0) else (0.0 if (sa == 0 or sb == 0) else float(2.0 * np.logical_and(a, b).sum() / (sa + sb)))


def norm_gauss3d(vol: np.ndarray, sigma: float) -> np.ndarray:
    m = (vol > 0).astype(np.float32)
    vc = np.where(vol > 0, vol, 0.0).astype(np.float32)
    num = gaussian_filter(vc, sigma=sigma)
    den = gaussian_filter(m, sigma=sigma)
    out = np.zeros_like(vc)
    ok = m > 0
    out[ok] = num[ok] / np.maximum(den[ok], 1e-6)
    return out


def zscore(vol: np.ndarray) -> np.ndarray:
    v = np.where(np.isfinite(vol), vol, 0.0).astype(np.float32)
    pos = v > 0
    if pos.any():
        pv = v[pos]
        v[pos] = (pv - float(pv.mean())) / (float(pv.std()) + 1e-8)
        v[~pos] = 0.0
    return v


def main():
    t0 = time.time()
    cfg = Config()
    tmp = Path("/mnt/win_data/p2p_dryrun_tmp")
    ref = nib.load(str(tmp / "run_out/preds/DRY-00_CLEAN.nii.gz")).get_fdata()
    ref_wt, ref_tc, ref_et = ref > 0, (ref == 1) | (ref == 3), ref == 3

    fd_raw = safe_find_case_files(tmp / "inputs/DRY-06_NOISY_T1C")
    fd_rep = safe_find_case_files(tmp / "run_out/repaired/DRY-06_NOISY_T1C")
    raw_img, _ = safe_load_modalities(fd_raw, cid="DRY-06_RAW")
    rep_img, _ = safe_load_modalities(fd_rep, cid="DRY-06_REP")
    t1c_raw_vol = nib.load(fd_raw["t1c"]).get_fdata(dtype=np.float32)

    g10 = raw_img.copy(); g10[1] = zscore(norm_gauss3d(t1c_raw_vol, 1.0))
    g15 = raw_img.copy(); g15[1] = zscore(norm_gauss3d(t1c_raw_vol, 1.5))
    z_t1c = raw_img.copy(); z_t1c[1] = 0.0
    c_t1n = raw_img.copy(); c_t1n[1] = raw_img[0]

    variants = [
        ("repaired_bilat3d", rep_img),
        ("raw_noisy", raw_img),
        ("gauss_s1.0", g10),
        ("gauss_s1.5", g15),
        ("zero_t1c", z_t1c),
        ("t1n_as_t1c", c_t1n),
    ]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    plan = build_ft15m_plan(cfg)
    weights = {"res5": 0.40, "mn5": 0.25, "seg5": 0.35}
    models = {}
    for arch, paths in plan.items():
        lst = []
        for p in paths:
            _, m = load_checkpoint(p, cfg, device)
            m.to("cpu")
            lst.append(m)
        models[arch] = lst
    torch.cuda.empty_cache()

    print(f"\n=== DRY-06_NOISY_T1C RESCUE BENCH (ref ET={int(ref_et.sum())} vox) ===", flush=True)
    for name, img_np in variants:
        tv = time.time()
        blend = None
        for arch in ("res5", "mn5", "seg5"):
            acc = None
            for m in models[arch]:
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="2x")
                m.to("cpu")
                acc = p if acc is None else (acc + p)
                del p
            amap = np.clip(acc * (1.0 / len(models[arch])), 0.0, 1.0) * weights[arch]
            blend = amap if blend is None else (blend + amap)
            del acc, amap
        seg, _ = apply_lock_pp(blend)
        dw = dice_bin(seg > 0, ref_wt)
        dt = dice_bin((seg == 1) | (seg == 3), ref_tc)
        de = dice_bin(seg == 3, ref_et)
        print(f"  {name:18s} | D_vs_clean={dw:.3f}/{dt:.3f}/{de:.3f} | ET={int((seg==3).sum()):5d} vox | {time.time()-tv:.1f}s", flush=True)
        del blend, seg

    print(f"[DONE] {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
