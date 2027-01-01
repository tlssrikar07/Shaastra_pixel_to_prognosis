"""
Toggleable CPU MRI Artifact-Repair Toolkit (Ubuntu & Windows).
Works out of the box with numpy, pandas, nibabel, scipy.
Optional upgrade: if SimpleITK is installed, automatically uses full 3D rigid Mattes MI
registration and N4 bias-field correction.

Modes:
  --auto  Read forensics_report.csv and apply ONLY the repairs triggered per case.
  --ops   Explicit comma-separated ops: nan,swap,reorient,bg,register,bias,denoise,impute
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from scipy.ndimage import (
    affine_transform,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    label as cc_label,
    shift as nd_shift,
    zoom,
)
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forensics import MODALITIES, discover_cases, robust_z_1d

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False


def save_nifti(arr: np.ndarray, ref_img: nib.Nifti1Image, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(arr.astype(np.float32, copy=False), ref_img.affine, hdr), str(out_path))


def reorient_to_lps(img: nib.Nifti1Image) -> nib.Nifti1Image:
    cur_ax = "".join(nib.aff2axcodes(img.affine))
    if cur_ax == "LPS":
        return img
    cur_ornt = io_orientation(img.affine)
    tgt_ornt = axcodes2ornt(("L", "P", "S"))
    xfm = ornt_transform(cur_ornt, tgt_ornt)
    return img.as_reoriented(xfm)


def resample_to_ref(arr: np.ndarray, src_aff: np.ndarray, ref_img: nib.Nifti1Image) -> np.ndarray:
    ref_shape = ref_img.shape[:3]
    if arr.shape == ref_shape and np.max(np.abs(src_aff - ref_img.affine)) <= 1e-2:
        return arr
    # Maps voxel coords in ref space -> voxel coords in src space
    mat = np.linalg.inv(src_aff) @ ref_img.affine
    return affine_transform(
        arr, matrix=mat[:3, :3], offset=mat[:3, 3],
        output_shape=ref_shape, order=1, mode="constant", cval=0.0,
    ).astype(np.float32)


def estimate_immerkaer_sigma(arr: np.ndarray, brain: np.ndarray) -> float:
    sub_a = arr[:, :, 1::2]
    sub_b = brain[:, :, 1::2]
    er = binary_erosion(sub_b, structure=np.ones((3, 3, 1), dtype=bool), iterations=1)
    if er[1:-1, 1:-1, :].sum() < 300:
        return 0.0
    resp = (
        sub_a[:-2, :-2, :] - 2.0 * sub_a[:-2, 1:-1, :] + sub_a[:-2, 2:, :]
        - 2.0 * sub_a[1:-1, :-2, :] + 4.0 * sub_a[1:-1, 1:-1, :] - 2.0 * sub_a[1:-1, 2:, :]
        + sub_a[2:, :-2, :] - 2.0 * sub_a[2:, 1:-1, :] + sub_a[2:, 2:, :]
    )
    rv = resp[er[1:-1, 1:-1, :]]
    mad = float(np.median(np.abs(rv - np.median(rv))))
    return mad / (0.6745 * 6.0)


def clean_background_noise(arr: np.ndarray) -> Tuple[np.ndarray, bool]:
    # Triggers only if the outer 3-voxel shell has significant non-zero background scatter
    shell = np.concatenate([
        arr[:3, :, :].ravel(), arr[-3:, :, :].ravel(),
        arr[:, :3, :].ravel(), arr[:, -3:, :].ravel(),
        arr[:, :, :3].ravel(), arr[:, :, -3:].ravel(),
    ])
    if (np.abs(shell) > 1e-4).mean() <= 0.05:
        return arr, False
    bg_hi = float(np.percentile(np.abs(shell), 99.5))
    thr = max(bg_hi * 1.05, 1e-4)
    fg = arr > thr
    # Connected component labeling on 2x downsampled mask for speed
    fg_ds = fg[::2, ::2, ::2]
    lbl, n = cc_label(fg_ds)
    if n == 0:
        return arr, False
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    # Fill interior holes (ventricles/dark CSF) unconditionally, and only allow
    # the 1-voxel outer dilation ring where intensity exceeds background noise.
    keep_int_ds = binary_fill_holes(lbl == int(np.argmax(counts)))
    keep_rim_ds = binary_dilation(keep_int_ds, iterations=1)
    scale = (
        arr.shape[0] / keep_int_ds.shape[0],
        arr.shape[1] / keep_int_ds.shape[1],
        arr.shape[2] / keep_int_ds.shape[2],
    )
    def up(mask_ds):
        m = zoom(mask_ds.astype(np.uint8), scale, order=0)[:arr.shape[0], :arr.shape[1], :arr.shape[2]] > 0
        if m.shape != arr.shape:
            pad = tuple((0, max(0, arr.shape[i] - m.shape[i])) for i in range(3))
            m = np.pad(m, pad, mode="constant")
        return m
    keep_int = up(keep_int_ds)
    keep_rim = up(keep_rim_ds)
    keep = keep_int | (keep_rim & fg)
    out = arr.copy()
    out[~keep] = 0.0
    return out, True


def solve_4mod_permutation(vols: Dict[str, np.ndarray], margin: float = 1.5) -> Tuple[Dict[str, str], float, str]:
    """
    Solves the 24-permutation assignment of 4 loaded volumes -> (t1n, t1c, t2w, flair)
    using anti-symmetric MRI physics: CSF brightness, T1 pair correlation, and T1c upper tail.
    Returns (new_to_old_map, score_gain, note).
    """
    if not all(m in vols for m in MODALITIES):
        return {m: m for m in vols}, 0.0, "skip_lt4_mods"
    shapes = {vols[m].shape for m in MODALITIES}
    if len(shapes) > 1:
        return {m: m for m in MODALITIES}, 0.0, "skip_shape_mismatch"

    ds = {m: vols[m][::4, ::4, ::4].astype(np.float32, copy=False) for m in MODALITIES}
    b_all = np.ones_like(ds["t1n"], dtype=bool)
    for m in MODALITIES:
        b_all &= ds[m] > 1e-4
    if b_all.sum() < 150:
        return {m: m for m in MODALITIES}, 0.0, "skip_small_overlap"

    rz = {}
    exc = {}
    csf_masks = {}
    for m in MODALITIES:
        vals = ds[m][b_all]
        z = robust_z_1d(vals)
        rz[m] = z
        exc[m] = float(np.percentile(z, 99.7) - np.percentile(z, 90.0))
        csf_masks[m] = z <= np.percentile(z, 8.0)

    rho = {}
    for m1 in MODALITIES:
        for m2 in MODALITIES:
            if m1 == m2:
                rho[(m1, m2)] = 1.0
            else:
                r = spearmanr(rz[m1], rz[m2]).statistic
                rho[(m1, m2)] = float(r) if np.isfinite(r) else 0.0

    def score_perm(perm: Tuple[str, str, str, str]) -> float:
        a, b, c, d = perm  # (t1n, t1c, t2w, flair)
        cm = csf_masks[a]
        if cm.sum() < 20:
            return -1e9
        csf_a, csf_b, csf_c, csf_d = (float(rz[x][cm].mean()) for x in (a, b, c, d))
        s_t2_fl = csf_c - csf_d
        s_t2_t1c = csf_c - csf_b
        s_t2_t1n = csf_c - csf_a
        s_t1_pair = 2.0 * rho[(a, b)] - 1.0 * rho[(a, c)]
        diff = rz[b] - rz[a]
        asym = float(np.percentile(diff, 99.7) + np.percentile(diff, 0.3))
        s_enh = 0.25 * float(np.clip(asym, -8.0, 8.0)) + 0.25 * float(np.clip(exc[b] - exc[a], -8.0, 8.0))
        return 1.5 * s_t2_fl + 1.0 * s_t2_t1c + 0.5 * s_t2_t1n + 1.5 * s_t1_pair + s_enh

    id_perm = MODALITIES
    id_score = score_perm(id_perm)
    best_perm = id_perm
    best_score = id_score
    for perm in itertools.permutations(MODALITIES):
        sc = score_perm(perm)
        if sc > best_score:
            best_score = sc
            best_perm = perm

    gain = best_score - id_score
    if best_perm != id_perm and gain > margin:
        mapping = {role: src for role, src in zip(MODALITIES, best_perm)}
        moves = [f"{role}<-{src}" for role, src in mapping.items() if role != src]
        return mapping, float(gain), f"swapped({','.join(moves)},gain={gain:.2f})"
    return {m: m for m in MODALITIES}, float(gain), f"kept_identity(gain={gain:.2f})"


def mask_dice_fast(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    denom = int(a.sum()) + int(b.sum())
    return (2.0 * inter / denom) if denom > 0 else 0.0


def register_to_ref(
    mov: np.ndarray, ref: np.ndarray, ref_img: nib.Nifti1Image, backend: str = "auto"
) -> Tuple[np.ndarray, str]:
    use_sitk = HAS_SITK and backend in ("auto", "sitk")
    bm_r = ref[::2, ::2, ::2] > 1e-4
    bm_m = mov[::2, ::2, ::2] > 1e-4
    if bm_r.shape != bm_m.shape or bm_r.sum() < 100 or bm_m.sum() < 100:
        return mov, "reg_skip_empty"
    init_dice = mask_dice_fast(bm_r, bm_m)
    if init_dice >= 0.985:
        return mov, f"reg_skip_aligned(dice={init_dice:.3f})"

    if use_sitk:
        ref_s = sitk.GetImageFromArray(np.transpose(ref, (2, 1, 0)).astype(np.float32))
        mov_s = sitk.GetImageFromArray(np.transpose(mov, (2, 1, 0)).astype(np.float32))
        sp = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
        ref_s.SetSpacing(sp); mov_s.SetSpacing(sp)
        tx0 = sitk.CenteredTransformInitializer(
            ref_s, mov_s, sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.05)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-2, numberOfIterations=120)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        reg.SetInitialTransform(tx0, inPlace=False)
        tx = reg.Execute(ref_s, mov_s)
        res = sitk.Resample(mov_s, ref_s, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        out = np.transpose(sitk.GetArrayFromImage(res), (2, 1, 0)).astype(np.float32)
        return out, f"sitk_rigid_mi(init_dice={init_dice:.3f})"

    # Pure-SciPy fallback: brain-mask centroid + local integer shift search maximizing Dice
    com_r = np.array([np.mean(c) for c in np.where(bm_r)], dtype=np.float32)
    com_m = np.array([np.mean(c) for c in np.where(bm_m)], dtype=np.float32)
    s0 = np.rint(com_r - com_m).astype(int)
    best_s = s0.copy()
    best_d = mask_dice_fast(bm_r, nd_shift(bm_m.astype(np.uint8), s0, order=0, cval=0) > 0)
    # Coarse search on 2x downsampled mask (±2 -> ±4 mm around centroid)
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            for dz in (-2, -1, 0, 1, 2):
                cand = s0 + np.array([dx, dy, dz])
                d = mask_dice_fast(bm_r, nd_shift(bm_m.astype(np.uint8), cand, order=0, cval=0) > 0)
                if d > best_d:
                    best_d, best_s = d, cand

    # 1-voxel refinement on full resolution around 2 * best_s
    full_r = ref > 1e-4
    full_m = (mov > 1e-4).astype(np.uint8)
    s_full = (2 * best_s).astype(int)
    best_sf = s_full.copy()
    best_df = mask_dice_fast(full_r, nd_shift(full_m, s_full, order=0, cval=0) > 0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                cand = s_full + np.array([dx, dy, dz])
                d = mask_dice_fast(full_r, nd_shift(full_m, cand, order=0, cval=0) > 0)
                if d > best_df:
                    best_df, best_sf = d, cand

    out = nd_shift(mov, best_sf, order=1, mode="constant", cval=0.0).astype(np.float32)
    return out, f"scipy_shift({best_sf.tolist()},dice:{init_dice:.3f}->{best_df:.3f})"


def bias_field_correct(arr: np.ndarray, ref_img: nib.Nifti1Image, backend: str = "auto") -> Tuple[np.ndarray, str]:
    brain = arr > 1e-4
    if brain.sum() < 500:
        return arr, "bias_skip_empty"
    orig_med = float(np.median(arr[brain]))

    if HAS_SITK and backend in ("auto", "sitk"):
        img_s = sitk.GetImageFromArray(np.transpose(arr, (2, 1, 0)).astype(np.float32))
        msk_s = sitk.GetImageFromArray(np.transpose(brain, (2, 1, 0)).astype(np.uint8))
        sp = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
        img_s.SetSpacing(sp); msk_s.SetSpacing(sp)
        shr = sitk.Shrink(img_s, [2, 2, 2])
        shm = sitk.Shrink(msk_s, [2, 2, 2])
        corr = sitk.N4BiasFieldCorrectionImageFilter()
        corr.SetMaximumNumberOfIterations([40, 30, 20])
        corr.Execute(shr, shm)
        log_bf = corr.GetLogBiasFieldAsImage(img_s)
        out_s = img_s / sitk.Exp(log_bf)
        out = np.transpose(sitk.GetArrayFromImage(out_s), (2, 1, 0)).astype(np.float32)
        out[~brain] = 0.0
        new_med = float(np.median(out[brain]))
        if new_med > 1e-5:
            out[brain] *= orig_med / new_med
        return out, "sitk_n4"

    # Pure-SciPy fallback: normalized low-frequency Gaussian bias field on 2x downsampled brain
    v_ds = arr[::2, ::2, ::2].astype(np.float32, copy=False)
    m_ds = (v_ds > 1e-4).astype(np.float32)
    sigma_ds = 12.0  # ~24 mm physical smoothing kernel on 1 mm isotropic scans
    num = gaussian_filter(v_ds * m_ds, sigma=sigma_ds, mode="nearest")
    den = gaussian_filter(m_ds, sigma=sigma_ds, mode="nearest")
    field_ds = num / np.maximum(den, 1e-4)
    valid = m_ds > 0.5
    med_f = float(np.median(field_ds[valid]))
    field_ds = np.clip(field_ds / max(med_f, 1e-5), 0.35, 2.5)
    field_full = zoom(field_ds, (
        arr.shape[0] / field_ds.shape[0],
        arr.shape[1] / field_ds.shape[1],
        arr.shape[2] / field_ds.shape[2],
    ), order=1)[:arr.shape[0], :arr.shape[1], :arr.shape[2]]
    if field_full.shape != arr.shape:
        pad = tuple((0, max(0, arr.shape[i] - field_full.shape[i])) for i in range(3))
        field_full = np.pad(field_full, pad, mode="edge")
    out = arr.copy()
    out[brain] = arr[brain] / np.maximum(field_full[brain], 0.35)
    new_med = float(np.median(out[brain]))
    if new_med > 1e-5:
        out[brain] *= orig_med / new_med
    return out.astype(np.float32), "scipy_gauss_bias(sigma=24mm)"


def bilateral_3d_crop(arr: np.ndarray, sigma_r_mult: float = 2.0) -> Tuple[np.ndarray, str]:
    brain = arr > 1e-4
    if brain.sum() < 500:
        return arr, "denoise_skip_empty"
    sigma_n = estimate_immerkaer_sigma(arr, brain)
    if sigma_n <= 1e-4:
        return arr, "denoise_skip_clean"
    sigma_r = max(sigma_r_mult * sigma_n, 1e-4)
    inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r)

    xs, ys, zs = np.where(brain)
    pad = 2
    sl = (
        slice(max(0, int(xs.min()) - pad), min(arr.shape[0], int(xs.max()) + 1 + pad)),
        slice(max(0, int(ys.min()) - pad), min(arr.shape[1], int(ys.max()) + 1 + pad)),
        slice(max(0, int(zs.min()) - pad), min(arr.shape[2], int(zs.max()) + 1 + pad)),
    )
    c = arr[sl].astype(np.float32, copy=False)
    m = brain[sl]
    # 6-neighbor padded fast vectorized 3D bilateral filter (preserves thin tumor edges)
    cp = np.pad(c, 1, mode="constant", constant_values=0.0)
    mp = np.pad(m, 1, mode="constant", constant_values=False)
    w_sum = np.ones_like(c, dtype=np.float32)
    v_sum = c.copy()
    offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    H, W, D = c.shape
    for dx, dy, dz in offsets:
        nb = cp[1+dx:1+dx+H, 1+dy:1+dy+W, 1+dz:1+dz+D]
        nm = mp[1+dx:1+dx+H, 1+dy:1+dy+W, 1+dz:1+dz+D]
        diff = nb - c
        w = np.exp(-0.5 - (diff * diff) * inv_2sr2) * nm.astype(np.float32)
        w_sum += w
        v_sum += w * nb
    out = arr.copy()
    out[sl] = np.where(m, v_sum / w_sum, 0.0)
    return out.astype(np.float32), f"bilateral3d(sigma_n={sigma_n:.1f},sr={sigma_r:.1f})"


def ops_from_flags(flag_str: str) -> Dict[str, object]:
    """Parses forensics_report.csv flags into per-op toggles & target modalities."""
    parts = [x for x in str(flag_str).split("|") if x and x != "nan"]
    ops = {"swap": False, "reorient": False, "bg": set(), "register": False, "bias": set(), "denoise": set(), "impute": False}
    for tok in parts:
        if "POSSIBLE_SWAP" in tok or "LOW_T1_ALIGNMENT" in tok:
            ops["swap"] = True
        elif any(k in tok for k in ("ORIENTATION_MISMATCH", "SHAPE_MISMATCH", "ANISOTROPIC_HDR", "NON_STD_SHAPE", "NON_STD_ORIENT")):
            ops["reorient"] = True
        elif "UNSKULL_OR_BG_NOISE" in tok:
            mod = tok.split(":", 1)[1] if ":" in tok else "all"
            ops["bg"].add(mod)
        elif "MISALIGNED_BRAIN_MASK" in tok or "AFFINE_MISMATCH" in tok:
            ops["register"] = True
        elif "STRONG_BIAS_FIELD" in tok:
            mod = tok.split(":", 1)[1].split("(")[0] if ":" in tok else "all"
            ops["bias"].add(mod)
        elif "LOW_SNR" in tok:
            # Disabled in --auto: FT15m handles raw noise natively (0.990/0.991/0.973 vs bilateral3d 0.897/0.367/0.285)
            pass
        elif "MISSING_MODALITY" in tok or "ALL_ZERO_OR_FLAT" in tok:
            ops["impute"] = True
    return ops


def main():
    parser = argparse.ArgumentParser(description="Toggleable CPU MRI Artifact-Repair Toolkit.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--auto", action="store_true", help="Apply only fixes flagged in --forensics-csv.")
    parser.add_argument("--forensics-csv", type=Path, default=None)
    parser.add_argument("--ops", type=str, default="", help="Manual comma-sep ops: nan,swap,reorient,bg,register,bias,denoise,impute")
    parser.add_argument("--backend", choices=("auto", "scipy", "sitk"), default="auto")
    parser.add_argument("--swap-margin", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.auto and not args.ops:
        raise ValueError("Specify either --auto (with --forensics-csv) or --ops ...")
    if args.auto and (args.forensics_csv is None or not args.forensics_csv.is_file()):
        raise FileNotFoundError(f"--forensics-csv missing: {args.forensics_csv}")

    manual_ops = {x.strip().lower() for x in args.ops.split(",") if x.strip()}
    flags_map = {}
    if args.auto:
        df_f = pd.read_csv(args.forensics_csv)
        flags_map = {str(r["case_id"]): str(r["flags"]) for _, r in df_f.iterrows()}

    cases_map = discover_cases(args.input_dir)
    print(f"[REPAIR] Found {len(cases_map)} cases | SimpleITK={HAS_SITK} (backend={args.backend}) | dry_run={args.dry_run}")

    manifest = {}
    for idx, (cid, mod_paths) in enumerate(sorted(cases_map.items()), 1):
        actions: List[str] = []
        needs_triage = False

        if args.auto:
            toggles = ops_from_flags(flags_map.get(cid, ""))
        else:
            toggles = {
                "swap": "swap" in manual_ops,
                "reorient": "reorient" in manual_ops,
                "bg": {"all"} if "bg" in manual_ops else set(),
                "register": "register" in manual_ops,
                "bias": {"all"} if "bias" in manual_ops else set(),
                "denoise": {"all"} if "denoise" in manual_ops else set(),
                "impute": "impute" in manual_ops,
            }

        imgs: Dict[str, nib.Nifti1Image] = {}
        vols: Dict[str, np.ndarray] = {}
        for m, p in mod_paths.items():
            img = nib.load(str(p))
            arr = np.asarray(img.dataobj, dtype=np.float32)
            if np.isnan(arr).any() or np.isinf(arr).any():
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                actions.append(f"nan_clean:{m}")
            imgs[m] = img
            vols[m] = arr

        # 1. Reorient to LPS & resample to ref grid (t1c preferred)
        ref_m = "t1c" if "t1c" in imgs else next(iter(imgs.keys()))
        if toggles["reorient"]:
            lps_imgs = {m: reorient_to_lps(im) for m, im in imgs.items()}
            ref_img = lps_imgs[ref_m]
            for m in list(vols.keys()):
                src_ax = "".join(nib.aff2axcodes(imgs[m].affine))
                if src_ax != "LPS":
                    vols[m] = np.asarray(lps_imgs[m].dataobj, dtype=np.float32)
                    imgs[m] = lps_imgs[m]
                    actions.append(f"reorient:{m}({src_ax}->LPS)")
                if m != ref_m:
                    new_v = resample_to_ref(vols[m], imgs[m].affine, ref_img)
                    if new_v.shape != vols[m].shape or not np.allclose(imgs[m].affine, ref_img.affine, atol=1e-2):
                        vols[m] = new_v
                        imgs[m] = nib.Nifti1Image(new_v, ref_img.affine, ref_img.header)
                        actions.append(f"resample:{m}->ref({ref_m})")
        else:
            ref_img = imgs[ref_m]

        # 2. Physics-based 4-modality un-swapping
        if toggles["swap"]:
            perm_map, gain, note = solve_4mod_permutation(vols, margin=args.swap_margin)
            if perm_map != {m: m for m in vols}:
                new_vols = {role: vols[src] for role, src in perm_map.items()}
                new_imgs = {role: imgs[src] for role, src in perm_map.items()}
                vols, imgs = new_vols, new_imgs
                actions.append(note)
                ref_m = "t1c" if "t1c" in imgs else ref_m
                ref_img = imgs[ref_m]
            elif "swapped" in note:
                actions.append(note)

        # 3. Background scatter cleaning (must precede registration)
        if toggles["bg"]:
            for m in list(vols.keys()):
                if "all" in toggles["bg"] or m in toggles["bg"]:
                    cleaned, did = clean_background_noise(vols[m])
                    if did:
                        vols[m] = cleaned
                        actions.append(f"bg_clean:{m}")

        # 4. Cross-modality alignment (majority-consensus reference modality!)
        if toggles["register"]:
            avail = list(vols.keys())
            if len(avail) >= 3:
                ds_m = {k: vols[k][::2, ::2, ::2] > 1e-4 for k in avail}
                pref = {"t1c": 3, "t1n": 2, "t2w": 1, "flair": 0}
                def cons_score(k):
                    tot = sum(
                        mask_dice_fast(ds_m[k], ds_m[j])
                        for j in avail if j != k and ds_m[k].shape == ds_m[j].shape
                    )
                    return (round(tot, 4), pref.get(k, -1))
                ref_m = max(avail, key=cons_score)
            else:
                ref_m = "t1c" if "t1c" in vols else avail[0]
            ref_img = imgs[ref_m]
            for m in list(vols.keys()):
                if m == ref_m:
                    continue
                reg_v, note = register_to_ref(vols[m], vols[ref_m], ref_img, backend=args.backend)
                if "skip" not in note:
                    vols[m] = reg_v
                    imgs[m] = nib.Nifti1Image(reg_v, ref_img.affine, ref_img.header)
                    actions.append(f"register:{m}->ref({ref_m}):{note}")

        # 5. Bias-field shading correction
        if toggles["bias"]:
            for m in list(vols.keys()):
                if "all" in toggles["bias"] or m in toggles["bias"]:
                    bc_v, note = bias_field_correct(vols[m], imgs[m], backend=args.backend)
                    if "skip" not in note:
                        vols[m] = bc_v
                        actions.append(f"bias:{m}:{note}")

        # 6. Edge-preserving 3D bilateral denoising
        if toggles["denoise"]:
            for m in list(vols.keys()):
                if "all" in toggles["denoise"] or m in toggles["denoise"]:
                    dn_v, note = bilateral_3d_crop(vols[m])
                    if "skip" not in note:
                        vols[m] = dn_v
                        actions.append(f"denoise:{m}:{note}")

        # 7. Honest missing-modality handling (zero-fill + triage flag — never hallucinate T1c!)
        missing = [m for m in MODALITIES if m not in vols]
        if missing:
            needs_triage = True
            if toggles["impute"]:
                ref_img = imgs[ref_m]
                for m in missing:
                    vols[m] = np.zeros(ref_img.shape[:3], dtype=np.float32)
                    imgs[m] = ref_img
                    actions.append(f"zero_fill_missing:{m}(NEEDS_TRIAGE)")
            else:
                actions.append(f"missing_left_absent:{','.join(missing)}(NEEDS_TRIAGE)")

        if not args.dry_run:
            case_out = args.out_dir / cid
            for m, arr in vols.items():
                save_nifti(arr, imgs[m], case_out / f"{cid}_{m}.nii.gz")

        manifest[cid] = {"actions": actions, "needs_triage": needs_triage}
        if idx % 20 == 0 or idx == len(cases_map):
            print(f"  processed {idx}/{len(cases_map)} cases...", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m_path = args.out_dir / "repair_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    n_changed = sum(1 for v in manifest.values() if v["actions"])
    n_tri = sum(1 for v in manifest.values() if v["needs_triage"])
    print(f"[REPAIR DONE] Modified {n_changed}/{len(manifest)} cases | needs_triage={n_tri} | manifest={m_path}")


if __name__ == "__main__":
    main()
