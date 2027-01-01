"""
60-Second MRI Forensics & Clinical Quality Auditor v2 (Pure CPU — Ubuntu & Windows).
Uses anti-symmetric MRI-physics swap tests, per-modality Z-sharpness checks,
smooth-interior SNR (avoids sulci/gyri false alarms), cross-modality alignment
(Mask Dice + NMI), and baseline drift flagging.

Requires: numpy, pandas, nibabel, scipy. Optional: matplotlib (for PNG grids).
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr

MODALITIES = ("t1n", "t1c", "t2w", "flair")
CASE_ID_RE = re.compile(r"(R2-\d+|BraTS[-_A-Za-z0-9]+)", re.IGNORECASE)
SKIP_KEYWORDS = ("seg", "mask", "label", "gt")

# Per-modality cutoffs calibrated on clean BraTS-style isotropic cohorts
Z_SHARP_INFO   = {"t1n": 0.35, "t1c": 0.35, "t2w": 0.30, "flair": 0.30}
Z_SHARP_LIMITS = {"t1n": 0.15, "t1c": 0.15, "t2w": 0.11, "flair": 0.11}
SNR_SMOOTH_LIMIT = 5.0
LR_DRIFT_LIMIT = 0.65
MASK_DICE_LIMIT = 0.96


def valid_nii_files(root: Path) -> List[Path]:
    files = []
    for p in root.rglob("*"):
        if not p.is_file() or p.name.startswith("._"):
            continue
        n = p.name.lower()
        if not (n.endswith(".nii") or n.endswith(".nii.gz")):
            continue
        if any(k in n for k in SKIP_KEYWORDS):
            continue
        if p.stat().st_size <= 100:
            continue
        files.append(p)
    files.sort(key=lambda x: (not x.name.lower().endswith(".nii.gz"), str(x)))
    return files


def classify_modality(name: str) -> Optional[str]:
    n = name.lower()
    for ext in (".nii.gz", ".nii"):
        if n.endswith(ext):
            n = n[: -len(ext)]
            break
    tokens = [t for t in re.split(r"[_\-\.\s]+", n) if t]
    # Scan rightmost token first so prefixes like "swap_t1n_t1c_t2w" resolve to "t2w"
    for tok in reversed(tokens):
        if tok in ("t2f", "flair", "t2flair"):
            return "flair"
        if tok in ("t1c", "t1ce", "t1gd", "t1post"):
            return "t1c"
        if tok in ("t2w", "t2"):
            return "t2w"
        if tok in ("t1n", "t1w", "t1", "t1pre"):
            return "t1n"
    return None


def discover_cases(input_dir: Path) -> Dict[str, Dict[str, Path]]:
    cases: Dict[str, Dict[str, Path]] = {}
    subdirs = sorted([p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if subdirs:
        for sd in subdirs:
            mods: Dict[str, Path] = {}
            for f in valid_nii_files(sd):
                m = classify_modality(f.name) or classify_modality(f.parent.name)
                if m is not None:
                    mods.setdefault(m, f)
            if mods or any(sd.iterdir()):
                cases[sd.name] = mods
        if any(cases.values()):
            return cases

    for f in valid_nii_files(input_dir):
        m = classify_modality(f.name)
        if m is None:
            continue
        hit = CASE_ID_RE.search(f.name)
        cid = hit.group(1) if hit else f.name.split("_")[0]
        cases.setdefault(cid, {}).setdefault(m, f)
    return cases


def robust_z_1d(vals: np.ndarray) -> np.ndarray:
    p25, med, p75 = np.percentile(vals, [25.0, 50.0, 75.0])
    rsd = max((p75 - p25) / 1.349, 1e-6)
    return (vals - med) / rsd


def compute_nmi(a: np.ndarray, b: np.ndarray, mask: np.ndarray, bins: int = 32) -> float:
    va = a[mask]
    vb = b[mask]
    if va.size < 100:
        return float("nan")
    la, ha = np.percentile(va, [1.0, 99.0])
    lb, hb = np.percentile(vb, [1.0, 99.0])
    if ha <= la + 1e-6 or hb <= lb + 1e-6:
        return float("nan")
    h2d, _, _ = np.histogram2d(np.clip(va, la, ha), np.clip(vb, lb, hb), bins=bins)
    total = h2d.sum()
    if total <= 0:
        return float("nan")
    pxy = h2d / total
    px, py = pxy.sum(axis=1), pxy.sum(axis=0)
    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0])))
    hxy = -float(np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0])))
    return (hx + hy) / hxy if hxy > 1e-9 else float("nan")


def fast_spearman(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    va = a[mask]
    vb = b[mask]
    if va.size < 100:
        return float("nan")
    if va.size > 40000:
        step = max(1, va.size // 30000)
        va, vb = va[::step], vb[::step]
    val = spearmanr(va, vb).statistic
    return float(val) if np.isfinite(val) else float("nan")


def modality_stats(arr: np.ndarray) -> dict:
    has_nan_inf = bool(np.isnan(arr).any() or np.isinf(arr).any())
    if has_nan_inf:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # 2x downsample for fast consistent CPU stats
    v = arr[::2, ::2, ::2].astype(np.float32, copy=False)
    neg_frac = float((v < -1e-4).mean())

    shell = np.concatenate([
        v[:2, :, :].ravel(), v[-2:, :, :].ravel(),
        v[:, :2, :].ravel(), v[:, -2:, :].ravel(),
        v[:, :, :2].ravel(), v[:, :, -2:].ravel(),
    ])
    bg_val = float(np.median(shell))
    border_nz_frac = float((np.abs(shell) > 1e-4).mean())
    brain = (v > 1e-4) if abs(bg_val) < 1e-4 and neg_frac < 0.01 else (np.abs(v - bg_val) > 1e-4)
    fg_frac = float(brain.mean())

    if brain.sum() < 200:
        return {
            "has_nan_inf": has_nan_inf, "all_zero": True, "neg_frac": neg_frac,
            "border_nz_frac": border_nz_frac, "fg_frac": fg_frac, "brain_std": 0.0,
            "iqr": 0.0, "clip_hi_frac": 0.0, "z_sharp_ratio": float("nan"),
            "snr_smooth": float("nan"), "lr_drift": float("nan"),
            "vol_ds": v, "brain_ds": brain,
        }

    vals = v[brain]
    p25, p75 = np.percentile(vals, [25.0, 75.0])
    iqr = float(max(p75 - p25, 1e-6))
    vmax = float(vals.max())
    clip_hi_frac = float((vals >= vmax - 1e-5 * max(abs(vmax), 1.0)).mean())

    # 2nd-derivative curvature ratio (d2z / mean(d2x, d2y)) inside the brain.
    # Linearly upsampled thick slices have ~0 curvature inside interpolated gaps,
    # catching thick-slice resampling even when 1st-diff total variation stays flat.
    full_brain_z = (arr > 1e-4) if abs(bg_val) < 1e-4 and neg_frac < 0.01 else (np.abs(arr - bg_val) > 1e-4)
    sub_xy = arr[:, :, 1::2]
    mb_xy = full_brain_z[:, :, 1::2]
    m2x = mb_xy[2:, :, :] & mb_xy[1:-1, :, :] & mb_xy[:-2, :, :]
    m2y = mb_xy[:, 2:, :] & mb_xy[:, 1:-1, :] & mb_xy[:, :-2, :]
    m2z = full_brain_z[:, :, 2:] & full_brain_z[:, :, 1:-1] & full_brain_z[:, :, :-2]
    d2x = float(np.abs(sub_xy[2:, :, :] - 2.0 * sub_xy[1:-1, :, :] + sub_xy[:-2, :, :])[m2x].mean()) if m2x.any() else float("nan")
    d2y = float(np.abs(sub_xy[:, 2:, :] - 2.0 * sub_xy[:, 1:-1, :] + sub_xy[:, :-2, :])[m2y].mean()) if m2y.any() else float("nan")
    d2z = float(np.abs(arr[:, :, 2:] - 2.0 * arr[:, :, 1:-1] + arr[:, :, :-2])[m2z].mean()) if m2z.any() else float("nan")
    xy_mean = 0.5 * (d2x + d2y)
    z_sharp_ratio = float(d2z / (xy_mean + 1e-6)) if np.isfinite(xy_mean) and np.isfinite(d2z) else float("nan")

    # Full-res 2D axial Immerkaer Laplacian noise estimator (every 2nd slice for speed).
    # Kernel [[1,-2,1],[-2,4,-2],[1,-2,1]] cancels linear ramps; i.i.d. noise std gain = 6.
    snr_smooth = float("nan")
    full_brain = (arr > 1e-4) if abs(bg_val) < 1e-4 and neg_frac < 0.01 else (np.abs(arr - bg_val) > 1e-4)
    sub_a = arr[:, :, 1::2]
    sub_b = full_brain[:, :, 1::2]
    er2d = binary_erosion(sub_b, structure=np.ones((3, 3, 1), dtype=bool), iterations=1)
    if er2d[1:-1, 1:-1, :].sum() > 500:
        resp = (
            sub_a[:-2, :-2, :] - 2.0 * sub_a[:-2, 1:-1, :] + sub_a[:-2, 2:, :]
            - 2.0 * sub_a[1:-1, :-2, :] + 4.0 * sub_a[1:-1, 1:-1, :] - 2.0 * sub_a[1:-1, 2:, :]
            + sub_a[2:, :-2, :] - 2.0 * sub_a[2:, 1:-1, :] + sub_a[2:, 2:, :]
        )
        rv = resp[er2d[1:-1, 1:-1, :]]
        mad = float(np.median(np.abs(rv - np.median(rv))))
        sigma = max(mad / (0.6745 * 6.0), 1e-4 * iqr)
        snr_smooth = float(min(iqr / sigma, 200.0))

    # Left-right intensity shading drift normalized by IQR
    xs = np.where(brain)[0]
    x_mid = int(np.median(xs))
    ma = brain.copy(); ma[x_mid:, :, :] = False
    mb = brain.copy(); mb[:x_mid, :, :] = False
    lr_drift = (
        float(abs(np.median(v[ma]) - np.median(v[mb])) / iqr)
        if ma.sum() >= 50 and mb.sum() >= 50 else float("nan")
    )

    return {
        "has_nan_inf": has_nan_inf, "all_zero": False, "neg_frac": neg_frac,
        "border_nz_frac": border_nz_frac, "fg_frac": fg_frac, "brain_std": float(vals.std()),
        "iqr": iqr, "clip_hi_frac": clip_hi_frac, "z_sharp_ratio": z_sharp_ratio,
        "snr_smooth": snr_smooth, "lr_drift": lr_drift,
        "vol_ds": v, "brain_ds": brain,
    }


def audit_case(args_tuple: Tuple[str, Dict[str, str]]) -> dict:
    cid, mod_paths_str = args_tuple
    mod_paths = {k: Path(v) for k, v in mod_paths_str.items()}
    flags: List[str] = []

    missing = [m for m in MODALITIES if m not in mod_paths]
    if missing:
        flags.append(f"MISSING_MODALITY:{','.join(missing)}")

    loaded, shapes, spacings, axcodes, affines = {}, {}, {}, {}, {}
    for m in MODALITIES:
        if m not in mod_paths:
            continue
        try:
            img = nib.load(str(mod_paths[m]))
            arr = np.asarray(img.dataobj, dtype=np.float32)
            if arr.ndim != 3:
                flags.append(f"NON_3D:{m}({arr.shape})")
                continue
            st = modality_stats(arr)
            loaded[m] = st
            shapes[m] = tuple(int(x) for x in arr.shape)
            spacings[m] = tuple(float(z) for z in img.header.get_zooms()[:3])
            axcodes[m] = "".join(nib.aff2axcodes(img.affine))
            affines[m] = img.affine.copy()

            if st["has_nan_inf"]:
                flags.append(f"NAN_OR_INF:{m}")
            if st["all_zero"] or st["brain_std"] < 1e-4:
                flags.append(f"ALL_ZERO_OR_FLAT:{m}")
            if st["neg_frac"] > 0.01:
                flags.append(f"NEG_VALUES:{m}")
            if st["border_nz_frac"] > 0.05 or st["fg_frac"] > 0.38:
                flags.append(f"UNSKULL_OR_BG_NOISE:{m}")
            if st["clip_hi_frac"] > 0.02:
                flags.append(f"CLIPPED_SATURATED:{m}")
            zmin = min(spacings[m])
            if zmin > 0 and (max(spacings[m]) / zmin) > 1.5:
                s0, s1, s2 = spacings[m]
                flags.append(f"ANISOTROPIC_HDR:{m}({s0:.1f}x{s1:.1f}x{s2:.1f})")
            if not st["all_zero"]:
                if np.isfinite(st["z_sharp_ratio"]):
                    if st["z_sharp_ratio"] < Z_SHARP_LIMITS[m]:
                        flags.append(f"HIDDEN_THICK_SLICE:{m}({st['z_sharp_ratio']:.2f})")
                    elif st["z_sharp_ratio"] < Z_SHARP_INFO[m]:
                        flags.append(f"RESAMPLED_2D_INFO:{m}({st['z_sharp_ratio']:.2f})")
                if np.isfinite(st["snr_smooth"]) and st["snr_smooth"] < SNR_SMOOTH_LIMIT:
                    flags.append(f"LOW_SNR:{m}({st['snr_smooth']:.1f})")
                if np.isfinite(st["lr_drift"]) and st["lr_drift"] > LR_DRIFT_LIMIT:
                    flags.append(f"STRONG_BIAS_FIELD:{m}({st['lr_drift']:.2f})")
        except Exception as exc:
            flags.append(f"CORRUPT_LOAD:{m}({type(exc).__name__})")

    uniq_shapes = set(shapes.values())
    if len(uniq_shapes) > 1:
        flags.append("SHAPE_MISMATCH")
    uniq_ax = set(axcodes.values())
    if len(uniq_ax) > 1:
        flags.append(f"ORIENTATION_MISMATCH:{','.join(sorted(uniq_ax))}")

    max_aff_diff = 0.0
    if len(affines) >= 2:
        ref_aff = next(iter(affines.values()))
        max_aff_diff = max(float(np.max(np.abs(a - ref_aff))) for a in affines.values())
        if max_aff_diff > 1e-2:
            flags.append(f"AFFINE_MISMATCH({max_aff_diff:.2f})")

    ref_m = "t1c" if "t1c" in loaded and not loaded["t1c"]["all_zero"] else next(
        (m for m in MODALITIES if m in loaded and not loaded[m]["all_zero"]), None
    )
    min_mask_dice = float("nan")
    min_nmi = float("nan")
    sp_t1n_t1c = float("nan")
    t1_enhance_excess = float("nan")
    t1_diff_asym = float("nan")
    csf_t2_minus_flair = float("nan")
    csf_t2_minus_t1c = float("nan")

    if ref_m is not None and len(uniq_shapes) == 1:
        v_ref, b_ref = loaded[ref_m]["vol_ds"], loaded[ref_m]["brain_ds"]
        mask_dices, nmis = [], []
        for m, st in loaded.items():
            if m == ref_m or st["all_zero"]:
                continue
            bm = st["brain_ds"]
            denom = int(b_ref.sum()) + int(bm.sum())
            mask_dices.append((2.0 * int((b_ref & bm).sum()) / denom) if denom > 0 else 0.0)
            nmi = compute_nmi(v_ref, st["vol_ds"], b_ref | bm)
            if np.isfinite(nmi):
                nmis.append(nmi)
        if mask_dices:
            min_mask_dice = float(min(mask_dices))
            if min_mask_dice < MASK_DICE_LIMIT:
                flags.append(f"MISALIGNED_BRAIN_MASK({min_mask_dice:.3f})")
        if nmis:
            min_nmi = float(min(nmis))

        # Anti-symmetric Physics Swap Check 1: T1n vs T1c (bright enhancement spikes above WM)
        if all(m in loaded and not loaded[m]["all_zero"] for m in ("t1n", "t1c")):
            common = loaded["t1n"]["brain_ds"] & loaded["t1c"]["brain_ds"]
            if common.sum() > 500:
                va = loaded["t1n"]["vol_ds"][common]
                vb = loaded["t1c"]["vol_ds"][common]
                sp_t1n_t1c = fast_spearman(loaded["t1n"]["vol_ds"], loaded["t1c"]["vol_ds"], common)
                a_rz = robust_z_1d(va)
                b_rz = robust_z_1d(vb)
                t1n_exc = float(np.percentile(a_rz, 99.7) - np.percentile(a_rz, 90.0))
                t1c_exc = float(np.percentile(b_rz, 99.7) - np.percentile(b_rz, 90.0))
                t1_enhance_excess = t1c_exc - t1n_exc
                diff = b_rz - a_rz
                t1_diff_asym = float(np.percentile(diff, 99.7) + np.percentile(diff, 0.3))
                if t1_diff_asym < -0.5 and t1_enhance_excess < -0.5:
                    flags.append(f"POSSIBLE_SWAP_T1N_T1C(exc={t1_enhance_excess:.2f},asym={t1_diff_asym:.2f})")
                elif np.isfinite(sp_t1n_t1c) and sp_t1n_t1c < 0.05:
                    flags.append(f"LOW_T1_ALIGNMENT(rho={sp_t1n_t1c:.2f})")

        # Anti-symmetric Physics Swap Checks 2 & 3: CSF (darkest 8% on T1n) brightest on T2w vs FLAIR & T1c
        if "t1n" in loaded and not loaded["t1n"]["all_zero"] and "t2w" in loaded and not loaded["t2w"]["all_zero"]:
            def csf_z(mod_name: str, mask_csf: np.ndarray, mask_brain: np.ndarray) -> float:
                mv = loaded[mod_name]["vol_ds"]
                bv = mv[mask_brain]
                return float((mv[mask_csf].mean() - bv.mean()) / (bv.std() + 1e-6))

            if "flair" in loaded and not loaded["flair"]["all_zero"]:
                b_all = loaded["t1n"]["brain_ds"] & loaded["t2w"]["brain_ds"] & loaded["flair"]["brain_ds"]
                if b_all.sum() > 500:
                    thr = np.percentile(loaded["t1n"]["vol_ds"][b_all], 8.0)
                    csf_m = b_all & (loaded["t1n"]["vol_ds"] <= thr)
                    if csf_m.sum() > 50:
                        csf_t2_minus_flair = csf_z("t2w", csf_m, b_all) - csf_z("flair", csf_m, b_all)
                        if csf_t2_minus_flair < 0.0:
                            flags.append(f"POSSIBLE_SWAP_T2W_FLAIR(csf={csf_t2_minus_flair:.2f})")

            if "t1c" in loaded and not loaded["t1c"]["all_zero"]:
                b_all = loaded["t1n"]["brain_ds"] & loaded["t2w"]["brain_ds"] & loaded["t1c"]["brain_ds"]
                if b_all.sum() > 500:
                    thr = np.percentile(loaded["t1n"]["vol_ds"][b_all], 8.0)
                    csf_m = b_all & (loaded["t1n"]["vol_ds"] <= thr)
                    if csf_m.sum() > 50:
                        csf_t2_minus_t1c = csf_z("t2w", csf_m, b_all) - csf_z("t1c", csf_m, b_all)
                        if csf_t2_minus_t1c < 0.0:
                            flags.append(f"POSSIBLE_SWAP_T1C_T2W(csf={csf_t2_minus_t1c:.2f})")

    def agg(key: str, fn) -> float:
        vs = [st[key] for st in loaded.values() if not st["all_zero"] and np.isfinite(st[key])]
        return float(fn(vs)) if vs else float("nan")

    ref_shape = shapes.get(ref_m, (0, 0, 0)) if ref_m else (0, 0, 0)
    ref_sp = spacings.get(ref_m, (0.0, 0.0, 0.0)) if ref_m else (0.0, 0.0, 0.0)
    ref_ax = axcodes.get(ref_m, "UNK") if ref_m else "UNK"

    row = {
        "case_id": cid,
        "n_mods": len(loaded),
        "shape": f"{ref_shape[0]}x{ref_shape[1]}x{ref_shape[2]}",
        "spacing_mm": f"{ref_sp[0]:.2f}x{ref_sp[1]:.2f}x{ref_sp[2]:.2f}",
        "axcodes": ref_ax,
        "max_aff_diff": round(max_aff_diff, 4),
        "min_mask_dice": round(min_mask_dice, 4) if np.isfinite(min_mask_dice) else np.nan,
        "min_nmi": round(min_nmi, 4) if np.isfinite(min_nmi) else np.nan,
        "sp_t1n_t1c": round(sp_t1n_t1c, 4) if np.isfinite(sp_t1n_t1c) else np.nan,
        "t1_enhance_excess": round(t1_enhance_excess, 3) if np.isfinite(t1_enhance_excess) else np.nan,
        "t1_diff_asym": round(t1_diff_asym, 3) if np.isfinite(t1_diff_asym) else np.nan,
        "csf_t2_minus_flair": round(csf_t2_minus_flair, 3) if np.isfinite(csf_t2_minus_flair) else np.nan,
        "csf_t2_minus_t1c": round(csf_t2_minus_t1c, 3) if np.isfinite(csf_t2_minus_t1c) else np.nan,
        "min_z_sharp": round(agg("z_sharp_ratio", min), 3) if np.isfinite(agg("z_sharp_ratio", min)) else np.nan,
        "min_snr_smooth": round(agg("snr_smooth", min), 2) if np.isfinite(agg("snr_smooth", min)) else np.nan,
        "max_lr_drift": round(agg("lr_drift", max), 3) if np.isfinite(agg("lr_drift", max)) else np.nan,
        "max_fg_frac": round(agg("fg_frac", max), 4) if np.isfinite(agg("fg_frac", max)) else np.nan,
        "flags": "|".join(flags),
    }
    for m in MODALITIES:
        st = loaded.get(m)
        row[f"{m}_z_sharp"] = round(st["z_sharp_ratio"], 3) if st and np.isfinite(st["z_sharp_ratio"]) else np.nan
        row[f"{m}_snr_smooth"] = round(st["snr_smooth"], 2) if st and np.isfinite(st["snr_smooth"]) else np.nan
        row[f"{m}_lr_drift"] = round(st["lr_drift"], 3) if st and np.isfinite(st["lr_drift"]) else np.nan
    return row


BASELINE_RULES = {
    "min_mask_dice": ("low", 4.5),
    "min_nmi": ("low", 4.0),
    "t1_enhance_excess": ("low", 4.0),
    "t1_diff_asym": ("low", 4.0),
    "csf_t2_minus_flair": ("low", 4.0),
    "csf_t2_minus_t1c": ("low", 4.0),
    "min_z_sharp": ("low", 4.0),
    "min_snr_smooth": ("low", 4.0),
    "max_lr_drift": ("high", 4.5),
    "max_fg_frac": ("high", 4.5),
}


def build_baseline(df: pd.DataFrame) -> dict:
    stats = {
        "n_cases": int(len(df)),
        "dominant_shape": str(df["shape"].mode().iloc[0]),
        "dominant_axcodes": str(df["axcodes"].mode().iloc[0]),
        "metrics": {},
    }
    for col in BASELINE_RULES:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        q25, q50, q75 = np.percentile(s, [25.0, 50.0, 75.0])
        p01, p05, p95, p99 = np.percentile(s, [1.0, 5.0, 95.0, 99.0])
        stats["metrics"][col] = {
            "median": float(q50), "rstd": float(max((q75 - q25) / 1.349, 0.005 if col == "min_mask_dice" else 1e-4)),
            "p01": float(p01), "p05": float(p05), "p95": float(p95), "p99": float(p99),
            "min": float(s.min()), "max": float(s.max()),
        }
    return stats


def apply_baseline(df: pd.DataFrame, baseline: dict) -> pd.DataFrame:
    df = df.copy()
    dom_shape, dom_ax = baseline.get("dominant_shape"), baseline.get("dominant_axcodes")
    metrics = baseline.get("metrics", {})
    new_flags = []
    for _, r in df.iterrows():
        fl = [x for x in str(r["flags"]).split("|") if x]
        if dom_shape and r["shape"] != dom_shape:
            fl.append(f"NON_STD_SHAPE({r['shape']}!={dom_shape})")
        if dom_ax and r["axcodes"] != dom_ax:
            fl.append(f"NON_STD_ORIENT({r['axcodes']}!={dom_ax})")
        for col, (direction, z_thr) in BASELINE_RULES.items():
            val = r[col]
            if not pd.notna(val) or col not in metrics:
                continue
            m = metrics[col]
            rz = (val - m["median"]) / m["rstd"]
            if direction == "low" and rz < -z_thr and val < m["p01"]:
                fl.append(f"DRIFT_LOW:{col}({val:.3f},rz={rz:.1f})")
            elif direction == "high" and rz > z_thr and val > m["p99"]:
                fl.append(f"DRIFT_HIGH:{col}({val:.3f},rz={rz:.1f})")
        new_flags.append("|".join(fl))
    df["flags"] = new_flags
    return df


def assign_severity(flag_str: str) -> str:
    tokens = [t for t in str(flag_str).split("|") if t and t != "nan" and "RESAMPLED_2D_INFO" not in t]
    if not tokens:
        return "GREEN"
    joined = "|".join(tokens)
    red_keys = (
        "MISSING_MODALITY", "CORRUPT_LOAD", "ALL_ZERO_OR_FLAT", "NAN_OR_INF",
        "SHAPE_MISMATCH", "ORIENTATION_MISMATCH", "AFFINE_MISMATCH",
        "MISALIGNED_BRAIN_MASK", "POSSIBLE_SWAP", "LOW_T1_ALIGNMENT",
        "UNSKULL_OR_BG_NOISE", "ANISOTROPIC_HDR",
    )
    return "RED" if any(k in joined for k in red_keys) else "YELLOW"


def norm_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, [1.0, 99.5])
    return np.clip((sl - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def save_flagged_grid(cases_map: Dict[str, Dict[str, Path]], df: pd.DataFrame, out_path: Path, max_cases: int = 8):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[VIS] matplotlib not installed; skipping PNG grid.")
        return

    flagged = df[df["severity"] != "GREEN"].copy()
    if flagged.empty:
        flagged = df.sort_values(["min_nmi", "min_z_sharp"]).head(min(4, len(df)))
        title = "Forensics v2 Sanity Check (All GREEN — Lowest NMI / Sharpness)"
    else:
        sev_order = {"RED": 0, "YELLOW": 1, "GREEN": 2}
        flagged["sev_rank"] = flagged["severity"].map(sev_order)
        flagged = flagged.sort_values(["sev_rank", "min_z_sharp"]).head(max_cases)
        title = "Forensics v2 Flagged Scans (RED / YELLOW Priority)"

    n = len(flagged)
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.0 * n), dpi=130)
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for r_idx, (_, row) in enumerate(flagged.iterrows()):
        cid = row["case_id"]
        mods = cases_map.get(cid, {})
        loaded_imgs = {}
        for m in MODALITIES:
            if m in mods:
                try:
                    loaded_imgs[m] = np.asarray(nib.load(str(mods[m])).dataobj, dtype=np.float32)
                except Exception:
                    pass
        ref_arr = next(iter(loaded_imgs.values()), np.zeros((64, 64, 64), dtype=np.float32))
        z, y = ref_arr.shape[2] // 2, ref_arr.shape[1] // 2
        for c_idx, m in enumerate(MODALITIES):
            ax = axes[r_idx, c_idx]
            if m in loaded_imgs:
                sl = np.rot90(norm_slice(loaded_imgs[m][:, :, min(z, loaded_imgs[m].shape[2] - 1)]))
                ax.imshow(sl, cmap="gray", vmin=0, vmax=1)
                lbl = f"{cid} [{row['severity']}] | {m.upper()}" if c_idx == 0 else m.upper()
            else:
                ax.imshow(np.zeros((64, 64)), cmap="gray")
                lbl = f"{m.upper()} MISSING"
            ax.set_title(lbl, fontsize=8); ax.axis("off")

        ax = axes[r_idx, 4]
        cor_arr = loaded_imgs.get("t1c", ref_arr)
        ax.imshow(np.rot90(norm_slice(cor_arr[:, min(y, cor_arr.shape[1] - 1), :])), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Coronal | {str(row['flags'])[:42] or 'CLEAN'}", fontsize=7); ax.axis("off")

    fig.suptitle(title, fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIS] Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="60-Second CPU MRI Forensics Auditor v2.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("forensics_out"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-baseline", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--no-vis", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_map = discover_cases(args.input_dir)
    if not cases_map:
        raise FileNotFoundError(f"No MRI cases found under {args.input_dir}")
    print(f"[FORENSICS v2] Found {len(cases_map)} cases under {args.input_dir} (workers={args.workers})")

    tasks = [(cid, {m: str(p) for m, p in mods.items()}) for cid, mods in sorted(cases_map.items())]
    rows = []
    if args.workers <= 1:
        for i, t in enumerate(tasks, 1):
            rows.append(audit_case(t))
            if i % 25 == 0 or i == len(tasks):
                print(f"  scanned {i}/{len(tasks)} cases...", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(audit_case, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 25 == 0 or i == len(tasks):
                    print(f"  scanned {i}/{len(tasks)} cases...", flush=True)

    df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    if args.baseline is not None and args.baseline.is_file():
        df = apply_baseline(df, json.loads(args.baseline.read_text(encoding="utf-8")))
        print(f"[FORENSICS v2] Applied baseline drift checks from {args.baseline}")

    df["severity"] = df["flags"].map(assign_severity)
    csv_path = args.out_dir / "forensics_report.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    if args.save_baseline is not None:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(build_baseline(df), indent=2), encoding="utf-8")
        print(f"[FORENSICS v2] Saved clean baseline profile to {args.save_baseline}")

    sc = df["severity"].value_counts().to_dict()
    print("\n=== FORENSICS v2 EXECUTIVE SUMMARY ===")
    print(f"Cases: {len(df)} | GREEN={sc.get('GREEN', 0)} | YELLOW={sc.get('YELLOW', 0)} | RED={sc.get('RED', 0)}")
    print(f"Shapes: {df['shape'].value_counts().to_dict()} | Spacings: {df['spacing_mm'].value_counts().to_dict()} | Orientations: {df['axcodes'].value_counts().to_dict()}")

    metric_cols = [
        "min_mask_dice", "min_nmi", "sp_t1n_t1c", "t1_enhance_excess", "t1_diff_asym",
        "csf_t2_minus_flair", "csf_t2_minus_t1c", "min_z_sharp", "min_snr_smooth", "max_lr_drift", "max_fg_frac",
    ]
    print("\n--- Clean Cohort Ranges (p05 / median / p95 / min / max) ---")
    for c in metric_cols:
        s = df[c].dropna()
        if len(s):
            q05, q50, q95 = np.percentile(s, [5, 50, 95])
            print(f"  {c:20s}: p05={q05:7.3f} | med={q50:7.3f} | p95={q95:7.3f} | min={s.min():7.3f} | max={s.max():7.3f}")

    flagged = df[df["severity"] != "GREEN"]
    if len(flagged) > 0:
        print(f"\n--- Flagged Cases ({len(flagged)}) ---")
        cols = ["case_id", "severity", "min_mask_dice", "t1_enhance_excess", "t1_diff_asym", "csf_t2_minus_flair", "csf_t2_minus_t1c", "min_z_sharp", "min_snr_smooth", "flags"]
        print(flagged[cols].to_string(index=False))
    else:
        print("\n--- Zero RED/YELLOW flags on this cohort ---")

    if not args.no_vis:
        save_flagged_grid(cases_map, df, args.out_dir / "forensics_flagged.png")
    print(f"\n[DONE] Report saved to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
