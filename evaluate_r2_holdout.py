"""
Read-only evaluation & failure forensics for Pixels to Prognosis Round 2 holdout.
Pure CPU (Windows & Linux compatible). Requires: numpy, pandas, nibabel, scipy.
Optional: matplotlib (for PNG comparison sheets when --images-dir is passed).
"""

import argparse
import importlib.util
import inspect
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label as cc_label,
)
from scipy.stats import wilcoxon

STRUCT_26 = np.ones((3, 3, 3), dtype=np.uint8)
STRUCT_6 = generate_binary_structure(3, 1)
R2_ID_RE = re.compile(r"(R2-\d+)", re.IGNORECASE)


def load_decode_fn(encode_script: Path):
    if not encode_script.is_file():
        raise FileNotFoundError(f"encode_submission.py not found at: {encode_script}")
    spec = importlib.util.spec_from_file_location("encode_submission_mod", str(encode_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {encode_script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encode_submission_mod"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "decode"):
        raise AttributeError(f"No `decode` function found in {encode_script}")
    fn = mod.decode
    sig = inspect.signature(fn)
    pos_params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    takes_shape = len(pos_params) >= 2
    return fn, takes_shape


def decode_prediction(decode_fn, takes_shape: bool, pred_val, expected_shape: Tuple[int, int, int]) -> np.ndarray:
    if pred_val is None or (isinstance(pred_val, float) and np.isnan(pred_val)):
        return np.zeros(expected_shape, dtype=np.uint8)
    pred_str = str(pred_val).strip()
    if pred_str == "" or pred_str.lower() in {"nan", "none", "empty"}:
        return np.zeros(expected_shape, dtype=np.uint8)
    arr = decode_fn(pred_str, expected_shape) if takes_shape else decode_fn(pred_str)
    arr = np.asarray(arr)
    if arr.shape != expected_shape:
        raise ValueError(f"Decoded mask shape {arr.shape} does not match GT shape {expected_shape}")
    return arr.astype(np.int16, copy=False)


def valid_nii_files(root: Path) -> List[Path]:
    # Handles nested directories like R2-0084_t1c.nii/<file>.nii and ignores macOS junk / empty files.
    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and (p.name.lower().endswith(".nii") or p.name.lower().endswith(".nii.gz"))
        and not p.name.startswith("._")
        and p.stat().st_size > 100
    ]
    files.sort(key=lambda p: (not p.name.lower().endswith(".nii.gz"), str(p)))
    return files


def extract_case_id(path: Path, root: Path) -> str:
    rel = str(path.relative_to(root))
    m = R2_ID_RE.search(rel)
    if m:
        return m.group(1).upper()
    name = path.name
    for ext in (".nii.gz", ".nii"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    name = re.sub(r"(_seg|_mask|_label|_labels|_gt)$", "", name, flags=re.IGNORECASE)
    return name


def find_gt_masks(gt_dir: Path) -> Dict[str, Path]:
    files = valid_nii_files(gt_dir)
    if not files:
        raise FileNotFoundError(f"No valid .nii/.nii.gz files found under {gt_dir}")
    gt_keywords = ("seg", "mask", "label", "gt")
    preferred = [f for f in files if any(k in f.name.lower() for k in gt_keywords)]
    pool = preferred if preferred else files
    mapping: Dict[str, Path] = {}
    for f in pool:
        cid = extract_case_id(f, gt_dir)
        mapping.setdefault(cid, f)
    return mapping


def find_modalities(images_dir: Path, case_id: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    candidates = [images_dir / case_id, images_dir / case_id.lower()]
    case_root = next((c for c in candidates if c.is_dir()), None)
    if case_root is None:
        return out
    for f in valid_nii_files(case_root):
        n = f.name.lower()
        if "t1c" in n:
            out.setdefault("t1c", f)
        elif "t2f" in n or "flair" in n:
            out.setdefault("flair", f)
    return out


def canonicalize_labels(mask: np.ndarray, et_label: int) -> np.ndarray:
    """Maps {0, 1, 2, et_label} -> {0, 1, 2, 3}."""
    out = np.zeros(mask.shape, dtype=np.uint8)
    out[mask == 1] = 1
    out[mask == 2] = 2
    out[mask == et_label] = 3
    return out


def detect_et_label(unique_vals: set, override: Optional[int], name: str) -> int:
    if override is not None:
        return override
    if 4 in unique_vals:
        return 4
    if 3 in unique_vals:
        return 3
    print(f"[WARN] Neither label 3 nor 4 seen in sampled {name} masks (seen={sorted(unique_vals)}). Defaulting ET=4.")
    return 4


def tight_bbox(mask: np.ndarray, pad: int = 1):
    x = np.any(mask, axis=(1, 2))
    y = np.any(mask, axis=(0, 2))
    z = np.any(mask, axis=(0, 1))
    if not np.any(x):
        return None
    x0, x1 = np.where(x)[0][[0, -1]]
    y0, y1 = np.where(y)[0][[0, -1]]
    z0, z1 = np.where(z)[0][[0, -1]]
    s = mask.shape
    return (
        slice(max(0, x0 - pad), min(s[0], x1 + 1 + pad)),
        slice(max(0, y0 - pad), min(s[1], y1 + 1 + pad)),
        slice(max(0, z0 - pad), min(s[2], z1 + 1 + pad)),
    )


def region_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float],
    hd95_penalty: float,
) -> dict:
    p_sum = int(pred.sum())
    g_sum = int(gt.sum())
    if p_sum == 0 and g_sum == 0:
        return {
            "dice": 1.0,
            "hd95": 0.0,
            "hd95_present": np.nan,
            "sens": 1.0,
            "prec": 1.0,
            "pred_vox": 0,
            "gt_vox": 0,
            "vol_rel_err": 0.0,
            "status": "TN_EMPTY",
        }
    if p_sum == 0 and g_sum > 0:
        return {
            "dice": 0.0,
            "hd95": hd95_penalty,
            "hd95_present": np.nan,
            "sens": 0.0,
            "prec": np.nan,
            "pred_vox": 0,
            "gt_vox": g_sum,
            "vol_rel_err": -1.0,
            "status": "FN_MISSED",
        }
    if p_sum > 0 and g_sum == 0:
        return {
            "dice": 0.0,
            "hd95": hd95_penalty,
            "hd95_present": np.nan,
            "sens": np.nan,
            "prec": 0.0,
            "pred_vox": p_sum,
            "gt_vox": 0,
            "vol_rel_err": np.nan,
            "status": "FP_EMPTY_GT",
        }

    inter = int((pred & gt).sum())
    dice = (2.0 * inter) / (p_sum + g_sum)
    sens = inter / g_sum
    prec = inter / p_sum
    vol_rel_err = (p_sum - g_sum) / g_sum

    # Tight union bbox crop preserves exact Euclidean distances while speeding up EDT.
    sl = tight_bbox(pred | gt, pad=1)
    p_c = pred[sl]
    g_c = gt[sl]
    p_surf = p_c & ~binary_erosion(p_c, structure=STRUCT_6, border_value=0)
    g_surf = g_c & ~binary_erosion(g_c, structure=STRUCT_6, border_value=0)

    dt_g = distance_transform_edt(~g_surf, sampling=spacing)
    dt_p = distance_transform_edt(~p_surf, sampling=spacing)
    d_pg = dt_g[p_surf]
    d_gp = dt_p[g_surf]
    hd95 = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))

    return {
        "dice": float(dice),
        "hd95": hd95,
        "hd95_present": hd95,
        "sens": float(sens),
        "prec": float(prec),
        "pred_vox": p_sum,
        "gt_vox": g_sum,
        "vol_rel_err": float(vol_rel_err),
        "status": "TP_BOTH",
    }


def cc_forensics(pred: np.ndarray, gt: np.ndarray, min_speckle: int = 20, max_speckle: int = 199) -> dict:
    p_lbl, n_p = cc_label(pred, structure=STRUCT_26)
    g_lbl, n_g = cc_label(gt, structure=STRUCT_26)

    n_fp_cc = 0
    n_fp_tiny = 0
    fp_tiny_vox = 0
    if n_p > 0:
        for cid, sl in enumerate(find_objects(p_lbl), start=1):
            if sl is None:
                continue
            comp = p_lbl[sl] == cid
            if not np.any(gt[sl][comp]):
                vol = int(comp.sum())
                n_fp_cc += 1
                if min_speckle <= vol <= max_speckle:
                    n_fp_tiny += 1
                    fp_tiny_vox += vol

    sig_gt_cc = 0
    detected_sig_gt_cc = 0
    if n_g > 0:
        for cid, sl in enumerate(find_objects(g_lbl), start=1):
            if sl is None:
                continue
            comp = g_lbl[sl] == cid
            if int(comp.sum()) >= min_speckle:
                sig_gt_cc += 1
                if np.any(pred[sl][comp]):
                    detected_sig_gt_cc += 1

    return {
        "n_cc_pred": int(n_p),
        "n_cc_gt": int(n_g),
        "n_fp_cc": int(n_fp_cc),
        "n_fp_tiny": int(n_fp_tiny),
        "fp_tiny_vox": int(fp_tiny_vox),
        "sig_gt_cc": int(sig_gt_cc),
        "det_sig_gt_cc": int(detected_sig_gt_cc),
    }


def build_regions(mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "WT": mask > 0,
        "TC": (mask == 1) | (mask == 3),
        "ET": mask == 3,
    }


def parse_labeled_csv(spec: str) -> Tuple[str, Path]:
    if "=" in spec and not Path(spec).exists():
        label, path_str = spec.split("=", 1)
        return label.strip(), Path(path_str.strip())
    p = Path(spec.strip())
    return p.stem, p


def norm_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, [1, 99.5])
    return np.clip((sl - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def save_comparison_sheet(
    cases: List[str],
    title: str,
    out_path: Path,
    images_dir: Path,
    gt_map: Dict[str, Path],
    gt_et_label: int,
    base_name: str,
    cand_name: str,
    base_preds: Dict[str, np.ndarray],
    cand_preds: Dict[str, np.ndarray],
    notes: Dict[str, str],
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print(f"[VIS] matplotlib not installed; skipping {out_path.name}")
        return

    if not cases:
        return
    # 0=bg (transparent), 1=NCR (red), 2=ED (green), 3=ET (yellow)
    cmap = ListedColormap([(0, 0, 0, 0), (1.0, 0.2, 0.2, 0.65), (0.15, 0.85, 0.25, 0.45), (1.0, 0.9, 0.1, 0.75)])

    fig, axes = plt.subplots(len(cases), 5, figsize=(15, 3.0 * len(cases)), dpi=130)
    if len(cases) == 1:
        axes = np.expand_dims(axes, 0)

    for row_idx, cid in enumerate(cases):
        gt_raw = np.asarray(nib.load(str(gt_map[cid])).dataobj, dtype=np.int16)
        gt = canonicalize_labels(gt_raw, gt_et_label)
        p_b = base_preds[cid]
        p_c = cand_preds[cid]

        mods = find_modalities(images_dir, cid)
        t1c = np.asarray(nib.load(str(mods["t1c"])).dataobj, dtype=np.float32) if "t1c" in mods else np.zeros_like(gt, dtype=np.float32)
        flair = np.asarray(nib.load(str(mods["flair"])).dataobj, dtype=np.float32) if "flair" in mods else t1c

        # Axial slice with largest disagreement between candidate and base (or largest GT WT)
        diff_z = ((p_c > 0) ^ (p_b > 0)).sum(axis=(0, 1))
        gt_z = (gt > 0).sum(axis=(0, 1))
        z = int(np.argmax(diff_z)) if diff_z.max() > 0 else int(np.argmax(gt_z))

        bg_t1c = np.rot90(norm_slice(t1c[:, :, z]))
        bg_flair = np.rot90(norm_slice(flair[:, :, z]))
        panels = [
            (bg_t1c, None, f"{cid} | T1c (z={z})"),
            (bg_flair, None, "FLAIR"),
            (bg_t1c, np.rot90(gt[:, :, z]), f"GT | {notes.get(cid, '')}"),
            (bg_t1c, np.rot90(p_b[:, :, z]), base_name),
            (bg_t1c, np.rot90(p_c[:, :, z]), cand_name),
        ]
        for col_idx, (bg, ov, col_title) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(bg, cmap="gray", vmin=0, vmax=1)
            if ov is not None:
                ax.imshow(ov, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            ax.set_title(col_title, fontsize=8)
            ax.axis("off")

    fig.suptitle(f"{title}   [Red=NCR, Green=ED, Yellow=ET]", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIS] Saved {out_path}")


def summarize_df(name: str, df: pd.DataFrame) -> dict:
    wt_p = df["WT_hd95_present"].dropna()
    tc_p = df["TC_hd95_present"].dropna()
    et_p = df["ET_hd95_present"].dropna()
    multi_tc = df[df["TC_sig_gt_cc"] >= 2]
    tc_multi_recall = (
        float((multi_tc["TC_det_sig_gt_cc"] / multi_tc["TC_sig_gt_cc"]).mean())
        if len(multi_tc) > 0 else np.nan
    )
    return {
        "model": name,
        "cases": len(df),
        "mean_dice": float(df["mean_dice"].mean()),
        "WT_dice": float(df["WT_dice"].mean()),
        "TC_dice": float(df["TC_dice"].mean()),
        "ET_dice": float(df["ET_dice"].mean()),
        "mean_hd95_pen": float(df["mean_hd95"].mean()),
        "WT_hd95_pen": float(df["WT_hd95"].mean()),
        "TC_hd95_pen": float(df["TC_hd95"].mean()),
        "ET_hd95_pen": float(df["ET_hd95"].mean()),
        "WT_hd95_pres": float(wt_p.mean()) if len(wt_p) else np.nan,
        "TC_hd95_pres": float(tc_p.mean()) if len(tc_p) else np.nan,
        "ET_hd95_pres": float(et_p.mean()) if len(et_p) else np.nan,
        "ET_FP_emptyGT": int((df["ET_status"] == "FP_EMPTY_GT").sum()),
        "ET_FN_missed": int((df["ET_status"] == "FN_MISSED").sum()),
        "TC_FP_emptyGT": int((df["TC_status"] == "FP_EMPTY_GT").sum()),
        "WT_FP_tiny_cc": int(df["WT_n_fp_tiny"].sum()),
        "TC_FP_tiny_cc": int(df["TC_n_fp_tiny"].sum()),
        "ET_FP_tiny_cc": int(df["ET_n_fp_tiny"].sum()),
        "NCR_FP_tiny_cc": int(df["NCR_n_fp_tiny"].sum()),
        "TC_multi_cases": int(len(multi_tc)),
        "TC_multi_recall": tc_multi_recall,
    }


def make_failure_tags(row: dict) -> str:
    tags = []
    if row["ET_status"] == "FP_EMPTY_GT":
        tags.append("EMPTY_ET_FP")
    if row["ET_status"] == "FN_MISSED":
        tags.append("MISSED_ET")
    if row["WT_hd95"] >= 25.0:
        tags.append("HIGH_HD95_WT")
    if row["WT_gt_vox"] < 5000:
        tags.append("SMALL_WT")
    if row["WT_n_fp_tiny"] > 0 or row["TC_n_fp_tiny"] > 0 or row["ET_n_fp_tiny"] > 0:
        tags.append("TINY_FP_SPECKLE")
    if row["TC_sig_gt_cc"] >= 2:
        tags.append("MULTIFOCAL_TC")
    if row["mean_dice"] < 0.65:
        tags.append("LOW_DICE")
    return "|".join(tags)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Round 2 submission CSVs against organizer GT masks (CPU).")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Folder containing the 115 organizer GT segmentation NIfTIs.")
    parser.add_argument("--encode-script", type=Path, required=True, help="Path to encode_submission.py containing decode().")
    parser.add_argument("--csv", action="append", required=True, help="Submission CSV (optional label=path.csv). Repeat for multiple models.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional test_inputs folder for PNG comparison sheets.")
    parser.add_argument("--out-dir", type=Path, default=Path("r2_eval_out"), help="Output directory for CSV reports and PNGs.")
    parser.add_argument("--id-col", type=str, default="Id")
    parser.add_argument("--pred-col", type=str, default="Prediction")
    parser.add_argument("--hd95-penalty", type=float, default=373.13, help="Penalty (mm) when pred XOR gt is empty.")
    parser.add_argument("--gt-et-label", type=int, default=None, help="Override GT ET label (3 or 4). Auto-detected if omitted.")
    parser.add_argument("--pred-et-label", type=int, default=None, help="Override decoded prediction ET label (3 or 4).")
    parser.add_argument("--max-vis", type=int, default=8, help="Rows per PNG comparison sheet.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    decode_fn, takes_shape = load_decode_fn(args.encode_script)
    print(f"[INIT] Loaded decode() from {args.encode_script} (takes_shape={takes_shape})")

    gt_map = find_gt_masks(args.gt_dir)
    print(f"[INIT] Found {len(gt_map)} GT masks under {args.gt_dir}")

    labeled_csvs = [parse_labeled_csv(spec) for spec in args.csv]
    subs: Dict[str, Dict[str, object]] = {}
    for name, csv_path in labeled_csvs:
        df_s = pd.read_csv(csv_path)
        if args.id_col not in df_s.columns or args.pred_col not in df_s.columns:
            raise KeyError(f"{csv_path} missing columns {args.id_col!r}/{args.pred_col!r}; got {list(df_s.columns)}")
        subs[name] = {str(k).strip().upper(): v for k, v in zip(df_s[args.id_col], df_s[args.pred_col])}
        print(f"[INIT] Loaded {name}: {len(subs[name])} rows from {csv_path}")

    common_cases = sorted(set(gt_map.keys()).intersection(*(set(d.keys()) for d in subs.values())))
    if not common_cases:
        sample_gt = sorted(gt_map.keys())[:5]
        sample_csv = sorted(next(iter(subs.values())).keys())[:5]
        raise RuntimeError(f"No overlapping case IDs! GT sample={sample_gt} | CSV sample={sample_csv}")
    print(f"[INIT] Evaluating {len(common_cases)} overlapping cases...")

    # Auto-detect ET label across up to 15 sample cases so {0,1,2,4} vs {0,1,2,3} never silently mismatches.
    gt_vals, pred_vals = set(), set()
    first_sub = next(iter(subs.values()))
    for cid in common_cases[:15]:
        g_raw = np.asarray(nib.load(str(gt_map[cid])).dataobj, dtype=np.int16)
        gt_vals.update(int(v) for v in np.unique(g_raw))
        p_raw = decode_prediction(decode_fn, takes_shape, first_sub[cid], g_raw.shape)
        pred_vals.update(int(v) for v in np.unique(p_raw))
    gt_et = detect_et_label(gt_vals, args.gt_et_label, "GT")
    pred_et = detect_et_label(pred_vals, args.pred_et_label, "Pred")
    print(f"[INIT] Label mapping -> GT ET={gt_et}, Pred ET={pred_et} (canonicalized to 0/1/2/3)")

    model_dfs: Dict[str, pd.DataFrame] = {}
    stored_preds: Dict[str, Dict[str, np.ndarray]] = {name: {} for name, _ in labeled_csvs}
    keep_preds_for_vis = args.images_dir is not None and len(labeled_csvs) >= 2
    vis_names = [labeled_csvs[0][0], labeled_csvs[1][0]] if keep_preds_for_vis else []

    rows_by_model: Dict[str, List[dict]] = {name: [] for name, _ in labeled_csvs}
    for idx, cid in enumerate(common_cases, 1):
        img = nib.load(str(gt_map[cid]))
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        spacing = zooms if len(zooms) == 3 and all(z > 0 for z in zooms) else (1.0, 1.0, 1.0)
        gt_raw = np.asarray(img.dataobj, dtype=np.int16)
        gt_c = canonicalize_labels(gt_raw, gt_et)
        gt_regs = build_regions(gt_c)
        gt_ncr = gt_c == 1

        for name, _ in labeled_csvs:
            p_raw = decode_prediction(decode_fn, takes_shape, subs[name][cid], gt_c.shape)
            p_c = canonicalize_labels(p_raw, pred_et)
            if name in vis_names:
                stored_preds[name][cid] = p_c
            p_regs = build_regions(p_c)
            p_ncr = p_c == 1

            rec = {"case_id": cid, "spacing_mm": f"{spacing[0]:.2f}x{spacing[1]:.2f}x{spacing[2]:.2f}"}
            dices, hd95s = [], []
            for r in ("WT", "TC", "ET"):
                m = region_metrics(p_regs[r], gt_regs[r], spacing, args.hd95_penalty)
                ccf = cc_forensics(p_regs[r], gt_regs[r])
                for k, v in m.items():
                    rec[f"{r}_{k}"] = v
                for k, v in ccf.items():
                    rec[f"{r}_{k}"] = v
                dices.append(m["dice"])
                hd95s.append(m["hd95"])

            ncr_ccf = cc_forensics(p_ncr, gt_ncr)
            rec["NCR_n_fp_tiny"] = ncr_ccf["n_fp_tiny"]
            rec["NCR_fp_tiny_vox"] = ncr_ccf["fp_tiny_vox"]
            rec["mean_dice"] = float(np.mean(dices))
            rec["mean_hd95"] = float(np.mean(hd95s))
            rec["tags"] = make_failure_tags(rec)
            rows_by_model[name].append(rec)

        if idx % 20 == 0 or idx == len(common_cases):
            print(f"  evaluated {idx}/{len(common_cases)} cases...", flush=True)

    summary_rows = []
    for name, _ in labeled_csvs:
        df_m = pd.DataFrame(rows_by_model[name])
        model_dfs[name] = df_m
        df_m.to_csv(args.out_dir / f"per_case_{name}.csv", index=False, encoding="utf-8")
        summary_rows.append(summarize_df(name, df_m))

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.out_dir / "summary.csv", index=False, encoding="utf-8")
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    print("\n=== SUMMARY (EXACT METRICS — NOT HIDDEN KAGGLE FORMULA) ===")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Paired head-to-head comparison between first two models
    if len(labeled_csvs) >= 2:
        base_name, cand_name = labeled_csvs[0][0], labeled_csvs[1][0]
        db = model_dfs[base_name].set_index("case_id")
        dc = model_dfs[cand_name].set_index("case_id")
        h2h = pd.DataFrame({
            "case_id": db.index,
            f"{base_name}_mean_dice": db["mean_dice"].values,
            f"{cand_name}_mean_dice": dc["mean_dice"].values,
            "delta_mean_dice": (dc["mean_dice"] - db["mean_dice"]).values,
            "delta_WT_dice": (dc["WT_dice"] - db["WT_dice"]).values,
            "delta_TC_dice": (dc["TC_dice"] - db["TC_dice"]).values,
            "delta_ET_dice": (dc["ET_dice"] - db["ET_dice"]).values,
            "delta_mean_hd95": (dc["mean_hd95"] - db["mean_hd95"]).values,
            "base_ET_status": db["ET_status"].values,
            "cand_ET_status": dc["ET_status"].values,
            "delta_FP_tiny_WT": (dc["WT_n_fp_tiny"] - db["WT_n_fp_tiny"]).values,
            "delta_FP_tiny_TC": (dc["TC_n_fp_tiny"] - db["TC_n_fp_tiny"]).values,
            "delta_FP_tiny_ET": (dc["ET_n_fp_tiny"] - db["ET_n_fp_tiny"]).values,
            "tags_base": db["tags"].values,
            "tags_cand": dc["tags"].values,
        }).sort_values("delta_mean_dice", ascending=False)
        h2h.to_csv(args.out_dir / "head_to_head.csv", index=False, encoding="utf-8")

        d = h2h["delta_mean_dice"].values
        dh = h2h["delta_mean_hd95"].values
        try:
            p_dice = float(wilcoxon(d).pvalue)
        except ValueError:
            p_dice = np.nan
        try:
            p_hd = float(wilcoxon(dh).pvalue)
        except ValueError:
            p_hd = np.nan

        print(f"\n=== HEAD-TO-HEAD: {cand_name} minus {base_name} ===")
        print(
            f"Mean Dice delta: {d.mean():+.4f} (median {np.median(d):+.4f}) | "
            f"wins={int((d > 1e-6).sum())}, losses={int((d < -1e-6).sum())}, ties={int((np.abs(d) <= 1e-6).sum())} | "
            f"Wilcoxon p={p_dice:.4g}"
        )
        print(
            f"Mean HD95 delta: {dh.mean():+.2f} mm (negative=better) | "
            f"wins={int((dh < -1e-6).sum())}, losses={int((dh > 1e-6).sum())} | "
            f"Wilcoxon p={p_hd:.4g}"
        )

        cols_show = [
            "case_id", f"{base_name}_mean_dice", f"{cand_name}_mean_dice",
            "delta_mean_dice", "delta_WT_dice", "delta_TC_dice", "delta_ET_dice",
            "delta_mean_hd95", "base_ET_status", "cand_ET_status",
        ]
        print(f"\n--- Top 10 {cand_name} WINS ---")
        print(h2h.head(10)[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"\n--- Top 10 {base_name} WINS ({cand_name} regressions) ---")
        print(h2h.tail(10).iloc[::-1][cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        if args.images_dir is not None and args.images_dir.is_dir():
            win_cases = list(h2h.head(args.max_vis)["case_id"])
            loss_cases = list(h2h.tail(args.max_vis).iloc[::-1]["case_id"])
            worst_cases = list(dc.sort_values("mean_dice").head(args.max_vis).index)
            notes = {
                r["case_id"]: f"dDice={r['delta_mean_dice']:+.3f} dHD={r['delta_mean_hd95']:+.1f}"
                for _, r in h2h.iterrows()
            }
            save_comparison_sheet(
                win_cases, f"Top {cand_name} Wins over {base_name}",
                args.out_dir / "top_cand_wins.png", args.images_dir, gt_map, gt_et,
                base_name, cand_name, stored_preds[base_name], stored_preds[cand_name], notes,
            )
            save_comparison_sheet(
                loss_cases, f"Top {base_name} Wins ({cand_name} Regressions)",
                args.out_dir / "top_base_wins.png", args.images_dir, gt_map, gt_et,
                base_name, cand_name, stored_preds[base_name], stored_preds[cand_name], notes,
            )
            worst_notes = {cid: f"Dice={dc.loc[cid, 'mean_dice']:.3f} {dc.loc[cid, 'tags']}" for cid in worst_cases}
            save_comparison_sheet(
                worst_cases, f"Worst {cand_name} Failure Cases",
                args.out_dir / "worst_cases.png", args.images_dir, gt_map, gt_et,
                base_name, cand_name, stored_preds[base_name], stored_preds[cand_name], worst_notes,
            )

    print(f"\n[DONE] Saved reports to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
