"""
CPU Clinical Triage & Abstention Module (Ubuntu & Windows).
Combines cross-architecture disagreement (R2-0017 style misses), anatomical sanity checks
(tiny ET cliff, fragmented NCR islands), optional adjacent fluid-cavity physics checks
(R2-0540 style cystic cores), optional voxel entropy (--probs-dir), and upstream
forensics/repair flags into a ranked review queue:

  AUTO_ACCEPT     -> safe to trust without manual review
  FLAG_REVIEW     -> moderate risk; inspect slice sheet first
  ABSTAIN_URGENT  -> high risk of catastrophic miss or corrupted input

Optional --eval-csv validates risk ranking against known per-case Dice/HD95 offline.
"""

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, find_objects, label as cc_label
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forensics import classify_modality, valid_nii_files

STRUCT_26 = np.ones((3, 3, 3), dtype=np.uint8)


def load_decode_fn(encode_script: Path):
    spec = importlib.util.spec_from_file_location("encode_submission_triage", str(encode_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {encode_script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encode_submission_triage"] = mod
    spec.loader.exec_module(mod)
    sig = inspect.signature(mod.decode)
    pos = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return mod.decode, len(pos) >= 2


def decode_mask(decode_fn, takes_shape: bool, val, shape: Tuple[int, int, int] = (240, 240, 155)) -> np.ndarray:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.zeros(shape, dtype=np.uint8)
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "empty"}:
        return np.zeros(shape, dtype=np.uint8)
    arr = np.asarray(decode_fn(s, shape) if takes_shape else decode_fn(s), dtype=np.int16)
    # Canonicalize {0,1,2,4} -> {0,1,2,3}
    out = np.zeros(arr.shape, dtype=np.uint8)
    out[arr == 1] = 1
    out[arr == 2] = 2
    out[arr >= 3] = 3
    return out


def parse_labeled_csv(spec: str) -> Tuple[str, Path]:
    if "=" in spec and not Path(spec).exists():
        lbl, p_str = spec.split("=", 1)
        return lbl.strip(), Path(p_str.strip())
    p = Path(spec.strip())
    return p.stem, p


def dice_binary(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(2.0 * int((a & b).sum()) / (sa + sb))


def count_tiny_cc(mask: np.ndarray, lo: int = 20, hi: int = 199) -> int:
    lbl, n = cc_label(mask, structure=STRUCT_26)
    if n == 0:
        return 0
    cnt = 0
    for cid, sl in enumerate(find_objects(lbl), start=1):
        if sl is None:
            continue
        vol = int((lbl[sl] == cid).sum())
        if lo <= vol <= hi:
            cnt += 1
    return cnt


def find_case_mods(images_dir: Path, cid: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    case_dir = next((c for c in (images_dir / cid, images_dir / cid.lower()) if c.is_dir()), None)
    if case_dir is None:
        return out
    for f in valid_nii_files(case_dir):
        m = classify_modality(f.name) or classify_modality(f.parent.name)
        if m is not None:
            out.setdefault(m, f)
    return out


def cystic_fluid_contact(images_dir: Path, cid: str, pred_c: np.ndarray) -> Tuple[int, float, float, float, float]:
    """Counts unsegmented CSF-like fluid (T1n-dark, T2w-bright, FLAIR-dark) touching TC/ET
    and computes tumor enclosure %, WT rim contact %, and midline offset (mm)."""
    seed = (pred_c == 1) | (pred_c == 3)
    seed_vox = int(seed.sum())
    if seed_vox == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    mods = find_case_mods(images_dir, cid)
    if not all(k in mods for k in ("t1n", "t2w", "flair")):
        return 0, 0.0, 0.0, 0.0, 0.0

    t1 = np.asarray(nib.load(str(mods["t1n"])).dataobj, dtype=np.float32)[::2, ::2, ::2]
    t2 = np.asarray(nib.load(str(mods["t2w"])).dataobj, dtype=np.float32)[::2, ::2, ::2]
    fl = np.asarray(nib.load(str(mods["flair"])).dataobj, dtype=np.float32)[::2, ::2, ::2]
    bm = (t1 > 1e-4) & (t2 > 1e-4) & (fl > 1e-4)
    if bm.sum() < 500:
        return 0, 0.0, 0.0, 0.0, 0.0

    def zs(v):
        vals = v[bm]
        return (v - float(vals.mean())) / (float(vals.std()) + 1e-6)

    fluid = bm & (zs(t1) < -1.0) & (zs(t2) > 1.5) & (zs(fl) < -0.5)
    seed_ds = seed[::2, ::2, ::2]
    pred_wt_ds = (pred_c > 0)[::2, ::2, ::2]
    if seed_ds.sum() == 0 or fluid.sum() == 0:
        return 0, 0.0, 0.0, 0.0, 0.0

    rim = binary_dilation(seed_ds, iterations=1)
    lbl, n = cc_label(fluid, structure=STRUCT_26)
    if n == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    touching_ids = np.unique(lbl[rim & fluid])
    touching_ids = touching_ids[touching_ids > 0]
    if len(touching_ids) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0

    touch_mask = np.isin(lbl, touching_ids) & (~pred_wt_ds)
    est_vox = int(touch_mask.sum()) * 8
    ratio = float(est_vox / max(seed_vox, 1))

    f_surf = binary_dilation(touch_mask, iterations=1) & (~touch_mask)
    encl_pct = float(100.0 * (f_surf & pred_wt_ds).sum() / max(int(f_surf.sum()), 1))
    wt_surf = binary_dilation(pred_wt_ds, iterations=1) & (~pred_wt_ds)
    wt_rim_pct = float(100.0 * (wt_surf & touch_mask).sum() / max(int(wt_surf.sum()), 1))
    xs = np.where(touch_mask)[0]
    mid_dx = float(abs(float(xs.mean()) - 0.5 * t1.shape[0]) * 2.0) if xs.size else 0.0
    return est_vox, ratio, encl_pct, wt_rim_pct, mid_dx

def load_prob_entropy(probs_dir: Path, cid: str) -> Tuple[float, float]:
    """Optional voxel-wise mean binary Shannon entropy over uncertain foreground band (p > 0.05)."""
    p_path = probs_dir / f"{cid}.npy"
    if not p_path.is_file():
        p_path = probs_dir / f"{cid}.npz"
    if not p_path.is_file():
        return float("nan"), float("nan")
    raw = np.load(str(p_path))
    arr = raw[raw.files[0]] if hasattr(raw, "files") else raw
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 3:
        return float("nan"), float("nan")
    p = np.clip(arr[:3], 1e-6, 1.0 - 1e-6)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    band = p > 0.05
    mean_ent = float(ent[band].mean()) if band.any() else 0.0
    et_band = p[2] > 0.05
    et_ent = float(ent[2][et_band].mean()) if et_band.any() else 0.0
    return mean_ent, et_ent


def assign_tier(row: dict) -> Tuple[str, float, str]:
    score = 0.0
    reasons: List[str] = []
    urgent = False

    if row["needs_triage"]:
        score += 5.0
        urgent = True
        reasons.append("REPAIR_NEEDS_TRIAGE")

    fsev = row["forensics_sev"]
    if fsev == "RED":
        score += 3.5
        urgent = True
        reasons.append("FORENSICS_RED")
    elif fsev == "YELLOW":
        score += 0.6
        reasons.append("FORENSICS_YELLOW")

    if row["wt_vox"] == 0:
        score += 4.0
        urgent = True
        reasons.append("EMPTY_WT_PRED")

    d_tc = row["max_dis_tc"]
    d_et = row["max_dis_et"]
    d_wt = row["max_dis_wt"]
    d_mean = row["max_dis_mean"]
    if pd.notna(d_mean):
        # Cross-architecture disagreement is heavily weighted (catches R2-0017 style cliffs)
        score += 4.0 * float(d_mean)
        if d_tc >= 0.40 or d_et >= 0.40 or d_wt >= 0.40:
            score += 2.5
            urgent = True
            reasons.append(f"SEVERE_ARCH_DISAGREE(WT={d_wt:.2f},TC={d_tc:.2f},ET={d_et:.2f})")
        elif d_mean >= 0.05:
            reasons.append(f"MOD_ARCH_DISAGREE({d_mean:.3f})")

    if 0 < row["et_vox"] <= 250:
        score += 1.5
        reasons.append(f"TINY_ET_CLIFF({row['et_vox']})")
    if 0 < row["wt_vox"] < 6000:
        score += 0.5
        reasons.append(f"SMALL_WT({row['wt_vox']})")
    if row["ncr_tiny_cc"] >= 2:
        score += 0.4
        reasons.append(f"FRAG_NCR_CC({row['ncr_tiny_cc']})")

    # Geometric CSF-like cavity checks: separates tumor-wrapped cystic cores from normal ventricles
    fl_vox = row["adj_fluid_vox"]
    fl_rat = row["adj_fluid_ratio"]
    fl_encl = row["adj_fluid_encl_pct"]
    fl_mid = row["adj_fluid_mid_dx"]
    if fl_vox >= 10000 and fl_encl >= 10.0:
        score += 3.5
        urgent = True
        reasons.append(f"CYSTIC_CAVITY_ENCLOSED({fl_vox}vox,encl={fl_encl:.1f}%,dx={fl_mid:.1f}mm)")
    elif fl_vox >= 20000 and fl_rat >= 10.0:
        score += 1.2
        reasons.append(f"HIGH_ADJ_FLUID_RATIO({fl_vox}vox,r={fl_rat:.1f})")
    elif fl_vox >= 20000 and fl_rat >= 1.5:
        score += 0.35
        reasons.append(f"ADJ_FLUID_CAVITY({fl_vox}vox)")

    ent = row["mean_entropy"]
    if pd.notna(ent) and ent >= 0.45:
        score += 1.5
        reasons.append(f"HIGH_ENTROPY({ent:.2f})")
    elif pd.notna(ent) and ent >= 0.32:
        score += 0.6
        reasons.append(f"MOD_ENTROPY({ent:.2f})")

    if urgent or score >= 3.5:
        tier = "ABSTAIN_URGENT"
    elif score >= 1.0:
        tier = "FLAG_REVIEW"
    else:
        tier = "AUTO_ACCEPT"
    return tier, round(score, 3), "|".join(reasons)


def main():
    parser = argparse.ArgumentParser(description="CPU Clinical Triage & Abstention Module.")
    parser.add_argument("--encode-script", type=Path, required=True)
    parser.add_argument("--csv", action="append", required=True, help="Submission CSV (label=path.csv). Repeat for multi-model disagreement.")
    parser.add_argument("--primary", type=str, default=None, help="Label of primary model (defaults to first --csv).")
    parser.add_argument("--forensics-csv", type=Path, default=None)
    parser.add_argument("--repair-manifest", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional MRI dir for adjacent fluid-cavity check.")
    parser.add_argument("--probs-dir", type=Path, default=None, help="Optional dir of (3,H,W,D) prob .npy/.npz files.")
    parser.add_argument("--eval-csv", type=Path, default=None, help="Optional per_case_<model>.csv for offline validation.")
    parser.add_argument("--out-dir", type=Path, default=Path("triage_out"))
    parser.add_argument("--id-col", type=str, default="Id")
    parser.add_argument("--pred-col", type=str, default="Prediction")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    decode_fn, takes_shape = load_decode_fn(args.encode_script)
    labeled = [parse_labeled_csv(s) for s in args.csv]
    names = [n for n, _ in labeled]
    primary = args.primary if args.primary else names[0]
    if primary not in names:
        raise ValueError(f"--primary {primary!r} not found in CSV labels {names}")

    subs: Dict[str, Dict[str, object]] = {}
    for name, path in labeled:
        df_s = pd.read_csv(path)
        subs[name] = {str(k).strip().upper(): v for k, v in zip(df_s[args.id_col], df_s[args.pred_col])}
    cases = sorted(set(subs[primary].keys()))
    other_names = [n for n in names if n != primary]

    forensics_map: Dict[str, str] = {}
    if args.forensics_csv and args.forensics_csv.is_file():
        df_f = pd.read_csv(args.forensics_csv)
        forensics_map = {str(r["case_id"]).strip().upper(): str(r["severity"]) for _, r in df_f.iterrows()}

    triage_flag_map: Dict[str, bool] = {}
    if args.repair_manifest and args.repair_manifest.is_file():
        man = json.loads(args.repair_manifest.read_text(encoding="utf-8"))
        triage_flag_map = {str(k).strip().upper(): bool(v.get("needs_triage", False)) for k, v in man.items()}

    print(f"[TRIAGE] Primary={primary} | Compare={other_names or 'none'} | Cases={len(cases)}")
    rows = []
    for idx, cid in enumerate(cases, 1):
        p_mask = decode_mask(decode_fn, takes_shape, subs[primary][cid])
        p_wt, p_tc, p_et = (p_mask > 0), ((p_mask == 1) | (p_mask == 3)), (p_mask == 3)
        p_ncr = (p_mask == 1)

        max_d_wt = max_d_tc = max_d_et = max_d_mean = float("nan")
        if other_names:
            d_wts, d_tcs, d_ets, d_means = [], [], [], []
            for on in other_names:
                if cid not in subs[on]:
                    continue
                o_mask = decode_mask(decode_fn, takes_shape, subs[on][cid], p_mask.shape)
                dw = 1.0 - dice_binary(p_wt, o_mask > 0)
                dt = 1.0 - dice_binary(p_tc, (o_mask == 1) | (o_mask == 3))
                de = 1.0 - dice_binary(p_et, o_mask == 3)
                d_wts.append(dw); d_tcs.append(dt); d_ets.append(de)
                d_means.append((dw + dt + de) / 3.0)
            if d_means:
                max_d_wt, max_d_tc, max_d_et, max_d_mean = max(d_wts), max(d_tcs), max(d_ets), max(d_means)

        fl_vox, fl_rat, fl_encl, fl_wt_rim, fl_mid = (
            cystic_fluid_contact(args.images_dir, cid, p_mask)
            if args.images_dir and args.images_dir.is_dir() else (0, 0.0, 0.0, 0.0, 0.0)
        )
        m_ent, e_ent = (
            load_prob_entropy(args.probs_dir, cid)
            if args.probs_dir and args.probs_dir.is_dir() else (float("nan"), float("nan"))
        )

        rec = {
            "case_id": cid,
            "forensics_sev": forensics_map.get(cid, "UNKNOWN"),
            "needs_triage": triage_flag_map.get(cid, False),
            "wt_vox": int(p_wt.sum()),
            "tc_vox": int(p_tc.sum()),
            "et_vox": int(p_et.sum()),
            "ncr_vox": int(p_ncr.sum()),
            "ncr_tiny_cc": count_tiny_cc(p_ncr),
            "max_dis_wt": round(max_d_wt, 4) if np.isfinite(max_d_wt) else np.nan,
            "max_dis_tc": round(max_d_tc, 4) if np.isfinite(max_d_tc) else np.nan,
            "max_dis_et": round(max_d_et, 4) if np.isfinite(max_d_et) else np.nan,
            "max_dis_mean": round(max_d_mean, 4) if np.isfinite(max_d_mean) else np.nan,
            "adj_fluid_vox": fl_vox,
            "adj_fluid_ratio": round(fl_rat, 3),
            "adj_fluid_encl_pct": round(fl_encl, 2),
            "adj_fluid_wt_rim_pct": round(fl_wt_rim, 2),
            "adj_fluid_mid_dx": round(fl_mid, 1),
            "mean_entropy": round(m_ent, 4) if np.isfinite(m_ent) else np.nan,
            "et_entropy": round(e_ent, 4) if np.isfinite(e_ent) else np.nan,
        }
        tier, score, reasons = assign_tier(rec)
        rec["tier"] = tier
        rec["risk_score"] = score
        rec["reasons"] = reasons
        rows.append(rec)
        if idx % 25 == 0 or idx == len(cases):
            print(f"  triaged {idx}/{len(cases)} cases...", flush=True)

    df = pd.DataFrame(rows).sort_values(["risk_score", "case_id"], ascending=[False, True]).reset_index(drop=True)
    out_csv = args.out_dir / "triage_report.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    tc = df["tier"].value_counts().to_dict()
    print("\n=== TRIAGE EXECUTIVE SUMMARY ===")
    print(
        f"Cases: {len(df)} | AUTO_ACCEPT={tc.get('AUTO_ACCEPT', 0)} | "
        f"FLAG_REVIEW={tc.get('FLAG_REVIEW', 0)} | ABSTAIN_URGENT={tc.get('ABSTAIN_URGENT', 0)}"
    )
    print("\n--- Top 12 Highest-Risk Cases (Review Queue) ---")
    cols = ["case_id", "tier", "risk_score", "max_dis_mean", "et_vox", "adj_fluid_vox", "adj_fluid_encl_pct", "adj_fluid_mid_dx", "reasons"]
    print(df.head(12)[cols].to_string(index=False))

    # Optional offline validation (strictly read-only evaluation of risk ranking)
    if args.eval_csv and args.eval_csv.is_file():
        ev = pd.read_csv(args.eval_csv)
        ev["case_id"] = ev["case_id"].astype(str).str.strip().str.upper()
        m = df.merge(ev[["case_id", "mean_dice", "WT_dice", "TC_dice", "ET_dice", "mean_hd95"]], on="case_id", how="inner")
        if len(m) > 0:
            r_err = spearmanr(m["risk_score"], 1.0 - m["mean_dice"]).statistic
            r_hd = spearmanr(m["risk_score"], m["mean_hd95"]).statistic
            print(f"\n=== OFFLINE RISK-RANKING VALIDATION ({args.eval_csv.name}, n={len(m)}) ===")
            print(f"Spearman(risk_score, 1-mean_dice) = {r_err:+.3f} | Spearman(risk_score, mean_hd95) = {r_hd:+.3f}")
            print("\n--- Tier Performance ---")
            for t in ("AUTO_ACCEPT", "FLAG_REVIEW", "ABSTAIN_URGENT"):
                sub_t = m[m["tier"] == t]
                if len(sub_t):
                    print(
                        f"  {t:15s}: n={len(sub_t):3d} | mean_dice={sub_t['mean_dice'].mean():.4f} | "
                        f"min_dice={sub_t['mean_dice'].min():.4f} | mean_hd95={sub_t['mean_hd95'].mean():.2f} mm"
                    )
            print("\n--- Selective Coverage (Auto-Accepting Lowest-Risk Scans) ---")
            ms = m.sort_values("risk_score", ascending=True)
            for frac in (0.50, 0.70, 0.80, 0.90, 1.00):
                k = max(1, int(round(frac * len(ms))))
                kept = ms.iloc[:k]
                print(
                    f"  Keep {int(frac*100):3d}% ({k:3d}/{len(ms)}): "
                    f"mean_dice={kept['mean_dice'].mean():.4f} | min_dice={kept['mean_dice'].min():.4f} | "
                    f"mean_hd95={kept['mean_hd95'].mean():.2f} mm"
                )
            print("\n--- Check Known Hard Round 2 Cases ---")
            hard = [c for c in ("R2-0540", "R2-0465", "R2-0047", "R2-0456", "R2-0026", "R2-0546", "R2-0017") if c in set(m["case_id"])]
            if hard:
                print(m[m["case_id"].isin(hard)][["case_id", "tier", "risk_score", "mean_dice", "mean_hd95", "reasons"]].sort_values("risk_score", ascending=False).to_string(index=False))

    print(f"\n[DONE] Saved triage report to {out_csv.resolve()}")


if __name__ == "__main__":
    main()
