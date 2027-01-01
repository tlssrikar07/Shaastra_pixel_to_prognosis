import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation, find_objects, label as cc_label
from scipy.stats import spearmanr
from dataset import _resolve_nifti
from finals_geom_guard import run_geom_guard

from config import Config
from run import find_case_files, load_checkpoint, predict_volume
from transattn_unet3d import TransAttnUNet3D

STRUCT = np.ones((3, 3, 3), dtype=np.uint8)
LOCK_WEIGHTS = (0.40, 0.25, 0.35)  # (res5, mn5, seg5) for ft15m
# Locked FT20m LOWMN20_ET0 per-channel (res5, mn5, seg5, ta5): OOF 76.534 (3/5), R2 77.885 (+0.138)
LOCK_FT20M_CH_WEIGHTS = (
    (0.35, 0.15, 0.30, 0.20),  # WT
    (0.35, 0.15, 0.30, 0.20),  # TC
    (0.40, 0.25, 0.35, 0.00),  # ET (ta5=0% eliminates ET FP)
)
LOCK_PP = {
    "det_thr": 0.40,
    "wk": 1,
    "lg_min_vol": 500,
    "lg_thr": 0.65,
    "keep_top_if_empty": True,
    "tc_thr": 0.50,
    "tc_seed": 0.85,
    "tk": 15,
    "et_thr": 0.50,
    "et_seed": 0.80,
    "ek": 20,
}


def build_ft15m_plan(cfg: Config):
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
            assert p.is_file(), f"Missing locked {arch} checkpoint: {p}"
    return plan


def build_ft20m_plan(cfg: Config):
    plan = build_ft15m_plan(cfg)
    ta_paths = [cfg.work_dir / "checkpoints_transattn" / f"transattn_fold{f}_best.pt" for f in range(5)]
    for p in ta_paths:
        assert p.is_file(), f"Missing locked ta5 checkpoint: {p}"
    plan["ta5"] = ta_paths
    return plan


def load_arch_model(arch: str, path: Path, cfg: Config, device: torch.device):
    if arch == "ta5":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = TransAttnUNet3D(deep_supervision=False)
        res = m.load_state_dict(ck["state_dict"], strict=False)
        assert len(res.missing_keys) == 0, f"Missing keys loading {path}: {res.missing_keys}"
        m.eval()
        return ck, m
    return load_checkpoint(path, cfg, device)


def blend_arch_probs(arch_maps: dict, arch_mode: str, weights3: tuple) -> np.ndarray:
    r = arch_maps["res5"].astype(np.float32)
    m = arch_maps["mn5"].astype(np.float32)
    s = arch_maps["seg5"].astype(np.float32)
    if arch_mode == "ft20m":
        t = arch_maps["ta5"].astype(np.float32)
        out = np.empty_like(r)
        for c in range(3):
            wr, wm, ws, wt = LOCK_FT20M_CH_WEIGHTS[c]
            out[c] = wr * r[c] + wm * m[c] + ws * s[c] + wt * t[c]
        return out
    return weights3[0] * r + weights3[1] * m + weights3[2] * s


def save_npy_atomic(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def filter_cc_hyst(mask: np.ndarray, prob: np.ndarray, seed_thr: float, min_keep: int) -> np.ndarray:
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    if n == 0:
        return out
    for cid, sl in enumerate(find_objects(lbl), 1):
        if sl is None:
            continue
        comp = lbl[sl] == cid
        if int(comp.sum()) < min_keep:
            continue
        if seed_thr > 0.0 and float(prob[sl][comp].max()) < seed_thr:
            continue
        out[sl] |= comp
    return out


def apply_lock_pp(probs: np.ndarray, pp: dict = LOCK_PP):
    wt_p = probs[0]
    mask = wt_p > pp["det_thr"]
    lbl, n = cc_label(mask, structure=STRUCT)
    wt_clean = np.zeros_like(mask, dtype=bool)
    best_sc, best_cid = -1.0, None
    dropped_lg = 0

    if n > 0:
        for cid, sl in enumerate(find_objects(lbl), 1):
            if sl is None:
                continue
            comp = lbl[sl] == cid
            vol = int(comp.sum())
            if vol < pp["wk"]:
                continue
            if pp["lg_thr"] > 0.0 and vol >= pp["lg_min_vol"]:
                sc = float(wt_p[sl][comp].mean())
                if sc > best_sc:
                    best_sc, best_cid = sc, cid
                if sc < pp["lg_thr"]:
                    dropped_lg += 1
                    continue
            wt_clean[sl] |= comp

    keep_top_fired = False
    if pp["keep_top_if_empty"] and (not wt_clean.any()) and (best_cid is not None):
        wt_clean = lbl == best_cid
        keep_top_fired = True

    tc_clean = filter_cc_hyst((probs[1] > pp["tc_thr"]) & wt_clean, probs[1], pp["tc_seed"], pp["tk"])
    et_mask = filter_cc_hyst((probs[2] > pp["et_thr"]) & tc_clean, probs[2], pp["et_seed"], pp["ek"])

    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    return seg, {"dropped_lg": dropped_lg, "keep_top_fired": keep_top_fired}


def load_team_prob(team_dir: Path, cid: str):
    p_npy = team_dir / f"{cid}.npy"
    if p_npy.is_file():
        return np.load(p_npy).astype(np.float32)
    p_npz = team_dir / f"{cid}.npz"
    if p_npz.is_file():
        z = np.load(p_npz)
        return z[z.files[0]].astype(np.float32)
    raise FileNotFoundError(f"Missing team prob for {cid} in {team_dir}")


def resolve_case_dir(cid: str, dirs) -> Path:
    for d in dirs:
        if d is not None and (d / cid).is_dir():
            return d / cid
    return dirs[-1] / cid



def _strip_nii_ext(name: str) -> str:
    nl = name.lower()
    if nl.endswith(".nii.gz"):
        return nl[:-7]
    if nl.endswith(".nii"):
        return nl[:-4]
    return nl


def _has_mod_suffix(name: str, tok: str) -> bool:
    stem = _strip_nii_ext(name)
    return stem == tok or stem.endswith((f"_{tok}", f"-{tok}", f".{tok}"))


def alias_repaired_modalities(repaired_dir: Path):
    """Add t2f/t1n/t2w aliases when repair.py writes flair/t1w/t2 suffixes."""
    if not repaired_dir.is_dir():
        return 0
    created = 0
    for cdir in sorted(p for p in repaired_dir.iterdir() if p.is_dir()):
        entries = sorted(p for p in cdir.iterdir() if p.is_file() and not p.name.startswith("._"))
        names = [p.name for p in entries]
        for req_tok, old_tok in (("t2f", "flair"), ("t1n", "t1w"), ("t2w", "t2")):
            if any(_has_mod_suffix(n, req_tok) for n in names):
                continue
            for p in entries:
                if ".nii" in p.name.lower() and _has_mod_suffix(p.name, old_tok):
                    ext = p.name[len(_strip_nii_ext(p.name)):]
                    stem_orig = p.name[:-len(ext)]
                    dst = cdir / (stem_orig[:-len(old_tok)] + req_tok + ext)
                    if not dst.exists() and not dst.is_symlink():
                        try:
                            os.symlink(p.name, dst)
                        except OSError:
                            shutil.copy2(p, dst)
                        created += 1
                    names.append(dst.name)
                    break
    if created:
        print(f"[ALIAS] Created {created} BraTS modality alias(es) in {repaired_dir}", flush=True)
    return created


def safe_find_case_files(case_dir: Path):
    """Suffix-anchored BraTS modality resolver (immune to tokens inside case IDs)."""
    if not case_dir.is_dir():
        return None
    entries = sorted(p for p in case_dir.iterdir() if not p.name.startswith("._"))

    def pick_any(tokens):
        for tok in tokens:
            for p in entries:
                if _has_mod_suffix(p.name, tok):
                    r = _resolve_nifti(p)
                    if r is not None:
                        return r
        return None

    out = {
        "t1n": pick_any(("t1n", "t1w", "t1")),
        "t1c": pick_any(("t1c", "t1ce", "t1gd")),
        "t2w": pick_any(("t2w", "t2")),
        "t2f": pick_any(("t2f", "flair", "t2flair")),
        "seg": pick_any(("seg",)),
    }
    if any(out[k] is None for k in ("t1n", "t1c", "t2w", "t2f")):
        return None
    return out


def safe_load_modalities(file_dict: dict, cid: str = ""):
    """Hardened z-score loader: local-median NaN/Inf repair + extreme-spike clip."""
    vols = []
    notes = []
    for m in ("t1n", "t1c", "t2w", "t2f"):
        v = nib.load(file_dict[m]).get_fdata().astype(np.float32)
        bad = ~np.isfinite(v)
        if bad.any():
            n_bad = int(bad.sum())
            dil = binary_dilation(bad, iterations=2) & (~bad)
            fin_pos = (~bad) & (v > 0)
            ring_pos = dil & fin_pos
            ring_zero = dil & (~fin_pos)
            if ring_pos.any() and int(ring_pos.sum()) >= int(ring_zero.sum()):
                fill_val = float(np.median(v[ring_pos]))
            else:
                fill_val = 0.0
            v[bad] = fill_val
            notes.append(f"nan_inf:{m}(n={n_bad}->fill={fill_val:.1f})")
        pos = v > 0
        if pos.any():
            pv = v[pos]
            p9995 = float(np.percentile(pv, 99.95))
            vmax = float(pv.max())
            if p9995 > 0.0 and vmax > 10.0 * p9995:
                n_spk = int((pv > p9995).sum())
                v[pos] = np.minimum(pv, p9995)
                notes.append(f"spike_clip:{m}(max={vmax:.1e}->{p9995:.1f},n={n_spk})")
            pv2 = v[pos]
            v[pos] = (pv2 - float(pv2.mean())) / (float(pv2.std()) + 1e-8)
            v[~pos] = 0.0
        vols.append(v)
    if notes:
        print(f"  [SANITIZE] {cid}: " + "; ".join(notes), flush=True)
    return np.stack(vols, axis=0), notes


def run_preflight_checks(cids, raw_input_dir: Path, out_dir: Path):
    """Fast raw-input audit catching NaN/Inf, spikes, scale, zero, swap, mask flips."""
    rows = []
    for cid in cids:
        flags = []
        sp_val = float("nan")
        min_dice = float("nan")
        cdir = raw_input_dir / cid
        fd = safe_find_case_files(cdir)
        if fd is None:
            flags.append("MISSING_MODALITY")
            rows.append({"case_id": cid, "status": "FLAG", "sp_t1n_t1c": sp_val, "min_mask_dice": min_dice, "flags": "|".join(flags)})
            continue

        vols = {}
        masks = {}
        for m in ("t1n", "t1c", "t2w", "t2f"):
            try:
                v = nib.load(fd[m]).get_fdata(dtype=np.float32)
            except Exception:
                flags.append(f"CORRUPT_LOAD:{m}")
                continue
            bad = ~np.isfinite(v)
            if bad.any():
                flags.append(f"NAN_OR_INF:{m}({int(bad.sum())})")
            fin = v[~bad]
            if fin.size == 0 or float(np.std(fin)) == 0.0:
                flags.append(f"ALL_ZERO:{m}")
                continue
            if float((fin < 0).mean()) > 0.01:
                flags.append(f"NEG_VALUES:{m}")
            pos = fin[fin > 0]
            if pos.size > 0:
                p99 = float(np.percentile(pos, 99.0))
                p9995 = float(np.percentile(pos, 99.95))
                vmax = float(pos.max())
                if p9995 > 0.0 and vmax > 10.0 * p9995:
                    flags.append(f"EXTREME_SPIKE:{m}(max={vmax:.1e})")
                if p99 > 50000.0:
                    flags.append(f"SCALE_HIGH:{m}(p99={p99:.0f})")
            vols[m] = v
            masks[m] = (~bad) & (v > 0)

        if len(masks) == 4:
            ms = list(masks.values())
            dices = []
            for i in range(4):
                for j in range(i + 1, 4):
                    s = int(ms[i].sum()) + int(ms[j].sum())
                    if s > 0:
                        dices.append(2.0 * int((ms[i] & ms[j]).sum()) / s)
            if dices:
                min_dice = min(dices)
                if min_dice < 0.985:
                    flags.append(f"MASK_MISALIGN({min_dice:.3f})")

        if "t1n" in vols and "t1c" in vols:
            a = vols["t1n"][::4, ::4, ::4]
            b = vols["t1c"][::4, ::4, ::4]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if int(ok.sum()) >= 100:
                sp_val = float(spearmanr(a[ok], b[ok])[0])
                if np.isfinite(sp_val) and sp_val < 0.45:
                    flags.append(f"LOW_SP_T1N_T1C({sp_val:.2f})")

        rows.append({
            "case_id": cid,
            "status": "FLAG" if flags else "OK",
            "sp_t1n_t1c": round(sp_val, 3) if np.isfinite(sp_val) else np.nan,
            "min_mask_dice": round(min_dice, 4) if np.isfinite(min_dice) else np.nan,
            "flags": "|".join(flags),
        })

    df = pd.DataFrame(rows)
    out_csv = out_dir / "preflight_report.csv"
    df.to_csv(out_csv, index=False)
    n_flag = int((df["status"] == "FLAG").sum())
    print(f"\n=== PREFLIGHT AUDIT ({len(df)} cases | FLAGGED={n_flag}) ===", flush=True)
    for _, r in df[df["status"] == "FLAG"].iterrows():
        print(f"  {r['case_id']:22s} | sp={r['sp_t1n_t1c']} md={r['min_mask_dice']} | {r['flags']}", flush=True)
    print(f"[SAVED] {out_csv}", flush=True)


def find_fallback_ref_nii(case_dir: Path):
    if not case_dir.is_dir():
        return None
    for p in sorted(case_dir.glob("*.nii*")):
        try:
            return nib.load(str(p))
        except Exception:
            continue
    return None


def main():
    cfg = Config()
    ap = argparse.ArgumentParser(description="Locked Shaastra Finals Pipeline (FT15m 2x + W40 wk1 lg500 mp65)")
    ap.add_argument("--input-dir", type=Path, default=cfg.data_root / "test_inputs")
    ap.add_argument("--ids-csv", type=Path, default=cfg.data_root / "test_case_ids.csv")
    ap.add_argument("--encode-script", type=Path, default=cfg.encode_script)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--probs-dir", type=Path, default=None, help="Where arch/blend float16 probs are read/saved.")
    ap.add_argument("--save-probs", choices=("none", "blend", "arch"), default="arch")
    ap.add_argument("--stages", type=str, default="forensics,repair,infer,postproc,encode,triage")
    ap.add_argument("--tta", choices=("none", "2x", "4x", "8x"), default="2x")
    ap.add_argument("--weights", type=str, default="0.40,0.25,0.35")
    ap.add_argument("--arch-mode", choices=("ft20m", "ft15m"), default="ft20m", help="ft20m (4-family LOWMN20_ET0) or ft15m (3-family fallback).")
    ap.add_argument("--team-probs-dir", type=Path, default=None)
    ap.add_argument("--team-weight", type=float, default=0.0)
    ap.add_argument("--baseline", type=Path, default=cfg.work_dir / "r2_clean_baseline_v24.json")
    ap.add_argument("--template", type=Path, default=cfg.work_dir / "r2_spearman_template.json")
    ap.add_argument("--no-geom-guard", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--strict", action="store_true", help="Abort immediately on a single corrupted case.")
    ap.add_argument("--keep-preds", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    valid_stages = {"forensics", "repair", "infer", "postproc", "encode", "triage"}
    assert stages.issubset(valid_stages), f"Unknown stages: {stages - valid_stages}"

    weights = tuple(float(x) for x in args.weights.split(","))
    assert len(weights) == 3 and abs(sum(weights) - 1.0) < 1e-4, f"Bad --weights: {args.weights}"
    assert 0.0 <= args.team_weight < 1.0, "Bad --team-weight"

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    probs_dir = args.probs_dir if args.probs_dir is not None else (out_dir / "probs")
    forensics_dir = out_dir / "forensics"
    repaired_dir = out_dir / "repaired"
    pred_dir = out_dir / "preds"
    triage_dir = out_dir / "triage"
    errors_log = out_dir / "errors.log"
    errors_list = []

    cids = pd.read_csv(args.ids_csv).iloc[:, 0].astype(str).tolist()
    print(f"[FINALS] {len(cids)} cases | stages={sorted(stages)} | TTA={args.tta} | w={weights} | save_probs={args.save_probs}", flush=True)
    if args.team_probs_dir is not None and args.team_weight > 0:
        print(f"[FINALS] Teammate blend ACTIVE: w_team={args.team_weight:.3f} from {args.team_probs_dir}", flush=True)

    stage_times = {}

    # 1) FORENSICS
    forensics_csv = forensics_dir / "forensics_report.csv"
    if "forensics" in stages:
        ts = time.time()
        forensics_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(cfg.work_dir / "forensics.py"),
            "--input-dir", str(args.input_dir),
            "--out-dir", str(forensics_dir),
            "--workers", str(args.workers),
            "--no-vis",
        ]
        if args.baseline is not None and args.baseline.is_file():
            cmd += ["--baseline", str(args.baseline)]
        print(f"\n=== STAGE: FORENSICS ===\n  {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            msg = f"forensics.py exited with rc={rc}"
            errors_list.append({"stage": "forensics", "case_id": "ALL", "error": msg})
            if args.strict:
                raise RuntimeError(msg)
            print(f"[WARN] {msg}; continuing.", flush=True)
        stage_times["forensics_s"] = round(time.time() - ts, 1)

    # 2) REPAIR
    active_input_dir = args.input_dir
    repair_manifest = None
    if "repair" in stages:
        ts = time.time()
        repaired_dir.mkdir(parents=True, exist_ok=True)
        if forensics_csv.is_file():
            cmd = [
                sys.executable, str(cfg.work_dir / "repair.py"),
                "--input-dir", str(args.input_dir),
                "--out-dir", str(repaired_dir),
                "--auto",
                "--forensics-csv", str(forensics_csv),
            ]
            print(f"\n=== STAGE: REPAIR ===\n  {' '.join(cmd)}", flush=True)
            rc = subprocess.run(cmd, check=False).returncode
            if rc != 0:
                msg = f"repair.py exited with rc={rc}"
                errors_list.append({"stage": "repair", "case_id": "ALL", "error": msg})
                if args.strict:
                    raise RuntimeError(msg)
                print(f"[WARN] {msg}; falling back to raw input_dir.", flush=True)
            else:
                alias_repaired_modalities(repaired_dir)
                active_input_dir = repaired_dir
                cands = sorted(repaired_dir.glob("*manifest*"))
                if cands:
                    repair_manifest = cands[0]
        else:
            print("[WARN] forensics_report.csv missing; skipping --auto repair.", flush=True)
        stage_times["repair_s"] = round(time.time() - ts, 1)
    elif repaired_dir.is_dir() and any(repaired_dir.iterdir()):
        alias_repaired_modalities(repaired_dir)
        active_input_dir = repaired_dir
        cands = sorted(repaired_dir.glob("*manifest*"))
        if cands:
            repair_manifest = cands[0]

    geom_dir = out_dir / "geom_fixed"
    geom_report_csv = out_dir / "geom_repair_report.csv"
    if "forensics" in stages or "infer" in stages:
        run_preflight_checks(cids, args.input_dir, out_dir)
    if (not args.no_geom_guard) and ("repair" in stages or "infer" in stages) and args.template.is_file():
        run_geom_guard(cids, active_input_dir, geom_dir, geom_report_csv, args.template, auto_fix=True)
    elif geom_dir.is_dir() and any(geom_dir.iterdir()):
        pass
    else:
        geom_dir = None

    # 3) INFER (+ optional inline POSTPROC if save_probs == "none")
    arch_names = ("res5", "mn5", "seg5", "ta5") if args.arch_mode == "ft20m" else ("res5", "mn5", "seg5")
    save_arch_csv = (args.save_probs == "arch")
    sub_path = out_dir / "submission.csv"
    arch_pred_dirs = {a: out_dir / f"preds_{a}" for a in arch_names}

    if "infer" in stages:
        ts = time.time()
        plan = build_ft20m_plan(cfg) if args.arch_mode == "ft20m" else build_ft15m_plan(cfg)
        print(f"\n=== STAGE: INFER (LOCKED {args.arch_mode.upper()}) ===", flush=True)
        for arch, paths in plan.items():
            for p in paths:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                mstr = f"pts85={ck['pts_85']:.3f}" if "pts_85" in ck else f"comp={ck.get('comp', float('nan')):.4f}"
                print(f"  {arch:4s} | {p.parent.name}/{p.name:26s} | {mstr} dice={ck['mean_dice']:.4f} hd95={ck['hd95']:.2f}", flush=True)

        if args.save_probs == "arch":
            for a in arch_names:
                (probs_dir / a).mkdir(parents=True, exist_ok=True)
            todo_n = sum(1 for c in cids if not all((probs_dir / a / f"{c}.npy").is_file() for a in arch_names))
            per_case_gb = 0.220 if args.arch_mode == "ft20m" else 0.165
            need_gb = todo_n * per_case_gb + 2.0
        elif args.save_probs == "blend":
            (probs_dir / "ens").mkdir(parents=True, exist_ok=True)
            todo_n = sum(1 for c in cids if not (probs_dir / "ens" / f"{c}.npy").is_file())
            need_gb = todo_n * 0.056 + 2.0
        else:
            pred_dir.mkdir(parents=True, exist_ok=True)
            todo_n = sum(1 for c in cids if not (pred_dir / f"{c}.nii.gz").is_file())
            need_gb = 1.0

        free_gb = shutil.disk_usage(probs_dir if args.save_probs != "none" else out_dir).free / 1e9
        print(f"[DISK] free={free_gb:.1f} GB | est_needed={need_gb:.1f} GB ({todo_n}/{len(cids)} todo)", flush=True)
        assert free_gb >= need_gb, f"Insufficient disk space: free={free_gb:.1f} GB < need={need_gb:.1f} GB"

        if todo_n > 0:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            models = {}
            for arch, paths in plan.items():
                lst = []
                for p in paths:
                    _, m = load_arch_model(arch, p, cfg, device)
                    m.to("cpu")
                    lst.append(m)
                models[arch] = lst
            torch.cuda.empty_cache()

            case_times = []
            for idx, cid in enumerate(cids, 1):
                if args.save_probs == "arch":
                    missing = [a for a in arch_names if not (probs_dir / a / f"{cid}.npy").is_file()]
                    if not missing:
                        continue
                elif args.save_probs == "blend":
                    if (probs_dir / "ens" / f"{cid}.npy").is_file():
                        continue
                    missing = list(arch_names)
                else:
                    if (pred_dir / f"{cid}.nii.gz").is_file():
                        continue
                    missing = list(arch_names)

                tc = time.time()
                cdir = resolve_case_dir(cid, (geom_dir, active_input_dir, args.input_dir))
                try:
                    fdict = safe_find_case_files(cdir)
                    if fdict is None:
                        raise FileNotFoundError(f"Missing modalities in {cdir}")
                    img_np, _ = safe_load_modalities(fdict, cid=cid)
                    ref_nii = nib.load(fdict["t1c"]) if args.save_probs == "none" else None

                    arch_maps = {}
                    for arch in missing:
                        acc = None
                        for m in models[arch]:
                            m.to(device)
                            p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=args.tta)
                            m.to("cpu")
                            acc = p if acc is None else (acc + p)
                            del p
                        arr = np.clip(acc * (1.0 / len(models[arch])), 0.0, 1.0).astype(np.float16)
                        del acc
                        if args.save_probs == "arch":
                            save_npy_atomic(probs_dir / arch / f"{cid}.npy", arr)
                        else:
                            arch_maps[arch] = arr

                    if args.save_probs == "blend":
                        b = blend_arch_probs(arch_maps, args.arch_mode, weights)
                        save_npy_atomic(probs_dir / "ens" / f"{cid}.npy", np.clip(b, 0.0, 1.0).astype(np.float16))
                        del b, arch_maps
                    elif args.save_probs == "none":
                        b = blend_arch_probs(arch_maps, args.arch_mode, weights)
                        if args.team_probs_dir is not None and args.team_weight > 0:
                            tp = load_team_prob(args.team_probs_dir, cid)
                            b = (1.0 - args.team_weight) * b + args.team_weight * tp
                        seg, _ = apply_lock_pp(b)
                        nib.save(nib.Nifti1Image(seg, ref_nii.affine, ref_nii.header), str(pred_dir / f"{cid}.nii.gz"))
                        del b, seg, arch_maps

                    del img_np
                    case_times.append(time.time() - tc)
                    if len(case_times) == 1 or len(case_times) % 5 == 0 or idx == len(cids):
                        gc.collect()
                        avg_c = float(np.mean(case_times))
                        print(f"  [{idx:3d}/{len(cids)}] {cid} ({case_times[-1]:.1f}s) | avg={avg_c:.1f}s | ETA={(len(cids)-idx)*avg_c/60:.1f}m", flush=True)

                except Exception as exc:
                    tb = traceback.format_exc()
                    with open(errors_log, "a") as ef:
                        ef.write(f"\n[INFER ERROR] {cid} ({cdir}):\n{tb}\n")
                    errors_list.append({"stage": "infer", "case_id": cid, "error": str(exc)})
                    print(f"  [ERROR] {cid}: {exc}", flush=True)
                    if args.strict:
                        raise
                    ref_fb = find_fallback_ref_nii(cdir) or find_fallback_ref_nii(args.input_dir / cid)
                    if args.save_probs == "none" and ref_fb is not None:
                        pred_dir.mkdir(parents=True, exist_ok=True)
                        nib.save(nib.Nifti1Image(np.zeros(ref_fb.shape, dtype=np.uint8), ref_fb.affine, ref_fb.header), str(pred_dir / f"{cid}.nii.gz"))

            del models
            gc.collect()
            torch.cuda.empty_cache()
        stage_times["infer_s"] = round(time.time() - ts, 1)

    # 4) POSTPROC (from saved probs)
    if "postproc" in stages and args.save_probs != "none":
        ts = time.time()
        print(f"\n=== STAGE: POSTPROC ({args.arch_mode.upper()} | W40 wk1 lg500 mp65 + TC/ET HYST) ===", flush=True)
        shutil.rmtree(pred_dir, ignore_errors=True)
        pred_dir.mkdir(parents=True, exist_ok=True)
        if save_arch_csv:
            for a, d in arch_pred_dirs.items():
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True, exist_ok=True)

        pp_stats = []
        for idx, cid in enumerate(cids, 1):
            cdir = resolve_case_dir(cid, (geom_dir, active_input_dir, args.input_dir))
            try:
                fdict = safe_find_case_files(cdir)
                if fdict is None:
                    raise FileNotFoundError(f"Missing modalities in {cdir}")
                ref_nii = nib.load(fdict["t1c"])
            except Exception as exc:
                ref_nii = find_fallback_ref_nii(cdir) or find_fallback_ref_nii(args.input_dir / cid)
                if ref_nii is None:
                    errors_list.append({"stage": "postproc", "case_id": cid, "error": f"No readable NIfTI header: {exc}"})
                    print(f"  [ERROR] {cid}: no readable NIfTI header ({exc})", flush=True)
                    if args.strict:
                        raise
                    continue

            try:
                if args.save_probs == "arch":
                    arch_maps = {a: np.load(probs_dir / a / f"{cid}.npy").astype(np.float32) for a in arch_names}
                    b = blend_arch_probs(arch_maps, args.arch_mode, weights)
                    for a in arch_names:
                        aseg, _ = apply_lock_pp(arch_maps[a])
                        nib.save(nib.Nifti1Image(aseg, ref_nii.affine, ref_nii.header), str(arch_pred_dirs[a] / f"{cid}.nii.gz"))
                        del aseg
                    del arch_maps
                else:
                    b = np.load(probs_dir / "ens" / f"{cid}.npy").astype(np.float32)

                if args.team_probs_dir is not None and args.team_weight > 0:
                    tp = load_team_prob(args.team_probs_dir, cid)
                    b = (1.0 - args.team_weight) * b + args.team_weight * tp

                seg, st = apply_lock_pp(b)
                nib.save(nib.Nifti1Image(seg, ref_nii.affine, ref_nii.header), str(pred_dir / f"{cid}.nii.gz"))
                st["case_id"] = cid
                st["wt_vol_cm3"] = round(float((seg > 0).sum()) / 1000.0, 3)
                pp_stats.append(st)
                del b, seg
            except Exception as exc:
                tb = traceback.format_exc()
                with open(errors_log, "a") as ef:
                    ef.write(f"\n[POSTPROC ERROR] {cid}:\n{tb}\n")
                errors_list.append({"stage": "postproc", "case_id": cid, "error": str(exc)})
                print(f"  [ERROR] {cid}: {exc}", flush=True)
                if args.strict:
                    raise
                nib.save(nib.Nifti1Image(np.zeros(ref_nii.shape, dtype=np.uint8), ref_nii.affine, ref_nii.header), str(pred_dir / f"{cid}.nii.gz"))

            if idx % 25 == 0 or idx == len(cids):
                gc.collect()
                print(f"  postproc {idx}/{len(cids)} ({time.time()-ts:.1f}s)", flush=True)

        pd.DataFrame(pp_stats).to_csv(out_dir / "postproc_stats.csv", index=False)
        stage_times["postproc_s"] = round(time.time() - ts, 1)

    # 5) ENCODE
    arch_csvs = {}
    if "encode" in stages:
        ts = time.time()
        print("\n=== STAGE: ENCODE & VALIDATE ===", flush=True)
        subprocess.run([sys.executable, str(args.encode_script), str(pred_dir), str(args.ids_csv), str(sub_path)], check=True)
        sub = pd.read_csv(sub_path)
        assert len(sub) == len(cids), f"Row mismatch: {len(sub)} vs {len(cids)}"
        assert int(sub.isna().sum().sum()) == 0, "Null values found in submission.csv!"
        print(f"[SUBMISSION OK] {sub_path} | rows={len(sub)} | nulls=0", flush=True)

        if save_arch_csv and all(d.is_dir() and any(d.glob("*.nii*")) for d in arch_pred_dirs.values()):
            for a, d in arch_pred_dirs.items():
                cp = out_dir / f"submission_{a}.csv"
                subprocess.run([sys.executable, str(args.encode_script), str(d), str(args.ids_csv), str(cp)], check=True)
                arch_csvs[a] = cp

        if not args.keep_preds:
            shutil.rmtree(pred_dir, ignore_errors=True)
            for d in arch_pred_dirs.values():
                shutil.rmtree(d, ignore_errors=True)
        stage_times["encode_s"] = round(time.time() - ts, 1)

    # 6) TRIAGE + FINALS AUDIT ADDON
    if "triage" in stages and sub_path.is_file():
        ts = time.time()
        print("\n=== STAGE: TRIAGE + AUDIT ADDON ===", flush=True)
        triage_dir.mkdir(parents=True, exist_ok=True)
        tcmd = [
            sys.executable, str(cfg.work_dir / "triage.py"),
            "--encode-script", str(args.encode_script),
            "--csv", f"ens={sub_path}",
            "--primary", "ens",
            "--images-dir", str(active_input_dir),
            "--out-dir", str(triage_dir),
        ]
        for a in arch_names:
            cp = arch_csvs.get(a, out_dir / f"submission_{a}.csv")
            if cp.is_file():
                tcmd += ["--csv", f"{a}={cp}"]
        if forensics_csv.is_file():
            tcmd += ["--forensics-csv", str(forensics_csv)]
        if repair_manifest is not None and repair_manifest.is_file():
            tcmd += ["--repair-manifest", str(repair_manifest)]
        if args.save_probs == "blend" and (probs_dir / "ens").is_dir():
            tcmd += ["--probs-dir", str(probs_dir / "ens")]
        rc = subprocess.run(tcmd, check=False).returncode
        if rc != 0:
            errors_list.append({"stage": "triage", "case_id": "ALL", "error": f"triage.py rc={rc}"})
            print(f"[WARN] triage.py exited rc={rc}", flush=True)

        addon = cfg.work_dir / "finals_triage_addon.py"
        if addon.is_file() and args.save_probs in ("arch", "blend") and probs_dir.is_dir():
            acmd = [
                sys.executable, str(addon),
                "--probs-dir", str(probs_dir),
                "--ids-csv", str(args.ids_csv),
                "--weights", args.weights,
                "--out-dir", str(out_dir / "audit_addon"),
            ]
            if (out_dir / "preflight_report.csv").is_file():
                acmd += ["--preflight-csv", str(out_dir / "preflight_report.csv")]
            if forensics_csv.is_file():
                acmd += ["--forensics-csv", str(forensics_csv)]
            if geom_report_csv.is_file():
                acmd += ["--geom-report-csv", str(geom_report_csv)]
            if args.team_probs_dir is not None and args.team_weight > 0:
                acmd += ["--team-probs-dir", str(args.team_probs_dir), "--team-weight", str(args.team_weight)]
            rc2 = subprocess.run(acmd, check=False).returncode
            if rc2 != 0:
                errors_list.append({"stage": "audit_addon", "case_id": "ALL", "error": f"finals_triage_addon.py rc={rc2}"})
        stage_times["triage_s"] = round(time.time() - ts, 1)

    manifest = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_sec": round(time.time() - t_start, 1),
        "stage_times": stage_times,
        "cases": len(cids),
        "arch_mode": args.arch_mode,
        "tta": args.tta,
        "weights": list(weights),
        "ft20m_ch_weights": [list(x) for x in LOCK_FT20M_CH_WEIGHTS] if args.arch_mode == "ft20m" else None,
        "pp": LOCK_PP,
        "team_probs_dir": str(args.team_probs_dir) if args.team_probs_dir else None,
        "team_weight": args.team_weight,
        "save_probs": args.save_probs,
        "errors": errors_list,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[FINALS PIPELINE DONE] total={manifest['total_sec']/60:.1f}m | errors={len(errors_list)} | manifest={out_dir / 'run_manifest.json'}", flush=True)
    if errors_list:
        print(f"  [ACTION REQUIRED] Check {errors_log} and manifest['errors']!", flush=True)


if __name__ == "__main__":
    main()
