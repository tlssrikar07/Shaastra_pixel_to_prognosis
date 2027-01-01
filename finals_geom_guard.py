import argparse
import itertools
import json
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import Config
from dataset import _resolve_nifti

MODS = ("t1n", "t1c", "t2w", "t2f")
PAIRS = [(MODS[i], MODS[j]) for i in range(4) for j in range(i + 1, 4)]
NON_ID_FLIPS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
ID_PERM = MODS
PURE_T1_SWAP = ("t1c", "t1n", "t2w", "t2f")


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


def find_mods(case_dir: Path):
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
    }
    return None if any(out[k] is None for k in MODS) else out


def _mask_dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else float(2.0 * int((a & b).sum()) / s)


def _pairwise_spearman(vols: dict) -> dict:
    ds = {m: vols[m][::4, ::4, ::4] for m in MODS}
    corr = {}
    for a, b in PAIRS:
        va, vb = ds[a], ds[b]
        ok = np.isfinite(va) & np.isfinite(vb) & (va > 0) & (vb > 0)
        if int(ok.sum()) < 100 or float(np.std(va[ok])) == 0.0 or float(np.std(vb[ok])) == 0.0:
            val = float("nan")
        else:
            val = float(spearmanr(va[ok], vb[ok])[0])
        corr[(a, b)] = val
        corr[(b, a)] = val
    return corr


def _perm_l1(perm, corr: dict, tpl: dict):
    tot = 0.0
    for idx_i in range(4):
        for idx_j in range(idx_i + 1, 4):
            ca, cb = MODS[idx_i], MODS[idx_j]
            val = corr[(perm[idx_i], perm[idx_j])]
            if not np.isfinite(val):
                return float("inf")
            tot += abs(val - tpl[f"{ca}-{cb}"])
    return tot


def load_template(path: Path) -> dict:
    return json.loads(path.read_text())["spearman_median"]


def check_and_repair_case(
    cid: str,
    src_dir: Path,
    geom_out_dir: Path,
    tpl: dict,
    auto_fix: bool = True,
    flip_out_thr: float = 0.985,
    flip_cons_thr: float = 0.988,
    flip_fix_min: float = 0.990,
    flip_gain_min: float = 0.020,
    swap_margin_min: float = 0.80,
    swap_best_max: float = 2.20,
):
    fd = find_mods(src_dir)
    if fd is None:
        return {"case_id": cid, "status": "SKIPPED_INCOMPLETE", "actions": "", "min_mask_dice": np.nan, "id_l1": np.nan, "best_l1": np.nan, "swap_margin": np.nan, "best_perm": ""}

    niis, vols = {}, {}
    for m in MODS:
        try:
            nii = nib.load(fd[m])
            arr = nii.get_fdata(dtype=np.float32)
        except Exception:
            return {"case_id": cid, "status": "SKIPPED_CORRUPT", "actions": f"CORRUPT:{m}", "min_mask_dice": np.nan, "id_l1": np.nan, "best_l1": np.nan, "swap_margin": np.nan, "best_perm": ""}
        if not np.isfinite(arr).any() or float(np.nanstd(arr)) == 0.0:
            return {"case_id": cid, "status": "SKIPPED_INCOMPLETE", "actions": f"FLAT_OR_BAD:{m}", "min_mask_dice": np.nan, "id_l1": np.nan, "best_l1": np.nan, "swap_margin": np.nan, "best_perm": ""}
        niis[m] = nii
        vols[m] = arr

    shapes = {vols[m].shape for m in MODS}
    if len(shapes) != 1:
        return {"case_id": cid, "status": "FLAG_MANUAL", "actions": "SHAPE_MISMATCH", "min_mask_dice": np.nan, "id_l1": np.nan, "best_l1": np.nan, "swap_margin": np.nan, "best_perm": ""}

    actions = []
    status = "OK"
    flipped_mods = {}  # src_mod -> flipped raw array

    # Step 1: Consensus axis-flip detection & repair (align anatomy before swap check)
    masks = {m: np.isfinite(vols[m]) & (vols[m] > 0) for m in MODS}
    dmat = np.ones((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(i + 1, 4):
            d = _mask_dice(masks[MODS[i]], masks[MODS[j]])
            dmat[i, j] = dmat[j, i] = d
    min_md = float(dmat.min())

    if min_md < flip_out_thr:
        found_outlier = False
        for i in range(4):
            others = [j for j in range(4) if j != i]
            cons_min = min(dmat[others[0], others[1]], dmat[others[0], others[2]], dmat[others[1], others[2]])
            out_max = max(dmat[i, j] for j in others)
            if cons_min >= flip_cons_thr and out_max < flip_cons_thr:
                found_outlier = True
                om = MODS[i]
                maj = (masks[MODS[others[0]]].astype(np.uint8) + masks[MODS[others[1]]].astype(np.uint8) + masks[MODS[others[2]]].astype(np.uint8)) >= 2
                orig_d = _mask_dice(masks[om], maj)
                best_d, best_ax = orig_d, None
                for ax in NON_ID_FLIPS:
                    fd_score = _mask_dice(np.flip(masks[om], axis=ax), maj)
                    if fd_score > best_d:
                        best_d, best_ax = fd_score, ax
                if best_ax is not None and best_d >= flip_fix_min and (best_d - orig_d) >= flip_gain_min:
                    vols[om] = np.ascontiguousarray(np.flip(vols[om], axis=best_ax))
                    if auto_fix:
                        raw = np.asanyarray(niis[om].dataobj).copy()
                        flipped_mods[om] = np.ascontiguousarray(np.flip(raw, axis=best_ax))
                        actions.append(f"AUTO_UNFLIP:{om}:ax{best_ax}({orig_d:.3f}->{best_d:.3f})")
                        status = "AUTO_FIXED"
                    else:
                        actions.append(f"WOULD_UNFLIP:{om}:ax{best_ax}({orig_d:.3f}->{best_d:.3f})")
                        status = "FLAG_MANUAL"
                else:
                    actions.append(f"MASK_MISALIGN_UNRESOLVED:{om}({orig_d:.3f}->best={best_d:.3f})")
                    status = "FLAG_MANUAL"
                break
        if not found_outlier:
            actions.append(f"MASK_MISALIGN_UNRESOLVED(min={min_md:.3f})")
            status = "FLAG_MANUAL"

    # Step 2: 24-permutation pairwise Spearman swap detection & safe repair
    corr = _pairwise_spearman(vols)
    id_l1 = _perm_l1(ID_PERM, corr, tpl)
    scored = sorted(((_perm_l1(p, corr, tpl), p) for p in itertools.permutations(MODS)), key=lambda x: x[0])
    best_l1, best_perm = scored[0]
    margin = (id_l1 - best_l1) if (np.isfinite(id_l1) and np.isfinite(best_l1)) else float("nan")
    final_perm = ID_PERM

    if best_perm != ID_PERM and np.isfinite(margin) and margin >= swap_margin_min and best_l1 <= swap_best_max:
        if best_perm == PURE_T1_SWAP:
            actions.append(f"POSSIBLE_T1N_T1C_SWAP(id={id_l1:.2f},best={best_l1:.2f})")
            if status != "AUTO_FIXED":
                status = "FLAG_MANUAL"
        else:
            # Occam's razor: prefer fewer displaced modalities when T1n/T1c Spearman profiles nearly tie
            alt_t1 = (best_perm[1], best_perm[0], best_perm[2], best_perm[3])
            alt_l1 = _perm_l1(alt_t1, corr, tpl)
            moved_best = sum(c != s for c, s in zip(MODS, best_perm))
            moved_alt = sum(c != s for c, s in zip(MODS, alt_t1))
            if alt_t1 != ID_PERM and (alt_l1 - best_l1) < 0.60 and moved_alt < moved_best:
                best_perm = alt_t1
                best_l1 = alt_l1
                margin = id_l1 - best_l1
            final_perm = best_perm
            desc = ",".join(f"{c}<-{s}" for c, s in zip(MODS, final_perm) if c != s)
            if auto_fix:
                actions.append(f"AUTO_UNSWAP:{desc}(l1:{id_l1:.2f}->{best_l1:.2f})")
                status = "AUTO_FIXED"
            else:
                actions.append(f"WOULD_UNSWAP:{desc}(l1:{id_l1:.2f}->{best_l1:.2f})")
                status = "FLAG_MANUAL"

    if auto_fix and (flipped_mods or final_perm != ID_PERM):
        dst_dir = geom_out_dir / cid
        dst_dir.mkdir(parents=True, exist_ok=True)
        for canon_m, src_m in zip(MODS, final_perm):
            src_path = Path(fd[src_m])
            ext = ".nii.gz" if src_path.name.lower().endswith(".nii.gz") else ".nii"
            dst_path = dst_dir / f"{cid}_{canon_m}{ext}"
            if src_m in flipped_mods:
                nib.save(nib.Nifti1Image(flipped_mods[src_m], niis[src_m].affine, niis[src_m].header), str(dst_path))
            else:
                shutil.copy2(src_path, dst_path)

    return {
        "case_id": cid,
        "status": status,
        "actions": ";".join(actions),
        "min_mask_dice": round(min_md, 4),
        "id_l1": round(id_l1, 3) if np.isfinite(id_l1) else np.nan,
        "best_l1": round(best_l1, 3) if np.isfinite(best_l1) else np.nan,
        "swap_margin": round(margin, 3) if np.isfinite(margin) else np.nan,
        "best_perm": ",".join(final_perm) if final_perm != ID_PERM else "ID",
    }


def build_template(out_path: Path):
    t0 = time.time()
    cfg = Config()
    cids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    in_dir = cfg.data_root / "test_inputs"
    vecs = {f"{a}-{b}": [] for a, b in PAIRS}
    for cid in cids:
        fd = find_mods(in_dir / cid)
        assert fd is not None, f"Missing mods in clean R2 case {cid}"
        vols = {m: nib.load(fd[m]).get_fdata(dtype=np.float32) for m in MODS}
        corr = _pairwise_spearman(vols)
        for a, b in PAIRS:
            vecs[f"{a}-{b}"].append(corr[(a, b)])

    tpl_med = {k: round(float(np.nanmedian(v)), 4) for k, v in vecs.items()}
    tpl_stats = {
        k: {
            "median": round(float(np.nanmedian(v)), 4),
            "p05": round(float(np.nanpercentile(v, 5)), 4),
            "p95": round(float(np.nanpercentile(v, 95)), 4),
        }
        for k, v in vecs.items()
    }
    payload = {"n_cases": len(cids), "spearman_median": tpl_med, "spearman_stats": tpl_stats}
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[TEMPLATE] Built {out_path} from {len(cids)} R2 cases in {time.time()-t0:.1f}s", flush=True)
    print("  medians:", tpl_med, flush=True)

    # Validate 0 false flips / 0 false swaps on clean R2
    rows = [check_and_repair_case(cid, in_dir / cid, out_path.parent, tpl_med, auto_fix=False) for cid in cids]
    df = pd.DataFrame(rows)
    bad = df[df["status"] != "OK"]
    print(f"[CLEAN VALIDATION] {len(df)-len(bad)}/{len(df)} OK | flagged={len(bad)} | min_mask_dice_min={df['min_mask_dice'].min():.4f} | max_id_l1={df['id_l1'].max():.3f} | max_swap_margin={df['swap_margin'].max():.3f}", flush=True)
    if len(bad):
        print(bad[["case_id", "status", "min_mask_dice", "id_l1", "best_l1", "swap_margin", "actions"]].to_string(index=False), flush=True)


def run_geom_guard(cids, input_dir: Path, geom_out_dir: Path, out_csv: Path, template_path: Path, auto_fix: bool = True):
    t0 = time.time()
    assert template_path.is_file(), f"Missing Spearman template: {template_path}"
    tpl = load_template(template_path)
    geom_out_dir.mkdir(parents=True, exist_ok=True)
    rows = [check_and_repair_case(cid, input_dir / cid, geom_out_dir, tpl, auto_fix=auto_fix) for cid in cids]
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    n_fix = int((df["status"] == "AUTO_FIXED").sum())
    n_man = int((df["status"] == "FLAG_MANUAL").sum())
    print(f"\n=== GEOM GUARD ({len(df)} cases, {time.time()-t0:.1f}s | AUTO_FIXED={n_fix} FLAG_MANUAL={n_man}) ===", flush=True)
    for _, r in df[df["status"].isin(["AUTO_FIXED", "FLAG_MANUAL", "SKIPPED_CORRUPT"])].iterrows():
        print(f"  {r['case_id']:22s} | {r['status']:15s} | md={r['min_mask_dice']} l1={r['id_l1']}->{r['best_l1']} | {r['actions']}", flush=True)
    print(f"[SAVED] {out_csv}", flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-template", action="store_true")
    ap.add_argument("--template", type=Path, default=Path("r2_spearman_template.json"))
    args = ap.parse_args()
    if args.build_template:
        build_template(args.template)


if __name__ == "__main__":
    main()
