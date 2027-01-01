import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from config import Config
from run import find_case_files


def copy_case(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / p.name)


def dice_bin(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(2.0 * np.logical_and(a, b).sum() / (sa + sb))


def save_mod(path: Path, data: np.ndarray, ref_nii):
    hdr = ref_nii.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_slope_inter(1.0, 0.0)
    nib.save(nib.Nifti1Image(data.astype(np.float32), ref_nii.affine, hdr), str(path))


def main():
    t0 = time.time()
    cfg = Config()
    tmp_root = Path("/mnt/win_data/p2p_dryrun_tmp")
    shutil.rmtree(tmp_root, ignore_errors=True)
    in_dir = tmp_root / "inputs"
    out_dir = tmp_root / "run_out"
    in_dir.mkdir(parents=True, exist_ok=True)

    cids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    skip = {"R2-0546", "R2-0096", "R2-0482", "R2-0042", "R2-0137"}
    src_cid = next(c for c in cids if c not in skip)
    src_dir = cfg.data_root / "test_inputs" / src_cid
    print(f"[DRYRUN] Base clean case: {src_cid} -> {tmp_root}", flush=True)

    def make_variant(name: str):
        d = in_dir / name
        copy_case(src_dir, d)
        return d, find_case_files(d, require_seg=False)

    # 0) Clean control
    make_variant("DRY-00_CLEAN")

    # 1) NaN + Inf inside brain ROI of t1c
    _, fd = make_variant("DRY-01_NAN_INF")
    nii = nib.load(fd["t1c"])
    arr = nii.get_fdata(dtype=np.float32).copy()
    arr[100:108, 100:108, 70:74] = np.nan
    arr[110:114, 110:114, 70:72] = np.inf
    save_mod(Path(fd["t1c"]), arr, nii)
    chk_d1 = np.asanyarray(nib.load(fd["t1c"]).dataobj)
    assert np.isnan(chk_d1).any() and np.isinf(chk_d1).any(), "DRY-01 failed to persist NaN/Inf on disk!"

    # 2) Swapped t1c <-> flair
    _, fd = make_variant("DRY-02_SWAP_T1C_FLAIR")
    p_t1c, p_fl = Path(fd["t1c"]), Path(fd["t2f"])
    tmp_p = p_t1c.with_suffix(".swap_tmp")
    shutil.move(p_t1c, tmp_p)
    shutil.move(p_fl, p_t1c)
    shutil.move(tmp_p, p_fl)

    # 3) Extreme spike on t1c + 100x scale shift on t2w
    _, fd = make_variant("DRY-03_SPIKE_SCALE")
    nii1 = nib.load(fd["t1c"])
    a1 = nii1.get_fdata(dtype=np.float32).copy()
    a1[120, 120, 75] = 1e6
    save_mod(Path(fd["t1c"]), a1, nii1)
    nii2 = nib.load(fd["t2w"])
    a2 = nii2.get_fdata(dtype=np.float32).copy() * 100.0
    save_mod(Path(fd["t2w"]), a2, nii2)

    # 4) Dead/zeroed modality (t1w)
    _, fd = make_variant("DRY-04_ZERO_T1W")
    nii = nib.load(fd["t1n"])
    save_mod(Path(fd["t1n"]), np.zeros(nii.shape, dtype=np.float32), nii)

    # 5) Voxel flip on flair only (header intact)
    _, fd = make_variant("DRY-05_FLIP_FLAIR")
    nii = nib.load(fd["t2f"])
    a = np.flip(nii.get_fdata(dtype=np.float32), axis=0).copy()
    save_mod(Path(fd["t2f"]), a, nii)

    # 6) High Gaussian noise in brain (stress-tests wk=1 speck burst)
    _, fd = make_variant("DRY-06_NOISY_T1C")
    nii = nib.load(fd["t1c"])
    a = nii.get_fdata(dtype=np.float32).copy()
    nz = a != 0
    rng = np.random.default_rng(42)
    sigma = float(np.std(a[nz])) * 0.6
    a[nz] = a[nz] + rng.normal(0.0, sigma, size=int(nz.sum())).astype(np.float32)
    save_mod(Path(fd["t1c"]), a, nii)

    # 7) Corrupt-bytes test in separate folder so we see how forensics/repair react too
    fault_in = tmp_root / "fault_input"
    fault_out = tmp_root / "fault_out"
    fd7 = fault_in / "DRY-07_BAD_BYTES"
    copy_case(src_dir, fd7)
    Path(find_case_files(fd7, require_seg=False)["t1c"]).write_bytes(b"NOT_A_NIFTI_FILE")
    fault_ids = tmp_root / "fault_ids.csv"
    pd.DataFrame({"case_id": ["DRY-07_BAD_BYTES"]}).to_csv(fault_ids, index=False)

    dry_ids = [
        "DRY-00_CLEAN", "DRY-01_NAN_INF", "DRY-02_SWAP_T1C_FLAIR",
        "DRY-03_SPIKE_SCALE", "DRY-04_ZERO_T1W", "DRY-05_FLIP_FLAIR", "DRY-06_NOISY_T1C",
    ]
    ids_csv = tmp_root / "dry_ids.csv"
    pd.DataFrame({"case_id": dry_ids}).to_csv(ids_csv, index=False)

    cmd = [
        sys.executable, "-u", str(cfg.work_dir / "finals_pipeline.py"),
        "--input-dir", str(in_dir),
        "--ids-csv", str(ids_csv),
        "--out-dir", str(out_dir),
        "--save-probs", "arch",
        "--keep-preds",
        "--stages", "forensics,repair,infer,postproc,encode,triage",
    ]
    print(f"\n[DRYRUN] Executing main 7-case pipeline...\n  {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    # Compare every sabotaged case against DRY-00_CLEAN
    ref = nib.load(str(out_dir / "preds/DRY-00_CLEAN.nii.gz")).get_fdata()
    ref_wt, ref_tc, ref_et = ref > 0, (ref == 1) | (ref == 3), ref == 3
    audit = pd.read_csv(out_dir / "audit_addon/finals_audit_report.csv").set_index("case_id")

    print("\n=== CORRUPTED-SCAN DRY RUN REPORT (vs DRY-00_CLEAN) ===", flush=True)
    for cid in dry_ids:
        p = out_dir / f"preds/{cid}.nii.gz"
        arr = nib.load(str(p)).get_fdata()
        dw = dice_bin(arr > 0, ref_wt)
        dt = dice_bin((arr == 1) | (arr == 3), ref_tc)
        de = dice_bin(arr == 3, ref_et)
        ar = audit.loc[cid]
        print(
            f"  {cid:22s} | D_vs_clean={dw:.3f}/{dt:.3f}/{de:.3f} | wt_cc={int(ar['wt_cc']):2d} (t10={int(ar['tiny_lt10']):2d}) "
            f"| {ar['tier']:11s} risk={float(ar['risk']):4.2f} | {ar['reasons']}",
            flush=True,
        )

    print("\n[DRYRUN] Testing fault isolation on DRY-07_BAD_BYTES...", flush=True)
    rc_f = subprocess.run([
        sys.executable, "-u", str(cfg.work_dir / "finals_pipeline.py"),
        "--input-dir", str(fault_in),
        "--ids-csv", str(fault_ids),
        "--out-dir", str(fault_out),
        "--save-probs", "none",
        "--stages", "forensics,repair,infer,encode",
    ], check=False).returncode
    print(f"[FAULT TEST] exit_rc={rc_f} (expected non-crash 0; inspect {fault_out}/run_manifest.json)", flush=True)
    if (fault_out / "run_manifest.json").is_file():
        print((fault_out / "run_manifest.json").read_text(), flush=True)

    print(f"\n[DRYRUN DONE] total={(time.time()-t0)/60:.1f}m | temp dir={tmp_root}", flush=True)
    print(f"  To reclaim ~1.2 GB afterward: rm -rf {tmp_root}", flush=True)


if __name__ == "__main__":
    main()
