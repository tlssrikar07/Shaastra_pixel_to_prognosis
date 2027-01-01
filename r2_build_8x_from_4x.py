import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import Config
from r2_infer_ft15m import build_ckpt_plan, save_npy_atomic
from run import find_case_files, load_checkpoint, load_modalities, predict_volume


class FlipProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, x):
        d0 = float((x[0, 0, -1, 0, 0] - x[0, 0, 0, 0, 0]).item())
        d1 = float((x[0, 1, 0, -1, 0] - x[0, 1, 0, 0, 0]).item())
        d2 = float((x[0, 2, 0, 0, -1] - x[0, 2, 0, 0, 0]).item())
        if abs(d0) < 0.5 or abs(d1) < 0.5 or abs(d2) < 0.5:
            self.seen.append("NON_FLIP")
        else:
            self.seen.append((d0 < 0, d1 < 0, d2 < 0))
        return torch.zeros((x.shape[0], 3) + x.shape[2:], device=x.device, dtype=x.dtype)


def detect_comp_flips(cfg: Config, device: torch.device):
    D, H, W = (int(v) for v in cfg.patch_size)
    dummy = np.zeros((4, D, H, W), dtype=np.float32)
    dummy[0] = np.arange(D, dtype=np.float32)[:, None, None]
    dummy[1] = np.arange(H, dtype=np.float32)[None, :, None]
    dummy[2] = np.arange(W, dtype=np.float32)[None, None, :]

    probe = FlipProbe().to(device).eval()
    predict_volume(probe, dummy, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="4x")
    s4 = list(probe.seen)
    probe.seen.clear()
    predict_volume(probe, dummy, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="8x")
    s8 = list(probe.seen)
    del probe
    torch.cuda.empty_cache()

    print(f"[PROBE] 4x flips ({len(s4)}): {s4}", flush=True)
    print(f"[PROBE] 8x flips ({len(s8)}): {s8}", flush=True)
    if any(not isinstance(f, tuple) for f in s4 + s8):
        raise RuntimeError("Detected non-flip TTA transform; aborting Stage 2 safely.")
    set4, set8 = set(s4), set(s8)
    if len(set4) != 4 or len(set8) != 8 or not set4.issubset(set8):
        raise RuntimeError(f"Unexpected flip sets: |4x|={len(set4)}, |8x|={len(set8)}, subset={set4.issubset(set8)}")
    return sorted(set8 - set4)


def predict_flips(m, img_np, cfg: Config, device: torch.device, flips):
    acc = None
    for flags in flips:
        axes = tuple(i + 1 for i in range(3) if flags[i])
        x_in = np.ascontiguousarray(np.flip(img_np, axis=axes)) if axes else img_np
        p = predict_volume(m, x_in, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="none")
        assert p.shape[0] == 3 and p.shape[1:] == img_np.shape[1:], f"Bad pred shape: {p.shape}"
        if axes:
            p = np.ascontiguousarray(np.flip(p, axis=axes))
        acc = p if acc is None else (acc + p)
        del p, x_in
    return acc * (1.0 / len(flips))


def verify_equiv(cfg: Config, ckpt_path: Path, cid: str, comp_flips, device: torch.device):
    test_root = cfg.data_root / "test_inputs"
    img_np = load_modalities(find_case_files(test_root / cid, require_seg=False))
    _, m = load_checkpoint(ckpt_path, cfg, device)
    p4 = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="4x")
    pc = predict_flips(m, img_np, cfg, device, comp_flips)
    p8_rec = 0.5 * (p4 + pc)
    p8_ref = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode="8x")
    del m, img_np
    torch.cuda.empty_cache()

    diff = np.abs(p8_rec - p8_ref)
    mean_d, max_d = float(diff.mean()), float(diff.max())
    print(f"[EQUIV] {cid} ({ckpt_path.name}): mean_diff={mean_d:.6f} max_diff={max_d:.6f}", flush=True)
    if mean_d >= 5e-4 or max_d >= 1e-2:
        raise RuntimeError(f"Equivalence check failed: mean={mean_d:.6f}, max={max_d:.6f}")


def main():
    in_dir = Path("/mnt/win_data/p2p_r2_ft15m_4x")
    out_dir = Path("/mnt/win_data/p2p_r2_ft15m_8x")
    assert (in_dir / "timing.json").is_file(), f"Missing Stage 1 output: {in_dir}/timing.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ("res5", "mn5", "seg5"):
        (out_dir / arch).mkdir(exist_ok=True)

    free_gb = shutil.disk_usage(out_dir).free / 1e9
    print(f"[DISK] {out_dir} free={free_gb:.1f} GB (needs ~18.5 GB)", flush=True)
    assert free_gb >= 22.0, f"Insufficient disk space on {out_dir}: {free_gb:.1f} GB free"

    cfg = Config()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    plan = build_ckpt_plan(cfg)
    test_ids = pd.read_csv(cfg.data_root / "test_case_ids.csv").iloc[:, 0].astype(str).tolist()
    test_root = cfg.data_root / "test_inputs"

    comp_flips = detect_comp_flips(cfg, device)
    print(f"[COMP4] Running complementary flips: {comp_flips}", flush=True)
    verify_equiv(cfg, plan["res5"][0], test_ids[0], comp_flips, device)

    models = {}
    for arch, paths in plan.items():
        lst = []
        for p in paths:
            _, m = load_checkpoint(p, cfg, device)
            m.to("cpu")
            lst.append(m)
        models[arch] = lst
    torch.cuda.empty_cache()

    arch_time = {"res5": [], "mn5": [], "seg5": []}
    case_time = []
    skipped = 0
    t0 = time.time()
    print(f"\n[BUILD 8x] {len(test_ids)} cases | 4x + comp4 -> {out_dir}", flush=True)

    for idx, cid in enumerate(test_ids, 1):
        missing = [a for a in ("res5", "mn5", "seg5") if not (out_dir / a / f"{cid}.npy").is_file()]
        if not missing:
            skipped += 1
            continue

        tc = time.time()
        img_np = load_modalities(find_case_files(test_root / cid, require_seg=False))
        for arch in missing:
            p4_path = in_dir / arch / f"{cid}.npy"
            assert p4_path.is_file(), f"Missing 4x map: {p4_path}"
            ta = time.time()
            acc = None
            for m in models[arch]:
                m.to(device)
                pc = predict_flips(m, img_np, cfg, device, comp_flips)
                m.to("cpu")
                acc = pc if acc is None else (acc + pc)
                del pc
            p_comp = acc * (1.0 / len(models[arch]))
            del acc
            p4 = np.load(p4_path).astype(np.float32)
            p8 = np.clip(0.5 * (p4 + p_comp), 0.0, 1.0).astype(np.float16)
            del p4, p_comp
            save_npy_atomic(out_dir / arch / f"{cid}.npy", p8)
            del p8
            arch_time[arch].append(time.time() - ta)

        del img_np
        dt_c = time.time() - tc
        case_time.append(dt_c)
        if idx == 1 or len(case_time) % 5 == 0 or idx == len(test_ids):
            gc.collect()
            avg_c = float(np.mean(case_time))
            eta_m = ((len(test_ids) - idx) * avg_c) / 60.0
            print(
                f"  [{idx:3d}/{len(test_ids)}] {cid} ({dt_c:.1f}s) | avg={avg_c:.1f}s/case "
                f"| elapsed={(time.time()-t0)/60:.1f}m | ETA={eta_m:.1f}m | skipped={skipped}",
                flush=True,
            )

    t4 = json.loads((in_dir / "timing.json").read_text())
    summary = {
        "tta": "8x_from_4x_plus_comp4",
        "comp_flips": [list(f) for f in comp_flips],
        "cases_total": len(test_ids),
        "cases_run": len(case_time),
        "cases_skipped": skipped,
        "comp4_elapsed_min": (time.time() - t0) / 60.0,
        "comp4_mean_sec_per_case": float(np.mean(case_time)) if case_time else 0.0,
        "comp4_arch_mean_sec": {a: (float(np.mean(v)) if v else 0.0) for a, v in arch_time.items()},
        "est_full_8x_min_115": (
            t4["est_115_cases_min"] + (float(np.mean(case_time)) * 115 / 60.0)
            if case_time else 0.0
        ),
    }
    (out_dir / "timing.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE 8x] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
