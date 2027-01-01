import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import find_objects, label as cc_label

from config import Config
from dataset import build_dataset_and_folds
from fast_data import prepare_npy_cache
from losses_metrics import _dice, _hd95_3d, postprocess_probs
from run import load_checkpoint, predict_volume

STRUCT = np.ones((3, 3, 3), dtype=np.uint8)
CACHE_DIR_NAME = "oof_cache_457_v2"


def eval_case_full(seg: np.ndarray, gt: np.ndarray) -> dict:
    p_wt, g_wt = seg > 0, gt > 0
    p_tc, g_tc = (seg == 1) | (seg == 3), (gt == 1) | (gt == 3) | (gt == 4)
    p_et, g_et = seg == 3, (gt == 3) | (gt == 4)

    wt_d, tc_d, et_d = _dice(p_wt, g_wt), _dice(p_tc, g_tc), _dice(p_et, g_et)
    mean_d = (wt_d + tc_d + et_d) / 3.0

    gt_cc, n_gt = cc_label(g_wt, structure=STRUCT)
    if n_gt == 0:
        lesion_sens = 1.0
    else:
        detected = sum(
            1 for cid, sl in enumerate(find_objects(gt_cc), start=1)
            if sl is not None and np.any(p_wt[sl] & (gt_cc[sl] == cid))
        )
        lesion_sens = detected / n_gt

    pr_cc, _ = cc_label(p_wt, structure=STRUCT)
    fp_vol = 0
    for cid, sl in enumerate(find_objects(pr_cc), start=1):
        if sl is None:
            continue
        comp = pr_cc[sl] == cid
        if not np.any(g_wt[sl] & comp):
            fp_vol += int(comp.sum())
    fp_score = float(np.exp(-fp_vol / 1000.0))

    hd_wt = _hd95_3d(p_wt, g_wt)
    hd_tc = _hd95_3d(p_tc, g_tc)
    hd_et = _hd95_3d(p_et, g_et)
    mean_hd = (hd_wt + hd_tc + hd_et) / 3.0
    hd_score = float(np.exp(-min(mean_hd, 100.0) / 30.0))
    comp = 0.50 * mean_d + 0.20 * hd_score + 0.15 * lesion_sens + 0.15 * fp_score

    return {
        "comp": comp,
        "mean_dice": mean_d,
        "wt_dice": wt_d,
        "tc_dice": tc_d,
        "et_dice": et_d,
        "mean_hd95": mean_hd,
        "wt_hd95": hd_wt,
        "tc_hd95": hd_tc,
        "et_hd95": hd_et,
        "ls": lesion_sens,
        "fp_vol": float(fp_vol),
        "et_fp": float((not g_et.any()) and p_et.any()),
        "et_fn": float(g_et.any() and (not p_et.any())),
    }


def _hyst_cc(mask: np.ndarray, prob: np.ndarray, seed_thr: float, min_keep: int = 20) -> np.ndarray:
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    if n == 0:
        return out
    for cid, sl in enumerate(find_objects(lbl), start=1):
        if sl is None:
            continue
        comp = lbl[sl] == cid
        if int(comp.sum()) >= min_keep and float(prob[sl][comp].max()) >= seed_thr:
            out[sl] |= comp
    return out


def _filter_cc_local(mask: np.ndarray, prob: np.ndarray, min_vol: int, conf_thr: float, min_keep: int = 20) -> np.ndarray:
    lbl, n = cc_label(mask, structure=STRUCT)
    out = np.zeros_like(mask, dtype=bool)
    if n == 0:
        return out
    for cid, sl in enumerate(find_objects(lbl), start=1):
        if sl is None:
            continue
        comp = lbl[sl] == cid
        vol = int(comp.sum())
        if vol >= min_vol or (vol >= min_keep and float(prob[sl][comp].max()) >= conf_thr):
            out[sl] |= comp
    return out


def apply_pp(probs: np.ndarray, spec: dict) -> np.ndarray:
    if spec["mode"] == "orig":
        return postprocess_probs(probs, **spec["pp"])

    wt_p, tc_p, et_p = probs[0], probs[1], probs[2]
    p = spec["pp"]
    if p["wt_seed"] > 0:
        wt_clean = _hyst_cc(wt_p > p["wt_thr"], wt_p, p["wt_seed"], min_keep=p["wt_min_keep"])
    else:
        wt_clean = _filter_cc_local(wt_p > p["wt_thr"], wt_p, p["min_wt_cc"], p["cc_conf_thr"], min_keep=20)

    tc_raw = (tc_p > p["tc_thr"]) & wt_clean
    if p["tc_seed"] > 0:
        tc_clean = _hyst_cc(tc_raw, tc_p, p["tc_seed"], min_keep=p["tc_min_keep"])
    else:
        tc_clean = _filter_cc_local(tc_raw, tc_p, p["min_tc_cc"], p["cc_conf_thr"], min_keep=15)

    et_raw = (et_p > p["et_thr"]) & tc_clean
    if p["et_seed"] > 0:
        et_mask = _hyst_cc(et_raw, et_p, p["et_seed"], min_keep=p["et_min_keep"])
    else:
        et_mask = et_raw.copy()
        et_vol = int(et_mask.sum())
        if 0 < et_vol < p["min_et_vol"] and float(et_p[et_mask].max()) < p["et_conf_thr"]:
            et_mask[:] = False

    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2
    seg[tc_clean] = 1
    seg[et_mask] = 3
    return seg


def collect_cache(cfg: Config, tta_mode: str):
    out_root = cfg.work_dir / CACHE_DIR_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    items, fold_map = build_dataset_and_folds(cfg.data_root, cfg.work_dir, cfg.n_splits, cfg.seed)
    prepare_npy_cache(items, cfg.cache_dir)

    ckpt_plan = {
        0: {"res_main": cfg.ckpt_dir / "resunet_fold0_best.pt", "mednext": cfg.ckpt_dir / "mednext_fold0_best.pt"},
        1: {
            "res_ft": cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold1_best.pt",
            "res_fresh": cfg.work_dir / "checkpoints_resunet_fresh_bak/resunet_fold1_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold1_best.pt",
        },
        2: {
            "res_ft": cfg.work_dir / "checkpoints_resunet_ft_bak/resunet_fold2_best.pt",
            "res_fresh": cfg.work_dir / "checkpoints_resunet_fresh_bak/resunet_fold2_best.pt",
            "mednext": cfg.ckpt_dir / "mednext_fold2_best.pt",
        },
        3: {"res_main": cfg.ckpt_dir / "resunet_fold3_best.pt", "mednext": cfg.ckpt_dir / "mednext_fold3_best.pt"},
        4: {"res_main": cfg.ckpt_dir / "resunet_fold4_best.pt", "mednext": cfg.ckpt_dir / "mednext_fold4_best.pt"},
    }
    for f, d in ckpt_plan.items():
        for k, cp in d.items():
            assert cp.is_file(), f"Missing Fold {f} {k}: {cp}"

    t0 = time.time()
    checked_equiv = False
    for fold in range(cfg.n_splits):
        val_items = [it for it in items if fold_map[it["case_id"]] == fold]
        todo = [it for it in val_items if not (out_root / it["case_id"] / "meta.json").is_file()]
        if not todo:
            print(f"[COLLECT] Fold {fold}: all {len(val_items)} cached, skipping.", flush=True)
            continue

        models = {}
        for k, cp in ckpt_plan[fold].items():
            _, m = load_checkpoint(cp, cfg, device)
            m.to("cpu")
            models[k] = m
        torch.cuda.empty_cache()
        print(f"[COLLECT] Fold {fold}: {len(todo)}/{len(val_items)} todo | keys={list(models)} | TTA={tta_mode}", flush=True)

        for idx, it in enumerate(todo, 1):
            cid = it["case_id"]
            img_np = np.load(cfg.cache_dir / f"{cid}_img.npy").astype(np.float32)
            gt = np.load(cfg.cache_dir / f"{cid}_lbl.npy").astype(np.uint8)
            fg_mask = gt > 0
            probs_u8 = {}
            for k, m in models.items():
                m.to(device)
                p = predict_volume(m, img_np, cfg.patch_size, cfg.sw_overlap, device, cfg.sw_batch_size, tta_mode=tta_mode)
                m.to("cpu")
                pu8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
                probs_u8[k] = pu8
                fg_mask |= (pu8.max(axis=0) >= 26)
                del p
            del img_np

            cdir = out_root / cid
            cdir.mkdir(exist_ok=True)
            if fg_mask.any():
                coords = np.argwhere(fg_mask)
                pad = 4
                z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
                z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, gt.shape)
                if not checked_equiv and (gt > 0).any():
                    checked_equiv = True
                    avg_f = np.mean([v.astype(np.float32) / 255.0 for v in probs_u8.values()], axis=0)
                    r_f = eval_case_full(postprocess_probs(avg_f), gt)
                    r_c = eval_case_full(postprocess_probs(avg_f[:, z0:z1, y0:y1, x0:x1]), gt[z0:z1, y0:y1, x0:x1])
                    del avg_f
                    assert abs(r_f["comp"] - r_c["comp"]) < 1e-4 and abs(r_f["mean_hd95"] - r_c["mean_hd95"]) < 1e-3, (
                        f"BBox mismatch! full={r_f} crop={r_c}"
                    )
                    print(f"[COLLECT] BBox exact verified: comp {r_f['comp']:.4f}, hd95 {r_f['mean_hd95']:.2f}", flush=True)
                for k, v in probs_u8.items():
                    np.save(cdir / f"{k}.npy", np.ascontiguousarray(v[:, z0:z1, y0:y1, x0:x1]))
                np.save(cdir / "gt.npy", np.ascontiguousarray(gt[z0:z1, y0:y1, x0:x1]))
            else:
                for k in probs_u8:
                    np.save(cdir / f"{k}.npy", np.zeros((3, 2, 2, 2), dtype=np.uint8))
                np.save(cdir / "gt.npy", np.zeros((2, 2, 2), dtype=np.uint8))

            (cdir / "meta.json").write_text(json.dumps({"case_id": cid, "fold": fold, "keys": list(probs_u8)}))
            del probs_u8, gt, fg_mask
            if idx % 20 == 0 or idx == len(todo):
                gc.collect()
                print(f"  Fold {fold}: {idx}/{len(todo)} ({(time.time()-t0)/60:.1f}m)", flush=True)

        del models
        gc.collect()
        torch.cuda.empty_cache()

    total_mb = sum(p.stat().st_size for p in out_root.rglob("*.npy")) / 1e6
    print(f"[COLLECT DONE] {out_root} | {total_mb:.0f} MB | {(time.time()-t0)/60:.1f}m", flush=True)


def load_all_cases(cache_root: Path):
    cases = []
    nbytes = 0
    for mf in sorted(cache_root.glob("*/meta.json")):
        meta = json.loads(mf.read_text())
        cdir = mf.parent
        probs = {k: np.load(cdir / f"{k}.npy") for k in meta["keys"]}
        gt = np.load(cdir / "gt.npy")
        nbytes += sum(v.nbytes for v in probs.values()) + gt.nbytes
        cases.append({"case_id": meta["case_id"], "fold": meta["fold"], "probs": probs, "gt": gt})
    print(f"[LOAD] {len(cases)} cases into RAM ({nbytes/1e6:.0f} MB)", flush=True)
    return cases


def get_res_prob(probs: dict, fold: int, f1_mode: str, f2_mode: str) -> np.ndarray:
    if fold == 1:
        mode = f1_mode
    elif fold == 2:
        mode = f2_mode
    else:
        return probs["res_main"].astype(np.float32) / 255.0
    if mode == "ft":
        return probs["res_ft"].astype(np.float32) / 255.0
    if mode == "fresh":
        return probs["res_fresh"].astype(np.float32) / 255.0
    return 0.5 * (probs["res_ft"].astype(np.float32) + probs["res_fresh"].astype(np.float32)) / 255.0


def run_eval(label: str, cases: list, f1_mode: str, f2_mode: str, w_res: float, w_mn: float, spec: dict):
    rows = []
    den = w_res + w_mn
    for c in cases:
        if w_res > 0 and w_mn > 0:
            p = (w_res * get_res_prob(c["probs"], c["fold"], f1_mode, f2_mode) + w_mn * (c["probs"]["mednext"].astype(np.float32) / 255.0)) / den
        elif w_res > 0:
            p = get_res_prob(c["probs"], c["fold"], f1_mode, f2_mode)
        else:
            p = c["probs"]["mednext"].astype(np.float32) / 255.0
        rows.append(eval_case_full(apply_pp(p, spec), c["gt"]))

    def avg(k):
        return float(np.mean([r[k] for r in rows]))

    def tot(k):
        return int(np.sum([r[k] for r in rows]))

    print(
        f"{label:30s} | comp={avg('comp'):.4f} | dice={avg('mean_dice'):.4f} "
        f"(WT {avg('wt_dice'):.4f} TC {avg('tc_dice'):.4f} ET {avg('et_dice'):.4f}) | "
        f"hd95={avg('mean_hd95'):5.2f} (W {avg('wt_hd95'):5.2f} T {avg('tc_hd95'):4.2f} E {avg('et_hd95'):4.2f}) | "
        f"LS={avg('ls'):.3f} fpV={avg('fp_vol'):5.1f} | ET_FP={tot('et_fp'):2d} ET_FN={tot('et_fn'):2d}",
        flush=True,
    )
    return avg("comp"), avg("mean_dice"), avg("mean_hd95")


def analyze_cache(cfg: Config):
    cases = load_all_cases(cfg.work_dir / CACHE_DIR_NAME)
    oof2x_pp = {
        "wt_thr": 0.50, "tc_thr": 0.50, "et_thr": 0.45,
        "min_wt_cc": 260, "min_tc_cc": 120, "min_et_vol": 100,
        "cc_conf_thr": 0.82, "et_conf_thr": 0.80,
    }
    bak55_pp = {
        "wt_thr": 0.55, "tc_thr": 0.55, "et_thr": 0.55,
        "min_wt_cc": 200, "min_tc_cc": 80, "min_et_vol": 100,
        "cc_conf_thr": 0.88, "et_conf_thr": 0.80,
    }
    spec_oof = {"mode": "orig", "pp": oof2x_pp}
    spec_55 = {"mode": "orig", "pp": bak55_pp}

    print("\n=== 1) FOLD 1 RESUNET: FT vs FRESH vs 50/50 BLEND (n=92) ===", flush=True)
    f1_cases = [c for c in cases if c["fold"] == 1]
    for m in ("ft", "fresh", "blend"):
        run_eval(f"F1 resunet({m})", f1_cases, m, "ft", 1.0, 0.0, spec_oof)
    for m in ("ft", "fresh", "blend"):
        run_eval(f"F1 ens({m}+mn 1:0.5)", f1_cases, m, "ft", 1.0, 0.5, spec_oof)

    print("\n=== 2) FOLD 2 RESUNET: FT vs FRESH vs 50/50 BLEND (n=91) ===", flush=True)
    f2_cases = [c for c in cases if c["fold"] == 2]
    for m in ("ft", "fresh", "blend"):
        run_eval(f"F2 resunet({m})", f2_cases, "ft", m, 1.0, 0.0, spec_oof)
    for m in ("ft", "fresh", "blend"):
        run_eval(f"F2 ens({m}+mn 1:0.5)", f2_cases, "ft", m, 1.0, 0.5, spec_oof)

    print("\n=== 3) ARCH WEIGHTS SWEEP (ALL 457, F1=ft, F2=ft vs blend) ===", flush=True)
    for tag, fm1, fm2 in [("FT+FT", "ft", "ft"), ("FT+BLEND", "ft", "blend"), ("BLEND+BLEND", "blend", "blend")]:
        for wr, wm in [(1.0, 0.0), (1.0, 0.5), (0.6, 0.4), (0.5, 0.5), (0.0, 1.0)]:
            if tag != "FT+FT" and (wr == 0.0 or (wr == 1.0 and wm == 0.0)):
                continue
            run_eval(f"{tag} w={wr}:{wm}", cases, fm1, fm2, wr, wm, spec_oof)

    print("\n=== 4) POST-PROCESSING: ORIG BYPASS vs 3D HYSTERESIS (ALL 457, FT+FT, w=1.0:0.5) ===", flush=True)
    run_eval("ORIG oof2x (50/50/45)", cases, "ft", "ft", 1.0, 0.5, spec_oof)
    run_eval("ORIG bak55 (55/55/55)", cases, "ft", "ft", 1.0, 0.5, spec_55)

    def hspec(wt_t=0.50, tc_t=0.50, et_t=0.45, wt_s=0.0, tc_s=0.0, et_s=0.0, wk=20, tk=15, ek=20):
        return {
            "mode": "hyst",
            "pp": {
                "wt_thr": wt_t, "tc_thr": tc_t, "et_thr": et_t,
                "min_wt_cc": 260, "min_tc_cc": 120, "min_et_vol": 100,
                "cc_conf_thr": 0.82, "et_conf_thr": 0.80,
                "wt_seed": wt_s, "tc_seed": tc_s, "et_seed": et_s,
                "wt_min_keep": wk, "tc_min_keep": tk, "et_min_keep": ek,
            },
        }

    for ws in (0.70, 0.75, 0.80, 0.85):
        run_eval(f"WT_hyst low=0.50 seed={ws:.2f}", cases, "ft", "ft", 1.0, 0.5, hspec(wt_t=0.50, wt_s=ws))
    for ws in (0.75, 0.80):
        run_eval(f"WT_hyst low=0.55 seed={ws:.2f}", cases, "ft", "ft", 1.0, 0.5, hspec(wt_t=0.55, wt_s=ws))
    for es in (0.70, 0.75, 0.80, 0.85):
        run_eval(f"ET_hyst low=0.45 seed={es:.2f}", cases, "ft", "ft", 1.0, 0.5, hspec(et_t=0.45, et_s=es))
    for et_t, es in [(0.50, 0.75), (0.50, 0.80), (0.55, 0.75), (0.55, 0.80)]:
        run_eval(f"ET_hyst low={et_t:.2f} seed={es:.2f}", cases, "ft", "ft", 1.0, 0.5, hspec(et_t=et_t, et_s=es))
    for ws, ts, es in [(0.75, 0.70, 0.75), (0.75, 0.75, 0.80), (0.80, 0.75, 0.80), (0.80, 0.80, 0.80)]:
        run_eval(f"ALL_hyst {ws:.2f}/{ts:.2f}/{es:.2f}", cases, "ft", "ft", 1.0, 0.5, hspec(wt_s=ws, tc_s=ts, et_s=es))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["collect", "analyze", "both"], required=True)
    ap.add_argument("--tta", default="2x")
    args = ap.parse_args()
    cfg = Config()
    if args.step in ("collect", "both"):
        collect_cache(cfg, args.tta)
    if args.step in ("analyze", "both"):
        analyze_cache(cfg)
