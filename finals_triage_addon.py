import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label as cc_label

from finals_pipeline import LOCK_PP, STRUCT, load_team_prob


def dice_bin(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(2.0 * np.logical_and(a, b).sum() / (sa + sb))


def _load_map(csv_path: Path):
    if csv_path is None or not csv_path.is_file():
        return {}
    df = pd.read_csv(csv_path)
    return {str(r["case_id"]): r for _, r in df.iterrows()}


def _max_secondary_cc_dist_mm(lbl: np.ndarray, kept_meta: list) -> float:
    if len(kept_meta) < 2:
        return 0.0
    main_k, _, main_sl = max(kept_meta, key=lambda x: x[1])
    mc = np.argwhere(lbl[main_sl] == main_k).astype(np.float32)
    mc += np.array([main_sl[0].start, main_sl[1].start, main_sl[2].start], dtype=np.float32)
    if len(mc) > 12000:
        step = max(1, len(mc) // 8000)
        mc = mc[::step]
    max_d = 0.0
    for k, _, sl in kept_meta:
        if k == main_k:
            continue
        sc = np.argwhere(lbl[sl] == k).astype(np.float32)
        cent = sc.mean(axis=0) + np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.float32)
        d = float(np.sqrt(((mc - cent) ** 2).sum(axis=1)).min())
        if d > max_d:
            max_d = d
    return max_d


def audit_case(cid: str, probs_dir: Path, weights, team_dir, team_w: float, pf_row, fr_row, gm_row):
    has_arch = all((probs_dir / a / f"{cid}.npy").is_file() for a in ("res5", "mn5", "seg5"))
    if has_arch:
        from finals_pipeline import blend_arch_probs
        r = np.load(probs_dir / "res5" / f"{cid}.npy").astype(np.float32)
        m = np.load(probs_dir / "mn5" / f"{cid}.npy").astype(np.float32)
        s = np.load(probs_dir / "seg5" / f"{cid}.npy").astype(np.float32)
        has_ta = (probs_dir / "ta5" / f"{cid}.npy").is_file()
        rw, mw, sw = r[0] > 0.40, m[0] > 0.40, s[0] > 0.40
        dis_rm = dice_bin(rw, mw)
        dis_rs = dice_bin(rw, sw)
        dis_ms = dice_bin(mw, sw)
        if has_ta:
            t = np.load(probs_dir / "ta5" / f"{cid}.npy").astype(np.float32)
            b = blend_arch_probs({"res5": r, "mn5": m, "seg5": s, "ta5": t}, "ft20m", weights)
            tw = t[0] > 0.40
            dis_min = min(dis_rm, dis_rs, dis_ms, dice_bin(rw, tw), dice_bin(mw, tw), dice_bin(sw, tw))
            del t, tw
        else:
            b = weights[0] * r + weights[1] * m + weights[2] * s
            dis_min = min(dis_rm, dis_rs, dis_ms)
        et_dis_min = min(
            dice_bin(r[2] > 0.50, m[2] > 0.50),
            dice_bin(r[2] > 0.50, s[2] > 0.50),
            dice_bin(m[2] > 0.50, s[2] > 0.50),
        )
        del r, m, s, rw, mw, sw
    else:
        b = np.load(probs_dir / "ens" / f"{cid}.npy").astype(np.float32)
        dis_rm = dis_rs = dis_ms = dis_min = et_dis_min = np.nan

    dis_team = np.nan
    if team_dir is not None and team_w > 0:
        tp = load_team_prob(team_dir, cid)
        dis_team = dice_bin(b[0] > 0.40, tp[0] > 0.40)
        b = (1.0 - team_w) * b + team_w * tp
        del tp

    wt_p = b[0]
    lbl, n = cc_label(wt_p > LOCK_PP["det_thr"], structure=STRUCT)

    kept_vol = 0
    kept_cc = 0
    tiny_lt10 = 0
    dropped_lg_cnt = 0
    dropped_lg_vol = 0
    dropped_bord_cnt = 0
    dropped_bord_max_mp = 0.0
    kept_bord_cnt = 0
    kept_bord_min_mp = 1.0
    kept_bord_vol = 0
    diffuse_lg_cnt = 0
    diffuse_lg_min_mp = 1.0
    best_sc, best_cid, best_sl = -1.0, None, None
    kept_meta = []

    if n > 0:
        for k, sl in enumerate(find_objects(lbl), 1):
            if sl is None:
                continue
            comp = lbl[sl] == k
            vol = int(comp.sum())
            if vol < LOCK_PP["wk"]:
                continue
            mp = float(wt_p[sl][comp].mean())
            if vol >= LOCK_PP["lg_min_vol"]:
                if mp > best_sc:
                    best_sc, best_cid, best_sl = mp, k, sl
                if mp < LOCK_PP["lg_thr"]:
                    dropped_lg_cnt += 1
                    dropped_lg_vol += vol
                    if mp >= 0.58:
                        dropped_bord_cnt += 1
                        dropped_bord_max_mp = max(dropped_bord_max_mp, mp)
                    continue
                if mp <= 0.72:
                    kept_bord_cnt += 1
                    kept_bord_min_mp = min(kept_bord_min_mp, mp)
                    kept_bord_vol += vol
                if vol >= 1500 and mp < 0.78:
                    diffuse_lg_cnt += 1
                    diffuse_lg_min_mp = min(diffuse_lg_min_mp, mp)

            kept_meta.append((k, vol, sl))
            kept_vol += vol
            kept_cc += 1
            if vol < 10:
                tiny_lt10 += 1

    keep_top_fired = bool(LOCK_PP["keep_top_if_empty"] and (not kept_meta) and (best_cid is not None))
    if keep_top_fired:
        kept_meta = [(best_cid, int((lbl[best_sl] == best_cid).sum()), best_sl)]
        kept_cc = 1
        kept_vol = kept_meta[0][1]

    max_cc_dist_mm = _max_secondary_cc_dist_mm(lbl, kept_meta)

    reasons = []
    risk = 0.0
    if keep_top_fired:
        reasons.append("KEEP_TOP_FIRED")
        risk += 3.0
    if tiny_lt10 >= 8:
        reasons.append(f"SPECK_BURST({tiny_lt10})")
        risk += 2.0 + 0.05 * tiny_lt10
    if kept_bord_cnt > 0:
        reasons.append(f"KEPT_BORDER_MP({kept_bord_min_mp:.3f},{kept_bord_vol/1000:.1f}cm3)")
        risk += 1.5
    if dropped_bord_cnt > 0:
        reasons.append(f"DROP_BORDER_MP({dropped_bord_max_mp:.3f})")
        risk += 1.2
    if diffuse_lg_cnt > 0:
        reasons.append(f"DIFFUSE_LG({diffuse_lg_cnt},min={diffuse_lg_min_mp:.3f})")
        risk += 1.4
    if dropped_lg_cnt > 0:
        reasons.append(f"DROP_LG({dropped_lg_cnt},{dropped_lg_vol/1000:.1f}cm3)")
        risk += 0.5
    if max_cc_dist_mm >= 35.0:
        reasons.append(f"DISTANT_CC({max_cc_dist_mm:.1f}mm)")
        risk += 1.3
    if np.isfinite(dis_min) and dis_min < 0.90:
        reasons.append(f"ARCH_DIS(min={dis_min:.3f})")
        risk += 1.8 * (0.90 - dis_min) * 10.0
    if np.isfinite(dis_team) and dis_team < 0.88:
        reasons.append(f"TEAM_DIS({dis_team:.3f})")
        risk += 2.0
    if kept_cc >= 6:
        reasons.append(f"MANY_CC({kept_cc})")
        risk += 0.3

    # Unified upstream signals (geom guard, forensics, preflight)
    gm_status = str(gm_row["status"]) if gm_row is not None else ""
    gm_actions = str(gm_row["actions"]) if (gm_row is not None and pd.notna(gm_row["actions"])) else ""
    if gm_status == "AUTO_FIXED":
        reasons.append(f"GEOM:{gm_actions}")
        risk += 1.6
    elif gm_status == "FLAG_MANUAL":
        reasons.append(f"GEOM:{gm_actions}")
        risk += 3.0

    if fr_row is not None:
        sev = str(fr_row.get("severity", ""))
        if sev == "RED":
            reasons.append("FORENSICS_RED")
            risk += 3.0
        elif sev == "YELLOW":
            reasons.append("FORENSICS_YELLOW")
            risk += 1.2

    if pf_row is not None and str(pf_row.get("status", "")) == "FLAG":
        pflags = str(pf_row.get("flags", ""))
        for tok in [t for t in pflags.split("|") if t]:
            if any(x in tok for x in ("CORRUPT_LOAD", "MISSING_MODALITY", "ALL_ZERO")):
                reasons.append(f"PF_{tok}")
                risk += 3.0
            elif "NAN_OR_INF" in tok:
                reasons.append(f"PF_{tok}")
                risk += 2.5
            elif "LOW_SP_T1N_T1C" in tok:
                reasons.append(f"PF_{tok}")
                risk += 0.5 if gm_status == "AUTO_FIXED" else 2.6
            elif "MASK_MISALIGN" in tok:
                reasons.append(f"PF_{tok}")
                risk += 0.5 if gm_status == "AUTO_FIXED" else 2.6
            elif "EXTREME_SPIKE" in tok:
                reasons.append(f"PF_{tok}")
                risk += 1.3
            elif "SCALE_HIGH" in tok or "NEG_VALUES" in tok:
                reasons.append(f"PF_{tok}")
                risk += 0.6

    tier = "HIGH_REVIEW" if risk >= 2.5 else ("FLAG_CHECK" if risk >= 1.2 else "AUTO_ACCEPT")
    return {
        "case_id": cid,
        "tier": tier,
        "risk": round(risk, 3),
        "wt_vol_cm3": round(kept_vol / 1000.0, 3),
        "wt_cc": kept_cc,
        "tiny_lt10": tiny_lt10,
        "max_cc_dist_mm": round(max_cc_dist_mm, 1),
        "dropped_lg_cnt": dropped_lg_cnt,
        "dropped_lg_cm3": round(dropped_lg_vol / 1000.0, 3),
        "kept_bord_cnt": kept_bord_cnt,
        "kept_bord_min_mp": round(kept_bord_min_mp, 3) if kept_bord_cnt else np.nan,
        "dropped_bord_cnt": dropped_bord_cnt,
        "dropped_bord_max_mp": round(dropped_bord_max_mp, 3) if dropped_bord_cnt else np.nan,
        "diffuse_lg_cnt": diffuse_lg_cnt,
        "diffuse_lg_min_mp": round(diffuse_lg_min_mp, 3) if diffuse_lg_cnt else np.nan,
        "keep_top_fired": int(keep_top_fired),
        "dis_rm": round(dis_rm, 3) if np.isfinite(dis_rm) else np.nan,
        "dis_rs": round(dis_rs, 3) if np.isfinite(dis_rs) else np.nan,
        "dis_ms": round(dis_ms, 3) if np.isfinite(dis_ms) else np.nan,
        "dis_min": round(dis_min, 3) if np.isfinite(dis_min) else np.nan,
        "et_dis_min": round(et_dis_min, 3) if np.isfinite(et_dis_min) else np.nan,
        "dis_team": round(dis_team, 3) if np.isfinite(dis_team) else np.nan,
        "reasons": ";".join(reasons),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-dir", type=Path, required=True)
    ap.add_argument("--ids-csv", type=Path, required=True)
    ap.add_argument("--weights", type=str, default="0.40,0.25,0.35")
    ap.add_argument("--team-probs-dir", type=Path, default=None)
    ap.add_argument("--team-weight", type=float, default=0.0)
    ap.add_argument("--preflight-csv", type=Path, default=None)
    ap.add_argument("--forensics-csv", type=Path, default=None)
    ap.add_argument("--geom-report-csv", type=Path, default=None)
    ap.add_argument("--eval-csv", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = tuple(float(x) for x in args.weights.split(","))
    cids = pd.read_csv(args.ids_csv).iloc[:, 0].astype(str).tolist()
    pf_map = _load_map(args.preflight_csv)
    fr_map = _load_map(args.forensics_csv)
    gm_map = _load_map(args.geom_report_csv)

    with ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(
            lambda c: audit_case(
                c, args.probs_dir, weights, args.team_probs_dir, args.team_weight,
                pf_map.get(c), fr_map.get(c), gm_map.get(c),
            ),
            cids,
        ))

    df = pd.DataFrame(rows).sort_values("risk", ascending=False).reset_index(drop=True)
    out_csv = args.out_dir / "finals_audit_report.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n=== FINALS AUDIT ADDON ({len(df)} cases, {(time.time()-t0):.1f}s) ===", flush=True)
    print(df["tier"].value_counts().to_dict(), flush=True)
    print("--- TOP 12 FLAGGED CASES ---", flush=True)
    for _, r in df.head(12).iterrows():
        print(f"  {r['case_id']:14s} | {r['tier']:11s} risk={r['risk']:4.2f} | cc={r['wt_cc']:2d} (t10={r['tiny_lt10']:2d}, d={r['max_cc_dist_mm']:4.1f}) | dis={r['dis_min']} | {r['reasons']}", flush=True)

    if args.eval_csv is not None and args.eval_csv.is_file():
        ev = pd.read_csv(args.eval_csv)
        m = df.merge(ev, on="case_id", how="inner")
        flagged = m["tier"] != "AUTO_ACCEPT"
        high_fp = m["fp_cm3"] >= 0.45
        bad_hd = m["wt_hd95"] >= 25.0
        print("\n--- OFFLINE VALIDATION vs eval_csv ---", flush=True)
        print(f"  Flagged (HIGH+FLAG): {int(flagged.sum())}/{len(m)} ({100*flagged.mean():.1f}%)", flush=True)
        print(f"  Catch FP>=0.45cm3:   {int((flagged & high_fp).sum())}/{int(high_fp.sum())}", flush=True)
        print(f"  Catch WH>=25mm:      {int((flagged & bad_hd).sum())}/{int(bad_hd.sum())}", flush=True)
        for _, r in m.sort_values("fp_cm3", ascending=False).head(8).iterrows():
            print(f"    {r['case_id']}: FP={r['fp_cm3']:5.2f} WH={r['wt_hd95']:4.1f} d={r['max_cc_dist_mm']:4.1f} | {r['tier']:11s} risk={r['risk']:4.2f} | {r['reasons']}", flush=True)

    print(f"[SAVED] {out_csv}", flush=True)


if __name__ == "__main__":
    main()
