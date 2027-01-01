import importlib.util
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import find_objects, label

ROOT = Path.home() / "p2p_round2"
spec = importlib.util.spec_from_file_location("enc", str(ROOT / "data/encode_submission.py"))
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)

gt_map = {re.search(r"(R2-\d+)", str(p), re.I).group(1).upper(): p for p in sorted((ROOT / "test_labels").rglob("*.nii*")) if re.search(r"(R2-\d+)", str(p), re.I)}
gts = {cid: (nib.load(str(p)).get_fdata() > 0) for cid, p in sorted(gt_map.items())}
struct = np.ones((3, 3, 3), dtype=np.uint8)
gt_ccs = {cid: label(g, structure=struct) for cid, g in gts.items()}
print(f"GT cases={len(gts)} | total 26-CC GT lesions={sum(n for _, n in gt_ccs.values())} (friend ref: 354)")

runs = [
    ("ens8m", "submission_final_8m_clean8x.csv"),
    ("ens10m_6040", "submission_ens10m_6040_8x.csv"),
    ("ens10m_oof2x", "submission_ens10m_oof2x_8x.csv"),
]

for name, csv in runs:
    pc = pd.read_csv(f"r2_eval_oof2x_out/per_case_{name}.csv").set_index("case_id")
    pts_65 = (
        0.2 * (0.7 * pc.WT_dice.mean() * 100 + 0.3 * (100 - pc.WT_hd95.clip(upper=100).mean()))
        + 0.2 * (0.7 * pc.TC_dice.mean() * 100 + 0.3 * (100 - pc.TC_hd95.clip(upper=100).mean()))
        + 0.25 * (0.7 * pc.ET_dice.mean() * 100 + 0.3 * (100 - pc.ET_hd95.clip(upper=100).mean()))
    )

    sens_l, fp_pts_l, fp_vols = [], [], []
    hit_tot, n_tot, fp_cc_tot, zero_fp, r546 = 0, 0, 0, 0, (0.0, 0, 0, 0)

    for _, row in pd.read_csv(csv).iterrows():
        cid = str(row.iloc[0])
        p_wt = enc.decode(row.iloc[1]) > 0
        g_wt, (g_cc, n_gt) = gts[cid], gt_ccs[cid]
        hits = sum(
            1 for k, sl in enumerate(find_objects(g_cc), 1)
            if sl is not None and np.any(p_wt[sl] & (g_cc[sl] == k))
        )
        hit_tot += hits
        n_tot += n_gt
        sens_l.append(1.0 if n_gt == 0 else hits / n_gt)

        p_cc, _ = label(p_wt, structure=struct)
        fv, fc = 0, 0
        for k, sl in enumerate(find_objects(p_cc), 1):
            if sl is None:
                continue
            comp = p_cc[sl] == k
            if not np.any(g_wt[sl] & comp):
                fv += int(comp.sum())
                fc += 1
        fv_cm3 = fv / 1000.0  # 1 mm isotropic
        fp_vols.append(fv_cm3)
        fp_cc_tot += fc
        zero_fp += int(fc == 0)
        fp_pts_l.append(max(0.0, 1.0 - fv_cm3 / 10.0))
        if cid == "R2-0546":
            r546 = (fv_cm3, fc, hits, n_gt)

    sens10 = 10.0 * float(np.mean(sens_l))
    fp10 = 10.0 * float(np.mean(fp_pts_l))
    print(
        f"{name:12s} | pts_85={pts_65 + sens10 + fp10:6.3f} "
        f"(reg={pts_65:6.3f} sens={sens10:5.3f} [{hit_tot}/{n_tot}] "
        f"fp={fp10:5.3f} [{sum(fp_vols):.2f}cm3/{fp_cc_tot}c zFP={zero_fp}/115]) | "
        f"R2-0546 FP={r546[0]:.2f}cm3/{r546[1]}c hit={r546[2]}/{r546[3]}"
    )
