import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label, center_of_mass

from config import Config
def find_case_files(d, require_seg=False):
    files = sorted(
        [f for f in Path(d).rglob("*.nii*") if f.is_file() and f.stat().st_size > 100 and not f.name.startswith("._")],
        key=lambda x: (not x.name.endswith(".nii.gz"), x.name),
    )
    out = {}
    for f in files:
        n = f.name.lower()
        if "t1c" in n:
            out.setdefault("t1c", f)
        elif "t2f" in n or "flair" in n:
            out.setdefault("flair", f)
    if "t1c" not in out and files:
        out["t1c"] = files[0]
    if "flair" not in out and files:
        out["flair"] = out.get("t1c", files[0])
    return out

cfg = Config()
sys.path.insert(0, str(cfg.encode_script.parent))
from encode_submission import decode

STRUCT = np.ones((3, 3, 3), dtype=np.uint8)
OUT_DIR = cfg.work_dir / "audit_vis"
OUT_DIR.mkdir(exist_ok=True)


def cc_stats(mask):
    lbl, n = cc_label(mask, structure=STRUCT)
    if n == 0:
        return lbl, [], 0.0
    sizes = np.bincount(lbl.ravel())[1:].tolist()
    max_dist = 0.0
    if n > 1:
        main_idx = int(np.argmax(sizes)) + 1
        c_main = np.array(center_of_mass(lbl == main_idx))
        for k in range(1, n + 1):
            if k == main_idx:
                continue
            d = float(np.linalg.norm(np.array(center_of_mass(lbl == k)) - c_main))
            max_dist = max(max_dist, d)
    return lbl, sizes, max_dist


def load_vol(path):
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)


def norm_slice(sl):
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, [1, 99.5])
    return np.clip((sl - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def save_sheet(rows, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(rows)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.3 * n), dpi=130)
    if n == 1:
        axes = np.expand_dims(axes, 0)
    fig.suptitle(title + "  |  Overlay: RED=Necrosis(1)  GREEN=Edema(2)  YELLOW=ET(3)", fontsize=11, fontweight="bold")

    test_root = cfg.data_root / "test_inputs"
    for r_idx, r in enumerate(rows):
        cid, seg, z, note = r["cid"], r["seg"], r["z"], r["note"]
        fdict = find_case_files(test_root / cid, require_seg=False)
        t1c_key = "t1c" if "t1c" in fdict else list(fdict.keys())[0]
        fl_key = "flair" if "flair" in fdict else ("t2f" if "t2f" in fdict else t1c_key)

        t1c = norm_slice(load_vol(fdict[t1c_key])[:, :, z])
        fl = norm_slice(load_vol(fdict[fl_key])[:, :, z])
        s2d = seg[:, :, z]

        rgb = np.stack([t1c, t1c, t1c], axis=-1)
        alpha = 0.55
        colors = {1: (1.0, 0.15, 0.15), 2: (0.15, 0.9, 0.25), 3: (1.0, 0.95, 0.1)}
        for cls_id, col in colors.items():
            m = s2d == cls_id
            if m.any():
                rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col)

        for c_idx, (img, lbl_t) in enumerate([
            (np.rot90(t1c), f"{cid} z={z} (T1c)"),
            (np.rot90(fl), f"{fl_key.upper()} | {note}"),
            (np.rot90(rgb), f"Overlay: NCR={r['ncr_v']} ED={r['ed_v']} ET={r['et_v']}"),
        ]):
            ax = axes[r_idx, c_idx]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(lbl_t, fontsize=8.5)
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


# 1. Audit Test Predictions (submission_safety.csv)
sub = pd.read_csv(cfg.work_dir / "submission_safety.csv")
test_root = cfg.data_root / "test_inputs"
records = []
segs_cache = {}

for idx, (_, row) in enumerate(sub.iterrows(), 1):
    if idx % 30 == 0: print(f"  audited {idx}/{len(sub)} test scans...", flush=True)
    cid = str(row["Id"])
    seg = decode(row["Prediction"])
    fdict = find_case_files(test_root / cid, require_seg=False)
    t1c = load_vol(fdict["t1c"])
    fl_key = "flair" if "flair" in fdict else ("t2f" if "t2f" in fdict else "t1c")
    fl = load_vol(fdict[fl_key])
    oob = int(((seg > 0) & (t1c == 0) & (fl == 0)).sum())

    wt_lbl, wt_sz, wt_dist = cc_stats(seg > 0)
    ncr_lbl, ncr_sz, ncr_dist = cc_stats(seg == 1)
    et_lbl, et_sz, et_dist = cc_stats(seg == 3)

    wt_tiny = sum(s < 50 for s in wt_sz)
    ncr_sites = sum(s >= 20 for s in ncr_sz)
    ncr_tiny = sum(s < 15 for s in ncr_sz)
    et_tiny = sum(s < 15 for s in et_sz)

    # Best slices for visualization
    wt_z = int(np.argmax((seg > 0).sum(axis=(0, 1)))) if (seg > 0).any() else 77
    ncr_slices = [(len(np.unique(ncr_lbl[:, :, z])) - 1, int((seg[:, :, z] == 1).sum()), z) for z in range(seg.shape[2])]
    ncr_z = max(ncr_slices)[2] if ncr_sz else wt_z

    rec = dict(
        cid=cid, oob=oob,
        wt_v=int((seg > 0).sum()), ncr_v=int((seg == 1).sum()),
        ed_v=int((seg == 2).sum()), et_v=int((seg == 3).sum()),
        n_wt=len(wt_sz), wt_tiny=wt_tiny, wt_dist=round(wt_dist, 1),
        n_ncr=len(ncr_sz), ncr_sites=ncr_sites, ncr_tiny=ncr_tiny, ncr_dist=round(ncr_dist, 1),
        n_et=len(et_sz), et_tiny=et_tiny,
        wt_z=wt_z, ncr_z=ncr_z,
    )
    records.append(rec)
    # Only keep full arrays for interesting candidates (keeps RAM tiny)
    if oob > 0 or wt_dist > 35 or et_tiny >= 5 or ncr_sites >= 2 or rec["et_v"] == 0 or rec["wt_v"] < 3000:
        segs_cache[cid] = seg

df = pd.DataFrame(records)

# 2. Quick GT baseline from half of cached training labels (229 scans)
gt_files = sorted(cfg.cache_dir.glob("*_lbl.npy"))[::2]
gt_wt_multi = gt_ncr_multi = gt_et_empty = gt_et_tiny_sum = 0
for fp in gt_files:
    g = np.load(fp)
    _, ws, _ = cc_stats(g > 0)
    _, ns, _ = cc_stats(g == 1)
    _, es, _ = cc_stats((g == 3) | (g == 4))
    gt_wt_multi += int(len(ws) >= 2)
    gt_ncr_multi += int(sum(s >= 20 for s in ns) >= 2)
    gt_et_empty += int(len(es) == 0)
    gt_et_tiny_sum += sum(s < 15 for s in es)
ng = max(len(gt_files), 1)

print("\n=== TEST PREDS (115 scans) vs TRAIN GT BASELINE ===")
print(f"Out-of-brain predicted voxels (>0): {(df['oob'] > 0).sum()} scans (max {df['oob'].max()} vox)")
print(f"Empty WT: {(df['wt_v'] == 0).sum()} | Empty NCR: {(df['ncr_v'] == 0).sum()} | Empty ET: {(df['et_v'] == 0).sum()} ({100*(df['et_v']==0).mean():.1f}% vs GT {100*gt_et_empty/ng:.1f}%)")
print(f"Multifocal WT (>=2 CCs): {(df['n_wt'] >= 2).sum()}/115 ({100*(df['n_wt']>=2).mean():.1f}% vs GT {100*gt_wt_multi/ng:.1f}%)")
print(f"Distant detached WT island (>40mm): {(df['wt_dist'] > 40).sum()}/115 (max {df['wt_dist'].max():.1f}mm)")
print(f"Multifocal Necrosis (>=2 sites >=20vox): {(df['ncr_sites'] >= 2).sum()}/115 ({100*(df['ncr_sites']>=2).mean():.1f}% vs GT {100*gt_ncr_multi/ng:.1f}%)")
print(f"Tiny speckles (<15 vox): ET avg {df['et_tiny'].mean():.2f}/scan (GT {gt_et_tiny_sum/ng:.2f}) | max ET tiny={df['et_tiny'].max()} | max NCR tiny={df['ncr_tiny'].max()}")

print("\n=== TOP 10 SUSPECT / DISTANT / NOISY SCANS ===")
suspect = df.sort_values(["oob", "wt_dist", "et_tiny", "wt_tiny"], ascending=False).head(10)
print(suspect[["cid", "oob", "n_wt", "wt_dist", "wt_tiny", "n_et", "et_tiny", "ncr_sites", "wt_v"]].to_string(index=False))

print("\n=== TOP 10 MULTIFOCAL NECROSIS SCANS ===")
multi_ncr = df.sort_values(["ncr_sites", "ncr_dist"], ascending=False).head(10)
print(multi_ncr[["cid", "ncr_sites", "n_ncr", "ncr_dist", "ncr_v", "et_v", "n_wt"]].to_string(index=False))

# 3. Render 3 visual PNG sheets
def pick_rows(sub_df, z_col, note_fn):
    out = []
    for _, r in sub_df.head(6).iterrows():
        cid = r["cid"]
        seg = segs_cache.get(cid)
        if seg is None:
            seg = decode(sub.loc[sub["Id"] == cid, "Prediction"].iloc[0])
        out.append(dict(cid=cid, seg=seg, z=int(r[z_col]), note=note_fn(r), ncr_v=int(r["ncr_v"]), ed_v=int(r["ed_v"]), et_v=int(r["et_v"])))
    return out

try:
    save_sheet(pick_rows(suspect, "wt_z", lambda r: f"WT_CC={r['n_wt']} dist={r['wt_dist']}mm ET_tiny={r['et_tiny']} OOB={r['oob']}"),
               "1. Suspect / Distant Islands / Noisy Speckles", OUT_DIR / "01_suspect_noisy_fps.png")
    save_sheet(pick_rows(multi_ncr, "ncr_z", lambda r: f"NCR_sites={r['ncr_sites']} dist={r['ncr_dist']}mm WT_CC={r['n_wt']}"),
               "2. Multifocal Necrosis Predictions", OUT_DIR / "02_multifocal_necrosis.png")
    edge = df.sort_values(["et_v", "wt_v"], ascending=True)
    save_sheet(pick_rows(edge, "wt_z", lambda r: f"WT={r['wt_v']} ET={r['et_v']} NCR={r['ncr_v']} WT_CC={r['n_wt']}"),
               "3. Small / Empty-ET Edge Cases", OUT_DIR / "03_edge_small_empty.png")
except ImportError:
    print("matplotlib not installed in venv — tables printed above; run `pip install matplotlib` if you want the PNG sheets.")
