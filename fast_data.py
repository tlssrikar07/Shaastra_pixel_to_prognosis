import time
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import label as cc_label, find_objects
import torch
from torch.utils.data import Dataset

from dataset import load_modalities


def clean_modalities(img: np.ndarray) -> np.ndarray:
    """Clip extreme z-score MRI intensity spikes while preserving zero background."""
    nz = img != 0
    return np.where(nz, np.clip(img, -5.0, 5.0), 0.0).astype(np.float32)


def crop_to_brain(img: np.ndarray, pad: int = 4):
    _, H, W, D = img.shape
    mask = np.any(img != 0, axis=0)
    if not mask.any():
        return img, (0, H, 0, W, 0, D)

    h_idx = np.where(mask.any(axis=(1, 2)))[0]
    w_idx = np.where(mask.any(axis=(0, 2)))[0]
    d_idx = np.where(mask.any(axis=(0, 1)))[0]
    h0, h1 = max(0, int(h_idx[0]) - pad), min(H, int(h_idx[-1]) + 1 + pad)
    w0, w1 = max(0, int(w_idx[0]) - pad), min(W, int(w_idx[-1]) + 1 + pad)
    d0, d1 = max(0, int(d_idx[0]) - pad), min(D, int(d_idx[-1]) + 1 + pad)
    return img[:, h0:h1, w0:w1, d0:d1], (h0, h1, w0, w1, d0, d1)


def prepare_npy_cache(items, cache_dir: Path):
    """One-time crop + float16 .npy + lesion-component bbox cache in /tmp (~3-4 min)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        it for it in items
        if not (cache_dir / f"{it['case_id']}_img.npy").exists()
        or not (cache_dir / f"{it['case_id']}_boxes.npy").exists()
    ]
    if not missing:
        print(f"Cache ready: {len(items)} cases in {cache_dir}", flush=True)
        return

    t0 = time.time()
    print(f"Caching {len(missing)}/{len(items)} cropped scans + lesion boxes to {cache_dir}...", flush=True)
    struct = np.ones((3, 3, 3), dtype=np.uint8)
    for idx, it in enumerate(missing, start=1):
        img = clean_modalities(load_modalities(it["files"]))
        lbl = nib.load(it["label"]).get_fdata().astype(np.uint8)
        crop_img, (h0, h1, w0, w1, d0, d1) = crop_to_brain(img, pad=4)
        crop_lbl = lbl[h0:h1, w0:w1, d0:d1]

        # Extract tight 3D bounding box of every disconnected tumor lesion for uniform LS sampling
        cc, n_cc = cc_label(crop_lbl > 0, structure=struct)
        boxes = []
        if n_cc > 0:
            for sl in find_objects(cc):
                if sl is not None:
                    boxes.append([sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, sl[2].start, sl[2].stop])
        boxes_arr = np.array(boxes, dtype=np.int16) if boxes else np.zeros((0, 6), dtype=np.int16)

        np.save(cache_dir / f"{it['case_id']}_img.npy", crop_img.astype(np.float16))
        np.save(cache_dir / f"{it['case_id']}_lbl.npy", crop_lbl.astype(np.uint8))
        np.save(cache_dir / f"{it['case_id']}_boxes.npy", boxes_arr)
        if idx % 50 == 0 or idx == len(missing):
            print(f"  Cached {idx}/{len(missing)} ({time.time() - t0:.0f}s)", flush=True)


class FastBrainTumorDataset(Dataset):
    def __init__(self, items, cache_dir: Path, patch_size=(112, 112, 112), fg_prob=0.85):
        self.items = items
        self.cache_dir = Path(cache_dir)
        self.patch_size = patch_size
        self.fg_prob = fg_prob

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cid = self.items[idx]["case_id"]
        img = np.load(self.cache_dir / f"{cid}_img.npy").astype(np.float32)
        lbl = np.load(self.cache_dir / f"{cid}_lbl.npy")
        boxes = np.load(self.cache_dir / f"{cid}_boxes.npy")

        ph, pw, pd_ = self.patch_size
        _, h, w, d = img.shape
        pad_h, pad_w, pad_d = max(0, ph - h), max(0, pw - w), max(0, pd_ - d)
        if pad_h or pad_w or pad_d:
            img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w), (0, pad_d)), mode="constant")
            _, h, w, d = img.shape

        use_fg = (np.random.rand() < self.fg_prob) and (len(boxes) > 0)
        if use_fg:
            r = np.random.rand()
            et_mask = (lbl == 3) | (lbl == 4)
            if r < 0.45 and et_mask.any():
                # 45%: Enhancing tumor centered
                coords = np.argwhere(et_mask)
                ch, cw, cd = coords[np.random.randint(len(coords))]
            elif r < 0.85:
                # 40%: Uniform lesion-component sampling (tiny satellite lesions = equal weight)
                b = boxes[np.random.randint(len(boxes))]
                ch = np.random.randint(int(b[0]), max(int(b[0]) + 1, int(b[1])))
                cw = np.random.randint(int(b[2]), max(int(b[2]) + 1, int(b[3])))
                cd = np.random.randint(int(b[4]), max(int(b[4]) + 1, int(b[5])))
            else:
                # 15%: Random WT foreground voxel
                coords = np.argwhere(lbl > 0)
                ch, cw, cd = coords[np.random.randint(len(coords))]

            jh = np.random.randint(-ph // 3, ph // 3 + 1)
            jw = np.random.randint(-pw // 3, pw // 3 + 1)
            jd = np.random.randint(-pd_ // 3, pd_ // 3 + 1)
            h0 = int(np.clip(ch - ph // 2 + jh, 0, h - ph))
            w0 = int(np.clip(cw - pw // 2 + jw, 0, w - pw))
            d0 = int(np.clip(cd - pd_ // 2 + jd, 0, d - pd_))
        else:
            h0 = np.random.randint(0, h - ph + 1)
            w0 = np.random.randint(0, w - pw + 1)
            d0 = np.random.randint(0, d - pd_ + 1)

        img_p = img[:, h0:h0 + ph, w0:w0 + pw, d0:d0 + pd_]
        lbl_p = lbl[h0:h0 + ph, w0:w0 + pw, d0:d0 + pd_]

        # 1. Random 3D flips
        for axis in (0, 1, 2):
            if np.random.rand() < 0.5:
                img_p = np.flip(img_p, axis=axis + 1)
                lbl_p = np.flip(lbl_p, axis=axis)

        # 2. Random 90-degree cubic rotations
        if ph == pw == pd_ and np.random.rand() < 0.5:
            k = np.random.randint(1, 4)
            ax = [(0, 1), (0, 2), (1, 2)][np.random.randint(3)]
            img_p = np.rot90(img_p, k=k, axes=(ax[0] + 1, ax[1] + 1))
            lbl_p = np.rot90(lbl_p, k=k, axes=ax)

        img_p = np.ascontiguousarray(img_p, dtype=np.float32)
        lbl_p = np.ascontiguousarray(lbl_p)
        nz = img_p != 0

        # 3. Safe MRI Gamma contrast augmentation
        if np.random.rand() < 0.35:
            for c in range(4):
                nz_c = nz[c]
                if nz_c.any():
                    vals = img_p[c, nz_c]
                    mn, mx = float(vals.min()), float(vals.max())
                    rng = mx - mn
                    if rng > 1e-5:
                        gamma = np.random.uniform(0.7, 1.5)
                        normed = np.clip((vals - mn) / rng, 0.0, 1.0)
                        img_p[c, nz_c] = (normed ** gamma) * rng + mn

        # 4. Smooth 3D MRI bias-field shading (clinical scanner robustness)
        if np.random.rand() < 0.25:
            gh = np.linspace(-1.0, 1.0, ph, dtype=np.float32)[:, None, None]
            gw = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :, None]
            gd = np.linspace(-1.0, 1.0, pd_, dtype=np.float32)[None, None, :]
            a, b_, c_ = np.random.uniform(-0.15, 0.15, size=3).astype(np.float32)
            field = np.exp(a * gh + b_ * gw + c_ * gd)[None, ...]
            img_p = np.where(nz, img_p * field, 0.0).astype(np.float32)

        # 5. Per-modality scale + shift
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.85, 1.15, size=(4, 1, 1, 1)).astype(np.float32)
            shift = np.random.uniform(-0.1, 0.1, size=(4, 1, 1, 1)).astype(np.float32)
            img_p = np.where(nz, img_p * scale + shift, 0.0).astype(np.float32)

        # 6. Mild Gaussian noise
        if np.random.rand() < 0.25:
            sigma = np.random.uniform(0.01, 0.08)
            noise = np.random.normal(0.0, sigma, size=img_p.shape).astype(np.float32)
            img_p = np.where(nz, img_p + noise, 0.0).astype(np.float32)

        wt = (lbl_p > 0).astype(np.float32)
        tc = ((lbl_p == 1) | (lbl_p == 3) | (lbl_p == 4)).astype(np.float32)
        et = ((lbl_p == 3) | (lbl_p == 4)).astype(np.float32)
        target = np.stack([wt, tc, et], axis=0)
        return torch.from_numpy(img_p), torch.from_numpy(target)
