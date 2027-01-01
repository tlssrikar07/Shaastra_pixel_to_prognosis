from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import Dataset


def _resolve_nifti(path: Path):
    """Returns path if it's a valid file, or the inner .nii/.nii.gz if path is a folder."""
    if path.is_file() and path.stat().st_size > 0:
        return str(path)
    if path.is_dir():
        inner = [
            f for f in path.rglob("*.nii*")
            if f.is_file() and not f.name.startswith("._") and f.stat().st_size > 0
        ]
        if inner:
            inner.sort(key=lambda f: (0 if f.name.endswith(".nii.gz") else 1, f.name))
            return str(inner[0])
    return None


def find_case_files(case_dir: Path, require_seg: bool = True):
    entries = [p for p in case_dir.iterdir() if not p.name.startswith("._")]

    def pick(token):
        for p in entries:
            if token in p.name.lower():
                resolved = _resolve_nifti(p)
                if resolved is not None:
                    return resolved
        return None

    fdict = {k: pick(k) for k in ("t1n", "t1c", "t2w", "t2f", "seg")}
    required = ["t1n", "t1c", "t2w", "t2f"] + (["seg"] if require_seg else [])
    return None if any(fdict[k] is None for k in required) else fdict


def load_modalities(file_dict: dict) -> np.ndarray:
    vols = [nib.load(file_dict[m]).get_fdata().astype(np.float32) for m in ("t1n", "t1c", "t2w", "t2f")]
    img = np.stack(vols, axis=0)  # (4, 240, 240, 155)
    for c in range(4):
        mask = img[c] > 0
        if np.any(mask):
            img[c, mask] = (img[c, mask] - img[c, mask].mean()) / (img[c, mask].std() + 1e-8)
            img[c, ~mask] = 0.0
    return img


def seg_to_regions(seg: np.ndarray) -> np.ndarray:
    """{0,1,2,3} -> (3, H, W, D) float32 [WT, TC, ET]."""
    wt = (seg > 0).astype(np.float32)
    tc = ((seg == 1) | (seg == 3)).astype(np.float32)
    et = (seg == 3).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)


def build_dataset_and_folds(data_root: Path, work_dir: Path, n_splits: int = 5, seed: int = 42):
    train_root = data_root / "train"
    case_dirs = {p.name: p for p in train_root.iterdir() if p.is_dir()}
    df = pd.read_csv(data_root / "train_manifest.csv")
    id_col = "case_id" if "case_id" in df.columns else df.columns[0]

    items, skipped = [], []
    for cid in df[id_col].astype(str):
        if cid not in case_dirs:
            skipped.append(cid)
            continue
        fdict = find_case_files(case_dirs[cid], require_seg=True)
        if fdict is None:
            skipped.append(cid)
            continue
        items.append({"case_id": cid, "files": fdict, "label": fdict["seg"]})

    folds_csv = work_dir / "stratified_folds.csv"
    if folds_csv.exists():
        df_f = pd.read_csv(folds_csv)
        fold_map = dict(zip(df_f["case_id"], df_f["fold"]))
        if len(fold_map) == len(items) and all(it["case_id"] in fold_map for it in items):
            print(f"Loaded {len(items)} valid cases (skipped {len(skipped)}) | Folds cached.", flush=True)
            return items, fold_map

    print(f"Building stratified {n_splits}-fold split for {len(items)} cases...", flush=True)
    strata = []
    for it in items:
        seg = nib.load(it["label"]).get_fdata()
        strata.append(f"{int(np.any(seg == 3))}_{int(np.sum(seg > 0) > 50000)}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(items, strata)):
        for i in val_idx:
            fold_map[items[i]["case_id"]] = fold_idx

    pd.DataFrame({"case_id": list(fold_map.keys()), "fold": list(fold_map.values())}).to_csv(folds_csv, index=False)
    print(f"Resolved {len(items)} valid cases (skipped {len(skipped)}).", flush=True)
    return items, fold_map


class BrainTumorDataset(Dataset):
    def __init__(self, items: list, patch_size: tuple = (128, 128, 128), is_train: bool = True):
        self.items = items
        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def _crop_patch(self, img, lbl):
        _, H, W, D = img.shape
        ph, pw, pd_ = self.patch_size
        if np.random.rand() < 0.5:
            fg = np.argwhere(lbl[0, ::4, ::4, ::4] > 0)
            if len(fg) > 0:
                c = fg[np.random.randint(len(fg))] * 4
                sh = np.clip(c[0] - ph // 2, 0, H - ph)
                sw = np.clip(c[1] - pw // 2, 0, W - pw)
                sd = np.clip(c[2] - pd_ // 2, 0, D - pd_)
                return img[:, sh:sh+ph, sw:sw+pw, sd:sd+pd_], lbl[:, sh:sh+ph, sw:sw+pw, sd:sd+pd_]
        sh = np.random.randint(0, H - ph + 1)
        sw = np.random.randint(0, W - pw + 1)
        sd = np.random.randint(0, D - pd_ + 1)
        return img[:, sh:sh+ph, sw:sw+pw, sd:sd+pd_], lbl[:, sh:sh+ph, sw:sw+pw, sd:sd+pd_]

    def _augment(self, img, lbl):
        for axis in (1, 2, 3):
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=axis)
                lbl = np.flip(lbl, axis=axis)
        if np.random.rand() < 0.5:
            k = np.random.randint(1, 4)
            img = np.rot90(img, k=k, axes=(1, 2))
            lbl = np.rot90(lbl, k=k, axes=(1, 2))
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1, size=(4, 1, 1, 1)).astype(np.float32)
            shift = np.random.uniform(-0.1, 0.1, size=(4, 1, 1, 1)).astype(np.float32)
            img = img * scale + shift
        if np.random.rand() < 0.2:
            img = img + np.random.normal(0.0, 0.05, img.shape).astype(np.float32)
        return np.ascontiguousarray(img), np.ascontiguousarray(lbl)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = load_modalities(it["files"])
        seg = nib.load(it["label"]).get_fdata().astype(np.uint8)
        lbl = seg_to_regions(seg)
        if self.is_train:
            img, lbl = self._crop_patch(img, lbl)
            img, lbl = self._augment(img, lbl)
        return torch.from_numpy(img), torch.from_numpy(lbl)
