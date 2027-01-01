import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc_label, find_objects, binary_erosion
from scipy.spatial import cKDTree


def batch_dice_boundary_topk_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Region-weighted Batch Soft Dice + Boundary-Weighted Top-K Focal BCE (direct HD95 & ET boost)."""
    logits_f = logits.float()
    targets_f = targets.float()
    probs = torch.sigmoid(logits_f)

    # 1. Region-weighted Batch-Level Soft Dice: [WT=1.0, TC=1.2, ET=1.4]
    dims = (0, 2, 3, 4)
    inter = (probs * targets_f).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
    dice_per_ch = 1.0 - (2.0 * inter + eps) / (denom + eps)
    ch_weights = torch.tensor([1.0, 1.2, 1.4], device=logits.device, dtype=torch.float32)
    dice_loss = (dice_per_ch * ch_weights).sum() / ch_weights.sum()

    # 2. Exact 3D morphological boundary shell (dilation - erosion) on GPU
    dilated = F.max_pool3d(targets_f, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool3d(-targets_f, kernel_size=3, stride=1, padding=1)
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    voxel_w = 1.0 + 3.0 * boundary

    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1.0 - pt) ** 2.0) * bce * voxel_w

    # 3. Blend global mean + Top-15% hardest voxels (OHEM for borders & satellite FPs)
    flat = focal.reshape(-1)
    k = max(1, int(0.15 * flat.numel()))
    topk_loss = torch.topk(flat, k, sorted=False).values.mean()
    cls_loss = 0.5 * flat.mean() + 0.5 * topk_loss
    return dice_loss + cls_loss


def compute_loss(out, targets: torch.Tensor) -> torch.Tensor:
    if isinstance(out, dict):
        loss = batch_dice_boundary_topk_loss(out["logits"], targets)
        aux_list = out.get("ds") or out.get("aux") or []
        weight = 0.5
        total_w = 1.0
        for aux in aux_list:
            t_ds = (
                F.interpolate(targets, size=aux.shape[2:], mode="nearest")
                if aux.shape[2:] != targets.shape[2:]
                else targets
            )
            loss = loss + weight * batch_dice_boundary_topk_loss(aux, t_ds)
            total_w += weight
            weight *= 0.5
        return loss / total_w
    return batch_dice_boundary_topk_loss(out, targets)


def _filter_cc(mask: np.ndarray, prob: np.ndarray, min_vol: int, conf_thr: float, min_keep: int = 20) -> np.ndarray:
    struct = np.ones((3, 3, 3), dtype=np.uint8)
    labeled, n_comp = cc_label(mask, structure=struct)
    clean = np.zeros_like(mask, dtype=bool)
    if n_comp > 0:
        for cid, sl in enumerate(find_objects(labeled), start=1):
            if sl is None:
                continue
            comp = labeled[sl] == cid
            vol = int(comp.sum())
            if vol >= min_vol or (vol >= min_keep and float(prob[sl][comp].max()) >= conf_thr):
                clean[sl] |= comp
    return clean


def postprocess_probs(
    probs: np.ndarray,
    min_wt_cc: int = 150,
    min_tc_cc: int = 50,
    min_et_vol: int = 100,
    wt_thr: float = 0.50,
    tc_thr: float = 0.55,
    et_thr: float = 0.55,
    cc_conf_thr: float = 0.82,
    et_conf_thr: float = 0.80,
    min_keep_cc: int = 20,
) -> np.ndarray:
    """Nested WT/TC/ET reconstruction with 3-region confidence-gated CC & Empty-ET filtering."""
    wt_prob, tc_prob, et_prob = probs[0], probs[1], probs[2]

    wt_clean = _filter_cc(wt_prob > wt_thr, wt_prob, min_wt_cc, cc_conf_thr, min_keep=min_keep_cc)
    tc_raw = (tc_prob > tc_thr) & wt_clean
    tc_clean = _filter_cc(tc_raw, tc_prob, min_tc_cc, cc_conf_thr, min_keep=15)
    et_mask = (et_prob > et_thr) & tc_clean

    # Empty-ET rule: drop uncertain small ET specks back to NCR (label 1), preserving TC
    et_vol = int(et_mask.sum())
    if 0 < et_vol < min_et_vol and float(et_prob[et_mask].max()) < et_conf_thr:
        et_mask[:] = False

    seg = np.zeros(wt_clean.shape, dtype=np.uint8)
    seg[wt_clean] = 2  # Edema (WT - TC)
    seg[tc_clean] = 1  # NCR (TC - ET)
    seg[et_mask] = 3   # Enhancing Tumor (ET)
    return seg


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return 1.0
    if ps == 0 or gs == 0:
        return 0.0
    return float(2.0 * np.logical_and(pred, gt).sum() / (ps + gs))


def _hd95_3d(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fast exact 3D 95th-percentile Hausdorff Distance on surface voxels (mm, 1mm iso BraTS)."""
    ps, gs = pred.any(), gt.any()
    if not ps and not gs:
        return 0.0
    if not ps or not gs:
        return 373.13  # BraTS empty-mismatch penalty

    struct = np.ones((3, 3, 3), dtype=bool)
    p_surf = pred ^ binary_erosion(pred, structure=struct, border_value=0)
    g_surf = gt ^ binary_erosion(gt, structure=struct, border_value=0)
    p_pts = np.argwhere(p_surf)
    g_pts = np.argwhere(g_surf)
    if len(p_pts) == 0:
        p_pts = np.argwhere(pred)
    if len(g_pts) == 0:
        g_pts = np.argwhere(gt)

    d_pg = cKDTree(g_pts).query(p_pts, k=1)[0]
    d_gp = cKDTree(p_pts).query(g_pts, k=1)[0]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def score_case(pred_seg: np.ndarray, gt_seg: np.ndarray, compute_hd95: bool = True) -> dict:
    p_wt, g_wt = pred_seg > 0, gt_seg > 0
    p_tc, g_tc = (pred_seg == 1) | (pred_seg == 3), (gt_seg == 1) | (gt_seg == 3) | (gt_seg == 4)
    p_et, g_et = pred_seg == 3, (gt_seg == 3) | (gt_seg == 4)

    wt_d, tc_d, et_d = _dice(p_wt, g_wt), _dice(p_tc, g_tc), _dice(p_et, g_et)
    mean_d = (wt_d + tc_d + et_d) / 3.0

    struct = np.ones((3, 3, 3), dtype=np.uint8)
    gt_cc, n_gt = cc_label(g_wt, structure=struct)
    if n_gt == 0:
        lesion_sens = 1.0
    else:
        detected = sum(
            1 for cid, sl in enumerate(find_objects(gt_cc), start=1)
            if sl is not None and np.any(p_wt[sl] & (gt_cc[sl] == cid))
        )
        lesion_sens = detected / n_gt

    pr_cc, _ = cc_label(p_wt, structure=struct)
    fp_vol = 0
    for cid, sl in enumerate(find_objects(pr_cc), start=1):
        if sl is None:
            continue
        comp = pr_cc[sl] == cid
        if not np.any(g_wt[sl] & comp):
            fp_vol += int(comp.sum())
    fp_score = float(np.exp(-fp_vol / 1000.0))

    if compute_hd95:
        hd_wt = _hd95_3d(p_wt, g_wt)
        hd_tc = _hd95_3d(p_tc, g_tc)
        hd_et = _hd95_3d(p_et, g_et)
        mean_hd = (hd_wt + hd_tc + hd_et) / 3.0
        hd_score = float(np.exp(-min(mean_hd, 100.0) / 30.0))
        comp = 0.50 * mean_d + 0.20 * hd_score + 0.15 * lesion_sens + 0.15 * fp_score
    else:
        mean_hd, hd_score = 0.0, 1.0
        comp = 0.70 * mean_d + 0.15 * lesion_sens + 0.15 * fp_score

    return {
        "wt_dice": wt_d,
        "tc_dice": tc_d,
        "et_dice": et_d,
        "mean_dice": mean_d,
        "mean_hd95": mean_hd,
        "hd_score": hd_score,
        "lesion_sens": float(lesion_sens),
        "fp_score": fp_score,
        "comp": float(comp),
    }
