# BraTS-Met 3D Segmentation - FT20m Ensemble (Pixel-to-Prognosis)

4-family 20-model 3D segmentation ensemble (**FT20m / `LOWMN20_ET0`**) with automated input forensics, geometry/modality repair, channel-specific ensembling, hysteresis post-processing, and risk triage.

## Locked Model & Validation Summary

* **Families (5 folds each, 20 checkpoints total, 2x TTA):**
  * **ResUNet** (`res5`), **MedNeXt** (`mn5`), **SegResNet** (`seg5`), **TransAttnUNet3D** (`ta5`)
* **Per-Channel Ensemble Weights (`LOWMN20_ET0`):**
  * **WT & TC:** `0.35 ResUNet + 0.15 MedNeXt + 0.30 SegResNet + 0.20 TransAttnUNet3D`
  * **ET:** `0.40 ResUNet + 0.25 MedNeXt + 0.35 SegResNet + 0.00 TransAttnUNet3D`
* **Post-Processing:** `det_thr=0.40`, `wk=1`, `lg_min_vol=500`, `lg_thr=0.65`, `keep_top_if_empty=True`, TC hysteresis (`0.50 / 0.85 / 15`), ET hysteresis (`0.50 / 0.80 / 20`).
* **Validated Performance:** `77.885 / 85` (Round 2 holdout) | `76.534 / 85` (OOF).

## Setup & Weights Download

1. **Clone and install dependencies** (install a CUDA-enabled PyTorch build matching your GPU):
```bash
git clone https://github.com/tlssrikar07/Shaastra_pixel_to_prognosis.git
cd Shaastra_pixel_to_prognosis
pip install -r requirements.txt
```

2. **Download and verify the 20 locked checkpoints (1.07 GiB from Release `v1.0-ft20m`):**
```bash
curl -L -o ft20m_weights.tar https://github.com/tlssrikar07/Shaastra_pixel_to_prognosis/releases/download/v1.0-ft20m/ft20m_weights.tar
tar -xf ft20m_weights.tar
sha256sum -c ft20m_checkpoints.sha256
rm -f ft20m_weights.tar
```

## Running Inference

```bash
python3 -u finals_pipeline.py \
  --input-dir /path/to/test_inputs \
  --ids-csv /path/to/test_case_ids.csv \
  --encode-script /path/to/encode_submission.py \
  --out-dir /path/to/output_dir \
  --arch-mode ft20m \
  --tta 2x \
  --save-probs arch \
  --keep-preds \
  --stages forensics,repair,infer,postproc,encode,triage
```

* Use `--save-probs blend` (or `none`) on disk-constrained machines, or `--arch-mode ft15m` for the faster 3-family (15-model) fallback.
* Outputs `submission.csv`, `run_manifest.json`, `geom_repair_report.csv`, `triage/triage_report.csv`, and `audit_addon/finals_audit_report.csv` inside `--out-dir`.

## Key Files

* `finals_pipeline.py` - End-to-end orchestration (forensics, repair, geometry guard, inference, post-processing, RLE encoding, triage)
* `finals_geom_guard.py`, `forensics.py`, `repair.py` - Input corruption, axis-flip, and modality-swap detection/repair
* `triage.py`, `finals_triage_addon.py` - 4-family ensemble disagreement and boundary-risk auditing
* `unet3d.py`, `mednext3d.py`, `model.py`, `transattn_unet3d.py` - 3D backbone definitions
* `ft20m_checkpoints.sha256` - SHA-256 manifest for all 20 locked weights
