from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    comp_root: Path = Path.home() / "p2p_round2/data"
    data_root: Path = Path.home() / "p2p_round2/data/participants/participants"
    work_dir: Path = Path.home() / "p2p_round2/work"
    cache_dir: Path = Path.home() / "p2p_round2/cache"

    in_channels: int = 4
    out_channels: int = 3            # [WT, TC, ET]
    init_filters: int = 32
    dropout: float = 0.2
    use_vae: bool = False
    deep_supervision: bool = True
    vae_weight: float = 0.1

    seed: int = 42
    patch_size: tuple = (112, 112, 112)
    batch_size: int = 2              # Overridden safely per-arch in run.py for 8 GB VRAM
    grad_accum: int = 2
    num_workers: int = 4             # Multi-core augmentation feeding the 4070
    lr: float = 3e-4
    weight_decay: float = 1e-5
    epochs: int = 75
    warmup_epochs: int = 5
    val_interval: int = 10
    n_splits: int = 5
    max_hours_per_fold: float = 6.0  # No artificial early cutoff locally

    sw_overlap: float = 0.5
    sw_batch_size: int = 4           # Safe for 8 GB Mobile 4070
    min_wt_cc: int = 150
    min_tc_cc: int = 50
    min_et_vol: int = 100

    @property
    def encode_script(self) -> Path:
        return self.comp_root / "encode_submission.py"

    @property
    def ckpt_dir(self) -> Path:
        p = self.work_dir / "checkpoints"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def pred_dir(self) -> Path:
        p = self.work_dir / "test_preds"
        p.mkdir(parents=True, exist_ok=True)
        return p
