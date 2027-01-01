import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    """Pre-activation 3D Residual Block (Myronenko 2018)."""
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.block(x)


class UpBlock3D(nn.Module):
    """1x1x1 channel reduction + trilinear upsampling + additive skip + ResBlock."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.reduce = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.res = ResBlock3D(out_ch)

    def forward(self, x, skip=None):
        x = self.reduce(x)
        x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        if skip is not None:
            x = x + skip
        return self.res(x)


class SegResNet3D(nn.Module):
    """Myronenko (2018) 3D SegResNet with Auto3DSeg Deep Supervision (Random Init)."""
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_filters: int = 32,
        dropout: float = 0.2,
        deep_supervision: bool = True,
    ):
        super().__init__()
        f = init_filters
        self.deep_supervision = deep_supervision

        # Encoder: (1, 2, 2, 4) ResBlocks
        self.stem = nn.Conv3d(in_channels, f, kernel_size=3, padding=1, bias=False)
        self.drop = nn.Dropout3d(dropout)
        self.enc1 = ResBlock3D(f)
        self.down1 = nn.Conv3d(f, f * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(ResBlock3D(f * 2), ResBlock3D(f * 2))
        self.down2 = nn.Conv3d(f * 2, f * 4, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = nn.Sequential(ResBlock3D(f * 4), ResBlock3D(f * 4))
        self.down3 = nn.Conv3d(f * 4, f * 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.bot = nn.Sequential(*[ResBlock3D(f * 8) for _ in range(4)])

        # Decoder: (1, 1, 1) ResBlocks
        self.up3 = UpBlock3D(f * 8, f * 4)
        self.up2 = UpBlock3D(f * 4, f * 2)
        self.up1 = UpBlock3D(f * 2, f)

        self.head = nn.Sequential(nn.GroupNorm(8, f), nn.ReLU(inplace=True), nn.Conv3d(f, out_channels, 1))
        if deep_supervision:
            self.ds2_head = nn.Conv3d(f * 2, out_channels, 1)
            self.ds3_head = nn.Conv3d(f * 4, out_channels, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(self.drop(self.stem(x)))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bot(self.down3(e3))

        d3 = self.up3(b, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        logits = self.head(d1)

        if not self.training:
            return logits

        out = {"logits": logits}
        if self.deep_supervision:
            out["ds2"] = self.ds2_head(d2)
            out["ds3"] = self.ds3_head(d3)
        return out
