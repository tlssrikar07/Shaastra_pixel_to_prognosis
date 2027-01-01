import torch
import torch.nn as nn


class MedNeXtBlock3D(nn.Module):
    """Large-kernel 3D ConvNeXt residual block (MedNeXt style) trained from scratch."""
    def __init__(self, ch: int, exp_r: int = 2, kernel_size: int = 5, dropout: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv3d(
            ch, ch, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, groups=ch
        )
        self.norm = nn.GroupNorm(num_groups=8, num_channels=ch)
        self.pw1 = nn.Conv3d(ch, ch * exp_r, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.pw2 = nn.Conv3d(ch * exp_r, ch, kernel_size=1)

    def forward(self, x):
        h = self.norm(self.dwconv(x))
        h = self.pw2(self.drop(self.act(self.pw1(h))))
        return x + h


class MedNeXtDown3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, exp_r: int = 2):
        super().__init__()
        self.dw = nn.Conv3d(in_ch, in_ch, kernel_size=2, stride=2, groups=in_ch)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=in_ch)
        self.pw1 = nn.Conv3d(in_ch, in_ch * exp_r, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(in_ch * exp_r, out_ch, kernel_size=1)
        self.res = nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=2)

    def forward(self, x):
        return self.res(x) + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class MedNeXtUp3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, exp_r: int = 2):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch, kernel_size=2, stride=2, groups=in_ch)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=in_ch)
        self.pw1 = nn.Conv3d(in_ch, in_ch * exp_r, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(in_ch * exp_r, out_ch, kernel_size=1)
        self.res = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x):
        return self.res(x) + self.pw2(self.act(self.pw1(self.norm(self.up(x)))))


class MedNeXt3D(nn.Module):
    """5-stage 3D MedNeXt with 5x5x5 depthwise kernels and Deep Supervision."""
    def __init__(self, in_channels=4, out_channels=3, base=32, kernel_size=5, dropout=0.1, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        chs = [base, base * 2, base * 4, base * 8, base * 10]  # 32, 64, 128, 256, 320

        self.stem = nn.Conv3d(in_channels, chs[0], kernel_size=1)
        self.enc0 = nn.Sequential(MedNeXtBlock3D(chs[0], exp_r=2, kernel_size=kernel_size))
        self.down1 = MedNeXtDown3D(chs[0], chs[1], exp_r=2)
        self.enc1 = nn.Sequential(MedNeXtBlock3D(chs[1], exp_r=2, kernel_size=kernel_size))
        self.down2 = MedNeXtDown3D(chs[1], chs[2], exp_r=2)
        self.enc2 = nn.Sequential(
            MedNeXtBlock3D(chs[2], exp_r=3, kernel_size=kernel_size, dropout=dropout),
            MedNeXtBlock3D(chs[2], exp_r=3, kernel_size=kernel_size),
        )
        self.down3 = MedNeXtDown3D(chs[2], chs[3], exp_r=2)
        self.enc3 = nn.Sequential(
            MedNeXtBlock3D(chs[3], exp_r=3, kernel_size=kernel_size, dropout=dropout),
            MedNeXtBlock3D(chs[3], exp_r=3, kernel_size=kernel_size),
        )
        self.down4 = MedNeXtDown3D(chs[3], chs[4], exp_r=2)
        self.bottleneck = nn.Sequential(
            MedNeXtBlock3D(chs[4], exp_r=4, kernel_size=3, dropout=dropout),
            MedNeXtBlock3D(chs[4], exp_r=4, kernel_size=3),
        )

        self.up3 = MedNeXtUp3D(chs[4], chs[3], exp_r=2)
        self.dec3 = MedNeXtBlock3D(chs[3], exp_r=3, kernel_size=kernel_size)
        self.up2 = MedNeXtUp3D(chs[3], chs[2], exp_r=2)
        self.dec2 = MedNeXtBlock3D(chs[2], exp_r=3, kernel_size=kernel_size)
        self.up1 = MedNeXtUp3D(chs[2], chs[1], exp_r=2)
        self.dec1 = MedNeXtBlock3D(chs[1], exp_r=2, kernel_size=kernel_size)
        self.up0 = MedNeXtUp3D(chs[1], chs[0], exp_r=2)
        self.dec0 = MedNeXtBlock3D(chs[0], exp_r=2, kernel_size=kernel_size)

        self.head0 = nn.Conv3d(chs[0], out_channels, kernel_size=1)
        self.head1 = nn.Conv3d(chs[1], out_channels, kernel_size=1)
        self.head2 = nn.Conv3d(chs[2], out_channels, kernel_size=1)

    def forward(self, x):
        e0 = self.enc0(self.stem(x))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))
        b = self.bottleneck(self.down4(e3))

        d3 = self.dec3(self.up3(b) + e3)
        d2 = self.dec2(self.up2(d3) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        d0 = self.dec0(self.up0(d1) + e0)

        logits = self.head0(d0)
        if self.training and self.deep_supervision:
            return {"logits": logits, "ds": [self.head1(d1), self.head2(d2)]}
        return logits
