import torch
import torch.nn as nn


class ResConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class ResUNet3D(nn.Module):
    """nnU-Net-style 3D Residual U-Net with Deep Supervision."""
    def __init__(self, in_channels=4, out_channels=3, base=32, dropout=0.1, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        chs = [base, base * 2, base * 4, base * 8, base * 10]

        self.enc0 = ResConvBlock3D(in_channels, chs[0], stride=1)
        self.enc1 = ResConvBlock3D(chs[0], chs[1], stride=2)
        self.enc2 = ResConvBlock3D(chs[1], chs[2], stride=2, dropout=dropout)
        self.enc3 = ResConvBlock3D(chs[2], chs[3], stride=2, dropout=dropout)
        self.bottleneck = ResConvBlock3D(chs[3], chs[4], stride=2, dropout=dropout)

        self.up3 = nn.ConvTranspose3d(chs[4], chs[3], kernel_size=2, stride=2)
        self.dec3 = ResConvBlock3D(chs[3] * 2, chs[3], stride=1)
        self.up2 = nn.ConvTranspose3d(chs[3], chs[2], kernel_size=2, stride=2)
        self.dec2 = ResConvBlock3D(chs[2] * 2, chs[2], stride=1)
        self.up1 = nn.ConvTranspose3d(chs[2], chs[1], kernel_size=2, stride=2)
        self.dec1 = ResConvBlock3D(chs[1] * 2, chs[1], stride=1)
        self.up0 = nn.ConvTranspose3d(chs[1], chs[0], kernel_size=2, stride=2)
        self.dec0 = ResConvBlock3D(chs[0] * 2, chs[0], stride=1)

        self.head0 = nn.Conv3d(chs[0], out_channels, kernel_size=1)
        self.head1 = nn.Conv3d(chs[1], out_channels, kernel_size=1)
        self.head2 = nn.Conv3d(chs[2], out_channels, kernel_size=1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))

        logits = self.head0(d0)
        if self.training and self.deep_supervision:
            return {"logits": logits, "ds": [self.head1(d1), self.head2(d2)]}
        return logits
