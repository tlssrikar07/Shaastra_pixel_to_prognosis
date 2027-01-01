import torch
import torch.nn as nn
import torch.nn.functional as F


class SE3D(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(ch, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResSEBlock3D(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(ch, ch, kernel_size=3, padding=1, bias=False),
            SE3D(ch),
        )

    def forward(self, x):
        return x + self.block(x)


class AttentionGate3D(nn.Module):
    """3D additive attention gate suppressing background false positives on skip features."""
    def __init__(self, g_ch: int, x_ch: int, inter_ch: int):
        super().__init__()
        self.wg = nn.Conv3d(g_ch, inter_ch, kernel_size=1, bias=False)
        self.wx = nn.Conv3d(x_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv3d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g, x):
        alpha = self.psi(self.wg(g) + self.wx(x))
        return x * alpha


class TransformerBlock3D(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.attn_drop = drop

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        attn = attn.transpose(1, 2).reshape(B, N, C)
        x = x + self.drop(self.proj(attn))
        x = x + self.mlp(self.norm2(x))
        return x


class BottleneckTransformer3D(nn.Module):
    def __init__(self, dim: int = 256, depth: int = 4, heads: int = 8, base_grid=(7, 7, 7), drop: float = 0.1):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, *base_grid))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock3D(dim, heads=heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W, D = x.shape
        pos = self.pos_embed
        if pos.shape[2:] != (H, W, D):
            pos = F.interpolate(pos, size=(H, W, D), mode="trilinear", align_corners=False)
        tokens = (x + pos).flatten(2).transpose(1, 2)  # (B, H*W*D, C)
        for blk in self.blocks:
            tokens = blk(tokens)
        out = self.norm(tokens).transpose(1, 2).reshape(B, C, H, W, D)
        return x + out


class AttnUpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up_proj = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.gate = AttentionGate3D(out_ch, skip_ch, max(16, out_ch // 2))
        self.fuse = nn.Conv3d(out_ch + skip_ch, out_ch, kernel_size=1, bias=False)
        self.res = ResSEBlock3D(out_ch)

    def forward(self, x, skip):
        g = self.up_proj(x)
        g = F.interpolate(g, size=skip.shape[2:], mode="trilinear", align_corners=False)
        s = self.gate(g, skip)
        return self.res(self.fuse(torch.cat([g, s], dim=1)))


class TransAttnUNet3D(nn.Module):
    """Hybrid 3D Attention-Gated ResSE-UNet with 4-Layer Global 3D Transformer Bottleneck."""
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        channels=(24, 48, 96, 192, 256),
        trans_depth: int = 4,
        trans_heads: int = 8,
        dropout: float = 0.15,
        deep_supervision: bool = True,
    ):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        self.deep_supervision = deep_supervision

        self.stem = nn.Conv3d(in_channels, c1, kernel_size=3, padding=1, bias=False)
        self.drop = nn.Dropout3d(dropout)
        self.enc1 = ResSEBlock3D(c1)

        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(ResSEBlock3D(c2), ResSEBlock3D(c2))

        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = nn.Sequential(ResSEBlock3D(c3), ResSEBlock3D(c3))

        self.down3 = nn.Conv3d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc4 = nn.Sequential(ResSEBlock3D(c4), ResSEBlock3D(c4))

        self.down4 = nn.Conv3d(c4, c5, kernel_size=3, stride=2, padding=1, bias=False)
        self.bot_conv = ResSEBlock3D(c5)
        self.bot_trans = BottleneckTransformer3D(dim=c5, depth=trans_depth, heads=trans_heads, drop=0.1)

        self.up4 = AttnUpBlock3D(c5, c4, c4)
        self.up3 = AttnUpBlock3D(c4, c3, c3)
        self.up2 = AttnUpBlock3D(c3, c2, c2)
        self.up1 = AttnUpBlock3D(c2, c1, c1)

        self.head = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(inplace=True), nn.Conv3d(c1, out_channels, 1))
        if deep_supervision:
            self.ds2_head = nn.Conv3d(c2, out_channels, 1)
            self.ds3_head = nn.Conv3d(c3, out_channels, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(self.drop(self.stem(x)))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        b = self.bot_trans(self.bot_conv(self.down4(e4)))

        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        logits = self.head(d1)
        if self.training and self.deep_supervision:
            return {"logits": logits, "ds": [self.ds2_head(d2), self.ds3_head(d3)]}
        return logits
