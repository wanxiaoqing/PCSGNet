import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return x


class SGFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=True)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1,
                                groups=hidden * 2, bias=True)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=True)

        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=True),
            LayerNorm(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=True),
            LayerNorm(dim),
            nn.GELU()
        )

        self.fusion = nn.Conv2d(hidden + dim, hidden, 1, bias=True)
        self.dwconv_fusion = nn.Conv2d(hidden, hidden, 3, padding=1,
                                       groups=hidden, bias=True)

    def forward(self, x, spatial):
        B, C, H, W = x.shape

        x_in = self.project_in(x)
        x1, x2 = self.dwconv(x_in).chunk(2, dim=1)

        y = self.spatial_enhance(spatial)

        if y.shape[2:] != x1.shape[2:]:
            y = F.interpolate(y, size=x1.shape[2:], mode='bilinear', align_corners=False)

        x1 = torch.cat([x1, y], dim=1)
        x1 = self.fusion(x1)
        x1 = self.dwconv_fusion(x1)
        x_out = F.gelu(x1) * x2

        return self.project_out(x_out)


if __name__ == "__main__":
    model = SGFFN(64, 2).cuda()
    x = torch.randn(1, 64, 16, 16).cuda()
    spatial = torch.randn(1, 64, 16, 16).cuda()
    out = model(x, spatial)
    print(out.shape)
    print(model)
