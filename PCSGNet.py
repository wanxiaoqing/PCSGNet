import torch
import torch.nn as nn
from einops import rearrange

if __package__:
    from .SGFFN import SGFFN
    from .SDRT import SDRT
    from .SFSC import SFSC
else:
    from SGFFN import SGFFN
    from SDRT import SDRT
    from SFSC import SFSC


class PCSGNet(nn.Module):
    def __init__(self, channels=1, num_classes=9, drop=0.1):
        super().__init__()
        spectral_bands = 30

        self.stem_3d = nn.Sequential(
            nn.Conv3d(channels, 8, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True)
        )

        in_ch_2d = 8 * spectral_bands
        self.stem_2d = nn.Sequential(
            nn.Conv2d(in_ch_2d, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.sfs_conv = SFSC(64, 64)

        self.sdrt = SDRT(
            embed_dim=64,
            num_heads=4,
            ffn_dim=128,
            drop_path=0.1
        )

        self.sgffn = SGFFN(64, 2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(drop)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        B, _, D, H, W = x.shape

        x = self.stem_3d(x)
        x = rearrange(x, 'b c d h w -> b (c d) h w')

        x_raw = self.stem_2d(x)

        x = self.sfs_conv(x_raw)


        x_deep = self.sdrt(x)

        x = self.sgffn(x_deep, x_raw)

        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    model = PCSGNet(channels=1, num_classes=9).cuda()
    x = torch.randn(64, 1, 30, 11, 11).cuda()
    with torch.no_grad():
        y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
