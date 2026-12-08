import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class DWConv(nn.Module):
    def __init__(self, dim, kernel_size, stride, padding):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, stride, padding, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class SPG(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        head_dim = embed_dim // num_heads
        half = head_dim // 2
        freq = 1.0 / (10000 ** (torch.arange(half) / half))
        self.register_buffer("freq", freq)
        decay = torch.log(1 - 2 ** (-2 - 4 * torch.arange(num_heads) / num_heads))
        self.register_buffer("decay", decay)

    def forward(self, H, W):
        index = torch.arange(H * W, device=self.freq.device)

        sin = torch.sin(index[:, None] * self.freq).view(H, W, -1)
        cos = torch.cos(index[:, None] * self.freq).view(H, W, -1)

        mask = (index[:, None] - index[None, :]).abs() * self.decay[:, None, None]

        return (sin, cos), mask


def angle_transform(x, sin, cos):
    B, nh, H, W, hd = x.shape
    half = hd // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    sin = sin.unsqueeze(0).unsqueeze(1)
    cos = cos.unsqueeze(0).unsqueeze(1)

    rot1 = x1 * cos - x2 * sin
    rot2 = x1 * sin + x2 * cos
    return rot1, rot2


class RSA(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.local_enhance = DWConv(embed_dim, 5, 1, 2)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x, spectral_prior):
        B, H, W, C = x.shape
        (sin, cos), mask = spectral_prior

        q = self.q_proj(x).view(B, H, W, self.num_heads, -1).permute(0, 3, 1, 2, 4) * self.scale
        k = self.k_proj(x).view(B, H, W, self.num_heads, -1).permute(0, 3, 1, 2, 4)
        v = self.v_proj(x).view(B, H, W, self.num_heads, -1).permute(0, 3, 1, 2, 4)

        q1, q2 = angle_transform(q, sin, cos)
        k1, k2 = angle_transform(k, sin, cos)
        q_rot = torch.cat([q1, q2], dim=-1).flatten(2, 3)
        k_rot = torch.cat([k1, k2], dim=-1).flatten(2, 3)
        v_flat = v.flatten(2, 3)

        attn = (q_rot @ k_rot.transpose(-2, -1)) + mask
        attn = attn.softmax(dim=-1)
        out = (attn @ v_flat).transpose(1, 2).reshape(B, H, W, C)

        local = self.local_enhance(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.out_proj(out + local)


class SpectralSpatialFFN(nn.Module):
    def __init__(self, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.ss_conv = DWConv(hidden_dim, 3, 1, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        x = self.fc1(x)
        x_conv = self.ss_conv(self.act(x.permute(0, 3, 1, 2)))
        x_conv = x_conv.permute(0, 2, 3, 1)
        return self.fc2(x_conv)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class SDRT(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4, ffn_dim=128, drop_path=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = RSA(embed_dim, num_heads)
        self.ffn = SpectralSpatialFFN(embed_dim, ffn_dim)
        self.drop_path = DropPath(drop_path)
        self.pos_embed = DWConv(embed_dim, 3, 1, 1)
        self.prior = SPG(embed_dim, num_heads)
        self.gamma_1 = nn.Parameter(1e-5 * torch.ones(embed_dim))
        self.gamma_2 = nn.Parameter(1e-5 * torch.ones(embed_dim))

    def forward(self, x):
        B, C, H, W = x.shape

        x = x.permute(0, 2, 3, 1)

        pos = self.pos_embed(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x + pos

        prior = self.prior(H, W)
        x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), prior))

        x = x + self.drop_path(self.gamma_2 * self.ffn(self.norm2(x)))

        return x.permute(0, 3, 1, 2)


if __name__ == '__main__':
    model = SDRT(embed_dim=64).cuda()
    x = torch.randn(64, 64, 11, 11).cuda()
    with torch.no_grad():
        y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
