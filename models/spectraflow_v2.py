from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        x = (x - mu) * torch.rsqrt(var + self.eps)
        x = x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return x.to(dtype)


def icnr_(conv: nn.Conv2d, scale: int) -> None:
    out_c, in_c, kh, kw = conv.weight.shape
    sub_c = out_c // (scale ** 2)
    kernel = torch.empty(sub_c, in_c, kh, kw)
    nn.init.kaiming_normal_(kernel)
    kernel = kernel.repeat_interleave(scale ** 2, dim=0)
    with torch.no_grad():
        conv.weight.copy_(kernel)
        if conv.bias is not None:
            conv.bias.zero_()


class DetailStem(nn.Module):
    def __init__(self, in_channels: int, detail_dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, detail_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(detail_dim, detail_dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class PixelUnshuffleEncoder(nn.Module):
    def __init__(self, detail_dim: int, embed_dim: int, scale: int = 4):
        super().__init__()
        self.down = nn.Sequential(
            nn.PixelUnshuffle(scale),
            nn.Conv2d(detail_dim * scale ** 2, embed_dim, 1),
            nn.GELU(),
        )

    def forward(self, detail: torch.Tensor) -> torch.Tensor:
        return self.down(detail)


class GlobalContextEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        scale: int = 4,
        large_kernel_size: int = 13,
        num_heads: int = 8,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0

        padding = large_kernel_size // 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=scale, stride=scale),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=large_kernel_size, padding=padding, groups=embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.GELU(),
        )

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(embed_dim, embed_dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            embed_dim * 3, embed_dim * 3, kernel_size=3, stride=1, padding=1,
            groups=embed_dim * 3, bias=False,
        )
        self.project_out = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(b, c, h, w)
        return x + self.project_out(out)


class DualStreamEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        detail_dim: int = 16,
        scale: int = 4,
        large_kernel_size: int = 13,
        num_heads: int = 8,
    ):
        super().__init__()
        self.stem = DetailStem(in_channels, detail_dim)
        self.detail_branch = PixelUnshuffleEncoder(detail_dim, embed_dim, scale=scale)
        self.norm1 = LayerNorm2d(embed_dim)
        self.context_branch = GlobalContextEncoder(
            in_channels, embed_dim, scale=scale, large_kernel_size=large_kernel_size, num_heads=num_heads,
        )
        self.norm2 = LayerNorm2d(embed_dim)
        self.feature_mixer = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim * 2, 3, padding=1, groups=embed_dim * 2),
            nn.Conv2d(embed_dim * 2, embed_dim, 1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor):
        detail = self.stem(x)
        x_detail = self.norm1(self.detail_branch(detail))
        x_context = self.norm2(self.context_branch(x))
        feat = self.feature_mixer(torch.cat([x_detail, x_context], dim=1))
        return feat, detail


class RefineBlock(nn.Module):
    def __init__(self, dim: int, expansion_factor: float = 2.0, kernel_size: int = 3):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.ffn = GatedFeedForward(dim, expansion_factor=expansion_factor, kernel_size=kernel_size)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.ffn(self.norm(x))


class UpsampleDecoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        detail_dim: int,
        out_channels: int = 3,
        decoder_dim: int = 32,
        scale: int = 4,
        use_detail_skip: bool = True,
        num_refine_blocks: int = 2,
        refine_expansion: float = 2.0,
        refine_kernel_sizes: Union[List[int], int] = 3,
    ):
        super().__init__()
        if isinstance(refine_kernel_sizes, int):
            refine_kernel_sizes = [refine_kernel_sizes] * num_refine_blocks
        if len(refine_kernel_sizes) != num_refine_blocks:
            raise ValueError(
                f"refine_kernel_sizes length ({len(refine_kernel_sizes)}) must match num_refine_blocks ({num_refine_blocks})"
            )

        self.use_detail_skip = use_detail_skip
        self.expand = nn.Conv2d(embed_dim, decoder_dim * scale ** 2, 1)
        icnr_(self.expand, scale=scale)
        self.shuffle = nn.PixelShuffle(scale)

        fuse_in = decoder_dim + (detail_dim if use_detail_skip else 0)
        self.fuse = nn.Conv2d(fuse_in, decoder_dim, 1)
        self.refine = nn.Sequential(*[
            RefineBlock(decoder_dim, expansion_factor=refine_expansion, kernel_size=refine_kernel_sizes[i])
            for i in range(num_refine_blocks)
        ])
        self.head = nn.Conv2d(decoder_dim, out_channels, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        x = self.shuffle(self.expand(x))
        if self.use_detail_skip:
            x = torch.cat([x, detail], dim=1)
        x = self.fuse(x)
        x = self.refine(x)
        return self.head(x)


class LocalAvgPool(nn.Module):
    """O(1) local box average via integral image in fp32 to avoid AMP overflow."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        k = min(self.kernel_size, x.shape[-1], x.shape[-2])
        pad = k // 2
        h, w = x.shape[-2], x.shape[-1]

        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        cs = xp.cumsum(dim=2).cumsum(dim=3)
        cs = F.pad(cs, (1, 0, 1, 0))

        br = cs[:, :, k:k + h, k:k + w]
        tl = cs[:, :, 0:h, 0:w]
        tr = cs[:, :, 0:h, k:k + w]
        bl = cs[:, :, k:k + h, 0:w]
        return ((br - tr - bl + tl) / (k * k)).to(dtype)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 3, local_kernel: int = 32):
        super().__init__()
        self.pool = LocalAvgPool(local_kernel)
        self.ca = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.ca(self.pool(x))


class GatedFeedForward(nn.Module):
    def __init__(self, embed_dim: int, expansion_factor: float = 2.0, kernel_size: int = 7):
        super().__init__()
        hidden_dim = int(embed_dim * expansion_factor)
        hidden_dim += hidden_dim % 2
        self.dim = hidden_dim // 2
        self.project_in = nn.Conv2d(embed_dim, hidden_dim, 1)
        self.dw = nn.Conv2d(self.dim, self.dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=self.dim)
        self.project_out = nn.Conv2d(self.dim, embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = torch.chunk(x, 2, dim=1)
        x = (x1.float() * self.dw(x2).float()).clamp(-1e4, 1e4).to(x.dtype)
        return self.project_out(x)


class SpectraBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_expansion: float = 2.0,
        ffn_kernel_size: int = 7,
        attn_reduction: int = 3,
        local_pool_kernel: int = 32,
        use_attn: bool = True,
    ):
        super().__init__()
        self.use_attn = use_attn
        self.norm = LayerNorm2d(embed_dim)
        self.ca = (
            ChannelAttention(embed_dim, reduction=attn_reduction, local_kernel=local_pool_kernel)
            if use_attn
            else nn.Identity()
        )
        self.ffn = GatedFeedForward(embed_dim, expansion_factor=ffn_expansion, kernel_size=ffn_kernel_size)
        self.gamma = nn.Parameter(torch.full((1, embed_dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.norm(x)
        if self.use_attn:
            x = x + self.ca(x)
        x = self.ffn(x)
        return res + self.gamma * x


class SpectraFlowV2(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        scale: int = 4,
        embed_dim: int = 144,
        detail_dim: int = 16,
        decoder_dim: int = 32,
        num_blocks: int = 21,
        encoder_kernel_size: int = 13,
        encoder_num_heads: int = 8,
        trunk_expansion: float = 2.0,
        trunk_kernel_sizes: Optional[Union[List[int], int]] = None,
        trunk_use_attn: Optional[Union[List[bool], bool]] = None,
        attn_reduction: int = 3,
        local_pool_kernel: Optional[int] = None,
        use_detail_skip: bool = True,
        num_refine_blocks: int = 2,
        refine_expansion: float = 2.0,
        refine_kernel_sizes: Union[List[int], int] = 3,
    ):
        super().__init__()
        self.scale = scale
        if local_pool_kernel is None:
            local_pool_kernel = 128 // scale

        if trunk_kernel_sizes is None:
            n_tail = min(5, num_blocks)
            trunk_kernel_sizes = [7] * (num_blocks - n_tail) + [3] * n_tail
        elif isinstance(trunk_kernel_sizes, int):
            trunk_kernel_sizes = [trunk_kernel_sizes] * num_blocks

        if trunk_use_attn is None:
            n_tail = min(5, num_blocks)
            trunk_use_attn = [True] * (num_blocks - n_tail) + [False] * n_tail
        elif isinstance(trunk_use_attn, bool):
            trunk_use_attn = [trunk_use_attn] * num_blocks

        if len(trunk_kernel_sizes) != num_blocks:
            raise ValueError(f"trunk_kernel_sizes length ({len(trunk_kernel_sizes)}) must match num_blocks ({num_blocks})")
        if len(trunk_use_attn) != num_blocks:
            raise ValueError(f"trunk_use_attn length ({len(trunk_use_attn)}) must match num_blocks ({num_blocks})")

        self.encoder = DualStreamEncoder(
            in_channels=in_channels,
            embed_dim=embed_dim,
            detail_dim=detail_dim,
            scale=scale,
            large_kernel_size=encoder_kernel_size,
            num_heads=encoder_num_heads,
        )
        self.blocks = nn.Sequential(*[
            SpectraBlock(
                embed_dim=embed_dim,
                ffn_expansion=trunk_expansion,
                ffn_kernel_size=trunk_kernel_sizes[i],
                attn_reduction=attn_reduction,
                local_pool_kernel=local_pool_kernel,
                use_attn=trunk_use_attn[i],
            )
            for i in range(num_blocks)
        ])
        self.decoder = UpsampleDecoder(
            embed_dim=embed_dim,
            detail_dim=detail_dim,
            out_channels=out_channels,
            decoder_dim=decoder_dim,
            scale=scale,
            use_detail_skip=use_detail_skip,
            num_refine_blocks=num_refine_blocks,
            refine_expansion=refine_expansion,
            refine_kernel_sizes=refine_kernel_sizes,
        )

    def all_blocks(self):
        return [m for m in self.modules() if isinstance(m, SpectraBlock)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (-h) % self.scale
        pad_w = (-w) % self.scale
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        img = x
        feat, detail = self.encoder(x)
        feat = self.blocks(feat)
        delta = self.decoder(feat, detail)
        return (img + delta)[..., :h, :w]
