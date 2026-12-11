"""ResNet18 (ImageNet weights, adapted first layer), an early-fusion ViT, and a channel-adaptive ViT
(one token per patch per channel, as in ChannelViT / DiChaViT). Both ViTs keep their attention maps."""
import types

import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock

from .config import VIT


# ------------------------------------------------------------------ ResNet18
def _block_forward(self, x):            # BasicBlock without a reused, in-place ReLU (Captum needs this)
    identity = x if self.downsample is None else self.downsample(x)
    out = self.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    return self.relu2(out + identity)


def make_resnet18(C, n_classes, pretrained=True, first_layer="shared"):
    """first_layer: "shared" (every input channel gets the mean ImageNet RGB filter x 3/C; the main runs),
    "independent" (ImageNet weights elsewhere, a randomly initialised first convolution). pretrained=False
    trains the whole network from scratch."""
    m = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    w = m.conv1.weight.detach().mean(1, keepdim=True)
    m.conv1 = nn.Conv2d(C, 64, 7, 2, 3, bias=False)
    if pretrained and first_layer == "shared":
        with torch.no_grad():
            m.conv1.weight.copy_(w.repeat(1, C, 1, 1) * 3 / C)
    m.fc = nn.Linear(512, n_classes)
    m.relu = nn.ReLU()
    for b in m.modules():
        if isinstance(b, BasicBlock):
            b.relu, b.relu2 = nn.ReLU(), nn.ReLU()
            b.forward = types.MethodType(_block_forward, b)
    m.arch = "resnet18"
    return m


# ------------------------------------------------------------------ ViTs
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.scale = heads, (dim // heads) ** -0.5
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        self.store, self.attn = False, None

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
        if self.store:
            self.attn = a.detach().float().mean(1)          # (B, T, T), mean over heads
        return self.proj((a @ v).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, C, S, n_classes, channel_adaptive, dim, depth, heads, mlp_ratio):
        super().__init__()
        self.C, self.ca = C, channel_adaptive
        P = S // 8
        self.N = (S // P) ** 2
        self.embed = nn.Conv2d(1 if channel_adaptive else C, dim, P, P)
        self.pos = nn.Parameter(torch.zeros(1, self.N, dim))
        self.chan = nn.Parameter(torch.zeros(1, C, 1, dim)) if channel_adaptive else None
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, n_classes)
        for p in (self.pos, self.cls) + ((self.chan,) if channel_adaptive else ()):
            nn.init.trunc_normal_(p, std=0.02)
        self.arch = "cavit" if channel_adaptive else "vit"

    def forward(self, x):
        B = x.shape[0]
        if self.ca:
            t = self.embed(x.reshape(B * self.C, 1, *x.shape[-2:])).flatten(2).transpose(1, 2)
            t = t.reshape(B, self.C, self.N, -1) + self.pos[:, None] + self.chan
            t = t.reshape(B, self.C * self.N, -1)                     # channel-major token order
        else:
            t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        t = torch.cat([self.cls.expand(B, -1, -1), t], 1)
        for b in self.blocks:
            t = b(t)
        return self.head(self.norm(t)[:, 0])

    def set_store(self, on):
        for b in self.blocks:
            b.attn.store, b.attn.attn = on, None


def build(arch, C, S, n_classes, pretrained=True, first_layer="shared"):
    if arch == "resnet18":
        return make_resnet18(C, n_classes, pretrained, first_layer)
    return ViT(C, S, n_classes, arch == "cavit", **VIT)
