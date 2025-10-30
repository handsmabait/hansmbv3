import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict
import math


class ConvBNAct(nn.Module):
    """Convolution + BatchNorm + Activation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 groups=1, dilation=1, use_act=True):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, 
                              padding, dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU() if use_act else nn.Identity()
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InvertedResidual(nn.Module):
    """MobileNetV2 Inverted Residual Block"""
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_residual = stride == 1 and in_channels == out_channels
        
        layers = []
        if expand_ratio != 1:
            # Pointwise expansion
            layers.append(ConvBNAct(in_channels, hidden_dim, kernel_size=1))
        
        # Depthwise convolution
        layers.extend([
            ConvBNAct(hidden_dim, hidden_dim, kernel_size=3, stride=stride, groups=hidden_dim),
            # Pointwise projection
            ConvBNAct(hidden_dim, out_channels, kernel_size=1, use_act=False)
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self Attention"""
    def __init__(self, dim, num_heads=8, attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(proj_dropout)
    
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        
        # Combine heads
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_dropout(x)
        
        return x


class FeedForward(nn.Module):
    """Feed Forward Network"""
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Transformer Encoder Block"""
    def __init__(self, dim, num_heads, ffn_dim, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_dropout, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_dim, dropout)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MobileViTv3Block(nn.Module):
    """
    MobileViT v3 Block
    Key differences from v1/v2:
    - Uses depthwise conv instead of regular conv for local features
    - Fuses local and global features differently
    - Has skip connection at the end
    """
    def __init__(self, in_channels, transformer_dim, ffn_dim, 
                 num_heads=4, num_transformer_blocks=2,
                 patch_size=(2, 2), dropout=0.1, attn_dropout=0.1):
        super().__init__()
        
        self.patch_h, self.patch_w = patch_size
        self.patch_area = self.patch_h * self.patch_w
        
        # Local representations (MobileViTv3: depthwise conv)
        self.conv_kxk = ConvBNAct(in_channels, in_channels, kernel_size=3, 
                                   groups=in_channels)  # Depthwise
        self.conv_1x1_in = ConvBNAct(in_channels, transformer_dim, kernel_size=1)
        
        # Global representations (Transformer)
        self.transformer = nn.Sequential(*[
            TransformerBlock(transformer_dim, num_heads, ffn_dim, dropout, attn_dropout)
            for _ in range(num_transformer_blocks)
        ])
        self.norm = nn.LayerNorm(transformer_dim)
        
        # Projection back
        self.conv_1x1_out = ConvBNAct(transformer_dim, in_channels, kernel_size=1)
        
        # Fusion (local + global)
        self.fusion = ConvBNAct(transformer_dim + in_channels, in_channels, kernel_size=1)
    
    def unfolding(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Convert feature map to patches"""
        B, C, H, W = x.shape
        
        # Pad if needed
        new_h = math.ceil(H / self.patch_h) * self.patch_h
        new_w = math.ceil(W / self.patch_w) * self.patch_w
        
        if new_h != H or new_w != W:
            x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        
        # Number of patches
        num_patch_h = new_h // self.patch_h
        num_patch_w = new_w // self.patch_w
        num_patches = num_patch_h * num_patch_w
        
        # Reshape: [B, C, H, W] -> [B*P, N, C] where P = patch_area, N = num_patches
        x = x.reshape(B, C, num_patch_h, self.patch_h, num_patch_w, self.patch_w)
        x = x.permute(0, 3, 5, 1, 2, 4)  # [B, pH, pW, C, nH, nW]
        x = x.reshape(B * self.patch_area, num_patches, C)
        
        info = {
            'batch_size': B,
            'orig_size': (H, W),
            'num_patches': num_patches,
            'num_patch_h': num_patch_h,
            'num_patch_w': num_patch_w
        }
        
        return x, info
    
    def folding(self, x: torch.Tensor, info: Dict) -> torch.Tensor:
        """Convert patches back to feature map"""
        B = info['batch_size']
        C = x.shape[-1]
        num_patch_h = info['num_patch_h']
        num_patch_w = info['num_patch_w']
        
        # [B*P, N, C] -> [B, C, H, W]
        x = x.reshape(B, self.patch_h, self.patch_w, C, num_patch_h, num_patch_w)
        x = x.permute(0, 3, 4, 1, 5, 2)  # [B, C, nH, pH, nW, pW]
        x = x.reshape(B, C, num_patch_h * self.patch_h, num_patch_w * self.patch_w)
        
        # Resize back to original if needed
        if x.shape[2:] != info['orig_size']:
            x = F.interpolate(x, size=info['orig_size'], mode='bilinear', align_corners=False)
        
        return x
    
    def forward(self, x):
        residual = x
        
        # Local features (depthwise conv for MobileViTv3)
        local_features = self.conv_kxk(x)
        local_features = self.conv_1x1_in(local_features)
        
        # Convert to patches
        patches, info = self.unfolding(local_features)
        
        # Global features (transformer)
        patches = self.transformer(patches)
        patches = self.norm(patches)
        
        # Convert back to feature map
        global_features = self.folding(patches, info)
        global_features = self.conv_1x1_out(global_features)
        
        # Fusion: concatenate local and global
        fused = self.fusion(torch.cat([local_features, global_features], dim=1))
        
        # Skip connection
        return fused + residual


class MobileViTv3(nn.Module):
    """
    MobileViT v3 Architecture
    A hybrid CNN-Transformer model for efficient mobile vision
    """
    def __init__(self, num_classes=1000, width_multiplier=1.0):
        super().__init__()
        
        # Calculate channels based on width multiplier
        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        channels = [int(c * width_multiplier) for c in [16, 32, 64, 96, 128, 160]]
        channels = [make_divisible(c) for c in channels]
        
        # Stem
        self.stem = ConvBNAct(3, channels[0], kernel_size=3, stride=2)
        
        # Stage 1: MV2 blocks
        self.stage1 = nn.Sequential(
            InvertedResidual(channels[0], channels[1], stride=2, expand_ratio=4),
            InvertedResidual(channels[1], channels[1], stride=1, expand_ratio=4),
        )
        
        # Stage 2: MV2 blocks
        self.stage2 = nn.Sequential(
            InvertedResidual(channels[1], channels[2], stride=2, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
        )
        
        # Stage 3: MobileViT v3 block
        self.stage3 = nn.Sequential(
            InvertedResidual(channels[2], channels[3], stride=2, expand_ratio=4),
            MobileViTv3Block(
                in_channels=channels[3],
                transformer_dim=144,
                ffn_dim=288,
                num_heads=4,
                num_transformer_blocks=2,
                patch_size=(2, 2)
            ),
        )
        
        # Stage 4: MobileViT v3 block
        self.stage4 = nn.Sequential(
            InvertedResidual(channels[3], channels[4], stride=2, expand_ratio=4),
            MobileViTv3Block(
                in_channels=channels[4],
                transformer_dim=192,
                ffn_dim=384,
                num_heads=4,
                num_transformer_blocks=3,
                patch_size=(2, 2)
            ),
        )
        
        # Stage 5: MobileViT v3 block
        self.stage5 = nn.Sequential(
            InvertedResidual(channels[4], channels[5], stride=2, expand_ratio=4),
            MobileViTv3Block(
                in_channels=channels[5],
                transformer_dim=240,
                ffn_dim=480,
                num_heads=4,
                num_transformer_blocks=3,
                patch_size=(2, 2)
            ),
        )
        
        # Head
        self.conv_1x1_exp = ConvBNAct(channels[5], 960, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(960, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.conv_1x1_exp(x)
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x


def mobilevit_v3_small(num_classes=1000):
    """MobileViT v3 Small variant"""
    return MobileViTv3(num_classes=num_classes, width_multiplier=0.5)


def mobilevit_v3_base(num_classes=1000):
    """MobileViT v3 Base variant"""
    return MobileViTv3(num_classes=num_classes, width_multiplier=1.0)


def mobilevit_v3_large(num_classes=1000):
    """MobileViT v3 Large variant"""
    return MobileViTv3(num_classes=num_classes, width_multiplier=1.5)


# Test the model
if __name__ == "__main__":
    # Create model
    model = mobilevit_v3_base(num_classes=1000)
    
    # Test with random input
    x = torch.randn(2, 3, 224, 224)  # Batch of 2 images
    
    print(f"Input shape: {x.shape}")
    
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / (1024**2):.2f} MB (fp32)")