import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the encoder blocks from your mobilevit_v3.py
from mobilevitv3 import (
    ConvBNAct, 
    InvertedResidual, 
    MobileViTv3Block
)


class SegmentationHead(nn.Module):
    """Simple segmentation head with upsampling"""
    def __init__(self, in_channels, num_classes, dropout=0.1):
        super().__init__()
        
        # Reduce channels first
        self.conv1 = ConvBNAct(in_channels, in_channels // 2, kernel_size=3)
        self.dropout = nn.Dropout2d(dropout)
        
        # Final 1x1 conv to get class predictions
        self.conv2 = nn.Conv2d(in_channels // 2, num_classes, kernel_size=1)
    
    def forward(self, x, output_size):
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        
        # Upsample to original input size
        x = F.interpolate(x, size=output_size, mode='bilinear', align_corners=False)
        
        return x


class DeepLabV3Head(nn.Module):
    """
    DeepLabV3+ style decoder with ASPP (Atrous Spatial Pyramid Pooling)
    Better for segmentation than simple upsampling
    """
    def __init__(self, in_channels, num_classes, aspp_dilations=(6, 12, 18)):
        super().__init__()
        
        # ASPP Module (captures multi-scale context)
        self.aspp = ASPP(in_channels, 256, aspp_dilations)
        
        # Decoder
        self.decoder = nn.Sequential(
            ConvBNAct(256, 256, kernel_size=3),
            nn.Dropout2d(0.1),
            ConvBNAct(256, 256, kernel_size=3),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
    
    def forward(self, x, output_size):
        x = self.aspp(x)
        x = self.decoder(x)
        
        # Upsample to original size
        x = F.interpolate(x, size=output_size, mode='bilinear', align_corners=False)
        
        return x


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    def __init__(self, in_channels, out_channels, dilations):
        super().__init__()
        
        modules = []
        
        # 1x1 convolution
        modules.append(ConvBNAct(in_channels, out_channels, kernel_size=1))
        
        # Atrous convolutions with different dilation rates
        for dilation in dilations:
            modules.append(
                ConvBNAct(in_channels, out_channels, kernel_size=3, dilation=dilation)
            )
        
        # Global average pooling
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNAct(in_channels, out_channels, kernel_size=1)
        )
        
        self.convs = nn.ModuleList(modules)
        
        # Project concatenated features
        self.project = ConvBNAct(
            out_channels * (len(dilations) + 2),  # +2 for 1x1 and global pool
            out_channels,
            kernel_size=1
        )
    
    def forward(self, x):
        res = []
        
        # Apply all atrous convolutions
        for conv in self.convs:
            res.append(conv(x))
        
        # Global pooling branch
        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=x.shape[2:], 
                                    mode='bilinear', align_corners=False)
        res.append(global_feat)
        
        # Concatenate and project
        res = torch.cat(res, dim=1)
        return self.project(res)


class MobileViTv3Seg(nn.Module):
    """
    MobileViT v3 for Semantic Segmentation
    
    Can use either:
    - Simple upsampling decoder
    - DeepLabV3+ style decoder (better performance)
    """
    def __init__(self, num_classes=21, width_multiplier=1.0, decoder_type='deeplabv3'):
        super().__init__()
        
        self.decoder_type = decoder_type
        
        # Calculate channels
        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        channels = [int(c * width_multiplier) for c in [16, 32, 64, 96, 128, 160]]
        channels = [make_divisible(c) for c in channels]
        
        # ==================== ENCODER ====================
        # (Same as classification model, but we'll extract intermediate features)
        
        # Stem
        self.stem = ConvBNAct(3, channels[0], kernel_size=3, stride=2)
        
        # Stage 1: stride 2 (output: H/4)
        self.stage1 = nn.Sequential(
            InvertedResidual(channels[0], channels[1], stride=2, expand_ratio=4),
            InvertedResidual(channels[1], channels[1], stride=1, expand_ratio=4),
        )
        
        # Stage 2: stride 2 (output: H/8)
        self.stage2 = nn.Sequential(
            InvertedResidual(channels[1], channels[2], stride=2, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
        )
        
        # Stage 3: stride 2 (output: H/16)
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
        
        # Stage 4: stride 2 (output: H/32)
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
        
        # Stage 5: stride 2 (output: H/64) - we'll skip this for segmentation
        # Using lower resolution features is better for dense prediction
        
        # ==================== DECODER ====================
        if decoder_type == 'simple':
            # Simple upsampling decoder
            self.decoder = SegmentationHead(channels[4], num_classes)
        elif decoder_type == 'deeplabv3':
            # DeepLabV3+ style decoder
            self.decoder = DeepLabV3Head(channels[4], num_classes)
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")
        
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
        input_size = x.shape[2:]  # Save original H, W
        
        # Encoder
        x = self.stem(x)       # H/2
        x = self.stage1(x)     # H/4
        x = self.stage2(x)     # H/8
        x = self.stage3(x)     # H/16
        x = self.stage4(x)     # H/32
        
        # Decoder (upsamples back to original size)
        x = self.decoder(x, input_size)
        
        return x


class MobileViTv3SegSkipConnections(nn.Module):
    """
    MobileViT v3 for Segmentation with Skip Connections (U-Net style)
    Better performance by fusing multi-scale features
    """
    def __init__(self, num_classes=21, width_multiplier=1.0):
        super().__init__()
        
        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        channels = [int(c * width_multiplier) for c in [16, 32, 64, 96, 128, 160]]
        channels = [make_divisible(c) for c in channels]
        
        # ==================== ENCODER ====================
        self.stem = ConvBNAct(3, channels[0], kernel_size=3, stride=2)
        
        self.stage1 = nn.Sequential(
            InvertedResidual(channels[0], channels[1], stride=2, expand_ratio=4),
            InvertedResidual(channels[1], channels[1], stride=1, expand_ratio=4),
        )
        
        self.stage2 = nn.Sequential(
            InvertedResidual(channels[1], channels[2], stride=2, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
            InvertedResidual(channels[2], channels[2], stride=1, expand_ratio=4),
        )
        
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
        
        # ==================== DECODER with Skip Connections ====================
        # Upsample path (similar to U-Net)
        
        # Decode stage 4 → 3
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBNAct(channels[4], channels[3], kernel_size=3)
        )
        self.decode3 = nn.Sequential(
            ConvBNAct(channels[3] * 2, channels[3], kernel_size=3),  # *2 for skip connection
            ConvBNAct(channels[3], channels[3], kernel_size=3)
        )
        
        # Decode stage 3 → 2
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBNAct(channels[3], channels[2], kernel_size=3)
        )
        self.decode2 = nn.Sequential(
            ConvBNAct(channels[2] * 2, channels[2], kernel_size=3),
            ConvBNAct(channels[2], channels[2], kernel_size=3)
        )
        
        # Decode stage 2 → 1
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBNAct(channels[2], channels[1], kernel_size=3)
        )
        self.decode1 = nn.Sequential(
            ConvBNAct(channels[1] * 2, channels[1], kernel_size=3),
            ConvBNAct(channels[1], channels[1], kernel_size=3)
        )
        
        # Final upsampling and prediction
        self.final_up = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.final_conv = nn.Sequential(
            ConvBNAct(channels[1], channels[1], kernel_size=3),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels[1], num_classes, kernel_size=1)
        )
        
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
    
    def forward(self, x):
        input_size = x.shape[2:]
        
        # Encoder with skip connections
        x0 = self.stem(x)           # H/2, C=16
        x1 = self.stage1(x0)        # H/4, C=32
        x2 = self.stage2(x1)        # H/8, C=64
        x3 = self.stage3(x2)        # H/16, C=96
        x4 = self.stage4(x3)        # H/32, C=128
        
        # Decoder with skip connections
        d3 = self.up4(x4)                           # H/16
        d3 = torch.cat([d3, x3], dim=1)             # Concatenate skip
        d3 = self.decode3(d3)                       # H/16
        
        d2 = self.up3(d3)                           # H/8
        d2 = torch.cat([d2, x2], dim=1)             # Concatenate skip
        d2 = self.decode2(d2)                       # H/8
        
        d1 = self.up2(d2)                           # H/4
        d1 = torch.cat([d1, x1], dim=1)             # Concatenate skip
        d1 = self.decode1(d1)                       # H/4
        
        # Final prediction
        out = self.final_up(d1)                     # H
        out = self.final_conv(out)                  # H x W x num_classes
        
        return out


# ==================== Model Factory Functions ====================

def mobilevit_v3_seg_simple(num_classes=21, width_multiplier=1.0):
    """MobileViT v3 Segmentation with simple upsampling decoder"""
    return MobileViTv3Seg(num_classes=num_classes, width_multiplier=width_multiplier, 
                          decoder_type='simple')


def mobilevit_v3_seg_deeplabv3(num_classes=21, width_multiplier=1.0):
    """MobileViT v3 Segmentation with DeepLabV3+ style decoder"""
    return MobileViTv3Seg(num_classes=num_classes, width_multiplier=width_multiplier, 
                          decoder_type='deeplabv3')


def mobilevit_v3_seg_unet(num_classes=21, width_multiplier=1.0):
    """MobileViT v3 Segmentation with U-Net style skip connections (BEST)"""
    return MobileViTv3SegSkipConnections(num_classes=num_classes, 
                                         width_multiplier=width_multiplier)


# ==================== Testing ====================

if __name__ == "__main__":
    # Test all three variants
    
    print("Testing MobileViT v3 Segmentation Models\n")
    print("=" * 60)
    
    num_classes = 2  # Binary segmentation (crack vs no-crack)
    batch_size = 2
    img_size = 512
    
    x = torch.randn(batch_size, 3, img_size, img_size)
    print(f"Input shape: {x.shape}\n")
    
    models = {
        'Simple': mobilevit_v3_seg_simple(num_classes),
        'DeepLabV3+': mobilevit_v3_seg_deeplabv3(num_classes),
        'U-Net': mobilevit_v3_seg_unet(num_classes)
    }
    
    for name, model in models.items():
        print(f"\n{name} Decoder:")
        print("-" * 60)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        print(f"Output shape: {output.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total_params:,}")
        print(f"Model size: ~{total_params * 4 / (1024**2):.2f} MB (fp32)")
        
        # Memory usage (rough estimate)
        print(f"Output size matches input: {output.shape[2:] == x.shape[2:]}")
    
    print("\n" + "=" * 60)
    print("\nRecommendation:")
    print("- For best accuracy: Use U-Net decoder (has skip connections)")
    print("- For speed: Use Simple decoder")
    print("- For balance: Use DeepLabV3+ decoder")