import torch
import torch.nn as nn
import torch.nn.functional as F
from .basicBlocks import ResConvBlock, ASPP, AttentionBlock

class AttentionResUNet(nn.Module):
    def __init__(self, in_channels, out_channels, layer_channels = [64, 128, 256, 512]):
        super().__init__()
        
        # Encoder
        self.enc1 = ResConvBlock(in_channels, layer_channels[0])
        self.enc2 = ResConvBlock(layer_channels[0], layer_channels[1])
        self.enc3 = ResConvBlock(layer_channels[1], layer_channels[2])
        self.enc4 = ResConvBlock(layer_channels[2], layer_channels[3])

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ASPP bottleneck
        self.aspp = ASPP(layer_channels[3], layer_channels[3])

        # Decoder
        self.att4 = AttentionBlock(layer_channels[3], layer_channels[3], layer_channels[3])
        self.dec4 = ResConvBlock(layer_channels[3]*2, layer_channels[2]*2)

        self.att3 = AttentionBlock(layer_channels[2]*2, layer_channels[2], layer_channels[2])
        self.dec3 = ResConvBlock(layer_channels[2]*3, layer_channels[1]*2)

        self.att2 = AttentionBlock(layer_channels[1]*2, layer_channels[1], layer_channels[1])
        self.dec2 = ResConvBlock(layer_channels[1]*3, layer_channels[0]*2)

        self.att1 = AttentionBlock(layer_channels[0]*2, layer_channels[0], layer_channels[0])
        self.dec1 = ResConvBlock(layer_channels[0]*3, layer_channels[0])

        # Final output
        self.final_conv = nn.Conv2d(layer_channels[0], out_channels, kernel_size=1)

    def encodering_pass(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b0 = self.aspp(self.pool(e4))
        return e1, e2, e3, e4, b0

    def forward(self, x):
        
        e1,e2,e3,e4,b0 = self.encodering_pass(x)
        
        
        b = F.interpolate(b0.clone(), scale_factor=2, mode='bilinear', align_corners=True)
        
        d4 = self.dec4(torch.cat([self.att4(b, e4), b], dim=1))
        d4 = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=True)
        
        d3 = self.dec3(torch.cat([self.att3(d4, e3), d4], dim=1))
        d3 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        
        d2 = self.dec2(torch.cat([self.att2(d3, e2), d3], dim=1))
        d2 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        
        d1 = self.dec1(torch.cat([self.att1(d2, e1), d2], dim=1))
        out = self.final_conv(d1)
        return out, b0

class AttentionResUNet_Deeper(AttentionResUNet):
    def __init__(self, in_channels, out_channels, layer_channels = [64, 128, 256, 512, 1024]):
        super().__init__(in_channels, out_channels, layer_channels)
        
        # Additional Encoder
        self.enc5 = ResConvBlock(layer_channels[3], layer_channels[4])
        
        # New ASPP bottleneck
        self.aspp = ASPP(layer_channels[4], layer_channels[4])

        # Additional Decoder
        
        self.att5 = AttentionBlock(layer_channels[4], layer_channels[4], layer_channels[4])
        self.dec5 = ResConvBlock(layer_channels[4]*2, layer_channels[3]*2)

        self.att4 = AttentionBlock(layer_channels[3]*2, layer_channels[3], layer_channels[3])
        self.dec4 = ResConvBlock(layer_channels[3]*3, layer_channels[2]*2)

    
    def encodering_pass(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))

        # Bottleneck
        b0 = self.aspp(self.pool(e5))
        return e1, e2, e3, e4, e5, b0

    def forward(self, x):
        
        e1,e2,e3,e4,e5,b0 = self.encodering_pass(x)
        
        
        b = F.interpolate(b0.clone(), scale_factor=2, mode='bilinear', align_corners=True)
        
        d5 = self.dec5(torch.cat([self.att5(b, e5), b], dim=1))
        d5 = F.interpolate(d5, scale_factor=2, mode='bilinear', align_corners=True)

        d4 = self.dec4(torch.cat([self.att4(d5, e4), d5], dim=1))
        d4 = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=True)
        
        
        d3 = self.dec3(torch.cat([self.att3(d4, e3), d4], dim=1))
        d3 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        
        d2 = self.dec2(torch.cat([self.att2(d3, e2), d3], dim=1))
        d2 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        
        d1 = self.dec1(torch.cat([self.att1(d2, e1), d2], dim=1))
        out = self.final_conv(d1)
        return out, b0

class AttentionResUNet_Deeper_noLatent(AttentionResUNet_Deeper):
    def __init__(self, in_channels, out_channels, layer_channels = [64, 128, 256, 512, 1024]):
        super().__init__(in_channels, out_channels, layer_channels)
    
    def forward(self, x):
        out, b0 = super().forward(x)
        return out
        
        