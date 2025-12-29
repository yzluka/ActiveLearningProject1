import torch
import torch.nn as nn
import torch.nn.functional as F

class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.InstanceNorm2d(out_channels)
        self.gelu = nn.GELU(approximate='tanh')
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.InstanceNorm2d(out_channels)
        
        self.res = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=True)

    def forward(self, x):
        res = self.res(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        return self.gelu(out+res)

class AttentionBlock(nn.Module):
    def __init__(self, g_channels, x_channels, inter_channels):
        super().__init__()
        self.g_conv = nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=True)
        self.x_conv = nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=True)
        
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True)
        self.gelu = nn.GELU(approximate='tanh')
        self.sigmoid = nn.Sigmoid()

    def forward(self, g, x):
        g1 = self.g_conv(g)
        x1 = self.x_conv(x)
        psi = self.gelu(g1 + x1)
        psi = self.psi(psi)
        psi = self.sigmoid(psi)
        return x * psi

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        self.bn1 = nn.InstanceNorm2d(out_channels)

        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=6, dilation=6, bias=True)
        self.bn2 = nn.InstanceNorm2d(out_channels)

        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=12, dilation=12, bias=True)
        self.bn3 = nn.InstanceNorm2d(out_channels)

        self.conv4 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=18, dilation=18, bias=True)
        self.bn4 = nn.InstanceNorm2d(out_channels)

        self.out_conv = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1, bias=True)
        self.out_bn = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x1 = F.relu(self.bn1(self.conv1(x)))
        x2 = F.relu(self.bn2(self.conv2(x)))
        x3 = F.relu(self.bn3(self.conv3(x)))
        x4 = F.relu(self.bn4(self.conv4(x)))

        x_cat = torch.cat([x1, x2, x3, x4], dim=1)
        x_out = self.out_conv(x_cat)
        x_out = self.out_bn(x_out)
        return x_out