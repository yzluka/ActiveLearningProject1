import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


mse = nn.MSELoss()

def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
    )
def up_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, 3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
    )
    
class Encoder(nn.Module):
    def __init__(self, first_latent_dim=32):
        super().__init__()
        self.e1 = nn.Sequential(
            double_conv(1, first_latent_dim),
            L2Norm(),
        )
        self.e2 = nn.Sequential(
            double_conv(first_latent_dim, first_latent_dim * 2),
            L2Norm(),
        )
        self.e3 = nn.Sequential(
            double_conv(first_latent_dim * 2, first_latent_dim * 4),
            L2Norm(),
        )
        self.e4 = nn.Sequential(
            double_conv(first_latent_dim * 4, first_latent_dim * 8),
            L2Norm(),
        )

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f4 = self.e4(f3)
        return f1, f2, f3, f4
    
class Autoencoder(nn.Module):
    def __init__(self, first_latent_dim = 32):
        super().__init__()

        self.encoder = Encoder(first_latent_dim)
        
        # ----- Decoder -----
        self.decoder = nn.Sequential(
            up_conv(first_latent_dim*8, first_latent_dim*4),
            up_conv(first_latent_dim*4, first_latent_dim*2),
            up_conv(first_latent_dim*2, first_latent_dim),
            nn.Conv2d(first_latent_dim, 1, 3, stride=1, padding=1),
            # nn.Sigmoid()
        )

    def forward(self, x):
        f1,f2,f3,f4 = self.encoder(x)
        recon = self.decoder(f4)
        return recon, (f1, f2, f3, f4)


class L2Norm(nn.Module):
    def __init__(self, dim: int = 1, eps: float = 1e-12):
        """
        A layer that applies L2 normalization along a given dimension.

        Args:
            dim (int): Dimension along which to apply normalization.
            eps (float): Small value to avoid division by zero.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return F.normalize(x, p=2, dim=self.dim, eps=self.eps)


class ConvDiscriminator(nn.Module):
    def __init__(self, in_channels=1, feature_dims=[64, 128, 256, 512]):
        super().__init__()
        layers = []

        for i, out_channels in enumerate(feature_dims):
            layers.append(nn.Conv2d(
                in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False
            ))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_channels = out_channels

        # Final output: 1 channel prediction map (PatchGAN style)
        
        self.net = nn.Sequential(*layers)
        self.clf = nn.Conv2d(in_channels, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, x):
        features = self.net(x)
        return features,  self.clf(features)   # shape: (B, 1, H', W')