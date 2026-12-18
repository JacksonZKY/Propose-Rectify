import torch
import torch.nn as nn
from .filters import SRMFilter, SobelFilter, BayarConv2d
import sys

class ForensicsFeatureExtractor(nn.Module):
    def __init__(self, in_channels=3, filters=["SRM", "Sobel", "Bayar", "Noiseprint"]):
        super().__init__()
        self.in_channels = in_channels

        self.srm = None
        self.bayar = None
        self.sobel = None
        self.noiseprint = None
        self.rgb = None

        if "SRM" in filters:
            self.srm = SRMFilter(in_channels=self.in_channels)
        if "Bayar" in filters:
            self.bayar = BayarConv2d(in_channels=self.in_channels, out_channels=3)
        if "Sobel" in filters:
            self.sobel = SobelFilter(in_channels=self.in_channels, out_channels=3)
        if "Noiseprint" in filters:
            self.noiseprint = True
        if "RGB" in filters:
            self.rgb = True

        self.feature_channels = (3 if self.srm is not None else 0) +                              (3 if self.sobel is not None else 0) +                              (3 if self.bayar is not None else 0) +                              (1 if self.noiseprint is not None else 0) +                              (3 if self.rgb is not None else 0)

        self.instance_norm = nn.InstanceNorm2d(self.feature_channels)

    def forward(self, x, noiseprint):
        original_dtype = x.dtype
        device = x.device
        assert x.shape[1] == self.in_channels, f"Input channels {x.shape[1]} do not match initialized channels {self.in_channels}"


        x = x.contiguous()
        noiseprint = noiseprint.contiguous()

        features = []
        if self.srm:
            srm_features = self.srm(x)
            features.append(srm_features)
        if self.sobel:
            sobel_features = self.sobel(x)
            features.append(sobel_features)
        if self.bayar:
            bayar_features = self.bayar(x)
            features.append(bayar_features)
        if self.noiseprint:
            features.append(noiseprint)
        if self.rgb:
            features.append(x)

        features = torch.cat(features, dim=1)
        features = self.instance_norm(features)
        features = features.to(original_dtype).contiguous()
        return features
