import torch
import torch.nn as nn
import torch.nn.functional as F

class DiscrepancyExtractor(nn.Module):
    """
    Computes a discrepancy embedding from semantic embeddings E and
    forensic embeddings F by stacking E, F, their difference, and
    element-wise product, followed by two 3x3 convolutions with GELU.
    """

    def __init__(self, channels: int):
        """
        Args:
            channels: Number of channels C of the input feature maps E and F.
                      The output will also have shape (B, C, H, W).
        """
        super().__init__()

        self.discrepancy_conv = nn.Sequential(
            nn.Conv2d(in_channels=4 * channels,
                                 out_channels=2*channels,
                                 kernel_size=3,
                                 padding=1,
                                 bias=True),
            nn.GELU(),
            nn.Conv2d(in_channels=2*channels,
                                 out_channels=channels,
                                 kernel_size=3,
                                 padding=1,
                                 bias=True),
            nn.GELU(),
        )


    def forward(self, sam_embeddings: torch.Tensor, forensics_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sam_embeddings: Semantic embedding, shape (B, C, H, W)
            forensics_embeddings: Forensic feature map, shape (B, C, H, W)

        Returns:
            discrepancy_embeddings: Discrepancy embedding, shape (B, C, H, W)

        """
        dtype = sam_embeddings.dtype
        assert sam_embeddings.shape == forensics_embeddings.shape


        diff = (sam_embeddings - forensics_embeddings).to(dtype)

        mul  = (sam_embeddings * forensics_embeddings).to(dtype)


        discrepancy_embeddings = torch.cat([sam_embeddings, forensics_embeddings, diff, mul], dim=1).to(dtype)

        discrepancy_embeddings = self.discrepancy_conv(discrepancy_embeddings)

        return discrepancy_embeddings

class AnomalyAmplifier(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=channels,
                                 out_channels=1,
                                 kernel_size=3,
                                 padding=1,
                                 bias=True)
        self.sigmoid = nn.Sigmoid()
        self.GAP = nn.AdaptiveAvgPool2d(1)
        self.MLP = nn.Linear(channels, channels)
        self.init_weights()

    def init_weights(self):

        for name, param in self.named_parameters():
            if 'weight' in name:
                param.data.zero_()
            elif 'bias' in name:
                param.data.fill_(0.00)

    def forward(self, sam_embeddings: torch.Tensor, discrepancy_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sam_embeddings: Semantic embedding, shape (B, C, H, W)
            discrepancy_embeddings: Discrepancy embedding, shape (B, C, H, W)
        """
        S = self.sigmoid(self.conv(discrepancy_embeddings))
        z = self.GAP(discrepancy_embeddings)
        c = self.sigmoid(self.MLP(z.flatten(1))).unsqueeze(2).unsqueeze(3)
        enhanced_embeddings = sam_embeddings*(1+S)*(1+c)
        return enhanced_embeddings

class SemFrsEnhancement(nn.Module):
    def __init__(self, feature_channels: int, sam_channels: int = 256):
        """
        Args:
            feature_channels: Number of channels K in the input feature_map [B, K, 512, 512]
            sam_channels: Number of channels in SAM embeddings (default: 256)
        """
        super().__init__()
        self.feature_channels = feature_channels
        self.sam_channels = sam_channels


        self.feature_preprocessor = nn.Sequential(

            nn.Conv2d(feature_channels, sam_channels, kernel_size=1, bias=True),
            nn.GELU(),


            nn.Conv2d(sam_channels, sam_channels, kernel_size=8, stride=8, bias=True),
        )


        self.discrepancy_extractor = DiscrepancyExtractor(channels=sam_channels)
        self.anomaly_amplifier = AnomalyAmplifier(channels=sam_channels)

    def forward(self, feature_map: torch.Tensor, sam_image_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: Input feature map, shape [B, K, 512, 512]
            sam_image_embeddings: SAM image embeddings, shape [B, 256, 64, 64]

        Returns:
            enhanced_sam_embeddings: Enhanced SAM embeddings, shape [B, 256, 64, 64]
        """

        target_dtype = self.feature_preprocessor[0].weight.dtype if isinstance(self.feature_preprocessor[0], nn.Conv2d) else sam_image_embeddings.dtype
        target_device = self.feature_preprocessor[0].weight.device if isinstance(self.feature_preprocessor[0], nn.Conv2d) else sam_image_embeddings.device
        feature_map = feature_map.to(dtype=target_dtype, device=target_device)
        sam_image_embeddings = sam_image_embeddings.to(dtype=target_dtype, device=target_device)
        feature_map = feature_map.contiguous()
        sam_image_embeddings = sam_image_embeddings.contiguous()


        preprocessed_feature_map = self.feature_preprocessor(feature_map)


        assert preprocessed_feature_map.shape == sam_image_embeddings.shape,            f"Shape mismatch: {preprocessed_feature_map.shape} vs {sam_image_embeddings.shape}"


        discrepancy_embeddings = self.discrepancy_extractor(sam_image_embeddings, preprocessed_feature_map)


        enhanced_sam_embeddings = self.anomaly_amplifier(sam_image_embeddings, discrepancy_embeddings)

        return enhanced_sam_embeddings
