import torch
from torch import nn
import yaml
import os

from .feature_extractor import ForensicsFeatureExtractor
from .feature_fusion_selection import ChannelFeatureFusionModule
from .sam_frs_enhancement import SemFrsEnhancement
from .ms_seg_ref_module import SegRefinementModule

class ForensicsBranch(nn.Module):
    def __init__(self, config=None):
        super(ForensicsBranch, self).__init__()


        if config is None:
            config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
            with open(config_path, "r") as f:
                config = yaml.load(f, Loader=yaml.FullLoader)

        feature_extractor_config = config["feature_extractor"]
        self.feature_extractor = ForensicsFeatureExtractor(**feature_extractor_config)
        feature_fusion_config = config["feature_fusion"]
        self.feature_fusion = ChannelFeatureFusionModule(feature_channels=self.feature_extractor.feature_channels, **feature_fusion_config)
        sam_enhancement_config = config["sem_frs_enhancement"]
        self.sam_enhancement = SemFrsEnhancement(feature_channels=self.feature_extractor.feature_channels, **sam_enhancement_config)
        seg_refinement_config = config["seg_refinement"]
        self.seg_refinement = SegRefinementModule(feature_channels=self.feature_extractor.feature_channels, **seg_refinement_config)

    def forward(self, images, noiseprints, cls_embeddings, seg_embeddings, sam_image_embeddings):
        frs_feature_maps = self.feature_extractor(images, noiseprints).to(images.dtype)
        selected_frs_feature_maps = self.feature_fusion(frs_feature_maps, cls_embeddings)
        new_seg_embeddings, logits = self.seg_refinement(selected_frs_feature_maps, cls_embeddings, seg_embeddings)
        new_sam_embeddings = self.sam_enhancement(frs_feature_maps, sam_image_embeddings)
        return new_sam_embeddings, new_seg_embeddings, logits
