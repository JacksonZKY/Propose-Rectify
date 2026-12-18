from .forensics_branch import ForensicsBranch
import os
import yaml

__all__ = ["ForensicsBranch", "load_frs_config"]


config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

def load_frs_config(config_path=config_path):
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

if __name__ == "__main__":
    import torch

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    model = ForensicsBranch().cuda().to(torch.bfloat16)

    images = torch.randn(8, 3, 512, 512).cuda().to(torch.bfloat16)
    noiseprints = torch.randn(8, 1, 512, 512).cuda().to(torch.bfloat16)
    cls_embeddings = torch.randn(8, 1, 512).cuda().to(torch.bfloat16)
    seg_embeddings = torch.randn(8, 1, 512).cuda().to(torch.bfloat16)
    sam_embeddings = torch.randn(8, 256, 64, 64).cuda().to(torch.bfloat16)
    new_sam_embeddings, new_seg_embeddings, logits = model(images, noiseprints, cls_embeddings, seg_embeddings, sam_embeddings)
    print(new_sam_embeddings.shape)
    print(new_seg_embeddings.shape)
    print(logits.shape)