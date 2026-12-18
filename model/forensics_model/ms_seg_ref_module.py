import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleAttentionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(SimpleAttentionLayer, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"


        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*4),
            nn.ReLU(),
            nn.Linear(embed_dim*4, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, q, k, v):

        target_dtype = self.q_proj.weight.dtype
        target_device = self.q_proj.weight.device


        q = q.to(dtype=target_dtype, device=target_device)
        k = k.to(dtype=target_dtype, device=target_device)
        v = v.to(dtype=target_dtype, device=target_device)


        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()


        residual = q


        q_proj = self.q_proj(q)
        k_proj = self.k_proj(k)
        v_proj = self.v_proj(v)


        B, q_len, embed_dim_actual = q_proj.shape
        _, k_len, _ = k_proj.shape


        if embed_dim_actual % self.num_heads != 0:
            raise ValueError(f"Embedding dimension {embed_dim_actual} must be divisible by number of heads {self.num_heads}")


        actual_head_dim = embed_dim_actual // self.num_heads


        q_proj = q_proj.view(B, q_len, self.num_heads, actual_head_dim).transpose(1, 2)
        k_proj = k_proj.view(B, k_len, self.num_heads, actual_head_dim).transpose(1, 2)
        v_proj = v_proj.view(B, k_len, self.num_heads, actual_head_dim).transpose(1, 2)


        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / (actual_head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)


        attn_output = torch.matmul(attn_weights, v_proj)


        attn_output = attn_output.transpose(1, 2).contiguous().view(B, q_len, embed_dim_actual)
        attn_output = self.out_proj(attn_output)


        q = self.norm1(residual + attn_output)


        ffn_output = self.ffn(q)


        q = self.norm2(q + ffn_output)

        return q

class RefinementAttentionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(RefinementAttentionLayer, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.layer_num = 3

        self.self_attention_layers = nn.ModuleList([
            SimpleAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(self.layer_num)
        ])
        self.cross_attention_layers = nn.ModuleList([
            SimpleAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(self.layer_num)
        ])

    def forward(self, feature_embeddings, cls_seg_embeddings):
        for i in range(self.layer_num):
            feature_embeddings = self.self_attention_layers[i](feature_embeddings, feature_embeddings, feature_embeddings)
            cls_seg_embeddings = self.cross_attention_layers[i](cls_seg_embeddings, feature_embeddings, feature_embeddings)
        return cls_seg_embeddings



class SegRefinementModule(nn.Module):
    def __init__(self, feature_channels: int, embed_dim: int, num_heads: int = 8, num_iterations: int = 3,
                 dropout: float = 0.1, patch_sizes=[16, 32, 64], kernel_params=[(3,1),(7,1),(9,2)]):
        super(SegRefinementModule, self).__init__()
        self.feature_channels = feature_channels
        self.num_iterations = num_iterations
        self.embed_dim = embed_dim
        self.patch_sizes = patch_sizes


        assert len(patch_sizes) >= num_iterations, f"Need at least {num_iterations} patch sizes"
        self.seg_pre_proj = nn.Linear(512, embed_dim) if embed_dim != 512 else nn.Identity()
        self.cls_pre_proj = nn.Linear(512, embed_dim) if embed_dim != 512 else nn.Identity()
        self.seg_post_proj = nn.Linear(embed_dim, 256) if embed_dim != 256 else nn.Identity()

        self.patch_embedders = nn.ModuleList()
        self.conv_layers = nn.ModuleList()
        self.position_embeddings_list = nn.ParameterList()

        for patch_size in patch_sizes[:num_iterations]:
            embedder = nn.Conv2d(16, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.patch_embedders.append(embedder)
            self.position_embeddings_list.append(nn.Parameter(torch.randn(1, (512//patch_size)**2, embed_dim)))

        for kernel_size, dilation in kernel_params:
            padding = (kernel_size - 1) * dilation // 2
            conv_layer = nn.Sequential(
                nn.Conv2d(feature_channels, 32, kernel_size=kernel_size, stride=1, padding=padding, dilation=dilation),
                nn.GELU(),
                nn.Conv2d(32, 16, kernel_size=kernel_size, stride=1, padding=padding, dilation=dilation),
            )
            self.conv_layers.append(conv_layer)

        self.refinement_attention_layers = nn.ModuleList([
            RefinementAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_iterations)
        ])

        self.cls_fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, 2),
        )

        self.final_attention_layer = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)


    def create_patch_embeddings(self, feature_channel, patch_embedder):
        """
        Convert a multi-channel feature map to patch embeddings.

        Args:
            feature_channel: [B, 16, H, W] - multi-scale convolutional feature map
            patch_embedder: Conv2d layer for patch embedding

        Returns:
            feature_embeddings: [B, num_patches, embed_dim] - patch embeddings
        """
        B, C, H, W = feature_channel.shape


        patch_size = patch_embedder.kernel_size[0]


        assert H % patch_size == 0 and W % patch_size == 0,            f"Feature map size {H}x{W} must be divisible by patch size {patch_size}"


        patches = patch_embedder(feature_channel)


        patches_seq = patches.flatten(2).transpose(1, 2)

        return patches_seq

    def forward(self, feature_map, cls_embeddings, seg_embeddings):
        """
        Args:
            feature_map: [B, 3, C, H, W] - gated forensic feature maps for 3 scales
            cls_embeddings: [B, 1, 512] - proposal analysis embedding
            seg_embeddings: [B, 1, 512] - proposal segmentation embedding

        Returns:
            out_seg_embeddings: [B, 1, 256] - refined segmentation prompt embedding
            logits: [B, 2] - rectified authenticity classification logits
        """
        B, C, K, H, W = feature_map.shape
        assert C >= self.num_iterations, f"Need at least {self.num_iterations} channels, got {C}"
        in_seg_embeddings = self.seg_pre_proj(seg_embeddings)
        in_cls_embeddings = self.cls_pre_proj(cls_embeddings)
        cls_seg_embeddings = torch.cat([in_cls_embeddings, in_seg_embeddings], dim=1)


        for i in range(self.num_iterations):
            channel_idx = i

            feature_channel = feature_map[:, channel_idx, :,:, :]

            feature_channel = self.conv_layers[i](feature_channel)


            feature_embeddings = self.create_patch_embeddings(feature_channel, self.patch_embedders[i])
            feature_embeddings = feature_embeddings + self.position_embeddings_list[i].repeat(B, 1, 1).to(device=feature_embeddings.device, dtype=feature_embeddings.dtype)


            feature_embeddings = feature_embeddings.to(dtype=seg_embeddings.dtype, device=seg_embeddings.device)


            feature_embeddings = feature_embeddings.contiguous()
            cls_seg_embeddings = self.refinement_attention_layers[i](feature_embeddings, cls_seg_embeddings)


        out_cls_embeddings = cls_seg_embeddings[:, 0:1, :]
        out_seg_embeddings = cls_seg_embeddings[:, 1:, :]
        out_seg_embeddings = self.final_attention_layer(out_seg_embeddings, out_cls_embeddings, out_cls_embeddings)[0]
        logits = self.cls_fc(out_cls_embeddings+in_cls_embeddings).squeeze(1)
        out_seg_embeddings = self.seg_post_proj(out_seg_embeddings+in_seg_embeddings)

        return out_seg_embeddings, logits
