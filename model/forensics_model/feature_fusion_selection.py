import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbedding(nn.Module):
    """
    Convert a 4D feature map (B, C, H, W) to 3D embeddings (B, N, D)

    Args:
        in_channels (int): Number of input channels
        patch_size (int or tuple): Size of each patch
        embedding_dim (int): Dimension of the output embeddings
        flatten (bool): Whether to flatten the patches into a single dimension
    """
    def __init__(self, in_channels, embedding_dim, patch_size, flatten=False):
        super().__init__()


        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)

        self.patch_size = patch_size
        self.flatten = flatten


        self.proj = nn.Conv2d(
            in_channels,
            embedding_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)

        Returns:
            torch.Tensor: Embedded tensor of shape (B, N, D) where:
                B = batch size
                N = number of patches
                D = embedding dimension
        """
        B, C, H, W = x.shape


        assert H % self.patch_size[0] == 0, f"Input height {H} must be divisible by patch height {self.patch_size[0]}"
        assert W % self.patch_size[1] == 0, f"Input width {W} must be divisible by patch width {self.patch_size[1]}"


        x = self.proj(x)


        if self.flatten:
            x = x.flatten(2)

        return x


class MultiHeadCrossAttentionModule(nn.Module):
    """
    Multi-head cross attention module using nn.MultiheadAttention with
    output projection, non-linearity, and normalization
    """
    def __init__(self, hidden_dim=256, num_heads=8, dropout=0.1):
        super(MultiHeadCrossAttentionModule, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads


        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )


        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )


        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)


        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, return_attention=False):
        """
        Args:
            query (torch.Tensor): Query tensor [B, seq_len_q, hidden_dim]
            key (torch.Tensor): Key tensor [B, seq_len_k, hidden_dim]
            value (torch.Tensor): Value tensor [B, seq_len_k, hidden_dim]
            return_attention (bool): Whether to return attention weights

        Returns:
            torch.Tensor: Attention output [B, seq_len_q, hidden_dim]
            torch.Tensor (optional): Attention weights if return_attention=True
        """

        residual = query


        attn_output, attn_weights = self.multihead_attn(
            query, key, value, need_weights=return_attention
        )


        attn_output = self.norm1(residual + self.dropout(attn_output))


        proj_output = self.out_proj(attn_output)


        proj_output = self.norm2(attn_output + self.dropout(proj_output))


        ffn_output = self.ffn(proj_output)


        final_output = proj_output + self.dropout(ffn_output)

        if return_attention:
            return final_output, attn_weights
        return final_output


class ChannelFeatureFusionModule(nn.Module):
    def __init__(self, feature_channels, dense_embedding_dim, patch_size=16, hidden_dim=256, num_heads=8, dropout=0.1):
        """
        Args:
            feature_channels (int): Number of channels in the feature map (C).
            dense_embedding_dim (int): Dimension of the dense embedding (e.g., 4096).
            patch_size (int): Size of the patches for patch embeddings (e.g., 16x16).
            hidden_dim (int): Hidden dimension for processing.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout rate.
        """
        super(ChannelFeatureFusionModule, self).__init__()

        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.feature_channels = feature_channels
        self.num_heads = num_heads


        self.map_dense_embedding = nn.Sequential(
            nn.Linear(dense_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )


        self.patch_embedding = PatchEmbedding(
            feature_channels,
            hidden_dim,
            patch_size,
            flatten=True
        )

        self.position_embedding = nn.Parameter(torch.randn(1, (512//patch_size)**2, hidden_dim))


        self.cross_attention = MultiHeadCrossAttentionModule(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )



        self.channel_selector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, feature_channels * 3),
        )



        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable training"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.constant_(module.bias, 0)
                torch.nn.init.constant_(module.weight, 1.0)

    def forward(self, feature_map, dense_embedding, return_attention=False):
        """
        Args:
            feature_map (torch.Tensor): Input feature map of shape [B, C, H, W].
            dense_embedding (torch.Tensor): Dense embedding of shape [B, 1, dense_embedding_dim].
            return_attention (bool): Whether to return attention weights for visualization.

        Returns:
            weighted_feature_map (torch.Tensor): Scale-weighted feature maps of shape [B, 3, C, H, W].
            attention_weights (torch.Tensor, optional): Attention weights if return_attention=True.
        """

        target_dtype = next(self.parameters()).dtype
        target_device = next(self.parameters()).device


        feature_map = feature_map.to(dtype=target_dtype, device=target_device)
        dense_embedding = dense_embedding.to(dtype=target_dtype, device=target_device)


        feature_map = feature_map.contiguous()
        dense_embedding = dense_embedding.contiguous()

        B, C, H, W = feature_map.shape
        P = self.patch_size
        assert H % P == 0 and W % P == 0, "Feature map dimensions must be divisible by patch size"


        mapped_dense_embedding = self.map_dense_embedding(dense_embedding)


        patch_embeddings = self.patch_embedding(feature_map).transpose(1, 2)

        patch_embeddings = patch_embeddings + self.position_embedding.repeat(B, 1, 1).to(patch_embeddings.device)




        query = mapped_dense_embedding

        if return_attention:
            attention_output, attention_weights = self.cross_attention(
                query, patch_embeddings, patch_embeddings, return_attention=True
            )
        else:
            attention_output = self.cross_attention(
                query, patch_embeddings, patch_embeddings, return_attention=False
            )
            attention_weights = None

        attention_output = attention_output.squeeze(1)


        channel_logits = self.channel_selector(attention_output)
        channel_weights = channel_logits.view(B, 3, C)


        channel_weights = F.softmax(channel_weights, dim=-1)




        channel_weights_expanded = channel_weights.unsqueeze(-1).unsqueeze(-1)
        feature_map_expanded = feature_map.unsqueeze(1)
        weighted_feature_map = channel_weights_expanded * feature_map_expanded

        if return_attention:
            return weighted_feature_map, attention_weights
        return weighted_feature_map

