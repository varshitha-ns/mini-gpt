import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(
        self,
        n_embd,
        n_heads,
        block_size,
        dropout=0.1
    ):
        super().__init__()

        assert n_embd % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = n_embd // n_heads

        # One projection produces Q, K and V
        self.qkv = nn.Linear(
            n_embd,
            3 * n_embd
        )

        # Final projection after attention heads are combined
        self.proj = nn.Linear(
            n_embd,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

        # Causal mask
        #
        # 1 = allowed to look
        # 0 = forbidden to look
        #
        # Example:
        #
        # 1 0 0 0
        # 1 1 0 0
        # 1 1 1 0
        # 1 1 1 1
        #
        mask = torch.tril(
            torch.ones(
                block_size,
                block_size
            )
        )

        self.register_buffer(
            "causal_mask",
            mask.view(
                1,
                1,
                block_size,
                block_size
            )
        )

    def forward(self, x):

        # x shape:
        # [Batch, Time, Channels]

        B, T, C = x.shape

        # Generate Q, K and V
        q, k, v = self.qkv(x).chunk(
            3,
            dim=-1
        )

        # Convert:
        #
        # [B, T, C]
        #
        # into:
        #
        # [B, Heads, T, HeadDim]

        q = q.view(
            B,
            T,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B,
            T,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B,
            T,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        # Attention scores
        #
        # Q @ K^T
        #
        # Shape:
        # [B, Heads, T, T]

        attention_scores = (
            q @ k.transpose(-2, -1)
        ) * (self.head_dim ** -0.5)

        # Apply causal mask
        #
        # Future tokens become -infinity
        # before softmax.
        attention_scores = attention_scores.masked_fill(
            self.causal_mask[
                :, :, :T, :T
            ] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.dropout(
            attention_weights
        )

        # Weighted sum of values
        output = attention_weights @ v

        # [B, Heads, T, HeadDim]
        #
        # →
        #
        # [B, T, C]

        output = output.transpose(
            1,
            2
        ).contiguous().view(
            B,
            T,
            C
        )

        # Final projection
        output = self.proj(output)

        return output