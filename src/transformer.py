import torch.nn as nn

from attention import CausalSelfAttention


class FeedForward(nn.Module):

    def __init__(
        self,
        n_embd,
        dropout=0.1
    ):
        super().__init__()

        self.network = nn.Sequential(

            # Expand representation
            nn.Linear(
                n_embd,
                4 * n_embd
            ),

            # Non-linearity
            nn.GELU(),

            # Project back
            nn.Linear(
                4 * n_embd,
                n_embd
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        n_embd,
        n_heads,
        block_size,
        dropout=0.1
    ):
        super().__init__()

        # Normalization before attention
        self.ln1 = nn.LayerNorm(n_embd)

        # Causal self-attention
        self.attention = CausalSelfAttention(
            n_embd,
            n_heads,
            block_size,
            dropout
        )

        # Normalization before feed-forward
        self.ln2 = nn.LayerNorm(n_embd)

        # Feed-forward network
        self.feed_forward = FeedForward(
            n_embd,
            dropout
        )

    def forward(self, x):

        # Attention + residual connection
        x = x + self.attention(
            self.ln1(x)
        )

        # Feed-forward + residual connection
        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x