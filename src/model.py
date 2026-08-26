from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import TransformerBlock


@dataclass
class GPTConfig:

    vocab_size: int

    block_size: int = 128

    n_embd: int = 128

    n_heads: int = 4

    n_layers: int = 4

    dropout: float = 0.1


class MiniGPT(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.n_embd,
                config.n_heads,
                config.block_size,
                config.dropout
            )
            for _ in range(config.n_layers)
        ])

        # Final normalization
        self.final_layer_norm = nn.LayerNorm(
            config.n_embd
        )

        # Convert hidden representation
        # into vocabulary logits
        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(
            module,
            nn.Linear
        ):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(
                    module.bias
                )

        elif isinstance(
            module,
            nn.Embedding
        ):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(
        self,
        idx,
        targets=None
    ):

        # idx:
        #
        # [Batch, Time]

        B, T = idx.shape

        if T > self.config.block_size:
            raise ValueError(
                "Sequence length exceeds block size."
            )

        # Position IDs
        positions = torch.arange(
            T,
            device=idx.device
        )

        # Token embeddings
        token_embeddings = self.token_embedding(
            idx
        )

        # Position embeddings
        position_embeddings = self.position_embedding(
            positions
        )

        # Combine token + position information
        x = (
            token_embeddings
            + position_embeddings
        )

        # Pass through Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.final_layer_norm(x)

        # Vocabulary logits
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            # logits:
            # [B, T, vocab_size]
            #
            # targets:
            # [B, T]

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.config.vocab_size
                ),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        for _ in range(max_new_tokens):

            # Only keep the most recent context
            idx_conditioned = idx[
                :,
                -self.config.block_size:
            ]

            # Get predictions
            logits, _ = self(
                idx_conditioned
            )

            # Only prediction for final position
            logits = logits[:, -1, :]

            # Temperature
            logits = logits / temperature

            # Optional Top-K sampling
            if top_k is not None:

                values, _ = torch.topk(
                    logits,
                    min(
                        top_k,
                        logits.size(-1)
                    )
                )

                minimum_value = values[
                    :, -1
                ].unsqueeze(-1)

                logits = torch.where(
                    logits < minimum_value,
                    torch.tensor(
                        float("-inf"),
                        device=logits.device
                    ),
                    logits
                )

            # Convert logits to probabilities
            probabilities = F.softmax(
                logits,
                dim=-1
            )

            # Sample next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append next token
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx