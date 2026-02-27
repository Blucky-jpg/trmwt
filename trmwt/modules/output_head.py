import torch
import torch.nn as nn
from torch import Tensor


class OutputHead(nn.Module):
    """
    Converts hidden states to class logits for prediction.

    A simple MLP head that projects the hidden state to class probabilities.
    Applied at each window to produce intermediate predictions.

    Args:
        embed_dim: Dimension of the hidden state
        num_classes: Number of output classes
        dropout: Dropout rate

    Shape:
        - Input: z [B, D, L]
        - Output: logits [B, L, num_classes]
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, z: Tensor) -> Tensor:
        """
        Convert hidden state to class logits.

        Args:
            z: Hidden state [B, D, L]

        Returns:
            Class logits [B, L, num_classes]
        """
        z_transposed = z.permute(0, 2, 1)
        logits = self.head(z_transposed)
        return logits
