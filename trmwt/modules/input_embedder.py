import torch
import torch.nn as nn
from torch import Tensor


class InputEmbedder(nn.Module):
    """
    Embeds discrete grid inputs into continuous vector representations.

    Combines token embeddings (for cell values) with learned positional embeddings.
    Designed for 2D grid inputs like Sudoku puzzles.

    Args:
        num_classes: Number of possible cell values (e.g., 10 for Sudoku: 0-9)
        embed_dim: Dimension of the embedding vectors
        max_grid_size: Maximum supported grid dimension (allocates max_grid_size² positions)
        dropout: Dropout rate applied after embedding

    Shape:
        - Input: [B, 1, H, W] where H, W <= max_grid_size
        - Output: [B, D, L] where L = H * W and D = embed_dim
    """

    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        max_grid_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.max_grid_size = max_grid_size

        self.token_embedding = nn.Embedding(num_classes, embed_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, max_grid_size * max_grid_size, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """
        Embed the input grid.

        Args:
            x: Input grid [B, 1, H, W] with integer values in [0, num_classes)

        Returns:
            Embedded representation [B, D, L] where L = H * W
        """
        B, _, H, W = x.shape
        L = H * W

        x_flat = x.view(B, H * W).long()
        z = self.token_embedding(x_flat)
        z = z + self.position_embedding[:, :L, :]
        z = self.dropout(z)
        z = z.permute(0, 2, 1)

        return z
