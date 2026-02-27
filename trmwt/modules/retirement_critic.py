import torch
import torch.nn as nn
from torch import Tensor


class RetirementCritic(nn.Module):
    """
    Predicts ERROR RATE SCORES for each branch to guide selection.

    The critic learns to predict which branches will have fewer errors.
    Lower scores indicate fewer errors = more promising branches.

    Output: Unbounded logits (not sigmoid-constrained).
    Why no sigmoid?
    - At high cell accuracy (96-97%), error rates are all near 0
    - Sigmoid compression near 0 reduces discrimination between branches
    - Raw logits preserve resolution for ranking
    - MSE loss works fine with unconstrained outputs
    - Ranking loss doesn't care about scale

    For reporting/interpretation, clamp or apply sigmoid externally if needed.

    Args:
        embed_dim: Dimension of the hidden state
        hidden_dim: Hidden dimension of the critic MLP

    Shape:
        - Input: z [B, D, L]
        - Output: scores [B] - unbounded scores (lower = better branch)
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 64,
    ):
        super().__init__()

        # Global pooling -> MLP -> raw output (no sigmoid)
        # Output is unbounded score; lower = better branch
        self.critic = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            # No Sigmoid - preserves resolution for ranking
        )

    def forward(self, z: Tensor) -> Tensor:
        """
        Predict error rate scores for each branch.

        Args:
            z: Hidden state [B, D, L]

        Returns:
            Predicted scores [B] - unbounded (lower = better branch)
        """
        scores = self.critic(z)
        return scores.squeeze(-1)
