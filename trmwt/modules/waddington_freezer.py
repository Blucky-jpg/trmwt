import torch
import torch.nn as nn
from torch import Tensor


class WaddingtonFreezer(nn.Module):
    """
    Implements progressive cell commitment through potency decay.

    Inspired by Waddington's epigenetic landscape, this module gradually
    "freezes" cells that have reached confident predictions, preventing
    them from changing and allowing the model to focus on uncertain cells.

    Anti-Confirmation-Bias Mechanism:
        The max_decay parameter prevents sudden freezing. A cell can only
        lose at most (max_decay * 100)% of its potency per step, forcing
        the model to "think" for multiple steps before freezing.

    Mechanism:
        1. Compute commitment score c ∈ [0, 1] for each cell
        2. Apply dampener: commitment = c * max_decay
        3. Decay potency: new_potency = potency * (1 - commitment)
        4. Freeze gradients for cells with potency below threshold

    Gradient Flow:
        Gradient flow to the commitment net happens entirely through `new_potency`
        downstream. Where cells are frozen, `torch.where` safely detaches `z`,
        stopping gradient flow to the TRMCore for those specific cells.

    Args:
        embed_dim: Dimension of the hidden state
        freeze_threshold: Potency below which cells are frozen (default: 0.05).
            Must be in [0, 1]. Validated on construction.
        max_decay: Maximum potency decay per step (default: 0.3).
            Must be in (0, 1]. With 0.3, a cell needs at least 4-5 steps to
            fully freeze. Prevents "knee-jerk hallucinations".

    Shape:
        - z: [B, D, L] - hidden state
        - potency: [B, 1, L] - per-cell potency values
        - Returns: (z_out [B, D, L], new_potency [B, 1, L])
    """

    def __init__(
        self,
        embed_dim: int,
        freeze_threshold: float = 0.05,
        max_decay: float = 0.3,
    ):
        super().__init__()

        # Validate parameters (defense in depth)
        if not 0.0 <= freeze_threshold <= 1.0:
            raise ValueError(
                f"freeze_threshold must be in [0, 1], got {freeze_threshold}"
            )
        if not 0.0 < max_decay <= 1.0:
            raise ValueError(f"max_decay must be in (0, 1], got {max_decay}")

        self.freeze_threshold = freeze_threshold
        self.max_decay = max_decay
        self.commitment_net = nn.Conv1d(embed_dim, 1, kernel_size=1)
        # Initialize with negative bias so it starts with low commitment (no freezing)
        nn.init.constant_(self.commitment_net.bias, -3.0)

    @torch.compiler.disable  # Opt out of torch.compile - contains scalar branching that Dynamo can't handle
    def forward(
        self, z: Tensor, potency: Tensor, threshold: float | None = None
    ) -> tuple[Tensor, Tensor]:
        """
        Apply potency decay and optionally freeze low-potency cells.

        Args:
            z: Hidden state [B, D, L]
            potency: Current per-cell potency [B, 1, L]
            threshold: Override freeze threshold (for curriculum learning).
                       If None, uses self.freeze_threshold.

        Returns:
            Tuple of:
                - z_out: Potentially gradient-frozen hidden state [B, D, L]
                - new_potency: Decayed potency values [B, 1, L]
        """
        # Get threshold with runtime validation
        freeze_threshold = threshold if threshold is not None else self.freeze_threshold
        if not 0.0 <= freeze_threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {freeze_threshold}")

        # Calculate commitment score [B, 1, L]
        c = torch.sigmoid(self.commitment_net(z))

        # DAMPENER: Max decay per step prevents sudden freezing
        commitment = c * self.max_decay

        # Decay potency gradually
        # No clamp needed: potency ∈ [0,1] and (1-commitment) ∈ [0.7, 1.0],
        # so product is strictly in [0,1].
        new_potency = potency * (1.0 - commitment)

        # FAST-PATH: If threshold <= 0, fully disable freezing
        if freeze_threshold <= 0.0:
            return z, new_potency

        # Spatial Pruning: freeze gradients for cells with low potency.
        # Creates a boolean mask [B, 1, L]
        is_frozen = new_potency < freeze_threshold

        # torch.where seamlessly passes z.detach() where frozen, and z where active.
        # This replaces the slower manual trick: z + (z.detach() - z) * mask.expand_as(z)
        # Also fixes bug: old sigmoid soft mask only blocked ~69% max gradient.
        # Now cells below threshold get 100% gradient cutoff.
        z_out = torch.where(is_frozen, z.detach(), z)

        return z_out, new_potency
