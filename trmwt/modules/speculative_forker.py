import torch
import torch.nn as nn
from torch import Tensor


class LowRankForker(nn.Module):
    """
    Creates diverse exploration branches via low-rank perturbations.

    Instead of maintaining S separate copies of the hidden state, this module
    generates branch-specific perturbations using a low-rank decomposition:
        delta_s = U_s @ V_s^T
    where U and V are predicted from the global context.

    This is memory-efficient and allows the model to explore multiple
    solution paths in parallel.

    The forward pass returns the base state and low-rank factors separately,
    allowing for efficient parallel computation of all branches:
        z_s = z_base + U[:,s,:,:] @ V[:,s,:,:].T

    Weight Initialization:
        Weights are initialized with std = perturbation_scale / R^0.25 to keep
        perturbation magnitude stable across ranks. Since Var(delta) = R * Var(U) * Var(V),
        using the 4th root ensures Var(delta) = scale^4 regardless of rank.

    Args:
        embed_dim: Dimension of the hidden state
        num_branches: Number of exploration branches (S)
        seq_len: Length of the sequence (max_grid_size²)
        rank: Rank of the perturbation decomposition (R)
        perturbation_scale: Base scale for perturbation weights. Actual init
            std = perturbation_scale / R^0.25 to keep delta variance constant.
            Default: 0.1

    Shape:
        - Input: z [B, D, L]
        - Output: (z_base [B, D, L], U [B, S, D, R], V [B, S, L, R])
    """

    def __init__(
        self,
        embed_dim: int,
        num_branches: int,
        seq_len: int = 81,
        rank: int = 8,
        perturbation_scale: float = 0.1,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.embed_dim = embed_dim
        self.rank = rank
        self.seq_len = seq_len

        # Each branch gets a unique learned query vector
        # This forces diversity by construction — branches can't collapse
        # to the same output because they start from different points
        self.branch_queries = nn.Parameter(torch.randn(num_branches, embed_dim) * 0.1)

        # Project per-branch from unique context
        self.u_proj = nn.Linear(embed_dim, num_branches * embed_dim * rank)
        self.v_proj = nn.Linear(embed_dim, num_branches * seq_len * rank)

        # Initialize with small weights so branches start near the base state
        #
        # For delta = U @ V^T, the variance of each element is:
        #   Var(delta_ij) = R * Var(U) * Var(V)
        #
        # To keep perturbation magnitude constant regardless of rank, we need:
        #   std = scale / R^0.25 (not scale / sqrt(R))
        # This ensures Var(delta) = scale^4, independent of R.
        #
        # Using scale/sqrt(R) would cause Var(delta) = scale^4 / R, making
        # higher-rank branches have vanishingly small perturbations.
        init_std = perturbation_scale / (rank**0.25)
        nn.init.normal_(self.u_proj.weight, std=init_std)
        nn.init.zeros_(self.u_proj.bias)
        nn.init.normal_(self.v_proj.weight, std=init_std)
        nn.init.zeros_(self.v_proj.bias)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        Generate low-rank factors for branch perturbations.

        Args:
            z: Current hidden state [B, D, L]

        Returns:
            Tuple of:
                - z_base: Base state (unchanged) [B, D, L]
                - U: First low-rank factors [B, S, D, R]
                - V: Second low-rank factors [B, S, L, R]
        """
        B, D, L = z.shape
        S = self.num_branches
        R = self.rank

        # Validate input dimensions match expected config
        assert D == self.embed_dim, f"Expected embed_dim={self.embed_dim}, got D={D}"
        assert L == self.seq_len, f"Expected seq_len={self.seq_len}, got L={L}"

        # Pool z to get global context for forking
        z_pooled = z.mean(dim=-1)  # [B, D]

        # Add branch-specific query to the pooled context
        # branch_queries: [S, D] -> [1, S, D] -> [B, S, D]
        branch_context = z_pooled.unsqueeze(1) + self.branch_queries.unsqueeze(0)

        # Optional: small noise during training to break symmetry
        if self.training:
            noise = torch.randn_like(branch_context) * 0.01
            branch_context = branch_context + noise

        # branch_context: [B, S, D] -> [B*S, D] for batch projection
        branch_context_flat = branch_context.view(B * S, D)

        # Project each branch independently from its unique context
        # Using shared weights but different inputs (branch_queries ensure diversity)
        u_params = self.u_proj(branch_context_flat).view(B, S, self.embed_dim, R)
        v_params = self.v_proj(branch_context_flat).view(B, S, self.seq_len, R)

        return z, u_params, v_params

    def materialize_branch(
        self, z_base: Tensor, U: Tensor, V: Tensor, branch_idx: int
    ) -> Tensor:
        """
        Materialize a single branch's state on-demand.

        This method is provided for inference/debugging scenarios where computing
        all branches at once is unnecessary. During training, the forward pass
        materializes all branches in parallel for efficiency.

        Args:
            z_base: Base state [B, D, L]
            U: Low-rank factors [B, S, D, R]
            V: Low-rank factors [B, S, L, R]
            branch_idx: Which branch to materialize (0 <= branch_idx < num_branches)

        Returns:
            Branch state: z_base + U[:,branch_idx,:,:] @ V[:,branch_idx,:,:].T -> [B, D, L]

        Raises:
            IndexError: If branch_idx is out of range
        """
        if not 0 <= branch_idx < self.num_branches:
            raise IndexError(
                f"branch_idx must be in [0, {self.num_branches}), got {branch_idx}"
            )

        B, D, L = z_base.shape
        U_s = U[:, branch_idx, :, :]  # [B, D, R]
        V_s = V[:, branch_idx, :, :]  # [B, L, R]

        # delta = U_s @ V_s.T -> [B, D, L]
        delta = torch.bmm(U_s, V_s.transpose(1, 2))

        return z_base + delta
