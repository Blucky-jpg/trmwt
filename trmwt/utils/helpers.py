import torch
from torch import Tensor


def gather_winning_branches(z_branches: Tensor, best_indices: Tensor) -> Tensor:
    """
    Select the winning branch state for each batch item.

    This is a utility function for alternative branch selection strategies.
    The main model uses inline torch.gather() for efficiency, but this
    function provides a clearer interface for custom selection logic.

    Args:
        z_branches: Stacked branch states [B*S, D, L] where S is num_branches
        best_indices: Index of winning branch for each batch item [B]

    Returns:
        Selected branch states [B, D, L]

    Example:
        >>> z_parallel = torch.randn(6, 64, 81)  # B=2, S=3
        >>> winners = torch.tensor([0, 2])  # Batch 0 picks branch 0, batch 1 picks branch 2
        >>> selected = gather_winning_branches(z_parallel, winners)
        >>> selected.shape
        torch.Size([2, 64, 81])
    """
    B = best_indices.shape[0]
    S = z_branches.shape[0] // B
    D, L = z_branches.shape[1], z_branches.shape[2]

    batch_indices = torch.arange(B, device=z_branches.device)

    z_branches_grouped = z_branches.view(B, S, D, L)

    selected = z_branches_grouped[batch_indices, best_indices]

    return selected
