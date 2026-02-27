import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TRMWTLoss(nn.Module):
    """
    Combined loss function for TRMWT training.

    Computes four loss components:
    1. Task Loss: Cross-entropy on predictions vs targets (window-weighted)
    2. Critic MSE Loss: MSE between predicted and actual error rates
    3. Critic Ranking Loss: Pairwise ranking to improve branch selection
    4. Waddington Loss: Penalty to encourage early cell commitment

    The ranking loss helps the critic learn to rank branches correctly,
    which is more important for routing than perfect calibration.

    Args:
        waddington_weight: Weight for Waddington loss (default: 0.0001).
        critic_weight: Weight for combined critic loss (default: 1.0)
        ranking_weight: Weight for ranking loss within critic (default: 0.5)
            Total critic loss = mse_loss + ranking_weight * ranking_loss
        task_weight: Weight for task loss (default: 1.0)
        label_smoothing: Label smoothing for cross-entropy (default: 0.0)
        window_weights: Weights for each window's task loss (default: exponential)
        critic_variance_weight: Weight for variance penalty (default: 1.0).
            Uses soft hinge: penalty = max(0, min_var_target - actual_var)
        min_var_target: Minimum variance target (default: 0.001).
            Critic penalized only when variance falls below this threshold.

    Example:
        >>> criterion = TRMWTLoss(waddington_weight=0.0001)
        >>> loss_dict = criterion(model_output, targets)
        >>> loss_dict["total_loss"].backward()
    """

    def __init__(
        self,
        waddington_weight: float = 0.0001,
        critic_weight: float = 1.0,
        ranking_weight: float = 0.5,
        task_weight: float = 1.0,
        label_smoothing: float = 0.0,
        window_weights: list[float] | None = None,
        critic_variance_weight: float = 1.0,
        min_var_target: float = 0.001,
    ):
        super().__init__()

        # Validate parameters
        if waddington_weight < 0:
            raise ValueError(f"waddington_weight must be >= 0, got {waddington_weight}")
        if critic_weight < 0:
            raise ValueError(f"critic_weight must be >= 0, got {critic_weight}")
        if ranking_weight < 0:
            raise ValueError(f"ranking_weight must be >= 0, got {ranking_weight}")
        if task_weight < 0:
            raise ValueError(f"task_weight must be >= 0, got {task_weight}")
        if not 0.0 <= label_smoothing <= 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1], got {label_smoothing}"
            )

        self.waddington_weight = waddington_weight
        self.critic_weight = critic_weight
        self.ranking_weight = ranking_weight
        self.task_weight = task_weight
        self.label_smoothing = label_smoothing
        self.critic_variance_weight = critic_variance_weight
        self.min_var_target = min_var_target

        # Window weights: later windows get higher weight
        # This prevents the model from being forced to guess accurately in early windows
        # Default: exponential weighting [0.1, 0.2, 0.3, 0.4] for 4 windows
        self.window_weights = window_weights

    def compute_task_loss(
        self,
        task_outputs: list[Tensor],
        targets: Tensor,
    ) -> Tensor:
        """
        Compute cross-entropy loss with exponentially weighted windows.

        Later windows get higher weights, so the model focuses on getting
        the final answer right rather than early guesses.

        Args:
            task_outputs: List of predictions from each window
            targets: Ground truth labels [B, H, W]

        Returns:
            Weighted cross-entropy loss (scalar)
        """
        if not task_outputs:
            return torch.tensor(0.0, device=targets.device)

        num_windows = len(task_outputs)

        # Generate window weights if not provided
        if self.window_weights is not None and len(self.window_weights) == num_windows:
            weights = self.window_weights
        else:
            # Default: exponential weighting that sums to 1.0
            # e.g., for 4 windows: [0.1, 0.2, 0.3, 0.4]
            weights = [
                (i + 1) / (num_windows * (num_windows + 1) / 2) * num_windows
                for i in range(num_windows)
            ]
            # Normalize to sum to 1
            total = sum(weights)
            weights = [w / total for w in weights]

        total_loss = torch.tensor(0.0, device=targets.device)

        targets_flat = targets.view(targets.size(0), -1)

        for w_idx, output in enumerate(task_outputs):
            loss = F.cross_entropy(
                output.view(-1, output.size(-1)),
                targets_flat.view(-1).long(),
                label_smoothing=self.label_smoothing,
            )
            total_loss = total_loss + weights[w_idx] * loss

        return total_loss

    def compute_critic_loss(
        self,
        branch_scores: list[Tensor],
        all_branch_logits: list[Tensor],
        targets: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Train the critic to predict ERROR RATE and rank branches correctly.

        Returns two losses:
        1. MSE Loss: Calibrated error rate prediction
        2. Ranking Loss: Correct pairwise ordering (more important for routing)

        The ranking loss uses pairwise comparisons:
        - For each pair of branches (i, j), we want:
          pred[i] < pred[j] when actual_error[i] < actual_error[j]
        - This is implemented as binary cross-entropy on pairwise differences

        Args:
            branch_scores: Critic predictions for each window [W x [B, S]]
            all_branch_logits: All branch predictions [W x [B, S, L, num_classes]]
                Each tensor is [B, S, L, C] containing all branch logits.
            targets: Ground truth labels [B, H, W]

        Returns:
            Tuple of (mse_loss, ranking_loss, variance_penalty) - all scalars
        """
        total_mse_loss = torch.tensor(0.0, device=targets.device)
        total_ranking_loss = torch.tensor(0.0, device=targets.device)
        total_variance_penalty = torch.tensor(0.0, device=targets.device)

        targets_flat = targets.view(targets.size(0), -1)  # [B, L]

        # Loop through each window (W)
        for scores, window_logits in zip(branch_scores, all_branch_logits):
            # scores is [B, S], window_logits is [B, S, L, num_classes]
            with torch.no_grad():
                # Vectorized: compute all branches at once
                # preds: [B, S, L]
                preds = window_logits.argmax(dim=-1)
                # Compare to targets: [B, L] -> [B, 1, L] for broadcasting
                # error_rate: [B, S]
                actual_error_rates = (
                    (preds != targets_flat.unsqueeze(1)).float().mean(dim=-1)
                )

            # MSE between predicted score and actual error rate
            mse_loss = F.mse_loss(scores, actual_error_rates)
            total_mse_loss = total_mse_loss + mse_loss

            # Ranking loss: pairwise comparisons
            # FIXED: Only compute on meaningful pairs + scale logits for gradient
            S = scores.size(1)
            if S >= 2:
                # Only compute ranking loss on pairs where branches actually differ meaningfully
                # This avoids zero-gradient from nearly-tied pairs
                margin = (
                    0.01  # ignore pairs where actual error rates differ by less than 1%
                )
                actual_diff = actual_error_rates.unsqueeze(
                    2
                ) - actual_error_rates.unsqueeze(1)
                meaningful_pairs = actual_diff.abs() > margin  # [B, S, S] boolean mask

                if meaningful_pairs.any():
                    pred_diff = scores.unsqueeze(2) - scores.unsqueeze(1)
                    target_sign = (actual_diff < 0).float()

                    ranking_loss = F.binary_cross_entropy_with_logits(
                        -pred_diff * 10.0,  # scale up so gradients aren't near-zero
                        target_sign,
                        reduction="none",
                    )
                    # Only average over meaningful pairs
                    ranking_loss = (
                        ranking_loss * meaningful_pairs.float()
                    ).sum() / meaningful_pairs.float().sum().clamp(min=1)
                    total_ranking_loss = total_ranking_loss + ranking_loss
                else:
                    # No meaningful pairs - add small dummy loss to maintain graph
                    total_ranking_loss = total_ranking_loss + torch.tensor(
                        0.0, device=targets.device
                    )

                # Variance regularization: penalize critic if scores are too uniform
                # Uses soft hinge: only penalize when variance is BELOW target minimum
                # This avoids the 1/var blowup when branches are genuinely similar
                score_var = scores.var(dim=-1)  # [B] - variance across branches
                # relu: penalty = max(0, target - actual_var) → only fires when too collapsed
                variance_penalty = F.relu(self.min_var_target - score_var).mean()
                total_variance_penalty = total_variance_penalty + variance_penalty

        n_windows = len(branch_scores) if branch_scores else 1
        avg_mse_loss = total_mse_loss / n_windows
        avg_ranking_loss = total_ranking_loss / n_windows
        avg_variance_penalty = total_variance_penalty / n_windows

        return avg_mse_loss, avg_ranking_loss, avg_variance_penalty

    def forward(
        self,
        model_output,
        targets: Tensor,
    ) -> dict[str, Tensor]:
        """
        Compute all loss components.

        Args:
            model_output: TRMWTOutput from model forward pass
            targets: Ground truth labels [B, H, W]

        Returns:
            Dictionary with keys:
                - "total_loss": Combined weighted loss
                - "task_loss": Cross-entropy loss
                - "critic_mse_loss": Critic MSE prediction loss
                - "critic_ranking_loss": Critic ranking loss
                - "critic_variance_penalty": Variance regularization penalty
                - "critic_loss": Combined critic loss (mse + ranking + variance)
                - "waddington_loss": Potency regularization
        """
        # Task Loss: mean CE of all task outputs
        task_loss = self.compute_task_loss(model_output.task_outputs, targets)

        # Critic Loss: MSE + ranking + variance regularization
        critic_mse_loss, critic_ranking_loss, critic_variance_penalty = (
            self.compute_critic_loss(
                model_output.branch_scores,
                model_output.all_branch_logits,
                targets,
            )
        )

        # Combined critic loss with variance regularization
        critic_loss = (
            critic_mse_loss
            + self.ranking_weight * critic_ranking_loss
            + self.critic_variance_weight * critic_variance_penalty
        )

        # Waddington Penalty: encourage early freezing
        waddington_loss = model_output.waddington_loss

        total_loss = (
            self.task_weight * task_loss
            + self.critic_weight * critic_loss
            + self.waddington_weight * waddington_loss
        )

        return {
            "total_loss": total_loss,
            "task_loss": task_loss,
            "critic_mse_loss": critic_mse_loss,
            "critic_ranking_loss": critic_ranking_loss,
            "critic_variance_penalty": critic_variance_penalty,
            "critic_loss": critic_loss,
            "waddington_loss": waddington_loss,
        }
