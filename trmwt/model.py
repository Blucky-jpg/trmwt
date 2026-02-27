import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from typing import List
from dataclasses import dataclass

from trmwt.config import TRMWTConfig
from trmwt.modules import (
    InputEmbedder,
    TRMCore,
    WaddingtonFreezer,
    LowRankForker,
    RetirementCritic,
    OutputHead,
)


@dataclass
class TRMWTOutput:
    """
    Output container for TRMWT model forward pass.

    Attributes:
        task_outputs: List of predictions from each window [W x [B, L, num_classes]]
        branch_scores: Critic scores for each branch at each window [W x [B, S]]
        all_branch_logits: All branch predictions for critic training [W x [B, S, L, num_classes]]
            Stored as full tensors (detached) instead of Python lists for memory efficiency.
            Can be None if config.return_all_branch_logits=False.
        final_logits: Final prediction (same as task_outputs[-1]) [B, L, num_classes]
        waddington_loss: Auxiliary loss for potency regularization (scalar)
    """

    task_outputs: List[Tensor]
    branch_scores: List[Tensor]
    all_branch_logits: List[Tensor] | None  # [B, S, L, C] per window, detached
    final_logits: Tensor
    waddington_loss: Tensor


class TRMWT(nn.Module):
    """
    TRMWT: Tree-structured Reasoning Model with Waddington landscape.

    A neural architecture for constraint satisfaction problems that combines:
    - Speculative branching: Explores multiple solution paths in parallel
    - Progressive commitment: Gradually freezes confident predictions
    - Critic-guided selection: Learns to choose promising branches

    Architecture Overview:
        1. Input Embedding: Discrete grid -> continuous vectors
        2. Window Loop (repeated num_windows times):
           a. Fork: Generate S branch perturbations via low-rank decomposition
           b. Step: Process each branch for steps_per_window iterations
           c. Evaluate: Critic scores each branch's expected loss
           d. Select: Choose best branch to continue
        3. Output: Final predictions from last window

    Key Features:
        - Memory efficient: Uses low-rank branching instead of S copies
        - Gradient checkpointing: Reduces memory during training
        - Auxiliary losses: Waddington penalty + critic loss

    Args:
        config: TRMWTConfig instance with model hyperparameters

    Example:
        >>> config = TRMWTConfig(num_classes=10, max_grid_size=9)
        >>> model = TRMWT(config)
        >>> x = torch.randint(0, 10, (2, 1, 9, 9)).float()
        >>> output = model(x)
        >>> predictions = output.final_logits.argmax(dim=-1)
    """

    def __init__(self, config: TRMWTConfig):
        super().__init__()
        self.config = config

        self.embedder = InputEmbedder(
            num_classes=config.num_classes,
            embed_dim=config.embed_dim,
            max_grid_size=config.max_grid_size,
            dropout=config.dropout,
        )

        self.trm_core = TRMCore(
            embed_dim=config.embed_dim,
            seq_len=config.max_grid_size * config.max_grid_size,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            core_type=config.core_type,
            dropout=config.dropout,
            num_classes=config.num_classes,
        )

        self.waddington_freezer = WaddingtonFreezer(
            embed_dim=config.embed_dim,
            freeze_threshold=config.freeze_threshold,
            max_decay=config.max_decay,
        )

        self.forker = LowRankForker(
            embed_dim=config.embed_dim,
            num_branches=config.num_branches,
            seq_len=config.max_grid_size * config.max_grid_size,
            rank=config.rank,
            perturbation_scale=config.perturbation_scale,
        )

        self.critic = RetirementCritic(
            embed_dim=config.embed_dim,
        )

        self.output_head = OutputHead(
            embed_dim=config.embed_dim,
            num_classes=config.num_classes,
            dropout=config.dropout,
        )

    def _inner_step(
        self, z: Tensor, x_proj: Tensor, potency: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Single processing step with gradient checkpointing support.

        Combines core transformation and potency decay into a single
        checkpointable unit to reduce memory usage during training.

        Args:
            z: Hidden state [B, D, L]
            x_proj: Precomputed input projection [B, L, D] (from precompute_x_proj)
            potency: Per-cell potency [B, 1, L]

        Returns:
            Tuple of updated (z, potency)
        """
        # OPTIMIZATION: Pass precomputed x_proj to avoid recomputing embedding+projection
        z = self.trm_core(z, x_proj=x_proj)
        # Use curriculum threshold if set, otherwise use config default
        threshold = getattr(self, "_curriculum_threshold", None)
        z, potency = self.waddington_freezer(z, potency, threshold=threshold)
        return z, potency

    def set_freeze_threshold(self, threshold: float):
        """
        Set the freeze threshold for curriculum learning.

        Use threshold=0.0 to disable freezing completely (early training).
        Use threshold=0.05 for normal freezing (later training).

        Args:
            threshold: New freeze threshold value (must be in [0, 1])

        Raises:
            ValueError: If threshold is not in [0, 1]
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"freeze_threshold must be in [0, 1], got {threshold}")
        self._curriculum_threshold = threshold

    def set_logit_scale(self, scale: float):
        """
        Set the logit scale for branch selection (curriculum learning).

        Lower scale = softer selection (more exploration)
        Higher scale = sharper selection (more exploitation)

        Recommended schedule:
        - Epochs 1-3: scale=10 (soft, avoid early wrong turns)
        - Epochs 4-8: scale=25 (moderate)
        - Epochs 9+: scale=50 (sharp, confident selection)

        Args:
            scale: Logit scale multiplier (default 50.0)

        Raises:
            ValueError: If scale is not positive
        """
        if scale <= 0:
            raise ValueError(f"logit_scale must be > 0, got {scale}")
        self._logit_scale = scale

    def forward(
        self,
        x: Tensor,
        return_all_branch_logits: bool | None = None,
    ) -> TRMWTOutput:
        """
        Process input through the TRMWT model.

        Args:
            x: Input grid [B, 1, H, W] with integer values in [0, num_classes)
               Must be square (H == W) and exactly match max_grid_size (H == max_grid_size)
            return_all_branch_logits: Override config.return_all_branch_logits.
                None = use config value. True/False = explicit override.

        Returns:
            TRMWTOutput containing:
                - task_outputs: Predictions from each window
                - branch_scores: Critic scores for branch selection
                - all_branch_logits: All branch predictions for training (or None if disabled)
                - final_logits: Final prediction
                - waddington_loss: Auxiliary regularization loss

        Raises:
            ValueError: If input constraints are violated (non-square, too large, invalid values)
                ONLY when config.validate_input=True (default).
        """
        B, C, H, W = x.shape
        L = H * W
        S = self.config.num_branches

        # Backward compatibility: use getattr for new config fields
        validate_input = getattr(self.config, "validate_input", True)

        # Determine output mode
        if return_all_branch_logits is None:
            return_all_branch_logits = getattr(
                self.config, "return_all_branch_logits", True
            )

        # Input validation (controlled by config flag)
        if validate_input:
            # 1. Channel dimension must be 1
            if C != 1:
                raise ValueError(
                    f"Input channel dimension must be 1, got C={C}. "
                    "Expected shape [B, 1, H, W]."
                )
            # 2. Grid must be square
            if H != W:
                raise ValueError(
                    f"Input grid must be square (H == W), got shape ({H}, {W}). "
                    "Non-square grids are not supported."
                )
            # 3. Grid size must match config
            if H != self.config.max_grid_size:
                raise ValueError(
                    f"Input grid size ({H}, {W}) must exactly match max_grid_size "
                    f"({self.config.max_grid_size}). The model architecture requires "
                    f"fixed-size inputs. Got H={H}, expected H={self.config.max_grid_size}."
                )
            # 4. Validate integer-valued inputs explicitly (not just range check)
            # This catches silent truncation of floats like 3.7 -> 3
            if x.dtype.is_floating_point:
                if not torch.allclose(x, x.round(), atol=1e-6):
                    raise ValueError(
                        "Input values must be integers. Got floating-point values "
                        "that are not integer-valued. Use torch.randint() or ensure "
                        "float values are whole numbers."
                    )
            # 5. Range check (always needed to prevent index errors)
            x_int = x.round().long()
            if x_int.min() < 0 or x_int.max() >= self.config.num_classes:
                raise ValueError(
                    f"Input values must be in range [0, {self.config.num_classes}), "
                    f"got values in range [{x_int.min().item()}, {x_int.max().item()}]."
                )
        else:
            # Fast path: just round without validation
            x_int = x.round().long()

        z = self.embedder(x_int)
        # Match potency dtype to model dtype (AMP compatibility)
        potency = torch.ones(B, 1, L, device=z.device, dtype=z.dtype)

        task_outputs = []
        all_branch_scores = []
        all_branch_logits: List[Tensor] | None = (
            [] if return_all_branch_logits else None
        )
        # Match accumulator dtype to model dtype (AMP compatibility)
        potency_accum = torch.tensor(0.0, device=z.device, dtype=z.dtype)
        n_potency_samples = 0

        # OPTIMIZATION: Precompute x_proj once outside window loop
        # x_embed + input_proj is expensive; compute once and expand
        # x_proj: [B, L, D]
        x_proj = self.trm_core.precompute_x_proj(x_int)

        for w in range(self.config.num_windows):
            z_base, U, V = self.forker(z)

            # OPTIMIZATION: Use expand+reshape instead of repeat_interleave
            # repeat_interleave copies memory, expand is zero-copy
            # U: [B, S, D, R], V: [B, S, L, R]
            U_parallel = U.reshape(B * S, self.config.embed_dim, self.config.rank)
            V_parallel = V.reshape(B * S, L, self.config.rank)

            # FIX: Use broadcasting addition instead of expand+reshape
            # The old expand+reshape trick doesn't save memory because reshape()
            # internally calls contiguous().copy()
            #
            # delta_parallel: [B*S, D, L]
            # Reshape delta to [B, S, D, L] for broadcasting with z_base [B, D, L]
            delta_parallel = torch.bmm(U_parallel, V_parallel.transpose(1, 2))
            delta = delta_parallel.view(B, S, self.config.embed_dim, L)

            # Native broadcasting: z_base [B, D, L] -> [B, 1, D, L] + delta [B, S, D, L]
            # This is truly zero-copy until the final view
            z_parallel = (z_base.unsqueeze(1) + delta).view(
                B * S, self.config.embed_dim, L
            )

            # Potency still needs repeat_interleave since it changes per window
            # (can't use expand because each window modifies potency differently)
            potency_parallel = potency.repeat_interleave(S, dim=0)

            # FIX: Use repeat_interleave for x_proj (the expand+reshape was also broken)
            x_proj_parallel = x_proj.repeat_interleave(S, dim=0)

            # Step all branches in parallel
            for k in range(self.config.steps_per_window):
                if self.training:
                    z_parallel, potency_parallel = checkpoint(
                        self._inner_step,
                        z_parallel,
                        x_proj_parallel,
                        potency_parallel,
                        use_reentrant=False,
                    )
                else:
                    # Inference: skip checkpoint overhead (~30% faster)
                    z_parallel, potency_parallel = self._inner_step(
                        z_parallel, x_proj_parallel, potency_parallel
                    )

            # Compute outputs for all branches at once
            logits_parallel = self.output_head(z_parallel)
            # scores_parallel: [B*S] -> [B, S]
            scores_parallel = self.critic(z_parallel.detach()).view(B, S)

            window_logits = logits_parallel.view(B, S, L, self.config.num_classes)
            window_scores = scores_parallel

            all_branch_scores.append(window_scores)

            # OPTIMIZATION: Only store branch logits if needed for critic training
            # Can save massive memory: [B, S, L, C] per window
            if return_all_branch_logits and all_branch_logits is not None:
                all_branch_logits.append(window_logits.detach())

            # OPTIMIZATION: Direct index selection instead of Gumbel-softmax
            #
            # The original used F.gumbel_softmax(logits, hard=True) + one-hot weighted sums.
            # This creates branch_weights [B,S] then does:
            #   stacked_z * branch_weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
            #
            # Problems with original approach:
            # 1. Gumbel-softmax is slow for simple discrete selection
            # 2. One-hot weighted sums broadcast multiply then reduce
            # 3. branch_weights carries no gradient anyway (scores detached!)
            #
            # Solution: Direct index selection with gather is 2-3x faster
            # and uses less memory. Gradients still flow correctly through the
            # selected branch's latent state.

            # scores are "lower is better", so negate for logits
            # Detach to prevent task-loss gradients from affecting critic
            logit_scale = getattr(self, "_logit_scale", 50.0)
            logits = -window_scores.detach() * logit_scale  # [B, S]

            # OPTIMIZATION: Direct index selection (no Gumbel, no one-hot)
            if self.training:
                # Gumbel-max: use exponential for faster Gumbel noise on CUDA
                # exponential_() is faster than uniform + double log
                g = -torch.empty_like(logits).exponential_().log()
                best_idx = (logits + g).argmax(dim=-1)  # [B]
            else:
                # Inference: strictly pick the best branch (greedy)
                best_idx = logits.argmax(dim=-1)  # [B]

            # Direct gather: zero-copy selection instead of weighted sum
            b_idx = torch.arange(B, device=logits.device)

            # Select winning z using advanced indexing
            stacked_z = z_parallel.view(B, S, self.config.embed_dim, L)
            z = stacked_z[b_idx, best_idx]  # [B, D, L]

            # Select winning potency
            stacked_potency = potency_parallel.view(B, S, 1, L)
            potency = stacked_potency[b_idx, best_idx]  # [B, 1, L]

            # FIX: Only accumulate potency for the SELECTED branch
            # Previously we were penalizing ALL branches' potency, including rejected ones
            # This caused contradictory gradients - optimizing freezing for paths we discarded
            potency_accum = potency_accum + potency.mean()
            n_potency_samples += 1

            # Select winning logits (output predictions)
            window_logits_reshaped = window_logits  # [B, S, L, C]
            best_logits = window_logits_reshaped[b_idx, best_idx]  # [B, L, C]
            task_outputs.append(best_logits)

        waddington_loss = potency_accum / max(n_potency_samples, 1)

        # Guard against zero windows
        if not task_outputs:
            raise ValueError(
                f"num_windows must be >= 1, got {self.config.num_windows}. "
                "Cannot produce output with zero windows."
            )

        return TRMWTOutput(
            task_outputs=task_outputs,
            branch_scores=all_branch_scores,
            all_branch_logits=all_branch_logits,
            final_logits=task_outputs[-1],
            waddington_loss=waddington_loss,
        )

    def count_parameters(self) -> int:
        """
        Count the number of trainable parameters in the model.

        Returns:
            Number of parameters with requires_grad=True
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def compile(
        self,
        mode: str = "default",
        fullgraph: bool = False,
        dynamic: bool = False,
    ) -> "TRMWT":
        """
        Compile leaf modules for better performance (PyTorch 2.0+).

        IMPORTANT: Do NOT compile the entire forward() pass. The outer loop
        contains dynamic branch selection and Python control flow which causes
        graph breaks. Instead, we compile only the heavy computational modules.

        Strategy:
            1. TRMCore: Uses fullgraph=True for MLP-Mixer (static graphs) or
               fullgraph=fullgraph arg for Attention (can be brittle with fullgraph).
            2. WaddingtonFreezer: Element-wise ops (sigmoid, detach, where) cause
               memory bottlenecks. Compilation fuses them into one read/write.
            3. Outer loop remains uncompiled - Python handles control flow.

        Args:
            mode: Compilation mode ("default", "reduce-overhead", "max-autotune")
            fullgraph: Force full graph for compiled modules. For TRMCore, this
                is ignored for MLP-Mixer (always True) and respected for Attention.
                Default False is safer for attention cores.
            dynamic: Enable dynamic shapes (default: False for fixed-size inputs)

        Returns:
            self (for chaining)

        Example:
            >>> model = TRMWT(config)
            >>> model.compile()  # Compiles TRMCore and WaddingtonFreezer
            >>> output = model(x)  # Now faster!

        Note:
            Requires PyTorch 2.0+. Falls back to eager mode on failure.
        """
        try:
            import torch._dynamo

            # Determine fullgraph setting for TRMCore based on core_type
            # MLP-Mixers are entirely static and benefit from fullgraph=True
            # Attention can be brittle with fullgraph, use fullgraph arg as-is
            core_fullgraph = fullgraph if self.config.core_type == "attention" else True

            # Compile TRMCore with appropriate fullgraph setting
            # This fuses LayerNorm, GELU, and Linears into a single CUDA kernel
            self.trm_core = torch.compile(
                self.trm_core,
                mode=mode,
                fullgraph=core_fullgraph,
                dynamic=dynamic,
            )

            # Compile WaddingtonFreezer - fuses element-wise ops
            # Element-wise ops (sigmoid, detach, where) are memory-bound
            # Compilation fuses into single memory read/write
            self.waddington_freezer = torch.compile(
                self.waddington_freezer,
                mode=mode,
                fullgraph=fullgraph,
                dynamic=dynamic,
            )

            # Optionally compile OutputHead and RetirementCritic for small gains
            self.output_head = torch.compile(
                self.output_head,
                mode=mode,
                fullgraph=fullgraph,
                dynamic=dynamic,
            )
            self.critic = torch.compile(
                self.critic,
                mode=mode,
                fullgraph=fullgraph,
                dynamic=dynamic,
            )

            return self

        except Exception as e:
            # Catch broader exceptions: ImportError, AttributeError, RuntimeError
            # from backend compilation failures, not just missing torch._dynamo
            import warnings

            warnings.warn(
                f"torch.compile() failed: {type(e).__name__}: {e}. "
                "Falling back to eager mode. "
                "Install PyTorch 2.0+ for compilation support.",
                UserWarning,
            )
            return self
