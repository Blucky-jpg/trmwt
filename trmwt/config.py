from dataclasses import dataclass
from typing import Literal


@dataclass
class TRMWTConfig:
    """
    Configuration for the TRMWT model.

    Attributes:
        num_classes: Number of possible cell values (e.g., 10 for Sudoku: 0-9)
        embed_dim: Dimension of the hidden state
        num_heads: Number of attention heads (must divide embed_dim)
        num_layers: Number of transformer/mixer layers
        max_grid_size: Required grid dimension (input must be exactly this size)
        num_branches: Number of exploration branches per window
        num_windows: Number of branch-explore-select cycles
        steps_per_window: Processing steps within each window
        core_type: "attention", "mixer", or "auto" (selects based on seq_len)
        freeze_threshold: Potency below which cells are frozen
        max_decay: Maximum potency decay per step (anti-confirm-bias, default 0.3)
        perturbation_scale: Standard deviation for branch perturbation initialization
        dropout: Dropout rate throughout the model
        rank: Rank of low-rank branch perturbations

    Class Methods:
        small(): Quick experimentation config
        base(): Standard config for production
        large(): High-capacity config for maximum performance

    Example:
        >>> config = TRMWTConfig(num_classes=10, max_grid_size=9)
        >>> config.total_steps  # Computed: num_windows * steps_per_window
        16
    """

    num_classes: int = 10
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    max_grid_size: int = 9  # Optimized for Sudoku
    num_branches: int = 3
    num_windows: int = 4
    steps_per_window: int = 4
    core_type: Literal["attention", "mixer", "auto"] = "mixer"
    freeze_threshold: float = 0.05
    max_decay: float = 0.3  # Anti-confirm-bias: max 30% potency loss per step
    perturbation_scale: float = 0.1
    dropout: float = 0.1
    rank: int = 16  # For Low-Rank Forking
    validate_input: bool = (
        True  # Enable/disable input validation (disable for production speed)
    )
    return_all_branch_logits: bool = True  # Store all branch logits for critic training
    branch_chunk_size: int = 0  # Process branches in chunks (0 = all at once)

    def __post_init__(self):
        # Validate all numeric parameters
        if self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes}")
        if self.embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {self.embed_dim}")
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {self.num_heads}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.max_grid_size < 1:
            raise ValueError(f"max_grid_size must be >= 1, got {self.max_grid_size}")
        if self.num_branches < 1:
            raise ValueError(f"num_branches must be >= 1, got {self.num_branches}")
        if self.num_windows < 1:
            raise ValueError(f"num_windows must be >= 1, got {self.num_windows}")
        if self.steps_per_window < 1:
            raise ValueError(
                f"steps_per_window must be >= 1, got {self.steps_per_window}"
            )
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")

        # Validate embed_dim is divisible by num_heads for attention
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        # Validate threshold ranges
        if not 0.0 <= self.freeze_threshold <= 1.0:
            raise ValueError(
                f"freeze_threshold must be in [0, 1], got {self.freeze_threshold}"
            )
        if not 0.0 < self.max_decay <= 1.0:
            raise ValueError(f"max_decay must be in (0, 1], got {self.max_decay}")
        if self.dropout < 0.0 or self.dropout > 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {self.dropout}")
        if self.perturbation_scale <= 0:
            raise ValueError(
                f"perturbation_scale must be > 0, got {self.perturbation_scale}"
            )

        # Validate new performance options
        if self.branch_chunk_size < 0:
            raise ValueError(
                f"branch_chunk_size must be >= 0, got {self.branch_chunk_size}"
            )
        if self.branch_chunk_size > 0 and self.branch_chunk_size > self.num_branches:
            raise ValueError(
                f"branch_chunk_size ({self.branch_chunk_size}) must be <= num_branches ({self.num_branches})"
            )

        self.total_steps = self.num_windows * self.steps_per_window

    @classmethod
    def small(cls) -> "TRMWTConfig":
        """Create a small config for quick experimentation."""
        return cls(
            embed_dim=64,
            num_heads=2,
            num_layers=1,
            num_branches=2,
        )

    @classmethod
    def poc(cls) -> "TRMWTConfig":
        """Create a POC config (~1M parameters) with MLP-Mixer core."""
        return cls(
            embed_dim=128,
            num_heads=4,
            num_layers=2,
            num_branches=4,
            num_windows=4,
            steps_per_window=4,
            rank=16,
            core_type="mixer",
        )

    @classmethod
    def base(cls) -> "TRMWTConfig":
        """Create the standard config for production use."""
        return cls(
            embed_dim=128,
            num_heads=4,
            num_layers=2,
        )

    @classmethod
    def large(cls) -> "TRMWTConfig":
        """Create a large config for maximum capacity."""
        return cls(
            embed_dim=768,
            num_heads=12,
            num_layers=3,
            num_branches=4,
            num_windows=6,
            steps_per_window=4,
        )
