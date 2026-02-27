# API Reference

This document provides detailed API documentation for all public classes and functions in TRMWT.

## Table of Contents

- [Configuration](#configuration)
  - [TRMWTConfig](#trmwtconfig)
- [Model](#model)
  - [TRMWT](#trmwt)
  - [TRMWTOutput](#trmwtoutput)
- [Modules](#modules)
  - [InputEmbedder](#inputembedder)
  - [TRMCore](#trmcore)
  - [WaddingtonFreezer](#waddingtonfreezer)
  - [LowRankForker](#lowrankforker)
  - [RetirementCritic](#retirementcritic)
  - [OutputHead](#outputhead)
- [Losses](#losses)
  - [TRMWTLoss](#trmwtloss)
- [Data](#data)
  - [SudokuDataset](#sudokudataset)
  - [generate_sudoku](#generate_sudoku)
  - [is_valid_sudoku](#is_valid_sudoku)

---

## Configuration

### TRMWTConfig

Configuration dataclass for the TRMWT model.

```python
from trmwt import TRMWTConfig

config = TRMWTConfig(
    num_classes=10,
    embed_dim=128,
    num_heads=4,
    num_layers=2,
    max_grid_size=9,
    num_branches=3,
    num_windows=4,
    steps_per_window=4,
    core_type="mixer",
    freeze_threshold=0.05,
    perturbation_scale=0.1,
    dropout=0.1,
    rank=16,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_classes` | `int` | `10` | Number of output classes (0-9 for Sudoku digits) |
| `embed_dim` | `int` | `128` | Dimension of token embeddings |
| `num_heads` | `int` | `4` | Number of attention heads (used when core_type="attention") |
| `num_layers` | `int` | `2` | Number of transformer layers in TRMCore |
| `max_grid_size` | `int` | `9` | Maximum grid dimension (9 for standard Sudoku) |
| `num_branches` | `int` | `3` | Number of speculative branches to generate |
| `num_windows` | `int` | `4` | Number of processing windows |
| `steps_per_window` | `int` | `4` | Number of processing steps within each window |
| `core_type` | `Literal["attention", "mixer", "auto"]` | `"mixer"` | Type of core layer to use |
| `freeze_threshold` | `float` | `0.05` | Potency threshold below which gradients are frozen |
| `perturbation_scale` | `float` | `0.1` | Scale of perturbations for branch generation |
| `dropout` | `float` | `0.1` | Dropout probability |
| `rank` | `int` | `16` | Rank for low-rank factorization in branch generation |

#### Computed Properties

| Property | Type | Description |
|----------|------|-------------|
| `total_steps` | `int` | Total number of steps (`num_windows * steps_per_window`) |

#### Class Methods

##### `small() -> TRMWTConfig`

Returns a lightweight configuration for fast experimentation.

```python
config = TRMWTConfig.small()
# embed_dim=64, num_heads=2, num_layers=1, num_branches=2
```

##### `base() -> TRMWTConfig`

Returns the base configuration for balanced performance.

```python
config = TRMWTConfig.base()
# embed_dim=128, num_heads=4, num_layers=2
```

##### `large() -> TRMWTConfig`

Returns a large configuration for maximum performance.

```python
config = TRMWTConfig.large()
# embed_dim=768, num_heads=12, num_layers=3, num_branches=4, num_windows=6
```

---

## Model

### TRMWT

The main TRMWT model implementing multi-branch speculative execution with Waddington freezing.

```python
from trmwt import TRMWT, TRMWTConfig

config = TRMWTConfig.base()
model = TRMWT(config)

# Forward pass
output = model(puzzle)  # puzzle: (B, 1, H, W)
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `config` | `TRMWTConfig` | Model configuration |

#### Methods

##### `forward(x: Tensor) -> TRMWTOutput`

Forward pass through the model.

**Parameters:**
- `x` (`Tensor`): Input tensor of shape `(batch, 1, height, width)` with values 0-9 (0 = empty cell)

**Returns:**
- `TRMWTOutput`: Named tuple containing outputs

##### `count_parameters() -> int`

Returns the number of trainable parameters.

```python
num_params = model.count_parameters()
print(f"Model has {num_params:,} parameters")
```

### TRMWTOutput

Output dataclass from the TRMWT model.

```python
@dataclass
class TRMWTOutput:
    task_outputs: List[Tensor]      # Logits from each window
    branch_scores: List[Tensor]     # Critic scores for each branch
    all_branch_logits: List[List[Tensor]]  # All branch logits for critic loss
    final_logits: Tensor            # Final output logits (B, L, num_classes)
    waddington_loss: Tensor         # Potency loss for regularization
```

#### Fields

| Field | Type | Shape | Description |
|-------|------|-------|-------------|
| `task_outputs` | `List[Tensor]` | `(B, L, num_classes)` each | Output logits from each processing window |
| `branch_scores` | `List[Tensor]` | `(B, S)` each | Predicted loss scores for each branch |
| `all_branch_logits` | `List[List[Tensor]]` | `(B, L, num_classes)` each | Logits from all branches for critic training |
| `final_logits` | `Tensor` | `(B, L, num_classes)` | Final prediction logits |
| `waddington_loss` | `Tensor` | scalar | Mean potency for regularization |

---

## Modules

### InputEmbedder

Token and position embedding layer for grid-based inputs.

```python
from trmwt.modules import InputEmbedder

embedder = InputEmbedder(
    num_classes=10,
    embed_dim=128,
    max_grid_size=9,
    dropout=0.1,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_classes` | `int` | required | Number of input classes |
| `embed_dim` | `int` | required | Embedding dimension |
| `max_grid_size` | `int` | `64` | Maximum grid dimension |
| `dropout` | `float` | `0.1` | Dropout probability |

#### Methods

##### `forward(x: Tensor) -> Tensor`

**Input:** `(B, 1, H, W)` grid tensor  
**Output:** `(B, D, L)` embedded sequence

---

### TRMCore

Core transformer module with adaptive attention/mixer selection.

```python
from trmwt.modules import TRMCore

core = TRMCore(
    embed_dim=128,
    seq_len=81,
    num_heads=4,
    num_layers=2,
    core_type="auto",
    dropout=0.1,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | `int` | required | Embedding dimension |
| `seq_len` | `int` | required | Sequence length |
| `num_heads` | `int` | `8` | Number of attention heads |
| `num_layers` | `int` | `2` | Number of layers |
| `core_type` | `Literal["attention", "mixer", "auto"]` | `"auto"` | Core type |
| `dropout` | `float` | `0.1` | Dropout probability |

#### Methods

##### `forward(z: Tensor, x_original: Tensor) -> Tensor`

**Parameters:**
- `z` (`Tensor`): Hidden state `(B, D, L)`
- `x_original` (`Tensor`): Original input `(B, 1, H, W)`

**Returns:** Updated hidden state `(B, D, L)`

---

### WaddingtonFreezer

Biology-inspired gradient freezing mechanism.

```python
from trmwt.modules import WaddingtonFreezer

freezer = WaddingtonFreezer(
    embed_dim=128,
    freeze_threshold=0.05,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | `int` | required | Embedding dimension |
| `freeze_threshold` | `float` | `0.05` | Potency threshold for freezing |

#### Methods

##### `forward(z: Tensor, potency: Tensor) -> Tuple[Tensor, Tensor]`

**Parameters:**
- `z` (`Tensor`): Hidden state `(B, D, L)`
- `potency` (`Tensor`): Potency values `(B, 1, L)`

**Returns:** Tuple of `(z_out, new_potency)`

---

### LowRankForker

Low-rank factorization for efficient branch generation.

```python
from trmwt.modules import LowRankForker

forker = LowRankForker(
    embed_dim=128,
    num_branches=3,
    seq_len=81,
    rank=16,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | `int` | required | Embedding dimension |
| `num_branches` | `int` | required | Number of branches |
| `seq_len` | `int` | `81` | Sequence length |
| `rank` | `int` | `8` | Low-rank dimension |

#### Methods

##### `forward(z: Tensor) -> Tuple[Tensor, Tensor, Tensor]`

**Input:** Hidden state `(B, D, L)`  
**Returns:** Tuple `(z_base, U, V)` for branch materialization

##### `materialize_branch(z_base: Tensor, U: Tensor, V: Tensor, branch_idx: int) -> Tensor`

Materialize a specific branch from low-rank factors.

---

### RetirementCritic

Network that scores branch quality.

```python
from trmwt.modules import RetirementCritic

critic = RetirementCritic(
    embed_dim=128,
    hidden_dim=64,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | `int` | required | Embedding dimension |
| `hidden_dim` | `int` | `64` | Hidden layer dimension |

#### Methods

##### `forward(z: Tensor) -> Tensor`

**Input:** Hidden state `(B, D, L)`  
**Output:** Predicted loss scores `(B,)`

---

### OutputHead

Classification head for final predictions.

```python
from trmwt.modules import OutputHead

head = OutputHead(
    embed_dim=128,
    num_classes=10,
    dropout=0.1,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embed_dim` | `int` | required | Embedding dimension |
| `num_classes` | `int` | required | Number of output classes |
| `dropout` | `float` | `0.1` | Dropout probability |

#### Methods

##### `forward(z: Tensor) -> Tensor`

**Input:** Hidden state `(B, D, L)`  
**Output:** Logits `(B, L, num_classes)`

---

## Losses

### TRMWTLoss

Multi-component loss function for training TRMWT.

```python
from trmwt.losses.trmwt_loss import TRMWTLoss

criterion = TRMWTLoss(
    waddington_weight=0.01,
    critic_weight=1.0,
    task_weight=1.0,
    label_smoothing=0.0,
)

loss_dict = criterion(model_output, targets)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `waddington_weight` | `float` | `0.01` | Weight for Waddington regularization |
| `critic_weight` | `float` | `1.0` | Weight for critic prediction loss |
| `task_weight` | `float` | `1.0` | Weight for task loss |
| `label_smoothing` | `float` | `0.0` | Label smoothing factor |

#### Methods

##### `forward(model_output: TRMWTOutput, targets: Tensor) -> Dict[str, Tensor]`

**Parameters:**
- `model_output` (`TRMWTOutput`): Model output
- `targets` (`Tensor`): Target values `(B, H, W)`

**Returns:** Dictionary with loss components:
- `total_loss`: Combined loss
- `task_loss`: Cross-entropy task loss
- `critic_loss`: MSE critic prediction loss
- `waddington_loss`: Potency regularization

---

## Data

### SudokuDataset

PyTorch Dataset for Sudoku puzzle generation.

```python
from trmwt.data.sudoku import SudokuDataset
from torch.utils.data import DataLoader

dataset = SudokuDataset(size=10000, difficulty=0.5)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for puzzle, solution in loader:
    # puzzle: (B, 1, 9, 9) with 0 for empty cells
    # solution: (B, 9, 9) with values 1-9
    pass
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `size` | `int` | `1000` | Number of puzzles to generate |
| `difficulty` | `float` | `0.5` | Difficulty 0 (easy) to 1 (hard) |

#### Methods

##### `__len__() -> int`

Returns dataset size.

##### `__getitem__(idx: int) -> Tuple[Tensor, Tensor]`

Returns `(puzzle, solution)` tuple.

---

### generate_sudoku

Generate a single Sudoku puzzle and solution.

```python
from trmwt.data.sudoku import generate_sudoku

puzzle, solution = generate_sudoku(difficulty=0.5)
# puzzle: np.ndarray (9, 9), 0 for empty cells
# solution: np.ndarray (9, 9), complete solution
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `difficulty` | `float` | `0.5` | Puzzle difficulty (0=easy, 1=hard) |

#### Returns

- `Tuple[np.ndarray, np.ndarray]`: (puzzle, solution) pair

---

### is_valid_sudoku

Validate a Sudoku grid.

```python
from trmwt.data.sudoku import is_valid_sudoku

valid = is_valid_sudoku(grid)  # Returns True/False
```

#### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `grid` | `np.ndarray` | Grid to validate, shape (9, 9) |

#### Returns

- `bool`: True if valid Sudoku solution
