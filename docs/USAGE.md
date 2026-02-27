# Usage Guide

This guide covers how to train, fine-tune, and use TRMWT for constraint satisfaction problems.

## Table of Contents

- [Quick Start](#quick-start)
- [Training a Model](#training-a-model)
- [Configuration Tuning](#configuration-tuning)
- [Custom Datasets](#custom-datasets)
- [Inference](#inference)
- [Troubleshooting](#troubleshooting)

## Quick Start

```python
import torch
from trmwt import TRMWT, TRMWTConfig

# Create model
config = TRMWTConfig.base()
model = TRMWT(config)

# Prepare input (Sudoku puzzle)
# Shape: (batch, 1, height, width)
# Values: 0 for empty cells, 1-9 for given digits
puzzle = torch.tensor([[
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]]).unsqueeze(0).float()

# Forward pass
output = model(puzzle)

# Get predictions
predictions = output.final_logits.argmax(dim=-1)  # (batch, 81)
solution = predictions.view(9, 9)
```

## Training a Model

### Basic Training

Use the provided training script:

```bash
python scripts/train_sudoku.py
```

### Custom Training Loop

```python
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from trmwt import TRMWT, TRMWTConfig
from trmwt.data.sudoku import SudokuDataset
from trmwt.losses.trmwt_loss import TRMWTLoss

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config = TRMWTConfig.base()

# Model and optimizer
model = TRMWT(config).to(device)
criterion = TRMWTLoss(waddington_weight=0.01)
optimizer = AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

# Data
train_dataset = SudokuDataset(size=100000, difficulty=0.4)
train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)

# Training loop
for epoch in range(num_epochs):
    model.train()
    for puzzles, solutions in tqdm(train_loader):
        puzzles = puzzles.to(device)
        solutions = solutions.to(device)
        
        optimizer.zero_grad()
        output = model(puzzles)
        loss_dict = criterion(output, solutions)
        loss_dict["total_loss"].backward()
        optimizer.step()
        
        print(f"Loss: {loss_dict['total_loss'].item():.4f}")
```

### Training with Gradient Accumulation

For larger effective batch sizes:

```python
accumulation_steps = 4

optimizer.zero_grad()
for i, (puzzles, solutions) in enumerate(train_loader):
    output = model(puzzles)
    loss = criterion(output, solutions)["total_loss"] / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

for epoch in range(num_epochs):
    train_one_epoch()
    scheduler.step()
```

## Configuration Tuning

### Presets

Use built-in presets for common scenarios:

```python
# Fast prototyping
config = TRMWTConfig.small()  # ~200K parameters

# Balanced performance
config = TRMWTConfig.base()   # ~1M parameters

# Maximum accuracy
config = TRMWTConfig.large()  # ~50M parameters
```

### Custom Configuration

```python
config = TRMWTConfig(
    # Core architecture
    embed_dim=256,      # Larger embeddings
    num_heads=8,        # More attention heads
    num_layers=4,       # Deeper network
    
    # Multi-branch settings
    num_branches=4,     # More branches for exploration
    rank=32,            # Higher rank for branch diversity
    
    # Processing depth
    num_windows=6,      # More processing windows
    steps_per_window=4, # Steps per window
    
    # Regularization
    dropout=0.15,       # Slightly higher dropout
    freeze_threshold=0.03,  # Earlier freezing
)
```

### Hyperparameter Recommendations

#### For Easy Puzzles (difficulty < 0.3)

```python
config = TRMWTConfig(
    num_branches=1,     # Single branch sufficient
    num_windows=2,
    steps_per_window=2,
)
```

#### For Medium Puzzles (difficulty 0.3-0.6)

```python
config = TRMWTConfig.base()  # Default settings work well
```

#### For Hard Puzzles (difficulty > 0.6)

```python
config = TRMWTConfig(
    num_branches=4,
    num_windows=6,
    steps_per_window=4,
    freeze_threshold=0.03,
)
```

### Loss Weight Tuning

```python
# Emphasize task accuracy
criterion = TRMWTLoss(
    task_weight=1.0,
    critic_weight=0.5,
    waddington_weight=0.005,
)

# Better critic training
criterion = TRMWTLoss(
    task_weight=1.0,
    critic_weight=2.0,
    waddington_weight=0.01,
)

# Earlier freezing
criterion = TRMWTLoss(
    task_weight=1.0,
    critic_weight=1.0,
    waddington_weight=0.05,  # Higher weight
)
```

## Custom Datasets

### Creating a Custom Dataset

```python
from torch.utils.data import Dataset
import torch

class CustomConstraintDataset(Dataset):
    """
    Example: Generic grid-based constraint satisfaction.
    
    Input: Grid with given values and empty cells (0)
    Target: Complete grid with all values filled
    """
    
    def __init__(self, size=1000, grid_size=9):
        self.size = size
        self.grid_size = grid_size
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        # Generate your puzzle and solution here
        puzzle = self.generate_puzzle()
        solution = self.solve(puzzle)
        
        # Return as tensors
        return (
            torch.tensor(puzzle).unsqueeze(0).float(),  # (1, H, W)
            torch.tensor(solution).long(),               # (H, W)
        )
    
    def generate_puzzle(self):
        # Your puzzle generation logic
        pass
    
    def solve(self, puzzle):
        # Your solving logic
        pass
```

### Using Custom Grid Sizes

```python
# For 4x4 mini Sudoku
config = TRMWTConfig(
    max_grid_size=4,
    num_classes=5,  # Values 0-4
)

# For 16x16 Sudoku
config = TRMWTConfig(
    max_grid_size=16,
    num_classes=17,  # Values 0-16
    core_type="attention",  # Attention better for longer sequences
)
```

## Inference

### Single Puzzle

```python
model.eval()
with torch.no_grad():
    output = model(puzzle)
    solution = output.final_logits.argmax(dim=-1).view(9, 9)
```

### Batch Inference

```python
from trmwt.data.sudoku import is_valid_sudoku
import numpy as np

model.eval()
correct = 0
valid = 0

with torch.no_grad():
    for puzzles, solutions in test_loader:
        output = model(puzzles)
        predictions = output.final_logits.argmax(dim=-1)
        
        # Reshape to grids
        batch_size = puzzles.shape[0]
        predictions = predictions.view(batch_size, 9, 9)
        
        # Evaluate
        correct += (predictions == solutions).sum().item()
        
        for i in range(batch_size):
            if is_valid_sudoku(predictions[i].cpu().numpy()):
                valid += 1

print(f"Cell accuracy: {correct / total_cells:.2%}")
print(f"Valid solutions: {valid / total:.2%}")
```

### Using Model Outputs

The `TRMWTOutput` provides multiple outputs:

```python
output = model(puzzle)

# Final predictions (most commonly used)
final = output.final_logits  # (B, L, num_classes)

# Intermediate outputs (for analysis)
for i, window_output in enumerate(output.task_outputs):
    print(f"Window {i}: {window_output.shape}")

# Branch scores (for debugging)
for i, scores in enumerate(output.branch_scores):
    print(f"Window {i} scores: {scores.shape}")
    print(f"Best branch: {scores.argmin(dim=1)}")
```

## Troubleshooting

### Out of Memory

**Solutions:**
1. Reduce batch size
2. Use smaller configuration
3. Enable gradient checkpointing (enabled by default)
4. Reduce number of branches

```python
config = TRMWTConfig(
    num_branches=2,      # Fewer branches
    steps_per_window=2,  # Fewer steps
)
```

### Slow Training

**Solutions:**
1. Use GPU if available
2. Increase batch size (if memory allows)
3. Use `core_type="mixer"` for short sequences
4. Reduce `num_windows` or `steps_per_window`

### Poor Accuracy

**Solutions:**
1. Train for more epochs
2. Increase model size
3. Use more branches
4. Adjust loss weights
5. Check data quality

```python
# Increase model capacity
config = TRMWTConfig.large()

# Better exploration
config.num_branches = 4
config.rank = 32
```

### Unstable Training

**Solutions:**
1. Reduce learning rate
2. Increase label smoothing
3. Reduce waddington weight
4. Use gradient clipping

```python
optimizer = AdamW(model.parameters(), lr=1e-4)  # Lower LR

criterion = TRMWTLoss(label_smoothing=0.1)  # Smoothing

# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Branch Selection Issues

If all branches produce similar outputs:

```python
# Increase branch diversity
config.rank = 32  # Higher rank
config.perturbation_scale = 0.2  # Larger perturbations
```

If critic predictions are inaccurate:

```python
# Increase critic weight
criterion = TRMWTLoss(critic_weight=2.0)

# Or pre-train critic separately
```
