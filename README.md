# TRMWT

**TRMWT** (Transformer with Multi-branch Waddington Transport) is a PyTorch-based deep learning library implementing a novel neural network architecture for solving constraint satisfaction problems, specifically optimized for Sudoku puzzles.

## Features

- **Speculative Multi-Branch Execution**: Creates multiple parallel branches using low-rank decomposition, evaluates each with a critic, and selects the best branch
- **Waddington Freezer**: A biology-inspired mechanism that progressively "freezes" parts of the hidden state, encouraging early commitment to solutions
- **Adaptive Core**: Automatically selects between self-attention or MLP-Mixer based on sequence length
- **Windowed Processing**: Multi-step reasoning pipeline with configurable windows and steps
- **Memory Efficient**: Uses PyTorch gradient checkpointing for large models

## Installation

```bash
pip install torch>=2.0.0 numpy>=1.24.0
```

Or install from source:

```bash
git clone https://github.com/yourusername/trmwt.git
cd trmwt
pip install -e .
```

## Quick Start

```python
import torch
from trmwt import TRMWT, TRMWTConfig

# Create model with default configuration
config = TRMWTConfig.base()
model = TRMWT(config)

# Or use presets
small_config = TRMWTConfig.small()   # Lightweight model
large_config = TRMWTConfig.large()   # Full-scale model

# Input: Sudoku puzzle as (batch, 1, 9, 9) tensor with values 0-9
# 0 represents empty cells
puzzle = torch.randint(0, 10, (1, 1, 9, 9))
output = model(puzzle)

# Get predictions
predictions = output.final_logits  # Shape: (batch, 81, 10)
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        TRMWT Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Input (B, 1, H, W)                                             │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐                                               │
│  │ InputEmbedder │ ── Token + Position Embeddings               │
│  └──────────────┘                                               │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────────────────────────────────────────────┐       │
│  │              Processing Windows (×N)                  │       │
│  │  ┌─────────────────────────────────────────────────┐ │       │
│  │  │ LowRankForker ──► Materialize S Branches        │ │       │
│  │  │       │                                          │ │       │
│  │  │       ▼                                          │ │       │
│  │  │  ┌─────────────────────────────────────────┐   │ │       │
│  │  │  │ Steps per Window (×K)                    │   │ │       │
│  │  │  │   TRMCore ──► WaddingtonFreezer         │   │ │       │
│  │  │  └─────────────────────────────────────────┘   │ │       │
│  │  │       │                                          │ │       │
│  │  │       ▼                                          │ │       │
│  │  │  RetirementCritic ──► Score Branches            │ │       │
│  │  │       │                                          │ │       │
│  │  │       ▼                                          │ │       │
│  │  │  Select Best Branch (soft/hard)                 │ │       │
│  │  └─────────────────────────────────────────────────┘ │       │
│  └──────────────────────────────────────────────────────┘       │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────┐                                               │
│  │  OutputHead   │ ──► Logits (B, L, num_classes)               │
│  └──────────────┘                                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_classes` | int | 10 | Number of output classes |
| `embed_dim` | int | 128 | Embedding dimension |
| `num_heads` | int | 4 | Number of attention heads |
| `num_layers` | int | 2 | Number of transformer layers |
| `max_grid_size` | int | 9 | Grid dimension (9 for Sudoku) |
| `num_branches` | int | 3 | Number of speculative branches |
| `num_windows` | int | 4 | Number of processing windows |
| `steps_per_window` | int | 4 | Processing steps per window |
| `core_type` | str | "mixer" | Core type: "attention", "mixer", or "auto" |
| `freeze_threshold` | float | 0.05 | Potency threshold for freezing |
| `perturbation_scale` | float | 0.1 | Scale for branch perturbations |
| `dropout` | float | 0.1 | Dropout rate |
| `rank` | int | 16 | Low-rank factorization rank |

### Presets

```python
# Small: Fast, lightweight model
TRMWTConfig.small()  # embed_dim=64, num_heads=2, num_layers=1

# Base: Balanced performance (default)
TRMWTConfig.base()   # embed_dim=128, num_heads=4, num_layers=2

# Large: Full-scale model
TRMWTConfig.large()  # embed_dim=768, num_heads=12, num_layers=3
```

## Project Structure

```
trmwt/
├── __init__.py              # Package exports
├── config.py                # Configuration dataclass
├── model.py                 # Main TRMWT model
├── data/
│   └── sudoku.py            # Sudoku dataset and utilities
├── losses/
│   └── trmwt_loss.py        # Multi-component loss function
├── modules/
│   ├── input_embedder.py    # Token and position embeddings
│   ├── trm_core.py          # Transformer core (attention/mixer)
│   ├── waddington_freezer.py # Gradient freezing mechanism
│   ├── speculative_forker.py # Low-rank branch generation
│   ├── retirement_critic.py  # Branch scoring network
│   └── output_head.py       # Classification head
└── utils/
    └── helpers.py           # Utility functions

scripts/
└── train_sudoku.py          # Training script

configs/                     # Configuration files (placeholder)
```

## Training

```bash
python scripts/train_sudoku.py
```

See [docs/USAGE.md](docs/USAGE.md) for detailed training instructions.

## Documentation

- [API Reference](docs/API.md) - Detailed API documentation
- [Architecture Guide](docs/ARCHITECTURE.md) - In-depth architecture explanation
- [Usage Guide](docs/USAGE.md) - Training and fine-tuning guide

## Requirements

- Python 3.8+
- PyTorch 2.0.0+
- NumPy 1.24.0+

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use TRMWT in your research, please cite:

```bibtex
@software{trmwt2024,
  title = {TRMWT: Transformer with Multi-branch Waddington Transport},
  year = {2024},
  version = {0.1.0}
}
```
