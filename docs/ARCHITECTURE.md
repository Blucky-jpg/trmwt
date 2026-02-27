# Architecture Guide

This document provides an in-depth explanation of the TRMWT architecture, its components, and the concepts behind them.

## Overview

TRMWT (Transformer with Multi-branch Waddington Transport) is a novel neural network architecture designed for constraint satisfaction problems. It combines concepts from:

1. **Speculative Execution** - From computer architecture, running multiple potential paths in parallel
2. **Waddington Landscape** - From developmental biology, progressive commitment to cell fates
3. **Low-Rank Factorization** - For efficient branch generation without quadratic memory costs

## Core Concepts

### Speculative Multi-Branch Execution

Traditional neural networks process input through a single computational path. TRMWT instead creates multiple parallel "branches" at each processing window, evaluates their quality, and selects the best one.

```
         ┌─── Branch 0 ───┐
         │                 │
z ──► Fork ──── Branch 1 ───┴──► Select Best ──► z'
         │                 │
         └─── Branch 2 ───┘
```

**Benefits:**
- Explores multiple solution paths simultaneously
- Reduces risk of getting stuck in local optima
- Enables "hedging" during training via soft selection

**Implementation:**
The `LowRankForker` module generates branch-specific perturbations using low-rank decomposition:
```
delta_s = U_s @ V_s^T
z_s = z_base + delta_s
```

This allows generating S branches with O(S × rank × (D + L)) parameters instead of O(S × D × L).

### Waddington Freezer

Inspired by Conrad Waddington's epigenetic landscape, this mechanism progressively "freezes" parts of the hidden state as the model becomes confident in its predictions.

**Biological Analogy:**
- A cell starts with high "potency" (can become any cell type)
- As development progresses, potency decreases
- Eventually, cells become "frozen" into their final fate

**Implementation:**
```
z: hidden state [B, D, L]
potency: per-position plasticity [B, 1, L]

commitment = sigmoid(commitment_net(z))
new_potency = potency * (1 - commitment)

# Freeze gradients where potency is low
freeze_mask = (new_potency < threshold)
z_out = z.detach() where frozen, z elsewhere
```

**Benefits:**
- Encourages early commitment to solutions
- Reduces gradient noise for stable predictions
- Creates implicit curriculum learning

### Adaptive Core Selection

TRMWT automatically selects between two core architectures based on sequence length:

| Sequence Length | Core Type | Rationale |
|-----------------|-----------|-----------|
| ≤ 256 | MLP-Mixer | Linear complexity, faster for short sequences |
| > 256 | Self-Attention | Better long-range modeling |

**MLP-Mixer Architecture:**
```
h = z + TokenMixer(LayerNorm(z))
h = h + ChannelMixer(LayerNorm(h))
```
- Token mixing: linear projections across sequence positions
- Channel mixing: MLP across embedding dimension

**Self-Attention Architecture:**
```
h = z + MultiHeadAttention(LayerNorm(z))
h = h + MLP(LayerNorm(h))
```

### RetirementCritic

The critic network predicts the quality of each branch by estimating the task loss it would produce. This enables:

1. **Training**: Soft selection based on predicted quality
2. **Inference**: Hard selection of the best branch

```python
# During training
probs = softmax(-predicted_scores)  # Lower loss = higher prob
z_selected = weighted_average(branches, probs)

# During inference
best_idx = argmin(predicted_scores)
z_selected = branches[best_idx]
```

## Data Flow

### Forward Pass

```
1. Input Embedding
   x: [B, 1, H, W] ──► z: [B, D, L]
   
2. Initialize Potency
   potency: [B, 1, L] = 1.0

3. For each window w in [0, num_windows):
   
   3.1 Fork into branches
       z_base, U, V = forker(z)
       
   3.2 For each branch s in [0, num_branches):
       a. Materialize branch
          z_s = z_base + U[s] @ V[s]^T
          
       b. Process through steps
          For k in [0, steps_per_window):
              z_s = trm_core(z_s, x)
              z_s, potency_s = waddington_freezer(z_s, potency_s)
              
       c. Generate output
          logits_s = output_head(z_s)
          score_s = critic(z_s)
          
   3.3 Select best branch
       - Training: soft selection via softmax(-scores)
       - Inference: hard selection via argmin(scores)
       
   3.4 Continue with selected z

4. Return outputs from all windows + final logits
```

### Memory Optimization

TRMWT uses gradient checkpointing for memory efficiency:

```python
z_s, potency_s = checkpoint(
    self._inner_step, 
    z_s, x, potency_s, 
    use_reentrant=False
)
```

This trades compute for memory, enabling larger batch sizes or models.

## Loss Function

The total loss combines three components:

```
total_loss = task_weight × task_loss
           + critic_weight × critic_loss
           + waddington_weight × waddington_loss
```

### Task Loss

Cross-entropy averaged across all window outputs:

```python
task_loss = mean([
    cross_entropy(logits_w, target) 
    for logits_w in task_outputs
])
```

This encourages intermediate predictions to be correct, not just the final output.

### Critic Loss

MSE between predicted and actual branch losses:

```python
predicted_scores = critic(z_branch)
actual_losses = cross_entropy(logits_branch, target)
critic_loss = mse_loss(predicted_scores, actual_losses)
```

This trains the critic to accurately predict branch quality.

### Waddington Loss

Mean potency across all positions:

```python
waddington_loss = mean(potency)
```

This penalizes high potency, encouraging early freezing and commitment.

## Hyperparameter Guidelines

### Branch Count (`num_branches`)

| Value | Use Case |
|-------|----------|
| 1 | Baseline (no branching) |
| 2-4 | Standard training |
| 4-8 | Complex problems |

**Trade-off**: More branches = better exploration but higher memory/compute.

### Windows and Steps

```
Total reasoning depth = num_windows × steps_per_window
```

| Problem Type | Recommended |
|--------------|-------------|
| Simple | windows=2, steps=2 |
| Medium | windows=4, steps=4 |
| Complex | windows=6, steps=4 |

### Freeze Threshold

| Value | Effect |
|-------|--------|
| 0.01 | Very aggressive freezing |
| 0.05 | Balanced (default) |
| 0.2 | Minimal freezing |

### Rank

The low-rank dimension controls branch diversity vs. computational cost:

| Rank | Effect |
|------|--------|
| 4 | Limited branch diversity, fast |
| 16 | Balanced (default) |
| 32 | High diversity, slower |

## Implementation Details

### Straight-Through Estimator

The WaddingtonFreezer uses a straight-through estimator (STE) for the freeze mask:

```python
mask_hard = (potency < threshold).float()
freeze_mask = mask_hard - (potency - potency.detach())
```

This allows gradients to flow through the discrete mask decision.

### Soft vs Hard Selection

```python
# Training: Differentiable soft selection
probs = softmax(-scores, dim=1)  # [B, S]
z_out = sum(probs[s] * z_s for s in branches)

# Inference: Deterministic hard selection
best_idx = argmin(scores, dim=1)
z_out = z_s[best_idx]
```

## Future Directions

1. **Adaptive Branching**: Learn to create variable numbers of branches
2. **Hierarchical Freezing**: Freeze at different levels of abstraction
3. **Transfer Learning**: Pre-train on easier puzzles, fine-tune on harder ones
4. **Multi-Task Extension**: Apply to other constraint satisfaction problems
