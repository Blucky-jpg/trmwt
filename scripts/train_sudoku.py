"""
Train the TRMWT model on Sudoku puzzles.

Usage:
    # After installing the package:
    pip install -e .
    python scripts/train_sudoku.py

    # With compilation enabled (PyTorch 2.0+):
    python scripts/train_sudoku.py --compile

    # With seed for reproducibility:
    python scripts/train_sudoku.py --seed 42

    # Full options:
    python scripts/train_sudoku.py --help

IMPORTANT - Waddington Collapse:
    If wad_weight is too high, the model exploits the loss by freezing all cells
    immediately (premature commitment). This leads to:
    - High cell accuracy (individual guesses are ok)
    - Low grid validity (can't fix early mistakes)

    Symptoms: wad loss drops to near-zero in epoch 1-2.
    Solution: Use --wad-weight 0.0001 or lower.

IMPORTANT - MLP-Mixer vs Attention:
    Waddington Freezing is designed for Self-Attention, not MLP-Mixer.
    - MLP-Mixer: dense nn.Linear across all tokens, freezing distorts weights
    - Attention: dynamic token routing, freezing works cleanly

    If using core_type='mixer', set --freeze-start-epoch 999 to disable freezing.
    Default POC config uses mixer core (configurable in trmwt/config.py).

Anti-Confirmation-Bias Mechanisms:
    1. max_decay=0.3: Cells lose at most 30% potency per step
    2. Curriculum freezing: No freezing in epochs 1-3, then enable
    3. Window weighting: Later windows weighted higher in loss
    4. Temperature scaling: Gumbel-Softmax scaled by 100x for confident selection
"""

import argparse
import random
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from trmwt.model import TRMWT
from trmwt.config import TRMWTConfig
from trmwt.data.sudoku import SudokuDataset, is_valid_sudoku
from trmwt.losses.trmwt_loss import TRMWTLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Train TRMWT on Sudoku")
    parser.add_argument(
        "--epochs", type=int, default=25, help="Number of epochs (recommend 20-30)"
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument(
        "--wad-weight",
        type=float,
        default=0.0001,
        help="Waddington loss weight (CRITICAL: keep very low to prevent premature freezing!)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile model with torch.compile() for better performance (PyTorch 2.0+)",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=1.0,
        help="Gradient clipping value (0 to disable)",
    )
    parser.add_argument(
        "--difficulty",
        type=float,
        default=0.4,
        help="Puzzle difficulty (0=easy to 1=hard)",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=100000,
        help="Training dataset size",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=5000,
        help="Test dataset size",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader workers",
    )
    parser.add_argument(
        "--freeze-start-epoch",
        type=int,
        default=4,
        help="Epoch to start freezing (curriculum learning). Before this, threshold=0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--critic-variance-weight",
        type=float,
        default=1.0,
        help="Weight for critic variance penalty (soft hinge formulation)",
    )
    parser.add_argument(
        "--min-var-target",
        type=float,
        default=0.001,
        help="Minimum variance the critic should maintain across branches",
    )
    return parser.parse_args()


def train():
    args = parse_args()

    # Set random seed for reproducibility
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use POC config (~1M params) for fast experimentation
    config = TRMWTConfig.poc()

    model = TRMWT(config).to(device)

    # Window weights: later windows get higher weight
    # This focuses the model on getting the FINAL answer right
    num_windows = config.num_windows
    # Simplified: weights = [1, 2, 3, ..., num_windows] normalized to sum to 1
    window_weights = [(i + 1) for i in range(num_windows)]
    total = sum(window_weights)
    window_weights = [w / total for w in window_weights]

    # Waddington weight MUST be very low to prevent premature freezing
    criterion = TRMWTLoss(
        waddington_weight=args.wad_weight,
        window_weights=window_weights,
        critic_variance_weight=args.critic_variance_weight,
        min_var_target=args.min_var_target,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Initialize for non-resume case
    start_epoch = 0
    best_accuracy = 0.0
    best_grid_validity = 0.0

    # Resume from checkpoint BEFORE compiling
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)

        # --- FEATURE FIX: Clean the state dict keys ---
        # If checkpoint was saved from a compiled model, keys have '_orig_mod.' prefix
        state_dict = checkpoint["model_state_dict"]
        clean_state_dict = {
            k.replace("_orig_mod.", ""): v for k, v in state_dict.items()
        }
        model.load_state_dict(clean_state_dict)

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_grid_validity = checkpoint.get("grid_validity", 0.0)
        best_accuracy = checkpoint.get("cell_accuracy", 0.0)
        print(
            f"Resumed from epoch {start_epoch}, best grid validity: {best_grid_validity:.2f}%"
        )

    # Compile model for better performance (PyTorch 2.0+) AFTER resume
    if args.compile:
        print("Compiling model with torch.compile()...")
        model = torch.compile(model, dynamic=True)

    # Count parameters BEFORE potential compile (OptimizedModule may not have custom methods)
    param_count = sum(p.numel() for p in model.parameters())

    train_dataset = SudokuDataset(size=args.train_size, difficulty=args.difficulty)
    test_dataset = SudokuDataset(size=args.test_size, difficulty=args.difficulty)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,  # Prevent torch.compile recompilation on last batch
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        drop_last=True,  # Consistent batch sizes
    )

    print(f"Training TRMWT on {device}")
    print(f"Model parameters: {param_count:,}")
    print(f"Waddington weight: {args.wad_weight} (prevents premature freezing)")
    print(
        f"Window weights: {[f'{w:.2f}' for w in window_weights]} (later windows weighted higher)"
    )
    print(f"Curriculum: Freezing starts at epoch {args.freeze_start_epoch}")
    print(f"Config: {config}")
    print("-" * 60)

    for epoch in range(start_epoch, args.epochs):
        # CURRICULUM LEARNING: Gradual freeze threshold ramp-up
        # This prevents premature commitment while allowing the model to learn
        # to freeze cells as training progresses.
        #
        # Schedule:
        #   epochs 1-3: threshold=0.00 (no freezing, explore freely)
        #   epoch 4:    threshold=0.01 (light freezing)
        #   epoch 5:    threshold=0.02 (moderate freezing)
        #   epoch 6+:   threshold=0.05 (normal freezing)
        epoch_num = epoch + 1
        if epoch_num < args.freeze_start_epoch:
            current_threshold = 0.0
        elif epoch_num == args.freeze_start_epoch:
            current_threshold = 0.01
        elif epoch_num == args.freeze_start_epoch + 1:
            current_threshold = 0.02
        else:
            current_threshold = 0.05

        model.set_freeze_threshold(current_threshold)

        # CURRICULUM LEARNING: Gradual logit_scale ramp-up
        # Softer selection early prevents committing to wrong branches before
        # the critic has learned to rank them accurately.
        #
        # Schedule:
        #   epochs 1-3: scale=10 (soft, more exploration)
        #   epochs 4-8: scale=25 (moderate)
        #   epochs 9+:  scale=50 (sharp, confident selection)
        if epoch_num <= 3:
            current_logit_scale = 10.0
        elif epoch_num <= 8:
            current_logit_scale = 25.0
        else:
            current_logit_scale = 50.0

        model.set_logit_scale(current_logit_scale)

        model.train()
        total_loss = 0.0
        total_task_loss = 0.0
        total_critic_mse_loss = 0.0
        total_critic_ranking_loss = 0.0
        total_waddington_loss = 0.0
        total_critic_variance_penalty = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{args.epochs} (thresh={current_threshold:.2f}, scale={current_logit_scale:.0f})",
        )

        for x, target in pbar:
            x, target = x.to(device), target.to(device)

            optimizer.zero_grad()

            output = model(x)
            loss_dict = criterion(output, target)
            loss = loss_dict["total_loss"]

            loss.backward()

            if args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)

            optimizer.step()

            total_loss += loss.item()
            total_task_loss += loss_dict["task_loss"].item()
            total_critic_mse_loss += loss_dict["critic_mse_loss"].item()
            total_critic_ranking_loss += loss_dict["critic_ranking_loss"].item()
            total_waddington_loss += loss_dict["waddington_loss"].item()
            total_critic_variance_penalty += loss_dict["critic_variance_penalty"].item()

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "task": f"{loss_dict['task_loss'].item():.4f}",
                }
            )

        scheduler.step()

        # Validation
        model.eval()
        correct_cells = 0
        total_cells = 0
        valid_grids = 0
        total_samples_seen = 0  # Track actual samples (drop_last may drop tail)

        # Critic correlation tracking
        # We collect predicted error rates and actual error rates across all branches
        # to measure how well the critic predicts branch quality
        all_predicted_errors = []  # Critic predictions
        all_actual_errors = []  # Actual error rates
        all_top1_correct = []  # Whether critic picked the actual best branch

        # CRITIC DIAGNOSTIC: accumulate per batch
        diag_pred_means = []
        diag_pred_stds = []
        diag_actual_means = []
        diag_actual_stds = []

        with torch.no_grad():
            for x, target in test_loader:
                x, target = x.to(device), target.to(device)
                output = model(x)

                B = x.shape[0]
                total_samples_seen += B
                # Use config.max_grid_size instead of hardcoded 9
                preds = torch.argmax(output.final_logits, dim=-1).view(
                    B, config.max_grid_size, config.max_grid_size
                )

                correct_cells += (preds == target).sum().item()
                total_cells += target.numel()

                # Check grid validity (move .cpu() outside loop for efficiency)
                preds_cpu = preds.cpu().numpy()
                for i in range(B):
                    if is_valid_sudoku(preds_cpu[i]):
                        valid_grids += 1

                # Compute critic correlation
                # branch_scores: list of [B, S] tensors (predicted error rates per branch)
                # all_branch_logits: list of [B, S, L, C] tensors (predictions per branch)
                targets_flat = target.view(B, -1)  # [B, L]
                for window_idx, (window_scores, window_logits) in enumerate(
                    zip(output.branch_scores, output.all_branch_logits)
                ):
                    # window_scores: [B, S] - critic's predicted scores (lower = better)
                    # window_logits: [B, S, L, C] - branch predictions
                    window_preds = window_logits.argmax(dim=-1)  # [B, S, L]
                    actual_error_rates = (
                        (window_preds != targets_flat.unsqueeze(1)).float().mean(dim=-1)
                    )  # [B, S]

                    # CRITIC DIAGNOSTIC: Track if critic is collapsed
                    # If std is near 0, critic outputs constant scores (collapsed)
                    critic_mean = window_scores.mean().item()
                    critic_std = window_scores.std().item()
                    actual_mean = actual_error_rates.mean().item()
                    actual_std = actual_error_rates.std().item()
                    if window_idx == 0:
                        diag_pred_means.append(critic_mean)
                        diag_pred_stds.append(critic_std)
                        diag_actual_means.append(actual_mean)
                        diag_actual_stds.append(actual_std)

                    # Flatten for correlation
                    all_predicted_errors.append(window_scores.cpu().flatten())
                    all_actual_errors.append(actual_error_rates.cpu().flatten())

                    # Top-1 hit rate: did critic pick the actual best branch?
                    # critic picks branch with lowest score, actual best has lowest error
                    critic_best = window_scores.argmin(dim=-1)  # [B]
                    actual_best = actual_error_rates.argmin(dim=-1)  # [B]
                    top1_correct = (critic_best == actual_best).float()
                    all_top1_correct.append(top1_correct.cpu())

        # Compute critic metrics
        if all_predicted_errors:
            predicted_tensor = torch.cat(all_predicted_errors)
            actual_tensor = torch.cat(all_actual_errors)

            # Pearson correlation: cov(X, Y) / (std(X) * std(Y))
            pred_mean = predicted_tensor.mean()
            actual_mean = actual_tensor.mean()
            pred_centered = predicted_tensor - pred_mean
            actual_centered = actual_tensor - actual_mean

            # Use correction=0 for both to use consistent biased estimator
            covariance = (pred_centered * actual_centered).mean()
            pred_std = predicted_tensor.std(correction=0)
            actual_std = actual_tensor.std(correction=0)

            if pred_std > 1e-8 and actual_std > 1e-8:
                critic_correlation = (covariance / (pred_std * actual_std)).item()
            else:
                critic_correlation = 0.0

            # Top-1 hit rate
            top1_hit_rate = torch.cat(all_top1_correct).mean().item()

            # Spearman correlation: compute global ranks across all values, then Pearson on ranks
            # This correctly measures monotonic relationship between predicted and actual errors
            pred_global_ranks = torch.argsort(torch.argsort(predicted_tensor)).float()
            actual_global_ranks = torch.argsort(torch.argsort(actual_tensor)).float()

            pred_r_mean = pred_global_ranks.mean()
            actual_r_mean = actual_global_ranks.mean()
            pred_r_centered = pred_global_ranks - pred_r_mean
            actual_r_centered = actual_global_ranks - actual_r_mean

            cov_ranks = (pred_r_centered * actual_r_centered).mean()
            pred_r_std = pred_global_ranks.std(correction=0)
            actual_r_std = actual_global_ranks.std(correction=0)

            if pred_r_std > 1e-8 and actual_r_std > 1e-8:
                critic_spearman = (cov_ranks / (pred_r_std * actual_r_std)).item()
            else:
                critic_spearman = 0.0
        else:
            critic_correlation = 0.0
            top1_hit_rate = 0.0
            critic_spearman = 0.0

        # Print critic diagnostic once per epoch
        if diag_pred_means:
            print(
                f"  [Critic DIAG] pred: mean={np.mean(diag_pred_means):.4f}, std={np.mean(diag_pred_stds):.4f} | "
                f"actual: mean={np.mean(diag_actual_means):.4f}, std={np.mean(diag_actual_stds):.4f}"
            )

        avg_loss = total_loss / len(train_loader)
        avg_task_loss = total_task_loss / len(train_loader)
        avg_critic_mse_loss = total_critic_mse_loss / len(train_loader)
        avg_critic_ranking_loss = total_critic_ranking_loss / len(train_loader)
        avg_waddington_loss = total_waddington_loss / len(train_loader)
        avg_critic_variance_penalty = total_critic_variance_penalty / len(train_loader)
        cell_accuracy = correct_cells / total_cells * 100
        # Use total_samples_seen instead of len(test_dataset) - drop_last may drop tail
        grid_validity = valid_grids / total_samples_seen * 100

        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"Loss: {avg_loss:.4f} (task: {avg_task_loss:.4f}, mse: {avg_critic_mse_loss:.4f}, rank: {avg_critic_ranking_loss:.4f}, var: {avg_critic_variance_penalty:.4f}, wad: {avg_waddington_loss:.4f}), "
            f"Cell Acc: {cell_accuracy:.2f}%, "
            f"Grid Validity: {grid_validity:.2f}%, "
            f"Critic: pearson={critic_correlation:.3f}, spearman={critic_spearman:.3f}, top1={top1_hit_rate:.3f}"
        )

        # Track best model by grid validity (what actually matters!)
        if grid_validity > best_grid_validity:
            best_grid_validity = grid_validity
            best_accuracy = cell_accuracy

            # --- FEATURE FIX: Extract uncompiled state dict ---
            # If the model is compiled, it has an '_orig_mod' attribute.
            # Always save from the underlying uncompiled module to avoid key mismatch.
            model_to_save = model._orig_mod if hasattr(model, "_orig_mod") else model

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "grid_validity": best_grid_validity,
                "cell_accuracy": best_accuracy,
                # It is also good practice to save your args to know how the model was trained
                "args": vars(args),
            }
            torch.save(checkpoint, "best_model.pt")
            print(
                f"  -> New best grid validity: {best_grid_validity:.2f}% (checkpoint saved)"
            )

    print(f"\nTraining complete.")
    print(f"Best Grid Validity: {best_grid_validity:.2f}%")
    print(f"Best Cell Accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    train()
