"""
Walk-Forward Optimization with Strict Leakage Prevention.

CRITICAL DIFFERENCES FROM walk_forward.py:
1. Feature statistics computed ONLY from training data (normalization_cutoff)
2. Model predictions are saved for later analysis
3. Proper checkpoint saving per window
4. Supports both expanding and rolling window modes
"""

import os
import json
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from src.dataset import MetalGraphDataset
from src.models.metal_gnn import DualHeadTemporalSAGE
import numpy as np
import polars as pl
from datetime import datetime
from pathlib import Path

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def evaluate(model, loader, device, seq_len):
    """Evaluate model on a loader, returning predictions and targets."""
    model.eval()
    
    all_preds_long = []
    all_probs_long = []
    all_targets_long = []
    
    all_preds_short = []
    all_probs_short = []
    all_targets_short = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            x_seq = batch.x_seq
            
            if x_seq.dim() == 4:
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            elif x_seq.dim() == 3:
                 x_seq = x_seq.reshape(-1, seq_len, 3, 4)
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            
            edge_index = batch.edge_index
            logits_long, logits_short = model(x_seq, edge_index)
            
            # Reshape to [Batch, Nodes] to isolate Gold (Node 0)
            gold_logits_long = logits_long.reshape(-1, 3)[:, 0]
            gold_logits_short = logits_short.reshape(-1, 3)[:, 0]
            
            gold_y_long = batch.y_long.reshape(-1, 3)[:, 0]
            gold_y_short = batch.y_short.reshape(-1, 3)[:, 0]
            
            # Probabilities
            probs_long = torch.sigmoid(gold_logits_long).cpu().numpy()
            probs_short = torch.sigmoid(gold_logits_short).cpu().numpy()
            
            # Predictions
            preds_long = (probs_long > 0.5).astype(float)
            preds_short = (probs_short > 0.5).astype(float)
            
            y_long = gold_y_long.cpu().numpy()
            y_short = gold_y_short.cpu().numpy()
            
            all_preds_long.extend(preds_long)
            all_probs_long.extend(probs_long)
            all_targets_long.extend(y_long)
            
            all_preds_short.extend(preds_short)
            all_probs_short.extend(probs_short)
            all_targets_short.extend(y_short)
            
    return {
        "preds_long": np.array(all_preds_long),
        "probs_long": np.array(all_probs_long),
        "targets_long": np.array(all_targets_long),
        "preds_short": np.array(all_preds_short),
        "probs_short": np.array(all_probs_short),
        "targets_short": np.array(all_targets_short),
    }


def compute_metrics(eval_results):
    """Compute comprehensive metrics from evaluation results."""
    metrics = {}
    
    for direction in ["long", "short"]:
        preds = eval_results[f"preds_{direction}"]
        probs = eval_results[f"probs_{direction}"]
        targets = eval_results[f"targets_{direction}"]
        
        if len(np.unique(targets)) < 2:
            # Can't compute AUC with single class
            auc = 0.5
        else:
            try:
                auc = roc_auc_score(targets, probs)
            except:
                auc = 0.5
        
        prec = precision_score(targets, preds, zero_division=0)
        rec = recall_score(targets, preds, zero_division=0)
        f1 = f1_score(targets, preds, zero_division=0)
        n_signals = int(preds.sum())
        n_true_positives = int((preds * targets).sum())
        
        metrics[direction] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "n_signals": n_signals,
            "n_true_positives": n_true_positives,
            "n_samples": len(preds),
        }
    
    return metrics


def run_wfo_strict(
    data_path="data/metal_clique.parquet",
    output_dir="outputs/wfo_strict",
    batch_size=1024,
    epochs=5,
    initial_train_pct=0.3,
    step_pct=0.1,
    mode="expanding",  # "expanding" or "rolling"
    validate_only=False,
):
    """
    Run Walk-Forward Optimization with strict leakage prevention.
    
    Args:
        data_path: Path to metal clique parquet
        output_dir: Directory to save results and checkpoints
        batch_size: Training batch size
        epochs: Epochs per window
        initial_train_pct: Initial training set percentage
        step_pct: Step size for rolling forward
        mode: "expanding" (growing train) or "rolling" (fixed train size)
        validate_only: If True, only validate train/test separation, don't train
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    print(f"Mode: {mode}")
    
    # 1. Get Total Length from Dataset
    print("Initializing Dataset to determine valid length...")
    temp_ds = MetalGraphDataset(data_path)
    total_len = len(temp_ds.X)
    
    seq_len = 60
    horizon = 12
    max_valid = total_len - seq_len - horizon
    
    print(f"Total Valid Samples (Post-Clean): {total_len}")
    print(f"Max Valid Index: {max_valid}")
    
    del temp_ds
    
    # 2. Define Windows
    current_train_pct = initial_train_pct
    
    results = []
    all_predictions = []
    
    window_id = 1
    
    while current_train_pct < 0.95:
        if mode == "expanding":
            train_start_idx = 0
        else:  # rolling
            train_start_idx = int(max_valid * (current_train_pct - initial_train_pct))
            
        train_end_idx = int(max_valid * current_train_pct)
        test_end_idx = int(max_valid * (current_train_pct + step_pct))
        
        if test_end_idx > max_valid:
            test_end_idx = max_valid
            
        print(f"\n{'='*60}")
        print(f"=== WFO STRICT Window {window_id} ===")
        print(f"{'='*60}")
        print(f"Train: [{train_start_idx}, {train_end_idx}) ({train_end_idx - train_start_idx} samples)")
        print(f"Test:  [{train_end_idx}, {test_end_idx}) ({test_end_idx - train_end_idx} samples)")
        
        # VALIDATION CHECK
        if train_end_idx >= test_end_idx:
            print("STOP: Test set would be empty")
            break
            
        if train_end_idx <= train_start_idx:
            print("STOP: Train set would be empty")
            break
        
        if validate_only:
            print("VALIDATE: Checking index separation...")
            assert train_end_idx <= test_end_idx, "Train must end before test!"
            print("✓ Index separation valid")
            current_train_pct += step_pct
            window_id += 1
            continue
        
        # 3. Create Datasets with LEAKAGE PREVENTION
        # Train dataset: computes stats from training data only
        print("Creating train dataset with normalization cutoff...")
        train_ds = MetalGraphDataset(
            data_path, 
            split="custom", 
            start_index=train_start_idx, 
            end_index=train_end_idx,
            normalization_cutoff=train_end_idx  # Stats only from train
        )
        
        # Get stats from train set
        train_stats = train_ds.get_normalization_stats()
        
        # Test dataset: uses pre-computed train stats
        print("Creating test dataset with pre-computed stats...")
        test_ds = MetalGraphDataset(
            data_path, 
            split="custom", 
            start_index=train_end_idx, 
            end_index=test_end_idx,
            precomputed_stats=train_stats
        )
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        
        # 4. Initialize Fresh Model
        model = DualHeadTemporalSAGE(in_channels=4, hidden=32, seq_len=60).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        # 5. Train
        print(f"Training for {epochs} epochs...")
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                
                x_seq = batch.x_seq
                if x_seq.dim() == 4:
                     x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
                elif x_seq.dim() == 3:
                     x_seq = x_seq.reshape(-1, seq_len, 3, 4)
                     x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
                
                edge_index = batch.edge_index
                
                logits_long, logits_short = model(x_seq, edge_index)
                
                y_long = batch.y_long.reshape(-1)
                y_short = batch.y_short.reshape(-1)
                
                loss = criterion(logits_long, y_long) + criterion(logits_short, y_short)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if epoch == epochs - 1:
                print(f"  Final Epoch Train Loss: {total_loss/len(train_loader):.4f}")
        
        # 6. Save Checkpoint
        checkpoint_path = os.path.join(output_dir, f"model_window_{window_id}.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "train_stats": train_stats,
            "train_indices": (train_start_idx, train_end_idx),
            "test_indices": (train_end_idx, test_end_idx),
        }, checkpoint_path)
        print(f"  Saved checkpoint: {checkpoint_path}")
        
        # 7. Evaluate on Test Set (TRUE OOS)
        eval_results = evaluate(model, test_loader, device, seq_len)
        metrics = compute_metrics(eval_results)
        
        # Print metrics
        for direction in ["long", "short"]:
            m = metrics[direction]
            direction_upper = direction.capitalize()
            print(f"  Gold {direction_upper} | Prec: {m['precision']*100:.1f}% | Rec: {m['recall']*100:.1f}% | AUC: {m['auc']:.3f} | Signals: {m['n_signals']}")
        
        # 8. Store Results
        window_result = {
            "window": window_id,
            "train_start": train_start_idx,
            "train_end": train_end_idx,
            "test_start": train_end_idx,
            "test_end": test_end_idx,
            "metrics": metrics,
        }
        results.append(window_result)
        
        # Store predictions for later analysis
        all_predictions.append({
            "window": window_id,
            "test_indices": (train_end_idx, test_end_idx),
            "probs_long": eval_results["probs_long"].tolist(),
            "targets_long": eval_results["targets_long"].tolist(),
            "preds_long": eval_results["preds_long"].tolist(),
        })
        
        # Update pointers
        current_train_pct += step_pct
        window_id += 1
    
    if validate_only:
        print("\n=== VALIDATION COMPLETE ===")
        print(f"All {window_id - 1} windows have valid train/test separation.")
        return
    
    # 9. Summary
    print("\n" + "="*60)
    print("=== WFO STRICT SUMMARY ===")
    print("="*60)
    
    avg_prec_long = np.mean([r['metrics']['long']['precision'] for r in results])
    avg_rec_long = np.mean([r['metrics']['long']['recall'] for r in results])
    avg_auc_long = np.mean([r['metrics']['long']['auc'] for r in results])
    
    avg_prec_short = np.mean([r['metrics']['short']['precision'] for r in results])
    avg_rec_short = np.mean([r['metrics']['short']['recall'] for r in results])
    avg_auc_short = np.mean([r['metrics']['short']['auc'] for r in results])
    
    print(f"\nGold Long  | Avg Precision: {avg_prec_long*100:.1f}% | Avg Recall: {avg_rec_long*100:.1f}% | Avg AUC: {avg_auc_long:.3f}")
    print(f"Gold Short | Avg Precision: {avg_prec_short*100:.1f}% | Avg Recall: {avg_rec_short*100:.1f}% | Avg AUC: {avg_auc_short:.3f}")
    
    # Save all results
    results_path = os.path.join(output_dir, "wfo_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_path}")
    
    # Save predictions for spot backtest
    predictions_path = os.path.join(output_dir, "predictions.json")
    with open(predictions_path, "w") as f:
        json.dump(all_predictions, f)
    print(f"Predictions saved: {predictions_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Walk-Forward Optimization (Strict)")
    parser.add_argument("--validate-only", action="store_true", help="Only validate index separation")
    parser.add_argument("--mode", default="expanding", choices=["expanding", "rolling"], help="WFO mode")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs per window")
    
    args = parser.parse_args()
    
    run_wfo_strict(
        validate_only=args.validate_only,
        mode=args.mode,
        epochs=args.epochs,
    )
