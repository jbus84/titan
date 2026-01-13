
import os
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from src.dataset import MetalGraphDataset
from src.models.metal_gnn import DualHeadTemporalSAGE
import numpy as np
import polars as pl

from sklearn.metrics import precision_score, recall_score, f1_score

from sklearn.metrics import precision_score, recall_score, f1_score

def evaluate(model, loader, device, seq_len):
    model.eval()
    
    all_preds_long = []
    all_targets_long = []
    
    all_preds_short = []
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
            # Logits are output of GNN -> [Batch * 3]
            # Reshape to [-1, 3]
            gold_logits_long = logits_long.reshape(-1, 3)[:, 0]
            gold_logits_short = logits_short.reshape(-1, 3)[:, 0]
            
            # Targets same reshape
            gold_y_long = batch.y_long.reshape(-1, 3)[:, 0]
            gold_y_short = batch.y_short.reshape(-1, 3)[:, 0]
            
            # Predictions
            preds_long = (torch.sigmoid(gold_logits_long) > 0.5).float().cpu().numpy()
            preds_short = (torch.sigmoid(gold_logits_short) > 0.5).float().cpu().numpy()
            
            y_long = gold_y_long.cpu().numpy()
            y_short = gold_y_short.cpu().numpy()
            
            all_preds_long.extend(preds_long)
            all_targets_long.extend(y_long)
            
            all_preds_short.extend(preds_short)
            all_targets_short.extend(y_short)
            
    # Metrics (GOLD ONLY)
    prec_long = precision_score(all_targets_long, all_preds_long, zero_division=0)
    rec_long = recall_score(all_targets_long, all_preds_long, zero_division=0)
    
    prec_short = precision_score(all_targets_short, all_preds_short, zero_division=0)
    rec_short = recall_score(all_targets_short, all_preds_short, zero_division=0)
    
    n_long_signals = sum(all_preds_long)
    n_short_signals = sum(all_preds_short)
    
    print(f"  Gold Long  | Precision: {prec_long*100:.2f}% | Recall: {rec_long*100:.2f}% | Signals: {int(n_long_signals)}")
    print(f"  Gold Short | Precision: {prec_short*100:.2f}% | Recall: {rec_short*100:.2f}% | Signals: {int(n_short_signals)}")
    
    return prec_long, rec_long, prec_short, rec_short

def run_wfo():
    DATA_PATH = "/Users/danielfisher/repositories/goldrush/data/metal_clique.parquet"
    BATCH_SIZE = 1024
    EPOCHS = 5 # Reduced epochs for WFO speed, or keep 10? user said "perform a quick training run" earlier, let's stick to 5-10. Let's do 5 for WFO iterations.
    
    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # 1. Get Total Length from Dataset (Post-Filtering)
    # We must use the Dataset class to know the true length after cleaning
    print("Initializing Dataset to determine valid length...")
    temp_ds = MetalGraphDataset(DATA_PATH)
    total_len = len(temp_ds.X)
    
    # Effective data length for dataset (accounting for lookback/lookahead)
    seq_len = 60
    horizon = 12
    max_valid = total_len - seq_len - horizon
    
    print(f"Total Valid Samples (Post-Clean): {total_len}")
    print(f"Max Valid Index: {max_valid}")
    
    del temp_ds # Free memory
    
    # 2. Define Windows
    # Start: 30% Train, Next 10% Test
    # Step: 10%
    
    start_train_pct = 0.3
    step_pct = 0.1
    
    current_train_pct = start_train_pct
    
    results = []
    
    window_id = 1
    
    while current_train_pct < 0.95: # Stop when test set is too small or end reached
        train_end_idx = int(max_valid * current_train_pct)
        test_end_idx = int(max_valid * (current_train_pct + step_pct))
        
        # Clip test end
        if test_end_idx > max_valid:
            test_end_idx = max_valid
            
        print(f"\n=== WFO Window {window_id} ===")
        print(f"Train: [0, {train_end_idx}] ({current_train_pct*100:.0f}%)")
        print(f"Test:  [{train_end_idx}, {test_end_idx}] (Next {(test_end_idx-train_end_idx)/max_valid*100:.1f}%)")
        
        # Check if test set is empty
        if train_end_idx >= test_end_idx:
            break
            
        # Create Datasets
        train_ds = MetalGraphDataset(DATA_PATH, split="custom", start_index=0, end_index=train_end_idx)
        test_ds = MetalGraphDataset(DATA_PATH, split="custom", start_index=train_end_idx, end_index=test_end_idx)
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
        
        # Re-init Model (Fresh start for each window to test pure OOS capability)
        # Or should we finetune? WFO usually implies retraining or verifying retrained models.
        # "Start with do 30%... then test... keep rolling" suggests expanding window retraining.
        model = DualHeadTemporalSAGE(in_channels=4, hidden=32, seq_len=60).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCEWithLogitsLoss()
        
        # Train
        model.train()
        for epoch in range(EPOCHS):
            total_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                
                x_seq = batch.x_seq
                # Reshape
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
            
            # Print last epoch loss only
            if epoch == EPOCHS - 1:
                print(f"  Train Loss: {total_loss/len(train_loader):.4f}")
                
        # Evaluate
        prec_long, rec_long, prec_short, rec_short = evaluate(model, test_loader, device, seq_len)
        
        results.append({
            "window": window_id,
            "train_end": train_end_idx,
            "prec_long": prec_long,
            "rec_long": rec_long,
            "prec_short": prec_short,
            "rec_short": rec_short
        })
        
        # Update Pointers
        current_train_pct += step_pct
        window_id += 1
        
    # Summary
    print("\n=== WFO Summary ===")
    avg_prec_long = sum(r['prec_long'] for r in results) / len(results)
    avg_prec_short = sum(r['prec_short'] for r in results) / len(results)
    print(f"Average Gold Long Precision: {avg_prec_long*100:.2f}%")
    print(f"Average Gold Short Precision: {avg_prec_short*100:.2f}%")

if __name__ == "__main__":
    run_wfo()
