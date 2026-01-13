
import torch
import polars as pl
import numpy as np
from src.dataset import MetalGraphDataset
from src.models.metal_gnn import DualHeadTemporalSAGE
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score

def validate_leakage():
    print("=== LEAKAGE VALIDATION SUITE ===")
    DATA_PATH = "data/metal_clique.parquet"
    
    # 1. Index Separation Check
    ds = MetalGraphDataset(DATA_PATH, start_index=0, end_index=1000)
    print("\n[Test 1] Index Separation Logic")
    # Manually inspect index calc
    t = ds.valid_indices[0]
    print(f"Sample 0 -> t={t}")
    print(f"  Input Window Indices: [{t} ... {t+ds.seq_len-1}]")
    print(f"  Target Current Price Index: {t+ds.seq_len-1}")
    print(f"  Target Future Price Index: {t+ds.seq_len+ds.prediction_horizon-1}")
    
    if (t + ds.seq_len - 1) >= (t + ds.seq_len + ds.prediction_horizon - 1):
        print("FAIL: Future Price Index <= Last Input Index!")
    else:
        print("PASS: Future Price is strictly ahead of Input Window.")
        
    # 2. Feature-Target Correlation
    print("\n[Test 2] Feature-Target Pearson Correlation")
    # Quick check on raw data
    data_x = ds.X
    print(f"  Data Shape: {data_x.shape}")
    # Construct target array
    y_longs = []
    
    # We need to mimic dataset logic
    prices = ds.prices
    seq = ds.seq_len
    hor = ds.prediction_horizon
    
    valid_range = ds.valid_indices
    # Let's check correlation on first 10k samples
    limit = min(10000, len(valid_range))
    
    # Gather X (last step features) and Y
    last_step_feats = []
    targets = []
    
    for i in range(limit):
        idx = valid_range[i]
        # Features at t+seq-1 (most recent in window)
        # Flatten nodes/feats: 3 nodes * 4 feats = 12
        feat_vec = data_x[idx+seq-1].flatten()
        last_step_feats.append(feat_vec)
        
        curr = prices[idx+seq-1, 0] # Gold Price
        fut = prices[idx+seq+hor-1, 0]
        ret = (fut - curr)/curr
        target = 1.0 if ret > 0.001 else 0.0
        targets.append(target)
        
    feats = np.array(last_step_feats)
    targs = np.array(targets)
    
    print("  Correlations with Gold Target:")
    feature_names = [f"{m}_{f}" for m in ["Au", "Ag", "Cu"] for f in ["ret", "vol", "sin", "cos"]]
    for i in range(12):
        corr = np.corrcoef(feats[:, i], targs)[0, 1]
        print(f"    {feature_names[i]}: {corr:.4f}")
        if abs(corr) > 0.8:
            print("    WARNING: High Correlation!")
            
    # 3. Randomized Label Test (The Ultimate Sanity Check)
    print("\n[Test 3] Randomized Label Training")
    print("  Training model with SHUFFLED labels. Accuracy should be ~50%.")
    print("  If Accuracy >> 50%, the MODEL or PIPELINE is leaking.")
    
    # Create small train/test
    # We use the real dataset class but we will monkeypatch the labels in the loop
    dataset = MetalGraphDataset(DATA_PATH, start_index=0, end_index=10000)
    train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = DualHeadTemporalSAGE(in_channels=4, hidden=32, seq_len=60).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epochs in range(3):
        epoch_loss = 0
        correct = 0
        total = 0
        for batch in train_loader:
            batch = batch.to(device) # Ensure device
            x_seq = batch.x_seq
            
            # Debug Shape
            # print(f"DEBUG: Raw x_seq shape: {x_seq.shape}")
            
            seq_len = 60
            # Reshape logic mirrors training
            if x_seq.dim() == 4:
                # [Batch, Seq, Nodes, Feats] -> [Seq, Batch*Nodes, Feats]
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            elif x_seq.dim() == 3:
                 # Ensure we handle [Batch, Seq, Nodes*Feats] or similar? 
                 # Or [Seq, Nodes, Feats] if unbatched? 
                 # In walk_forward we had this:
                 x_seq = x_seq.reshape(-1, seq_len, 3, 4)
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            
            edge_index = batch.edge_index
            
            # RANDOMIZE TARGETS
            # Generate random binary targets matching batch size
            rand_y = torch.randint(0, 2, (batch.y_long.size(0),), dtype=torch.float).to(device)
            
            logits_long, _ = model(x_seq, edge_index)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits_long, rand_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            preds = (torch.sigmoid(logits_long) > 0.5).float()
            correct += (preds == rand_y).sum().item()
            total += rand_y.size(0)
            
        print(f"  Epoch {epochs+1} Random-Target Accuracy: {correct/total*100:.2f}% (Loss: {epoch_loss:.4f})")

if __name__ == "__main__":
    validate_leakage()
