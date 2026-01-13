
import torch
import torch.nn.functional as F
from src.dataset import MetalGraphDataset
from src.models.metal_gnn import DualHeadTemporalSAGE
from torch_geometric.loader import DataLoader
import numpy as np

def explain_model():
    print("=== MODEL EXPLANATION SUITE ===")
    DATA_PATH = "data/metal_clique.parquet"
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # 1. Train a model on the first 30% (Standard)
    print("Training Reference Model...")
    ds_train = MetalGraphDataset(DATA_PATH, split="custom", start_index=0, end_index=100000)
    ds_test = MetalGraphDataset(DATA_PATH, split="custom", start_index=100000, end_index=130000)
    
    loader = DataLoader(ds_train, batch_size=1024, shuffle=True)
    test_loader = DataLoader(ds_test, batch_size=1024, shuffle=False) # Wait shuffle=False
    
    model = DualHeadTemporalSAGE(in_channels=4, hidden=32, seq_len=60).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epochs in range(3):
        for batch in loader:
            batch = batch.to(device)
            x_seq = batch.x_seq
            # Reshape logic (Standardized)
            seq_len = 60
            if x_seq.dim() == 4:
                 # [Batch, Seq, Nodes, Feats] -> [Seq, Batch*Nodes, Feats]
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            elif x_seq.dim() == 3:
                 x_seq = x_seq.reshape(-1, seq_len, 3, 4)
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
                 
            edge_index = batch.edge_index
            logits, _ = model(x_seq, edge_index)
            
            # Helper: Align targets
            targets = batch.y_long.reshape(-1) # [Batch*3]
            logits = logits.reshape(-1)        # [Batch*3]
            
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    # Baseline Accuracy
    base_acc = evaluate_acc(model, test_loader, device)
    print(f"Baseline Accuracy: {base_acc:.2f}%")
    
    print("\n=== PERMUTATION IMPORTANCE ===")
    # Features: [Ret, Vol, Sin, Cos]
    feat_names = ["LogReturn", "Volatility", "TimeSin", "TimeCos"]
    nodes = ["Gold", "Silver", "Copper"]
    
    # Node Importance (Masking entire node)
    for node_idx, node_name in enumerate(nodes):
        masked_acc = evaluate_acc(model, test_loader, device, mask_node=node_idx)
        drop = base_acc - masked_acc
        print(f"Masking {node_name}: {masked_acc:.2f}% (Drop: {drop:.2f}%)")
        
    # Feature Importance (Shuffling specific feature across all nodes)
    for feat_idx, feat_name in enumerate(feat_names):
        shuffled_acc = evaluate_acc(model, test_loader, device, shuffle_feat=feat_idx)
        drop = base_acc - shuffled_acc
        print(f"Shuffling {feat_name}: {shuffled_acc:.2f}% (Drop: {drop:.2f}%)")
        
def evaluate_acc(model, loader, device, mask_node=None, shuffle_feat=None):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            x_seq = batch.x_seq.clone() # Clone to avoid modifying original batch in place if re-used
            
            # Application Perturbation
            # print(f"DEBUG Shape: {x_seq.shape}")
            
            if mask_node is not None:
                if x_seq.dim() == 4:
                    x_seq[:, :, mask_node, :] = 0
                elif x_seq.dim() == 3:
                    # Assume [Batch*Seq, Nodes, Feats] ? 
                    # If [1920, 3, 4], index 1 is Node
                    x_seq[:, mask_node, :] = 0
            
            if shuffle_feat is not None:
                if x_seq.dim() == 4:
                    x_seq[:, :, :, shuffle_feat] = 0
                elif x_seq.dim() == 3:
                    # [*, *, F]
                    x_seq[:, :, shuffle_feat] = 0
                
            # Reshape
            seq_len = 60
            if x_seq.dim() == 4:
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
            elif x_seq.dim() == 3:
                 x_seq = x_seq.reshape(-1, seq_len, 3, 4)
                 x_seq = x_seq.permute(1, 0, 2, 3).reshape(seq_len, -1, 4)
                 
            logits, _ = model(x_seq, batch.edge_index)
            
            targets = batch.y_long.reshape(-1)
            logits = logits.reshape(-1)
            
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return 100 * correct / total

if __name__ == "__main__":
    explain_model()
