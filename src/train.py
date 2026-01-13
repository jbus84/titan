
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from src.dataset import MetalGraphDataset
from src.models.metal_gnn import DualHeadTemporalSAGE
import numpy as np

def train_model():
    # parameters
    BATCH_SIZE = 1024
    EPOCHS = 10
    LR = 0.001
    
    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    print("Loading Datasets...")
    train_dataset = MetalGraphDataset("/Users/danielfisher/repositories/goldrush/data/metal_clique.parquet", split="train")
    test_dataset = MetalGraphDataset("/Users/danielfisher/repositories/goldrush/data/metal_clique.parquet", split="test")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Model
    # Input Dim = 4 (Ret, Vol, Sin, Cos)
    model = DualHeadTemporalSAGE(in_channels=4, hidden=64, seq_len=60).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    
    print("Starting Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            # Forward
            # x is [Batch * Seq, Nodes, Feats] ? 
            # Wait, DataLoader collates. 
            # If we returned Data object with x=[Seq, 3, 4], PyG creates a batch.
            # Batch size B.
            # batch.x shape? 
            # Let's verify shape in loop.
            
            # Our dataset returns x: [Seq, 3, 4]
            # PyG Collation stacks along dimension 0 usually?
            # Actually PyG batching merges graphs into one big graph.
            # But we are doing temporal sequence batching.
            # batch.x will be [B * Seq, 3, 4] if standard?
            
            # Since we defined x as a tensor attribute in Data, PyG might just stack it.
            x_seq = batch.x_seq
            print(f"Batch x_seq shape: {x_seq.shape}")
            
            # If PyG stacks (default for unknown attributes): [Batch, Seq, Nodes, Feats]
            # Verify shape: [32, 60, 3, 4]
            
            # x_seq: [B, S, N, F] -> [S, B, N, F] -> [S, B*N, F]
            if x_seq.dim() == 4:
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(train_dataset.seq_len, -1, 4)
            elif x_seq.dim() == 3:
                # PyG concatenated: [B*S, N, F]
                # Restore Batch dim: [B, S, N, F]
                # Assuming N=3, F=4
                x_seq = x_seq.reshape(-1, train_dataset.seq_len, 3, 4)
                x_seq = x_seq.permute(1, 0, 2, 3).reshape(train_dataset.seq_len, -1, 4)
            else:
                pass
            
            # Edge Index needs to be adjusted for batching!
            # batch.edge_index is automatically batched by PyG if we use standard attributes.
            # BUT we passed edge_index as a fixed tensor in Data(edge_index=...).
            # PyG DataLoader increments edge indices for the batch.
            
            edge_index = batch.edge_index
            
            logits_long, logits_short = model(x_seq, edge_index)
            
            # Targets
            # batch.y_long: [B, 3] -> Flatten to [B*3]
            y_long = batch.y_long.reshape(-1)
            y_short = batch.y_short.reshape(-1)
            
            loss_long = criterion(logits_long, y_long)
            loss_short = criterion(logits_short, y_short)
            
            loss = loss_long + loss_short
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")
        evaluate(model, test_loader, device, test_dataset.seq_len)

def evaluate(model, loader, device, seq_len):
    model.eval()
    correct_long = 0
    correct_short = 0
    total = 0
    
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
            
            pred_long = (torch.sigmoid(logits_long) > 0.5).float()
            pred_short = (torch.sigmoid(logits_short) > 0.5).float()
            
            y_long = batch.y_long.reshape(-1)
            y_short = batch.y_short.reshape(-1)
            
            correct_long += (pred_long == y_long).sum().item()
            correct_short += (pred_short == y_short).sum().item()
            total += y_long.size(0)
            
    acc_long = correct_long / total
    acc_short = correct_short / total
    print(f"Validation Acc | Long: {acc_long:.2%} | Short: {acc_short:.2%}")

if __name__ == "__main__":
    train_model()
