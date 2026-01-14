import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score, accuracy_score, classification_report
import numpy as np

from src.models.graph_10min import Graph10Min
from src.data.dataset_10min import GraphDataset10Min

def train():
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 1e-3
    SEQ_LEN = 5
    FILE = 'data/graph_dataset_10min.parquet'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Simple Time Split
    # Total ~355k
    # Train: 0 - 250k
    # Val: 250k - 300k
    # Test: 300k+
    
    print("Initializing Datasets...")
    train_ds = GraphDataset10Min(FILE, seq_len=SEQ_LEN, split_idx=(0, 250000))
    val_ds = GraphDataset10Min(FILE, seq_len=SEQ_LEN, split_idx=(250000, 300000))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True) # Shuffle OK for IID update, strictly speak purge needed but gap is small 10m vs sample space
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Model
    # 5 nodes, 4 features input
    model = Graph10Min(in_channels=4, hidden=64, seq_len=SEQ_LEN, num_classes=3).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    
    # Loss - Weighted for imbalance?
    # Counts roughly: Buy 144k, Sell 135k, Hold 75k
    # Holds are minority (class 0). 
    # Mapped: 0(Hold), 1(Buy), 2(Sell)
    # Weights ~ Inverse frequency: [1.0/0.2, 1.0/0.4, 1.0/0.4] => [5, 2.5, 2.5] -> [2.0, 1.0, 1.0] approx
    weights = torch.tensor([2.0, 1.0, 1.0], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    # Edge Index (Static)
    edge_index = train_ds.edge_index.to(device)
    
    print("Starting Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            # Logits: [Batch, Nodes, Classes]
            logits = model(x, edge_index)
            
            # Select Target Node (Node 1: Spot Gold)
            target_logits = logits[:, 1, :] # [Batch, 3]
            
            loss = criterion(target_logits, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        all_preds = []
        all_true = []
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x, edge_index)
                target_logits = logits[:, 1, :]
                preds = torch.argmax(target_logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(y.cpu().numpy())
                
        val_acc = accuracy_score(all_true, all_preds)
        val_kappa = cohen_kappa_score(all_true, all_preds)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val Kappa: {val_kappa:.4f}")
        
    print("\nTraining Complete.")
    print("Classification Report (Val):")
    print(classification_report(all_true, all_preds, target_names=['Hold', 'Buy', 'Sell']))
    
    torch.save(model.state_dict(), 'models/graph_10min.pth')
    print("Model saved to models/graph_10min.pth")

if __name__ == "__main__":
    train()
