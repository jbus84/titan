import torch
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, accuracy_score

from src.models.graph_10min import Graph10Min
from src.data.dataset_10min import GraphDataset10Min

def backtest():
    FILE = 'data/graph_dataset_10min.parquet'
    MODEL_PATH = 'models/graph_10min.pth'
    SEQ_LEN = 10
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    
    print("Loading Test Data...")
    # Test Split: 300k+
    test_ds = GraphDataset10Min(FILE, seq_len=SEQ_LEN, split_idx=(300000, 355000))
    loader = torch.utils.data.DataLoader(test_ds, batch_size=128, shuffle=False)
    
    print("Loading Model...")
    model = Graph10Min(in_channels=4, hidden=64, seq_len=SEQ_LEN, num_classes=3).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except:
        print("Model file not found or incompatible. Ensure training completed.")
        return

    model.eval()
    
    all_preds = []
    all_probs = []
    all_true = []
    
    print("Running Inference...")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            # Edge index needs to be on device
            edge_index = test_ds.edge_index.to(DEVICE)
            
            logits = model(x, edge_index)
            target_logits = logits[:, 1, :] # Spot Gold Node
            probs = torch.softmax(target_logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_true.extend(y.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_true = np.array(all_true)
    
    print("\n=== Model Performance ===")
    print(classification_report(all_true, all_preds, target_names=['Hold', 'Buy', 'Sell']))
    
    # Simulate PnL
    # Strategy:
    # If Pred = Buy (1) -> Enter Long, Hold 10 min
    # If Pred = Sell (2) -> Enter Short, Hold 10 min
    # If Pred = Hold (0) -> Flat
    
    # We need returns for the next 10 minutes.
    # The dataset provides 'labels' but not raw returns directly in __getitem__.
    # We can fetch returns from the dataframe slice corresponding to test set
    
    df = pl.read_parquet(FILE).slice(300000, 55000)
    # Adjust for sequence length: predictions start at index SEQ_LEN in the split
    df_eval = df.slice(SEQ_LEN, len(all_preds))
    
    # We used 'fwd_ret_10m' for labeling. We can use that for PnL proxy.
    returns_10m = df_eval['fwd_ret_10m'].to_numpy()
    
    # Map preds: 0->0, 1->1, 2->-1
    signals = np.zeros_like(all_preds)
    signals[all_preds == 1] = 1
    signals[all_preds == 2] = -1
    
    # Raw PnL (No spread yet)
    pnl = signals * returns_10m
    
    # Spread Cost (Estimate 1.2 BPS = 0.00012)
    COST = 0.00012
    costs = np.abs(signals) * COST
    net_pnl = pnl - costs
    
    # Equity Curve
    cum_pnl = np.cumsum(net_pnl)
    
    print("\n=== Trading Simulation (10m Hold) ===")
    print(f"Total Trades: {np.sum(np.abs(signals))}")
    print(f"Gross Return: {np.sum(pnl):.4f}")
    print(f"Net Return: {np.sum(net_pnl):.4f}")
    print(f"Win Rate: {np.mean(pnl[signals!=0] > 0):.2%}")
    
    # Plot
    # plt.figure(figsize=(10, 6))
    # plt.plot(cum_pnl, label='Net PnL')
    # plt.title('10-Minute Graph Strategy Equity Curve')
    # plt.legend()
    # plt.savefig('backtest_curve.png')
    # print("Saved backtest_curve.png")

if __name__ == "__main__":
    backtest()
