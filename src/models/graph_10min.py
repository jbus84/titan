import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GATConv
except ImportError:
    pass

class Graph10Min(nn.Module):
    """
    Graph Neural Network for 10-Minute Horizon Prediction (GAT Version).
    """
    
    def __init__(self, in_channels, hidden=64, dropout=0.3, seq_len=5, num_classes=3):
        super().__init__()
        self.seq_len = seq_len
        self.drop = dropout
        
        # Spatial Encoder (GAT)
        # Heads=4 for multi-perspective attention
        self.conv1 = GATConv(in_channels, hidden // 4, heads=4, dropout=dropout)
        self.conv2 = GATConv(hidden, hidden // 4, heads=4, dropout=dropout)
        # Note: Output of GAT with heads is heads*out_channels = 4 * (hidden//4) = hidden
        
        # Temporal Fusion
        self.temporal_fc = nn.Linear(hidden * seq_len, hidden)
        
        # Header
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes)
        )

    def forward(self, x_seq, edge_index):
        """
        x_seq: [Batch, Seq_Len, Nodes, Features]
        """
        batch_size, seq_len, num_nodes, n_feats = x_seq.shape
        embeddings = []
        
        for t in range(seq_len):
            xt = x_seq[:, t, :, :].reshape(batch_size * num_nodes, n_feats)
            
            # Conv1
            h = self.conv1(xt, edge_index) # [BN, Hidden]
            h = F.elu(h)
            h = F.dropout(h, p=self.drop, training=self.training)
            
            # Conv2
            h = self.conv2(h, edge_index) # [BN, Hidden]
            
            embeddings.append(h)
            
        stacked = torch.stack(embeddings, dim=1)
        flattened = stacked.reshape(batch_size * num_nodes, -1)
        fused = F.relu(self.temporal_fc(flattened))
        logits = self.head(fused)
        logits = logits.reshape(batch_size, num_nodes, -1)
        return logits
