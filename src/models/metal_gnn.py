import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import SAGEConv
except ImportError:
    # Fallback or placeholder if torch_geometric is not installed in this env yet
    # But usually we assume standard PyG availability or will treat as dependency
    pass

class DualHeadTemporalSAGE(nn.Module):
    """
    Dual-Head Temporal SAGE classifier for Metal Clique (Gold, Silver, Copper).
    
    Structure:
    - Nodes: Assets (Au, Ag, Cu)
    - Edges: Clique (Fully Connected Inter-market relationships)
    - Temporal: Sequence of graphs over time
    
    Head 1: Predicts P(Long TP Hit)
    Head 2: Predicts P(Short TP Hit)
    
    Shared Encoder -> Temporal Fusion -> Split Heads
    """
    
    def __init__(self, in_channels, hidden=64, dropout=0.2, seq_len=6):
        super().__init__()
        self.seq_len = seq_len
        
        # Shared Encoder (Spatial Message Passing)
        # SAGEConv aggregates neighbor information (Inter-market correlations)
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        
        # Temporal Fusion (Shared)
        # Collapses the time dimension [nodes, hidden * seq_len] -> [nodes, hidden]
        self.temporal_fc = nn.Linear(hidden * seq_len, hidden)
        
        # Head 1: Long Signal Probability
        self.long_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1) # Sigmoid applied in loss or usage
        )
        
        # Head 2: Short Signal Probability
        self.short_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )
        
        self.drop = dropout

    def encode_graph(self, x, edge_index):
        """
        Encodes a single time step's graph structure.
        x: [nodes, features]
        edge_index: [2, num_edges]
        """
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.drop, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return x

    def forward(self, x_seq, edge_index):
        """
        x_seq: [seq_len, nodes, features] - Sequence of node features
        edge_index: [2, num_edges] - Static graph structure (Clique)
        
        Returns: (logits_long, logits_short)
        """
        embeddings = []
        for t in range(self.seq_len):
            # Encode each time step sharing the same spatial weights
            emb = self.encode_graph(x_seq[t], edge_index)
            embeddings.append(emb)
            
        # Stack and Flatten temporal dimension
        # Concatenates features diagonally across time for each node
        stacked = torch.cat(embeddings, dim=-1) # [nodes, hidden * seq_len]
        
        # Shared Temporal Representation
        fused = F.relu(self.temporal_fc(stacked)) # [nodes, hidden]
        
        # Dual Heads
        out_long = self.long_head(fused)
        out_short = self.short_head(fused)
        
        # Squeeze to [nodes] shape
        return out_long.squeeze(-1), out_short.squeeze(-1)
