import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool, GATConv

class GINEModel(nn.Module):
    def __init__(self, in_channels, hidden_dim=128, num_layers=5, num_tasks=12, dropout=0.2, edge_dim=None, use_attention=False, heads=4):
        super().__init__()
        self.embedding = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.use_attention = use_attention
        self.heads = heads
        for _ in range(num_layers):
            if use_attention:
                # GATConv with concat=True returns out_channels * heads, so set out_channels accordingly
                out_per_head = hidden_dim // heads
                self.convs.append(GATConv(hidden_dim, out_per_head, heads=heads, concat=True))
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            else:
                nn_lin = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
                # use GINEConv when edge attributes are available
                self.convs.append(GINEConv(nn_lin, edge_dim=edge_dim))
                self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.pool = global_add_pool
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_tasks),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        x = x.float()
        x = self.embedding(x)
        for conv, bn in zip(self.convs, self.bns):
            if self.use_attention:
                x = conv(x, edge_index)
            else:
                if edge_attr is not None:
                    ea = edge_attr.float()
                else:
                    ea = None
                x = conv(x, edge_index, ea)
            x = bn(x)
            x = torch.relu(x)
        x = self.pool(x, batch)
        return self.readout(x)
