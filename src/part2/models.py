import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_max_pool, global_mean_pool
from torch_geometric.utils import dropout_edge


def root_index(data):
    return data.ptr[:-1]


def undirected(edge_index):
    return torch.cat([edge_index, edge_index.flip(0)], dim=1)


class RootMLP(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, dropout, **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, data):
        return self.net(data.x[root_index(data)])


class GraphClassifier(nn.Module):
    def __init__(self, kind, in_dim, hidden, num_classes, dropout, num_layers, gat_heads=4, **kwargs):
        super().__init__()
        self.dropout = dropout
        self.act = F.elu if kind == "gat" else F.relu
        self.l2_normalize = kind == "sage"
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden] * num_layers
        for i in range(num_layers):
            if kind == "gcn":
                conv = GCNConv(dims[i], dims[i + 1])
            elif kind == "sage":
                conv = SAGEConv(dims[i], dims[i + 1])
            elif kind == "gat":
                conv = GATConv(dims[i], dims[i + 1] // gat_heads, heads=gat_heads, dropout=dropout)
            else:
                raise ValueError(kind)
            self.convs.append(conv)
        self.news = nn.Linear(in_dim, hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, data):
        x, edge_index = data.x, undirected(data.edge_index)
        h = x
        for conv in self.convs:
            h = F.dropout(h, self.dropout, self.training)
            h = self.act(conv(h, edge_index))
            if self.l2_normalize:
                h = F.normalize(h, p=2, dim=-1)
        pooled = global_max_pool(h, data.batch)
        news = F.relu(self.news(x[root_index(data)]))
        return self.head(torch.cat([pooled, news], dim=-1))


class RumorGCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden + in_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, roots):
        root_of_node = roots[batch]
        h1 = F.relu(self.conv1(x, edge_index))
        h = torch.cat([h1, x[root_of_node]], dim=-1)
        h = F.dropout(h, self.dropout, self.training)
        h2 = F.relu(self.conv2(h, edge_index))
        h = torch.cat([h2, h1[root_of_node]], dim=-1)
        return global_mean_pool(h, batch)


class BiGCN(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, dropout, drop_edge=0.2, **kwargs):
        super().__init__()
        self.td = RumorGCN(in_dim, hidden, hidden, dropout)
        self.bu = RumorGCN(in_dim, hidden, hidden, dropout)
        self.drop_edge = drop_edge
        self.head = nn.Linear(4 * hidden, num_classes)

    def forward(self, data):
        td_edges = data.edge_index
        bu_edges = data.edge_index.flip(0)
        if self.training and self.drop_edge > 0:
            td_edges, _ = dropout_edge(td_edges, p=self.drop_edge)
            bu_edges, _ = dropout_edge(bu_edges, p=self.drop_edge)
        roots = root_index(data)
        td = self.td(data.x, td_edges, data.batch, roots)
        bu = self.bu(data.x, bu_edges, data.batch, roots)
        return self.head(torch.cat([td, bu], dim=-1))


def build_model(name, in_dim, cfg):
    common = dict(
        in_dim=in_dim,
        hidden=cfg["hidden"],
        num_classes=2,
        dropout=cfg["dropout"],
        num_layers=cfg["num_layers"],
        gat_heads=cfg["gat_heads"],
        drop_edge=cfg["bigcn_drop_edge"],
    )
    if name == "mlp":
        return RootMLP(**common)
    if name == "bigcn":
        return BiGCN(**common)
    return GraphClassifier(name, **common)
