"""
Homogeneous GNN model for DES metamodeling.

Uses NNConv (edge-conditioned message passing) to incorporate delay
distribution parameters and condition thresholds from edge features.

Predicts:
    - graph-level labels  (.y)      — time-averaged state values
    - node-level labels   (.y_node) — event occurrence rates
    - edge-level labels   (.y_edge) — average wait times
"""

import torch
from torch import nn
from torch_geometric.nn import NNConv, global_mean_pool


class HomoGNN(nn.Module):
    """
    Edge-conditioned GNN for DES graph metamodeling.

    Architecture:
        - Two NNConv message-passing layers with sum aggregation
        - Residual connection from input node features
        - Graph-level MLP encoder over state capacities
        - Explicit edge update network (learned edge embeddings)
        - Three prediction heads: node, edge, graph

    Parameters
    ----------
    dim_in_node : int
        Node feature dimension (event effect on each state variable).
    dim_in_edge : int
        Edge feature dimension (4 distribution params + num_states condition thresholds).
    dim_in_graph : int
        Graph-level feature dimension (state capacities vector).
    dim_out_node : int
        Node prediction output dimension.
    dim_out_edge : int
        Edge prediction output dimension.
    dim_out_graph : int
        Graph prediction output dimension.
    dim_h : int
        Hidden dimension. Default 64.
    dropout : float
        Dropout rate. Default 0.1.
    """

    def __init__(
        self,
        dim_in_node: int,
        dim_in_edge: int,
        dim_in_graph: int,
        dim_out_node: int,
        dim_out_edge: int,
        dim_out_graph: int,
        dim_h: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        # ----------------------------------------------------------
        # 1. Edge networks for NNConv
        # Each produces a (dim_in × dim_out) weight matrix per edge
        # ----------------------------------------------------------
        self.edge_mlp1 = nn.Sequential(
            nn.Linear(dim_in_edge, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_in_node * dim_h),
        )
        self.edge_mlp2 = nn.Sequential(
            nn.Linear(dim_in_edge, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_h * dim_h),
        )

        # ----------------------------------------------------------
        # 2. NNConv message-passing layers with sum aggregation
        # ----------------------------------------------------------
        self.conv1 = NNConv(
            in_channels=dim_in_node,
            out_channels=dim_h,
            nn=self.edge_mlp1,
            aggr="add",
        )
        self.conv2 = NNConv(
            in_channels=dim_h,
            out_channels=dim_h,
            nn=self.edge_mlp2,
            aggr="add",
        )

        # Residual projection: maps raw node features to dim_h
        # so they can be added back after message passing
        self.node_res = nn.Linear(dim_in_node, dim_h)

        # ----------------------------------------------------------
        # 3. Graph-level encoder (state capacities → embedding)
        # ----------------------------------------------------------
        self.graph_mlp = nn.Sequential(
            nn.Linear(dim_in_graph, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_h),
        )

        # ----------------------------------------------------------
        # 4. Edge update network
        # Produces learned edge embeddings from updated node features
        # and raw edge attributes, used as input to the edge head.
        # ----------------------------------------------------------
        self.edge_update = nn.Sequential(
            nn.Linear(2 * dim_h + dim_in_edge, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_h),
            nn.ReLU(),
        )

        # ----------------------------------------------------------
        # 5. Prediction heads
        # node:  [h, graph_h_nodes]                          → 2 * dim_h
        # edge:  [h[src], h[dst], edge_h, graph_h_nodes[src]]→ 4 * dim_h
        # graph: [pooled, graph_h]                           → 2 * dim_h
        # ----------------------------------------------------------
        self.node_head = nn.Sequential(
            nn.Linear(dim_h + dim_h, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_out_node),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(2 * dim_h + dim_h + dim_h, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_out_edge),
        )
        self.graph_head = nn.Sequential(
            nn.Linear(dim_h + dim_h, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, dim_out_graph),
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    # ----------------------------------------------------------
    # Forward
    # ----------------------------------------------------------
    def forward(self, data, mode: str = "all"):
        """
        Parameters
        ----------
        data : torch_geometric.data.Data (or Batch)
        mode : {"node", "edge", "graph", "all"}

        Returns
        -------
        Tensor if mode in {"node", "edge", "graph"}, else dict with all three.
        """
        x = data.x.float()
        edge_index = data.edge_index.long()
        edge_attr = data.edge_attr.float()
        graph_x = data.graph_x.float()
        batch = data.batch

        # Graph-level encoding (one vector per graph in the batch)
        graph_h = self.graph_mlp(graph_x)          # (B, dim_h)
        graph_h_nodes = graph_h[batch]             # (N, dim_h)

        # Node message passing with residual connection
        h0 = self.node_res(x)                      # residual branch

        h = self.relu(self.conv1(x, edge_index, edge_attr))
        h = self.dropout(h)
        h = self.relu(self.conv2(h, edge_index, edge_attr))
        h = self.dropout(h)

        h = h + h0                                 # residual addition

        # Edge update: learned embedding from updated node + raw edge features
        row, col = edge_index
        edge_h = self.edge_update(
            torch.cat([h[row], h[col], edge_attr], dim=-1)
        )

        if mode == "node":
            return self.node_head(torch.cat([h, graph_h_nodes], dim=-1))

        if mode == "edge":
            return self.edge_head(
                torch.cat([h[row], h[col], edge_h, graph_h_nodes[row]], dim=-1)
            )

        if mode == "graph":
            pooled = global_mean_pool(h, batch)
            return self.graph_head(torch.cat([pooled, graph_h], dim=-1))

        if mode == "all":
            node_out = self.node_head(torch.cat([h, graph_h_nodes], dim=-1))
            edge_out = self.edge_head(
                torch.cat([h[row], h[col], edge_h, graph_h_nodes[row]], dim=-1)
            )
            pooled = global_mean_pool(h, batch)
            graph_out = self.graph_head(torch.cat([pooled, graph_h], dim=-1))
            return {"node": node_out, "edge": edge_out, "graph": graph_out}

        raise ValueError(
            f"Unknown mode: {mode!r}. Choose from 'node', 'edge', 'graph', 'all'."
        )
