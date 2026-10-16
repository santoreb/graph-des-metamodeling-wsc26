"""
Z-score normalizer for homogeneous DES graphs.

Fits on a training dataset, transforms node/edge/graph features and all
three label types, and provides inverse transforms for reporting metrics
on the original scale.
"""

import copy
import torch
from torch import Tensor


class HomoGraphNormalizer:
    """
    Z-score (mean/std) normalizer for HomoGraphDataset.

    Workflow::

        normalizer = HomoGraphNormalizer().fit(train_set)
        train_norm = normalizer.transform(train_set)
        val_norm   = normalizer.transform(val_set)
        test_norm  = normalizer.transform(test_set)

        # After inference:
        preds_orig = normalizer.inverse_graph_targets(preds_norm)

    Notes
    -----
    Constant features (std == 0) are left unchanged to avoid division by zero.
    """

    def __init__(self):
        # Feature stats
        self.x_mean: Tensor | None = None
        self.x_std: Tensor | None = None
        self.edge_mean: Tensor | None = None
        self.edge_std: Tensor | None = None
        self.graph_mean: Tensor | None = None
        self.graph_std: Tensor | None = None

        # Label stats
        self.y_mean: Tensor | None = None
        self.y_std: Tensor | None = None
        self.y_node_mean: Tensor | None = None
        self.y_node_std: Tensor | None = None
        self.y_edge_mean: Tensor | None = None
        self.y_edge_std: Tensor | None = None

    # ----------------------------------------------------------
    # Fit
    # ----------------------------------------------------------
    def fit(self, dataset) -> "HomoGraphNormalizer":
        """
        Compute per-feature mean and std from the training dataset.

        Parameters
        ----------
        dataset : iterable of torch_geometric.data.Data

        Returns
        -------
        self
        """
        xs, edges, graphs = [], [], []
        ys, y_nodes, y_edges = [], [], []

        for graph in dataset:
            xs.append(graph.x)
            edges.append(graph.edge_attr)
            graphs.append(graph.graph_x)
            ys.append(graph.y)
            y_nodes.append(graph.y_node)
            y_edges.append(graph.y_edge)

        self.x_mean, self.x_std = self._stats(torch.cat(xs, dim=0))
        self.edge_mean, self.edge_std = self._stats(torch.cat(edges, dim=0))
        self.graph_mean, self.graph_std = self._stats(torch.cat(graphs, dim=0))
        self.y_mean, self.y_std = self._stats(torch.cat(ys, dim=0))
        self.y_node_mean, self.y_node_std = self._stats(torch.cat(y_nodes, dim=0))
        self.y_edge_mean, self.y_edge_std = self._stats(torch.cat(y_edges, dim=0))

        return self

    # ----------------------------------------------------------
    # Transform
    # ----------------------------------------------------------
    def transform(self, dataset) -> list:
        """
        Return a new list of normalized graph objects (originals unchanged).

        Parameters
        ----------
        dataset : iterable of torch_geometric.data.Data

        Returns
        -------
        list of torch_geometric.data.Data
        """
        normalized = []
        for graph in dataset:
            g = copy.deepcopy(graph)
            g.x = self._normalize(g.x, self.x_mean, self.x_std)
            g.edge_attr = self._normalize(g.edge_attr, self.edge_mean, self.edge_std)
            g.graph_x = self._normalize(g.graph_x, self.graph_mean, self.graph_std)
            g.y = self._normalize(g.y, self.y_mean, self.y_std)
            g.y_node = self._normalize(g.y_node, self.y_node_mean, self.y_node_std)
            g.y_edge = self._normalize(g.y_edge, self.y_edge_mean, self.y_edge_std)
            normalized.append(g)
        return normalized

    # ----------------------------------------------------------
    # Inverse transforms (for evaluation on original scale)
    # ----------------------------------------------------------
    def inverse_graph_targets(self, tensor: Tensor) -> Tensor:
        """Inverse-transform graph-level (state average) predictions."""
        return tensor * self.y_std + self.y_mean

    def inverse_node_targets(self, tensor: Tensor) -> Tensor:
        """Inverse-transform node-level (event occurrence) predictions."""
        return tensor * self.y_node_std + self.y_node_mean

    def inverse_edge_targets(self, tensor: Tensor) -> Tensor:
        """Inverse-transform edge-level (wait time) predictions."""
        return tensor * self.y_edge_std + self.y_edge_mean

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------
    @staticmethod
    def _stats(t: Tensor) -> tuple[Tensor, Tensor]:
        mean = t.mean(dim=0)
        std = t.std(dim=0)
        std[std == 0] = 1.0  # avoid division by zero for constant features
        return mean, std

    @staticmethod
    def _normalize(t: Tensor, mean: Tensor, std: Tensor) -> Tensor:
        return (t - mean) / std
