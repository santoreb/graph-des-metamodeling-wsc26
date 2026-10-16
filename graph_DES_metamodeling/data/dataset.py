"""
PyTorch Geometric Dataset backed by saved .pt graph files, plus
a pad_dataset() utility to unify feature dimensions across graphs
with different topologies (e.g. different number of series stages).
"""

import copy
import glob
import torch
from torch_geometric.data import Dataset, Data


class HomoGraphDataset(Dataset):
    """
    Loads homogeneous graph files matching ``<root>/<pattern>_*.pt``.

    Parameters
    ----------
    root : str
        Directory containing the saved graph files.
    pattern : str
        Glob prefix to match files. Default ``"homo_graph"``.

    Examples
    --------
    >>> dataset = HomoGraphDataset("data/graphs")
    >>> len(dataset)
    500
    >>> graph = dataset[0]
    >>> graph.x.shape
    torch.Size([3, 2])
    """

    def __init__(self, root: str, pattern: str = "homo_graph"):
        super().__init__(root)
        self.files = sorted(glob.glob(f"{root}/{pattern}_*.pt"))

    @property
    def raw_file_names(self):
        return []

    def len(self) -> int:
        return len(self.files)

    def get(self, idx: int):
        return torch.load(self.files[idx], weights_only=False)


# ------------------------------------------------------------------
# Padding utilities
# ------------------------------------------------------------------

def _pad_tensor(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Zero-pad the last dimension of ``t`` to ``target_dim``."""
    current_dim = t.shape[-1]
    if current_dim == target_dim:
        return t
    pad = torch.zeros(*t.shape[:-1], target_dim - current_dim, dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)


def pad_dataset(
    dataset: HomoGraphDataset,
) -> tuple["HomoGraphDataset", int, int, int, int, int, int]:
    """
    Pad all graphs in ``dataset`` to uniform feature dimensions and
    save them back to disk in-place.

    Graphs generated from different simulation topologies (e.g. 1-stage
    vs 3-stage tandem queues) have different numbers of events/states/edges
    and therefore different feature tensor widths.  PyG's DataLoader
    requires uniform dimensions within a batch, so padding to the maximum
    observed dimension is necessary before training.

    Parameters
    ----------
    dataset : HomoGraphDataset

    Returns
    -------
    dataset : HomoGraphDataset
        Reloaded dataset with padded graphs.
    dim_in_node, dim_in_edge, dim_in_graph : int
        Maximum input feature dimensions across all graphs.
    dim_out_node, dim_out_edge, dim_out_graph : int
        Maximum output label dimensions across all graphs.

    Notes
    -----
    Graphs are saved back to their original ``.pt`` paths.  The dataset
    object is reloaded after saving so callers always get fresh references.
    """
    # ----------------------------------------------------------
    # 1. Compute maximum dimensions across all graphs
    # ----------------------------------------------------------
    dim_in_node  = max(g.x.shape[1]         for g in dataset)
    dim_in_edge  = max(g.edge_attr.shape[1]  for g in dataset)
    dim_in_graph = max(g.graph_x.shape[1]    for g in dataset)

    dim_out_node  = max(g.y_node.shape[1] for g in dataset)
    dim_out_edge  = max(g.y_edge.shape[1] for g in dataset)
    dim_out_graph = max(g.y.shape[1]      for g in dataset)

    # ----------------------------------------------------------
    # 2. Pad every graph and save back to disk
    # ----------------------------------------------------------
    for idx, graph in enumerate(dataset):
        graph = copy.deepcopy(graph)

        # Pad input features
        graph.x         = _pad_tensor(graph.x,        dim_in_node)
        graph.edge_attr  = _pad_tensor(graph.edge_attr, dim_in_edge)
        graph.graph_x    = _pad_tensor(graph.graph_x,   dim_in_graph)

        # Pad output labels
        graph.y_node = _pad_tensor(graph.y_node, dim_out_node)
        graph.y_edge = _pad_tensor(graph.y_edge, dim_out_edge)
        graph.y      = _pad_tensor(graph.y,      dim_out_graph)

        torch.save(graph, dataset.files[idx])

    # ----------------------------------------------------------
    # 3. Reload to get fresh references to the padded files
    # ----------------------------------------------------------
    dataset = HomoGraphDataset(
        root=dataset.root,
        pattern=dataset.files[0].split("/")[-1].rsplit("_", 1)[0]
        if dataset.files else "homo_graph",
    )

    return (
        dataset,
        dim_in_node, dim_in_edge, dim_in_graph,
        dim_out_node, dim_out_edge, dim_out_graph,
    )
