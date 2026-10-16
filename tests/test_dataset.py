"""Tests for HomoGraphDataset and pad_dataset()."""

import torch
from torch_geometric.data import Data

from graph_DES_metamodeling.data.dataset import HomoGraphDataset, pad_dataset


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_graph(num_events: int, num_states: int, num_edges: int) -> Data:
    """A graph whose tensor widths depend on its topology size."""
    data = Data()
    data.x = torch.randn(num_events, num_states)
    data.edge_index = torch.randint(0, num_events, (2, num_edges))
    data.edge_attr = torch.randn(num_edges, 4 + num_states)
    data.graph_x = torch.randn(1, num_states)
    data.y = torch.randn(1, num_states)
    data.y_node = torch.randn(num_events, 1)
    data.y_edge = torch.randn(num_edges, 1)
    return data


def _write_graphs(tmp_path, graphs) -> str:
    """Save graphs as homo_graph_*.pt under tmp_path; return the dir."""
    root = str(tmp_path)
    for i, g in enumerate(graphs):
        torch.save(g, f"{root}/homo_graph_{i:05d}.pt")
    return root


# ------------------------------------------------------------------
# HomoGraphDataset
# ------------------------------------------------------------------

def test_dataset_loads_all_files(tmp_path):
    graphs = [_make_graph(3, 2, 4) for _ in range(5)]
    root = _write_graphs(tmp_path, graphs)

    dataset = HomoGraphDataset(root=root)
    assert len(dataset) == 5


def test_dataset_files_sorted(tmp_path):
    graphs = [_make_graph(3, 2, 4) for _ in range(3)]
    root = _write_graphs(tmp_path, graphs)

    dataset = HomoGraphDataset(root=root)
    assert dataset.files == sorted(dataset.files)


def test_dataset_pattern_filters(tmp_path):
    # Write both normal and dumb variants; pattern should separate them
    for i in range(3):
        torch.save(_make_graph(3, 2, 4), f"{tmp_path}/homo_graph_{i:05d}.pt")
        torch.save(_make_graph(3, 2, 4), f"{tmp_path}/homo_graph_dumb_{i:05d}.pt")

    full = HomoGraphDataset(root=str(tmp_path), pattern="homo_graph")
    dumb = HomoGraphDataset(root=str(tmp_path), pattern="homo_graph_dumb")

    # "homo_graph" glob also matches the dumb files, so it sees all 6;
    # "homo_graph_dumb" matches only the 3 dumb ones.
    assert len(dumb) == 3
    assert len(full) == 6


# ------------------------------------------------------------------
# pad_dataset
# ------------------------------------------------------------------

def test_pad_dataset_unifies_dimensions(tmp_path):
    """Graphs of different topology sizes must come out with matching dims."""
    graphs = [
        _make_graph(num_events=3, num_states=2, num_edges=4),   # small (1 stage)
        _make_graph(num_events=7, num_states=4, num_edges=9),   # large (3 stages)
        _make_graph(num_events=5, num_states=3, num_edges=6),   # medium (2 stages)
    ]
    root = _write_graphs(tmp_path, graphs)
    dataset = HomoGraphDataset(root=root)

    padded, in_node, in_edge, in_graph, out_node, out_edge, out_graph = pad_dataset(dataset)

    # Returned max dims should equal the largest graph's dims
    assert in_node == 4      # max num_states
    assert in_edge == 4 + 4  # 4 + max num_states
    assert in_graph == 4
    assert out_graph == 4

    # Every graph's feature widths must now match the maxima
    for g in padded:
        assert g.x.shape[1] == in_node
        assert g.edge_attr.shape[1] == in_edge
        assert g.graph_x.shape[1] == in_graph
        assert g.y.shape[1] == out_graph


def test_pad_dataset_preserves_graph_count(tmp_path):
    graphs = [_make_graph(3, 2, 4), _make_graph(5, 3, 6)]
    root = _write_graphs(tmp_path, graphs)
    dataset = HomoGraphDataset(root=root)

    padded, *_ = pad_dataset(dataset)
    assert len(padded) == 2


def test_pad_dataset_is_batchable(tmp_path):
    """After padding, graphs of different sizes must batch without error."""
    from torch_geometric.loader import DataLoader

    graphs = [_make_graph(3, 2, 4), _make_graph(7, 4, 9)]
    root = _write_graphs(tmp_path, graphs)
    dataset = HomoGraphDataset(root=root)

    padded, *_ = pad_dataset(dataset)
    loader = DataLoader(padded, batch_size=2)
    batch = next(iter(loader))
    # If dims were mismatched, batching would have raised before this point
    assert batch.x.shape[1] == 4
