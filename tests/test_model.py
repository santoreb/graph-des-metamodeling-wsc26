"""Tests for HomoGNN model."""

import torch
import pytest
from torch_geometric.data import Data, Batch

from graph_DES_metamodeling.models.gnn_homo import HomoGNN


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_batch(
    num_graphs: int = 2,
    num_nodes: int = 3,
    num_edges: int = 4,
    dim_in_node: int = 3,
    dim_in_edge: int = 7,
    dim_in_graph: int = 2,
    dim_out_node: int = 1,
    dim_out_edge: int = 1,
    dim_out_graph: int = 2,
) -> Batch:
    """Create a minimal batched graph for model testing."""
    graphs = []
    for _ in range(num_graphs):
        data = Data()
        data.x = torch.randn(num_nodes, dim_in_node)
        data.edge_index = torch.randint(0, num_nodes, (2, num_edges))
        data.edge_attr = torch.randn(num_edges, dim_in_edge)
        data.graph_x = torch.randn(1, dim_in_graph)
        data.y = torch.randn(1, dim_out_graph)
        data.y_node = torch.randn(num_nodes, dim_out_node)
        data.y_edge = torch.randn(num_edges, dim_out_edge)
        graphs.append(data)
    return Batch.from_data_list(graphs)


def _make_model(
    dim_in_node: int = 3,
    dim_in_edge: int = 7,
    dim_in_graph: int = 2,
    dim_out_node: int = 1,
    dim_out_edge: int = 1,
    dim_out_graph: int = 2,
) -> HomoGNN:
    return HomoGNN(
        dim_in_node=dim_in_node,
        dim_in_edge=dim_in_edge,
        dim_in_graph=dim_in_graph,
        dim_out_node=dim_out_node,
        dim_out_edge=dim_out_edge,
        dim_out_graph=dim_out_graph,
    )


# ------------------------------------------------------------------
# Forward pass tests
# ------------------------------------------------------------------

def test_forward_all_mode_returns_dict():
    batch = _make_batch()
    model = _make_model()
    out = model(batch, mode="all")
    assert isinstance(out, dict)
    assert set(out.keys()) == {"node", "edge", "graph"}


def test_node_output_shape():
    num_graphs, num_nodes = 2, 3
    batch = _make_batch(num_graphs=num_graphs, num_nodes=num_nodes, dim_out_node=1)
    model = _make_model()
    out = model(batch, mode="node")
    assert out.shape == (num_graphs * num_nodes, 1)


def test_graph_output_shape():
    num_graphs, dim_out_graph = 2, 4
    batch = _make_batch(num_graphs=num_graphs, dim_out_graph=dim_out_graph)
    model = _make_model(dim_out_graph=dim_out_graph)
    out = model(batch, mode="graph")
    assert out.shape == (num_graphs, dim_out_graph)


def test_edge_output_shape():
    num_graphs, num_edges, dim_out_edge = 2, 4, 1
    batch = _make_batch(num_graphs=num_graphs, num_edges=num_edges, dim_out_edge=dim_out_edge)
    model = _make_model(dim_out_edge=dim_out_edge)
    out = model(batch, mode="edge")
    assert out.shape == (num_graphs * num_edges, dim_out_edge)


def test_invalid_mode_raises_value_error():
    batch = _make_batch()
    model = _make_model()
    with pytest.raises(ValueError, match="Unknown mode"):
        model(batch, mode="invalid")


def test_all_mode_shapes_consistent():
    """Shapes from mode='all' must match individual mode calls."""
    num_graphs, num_nodes, num_edges = 2, 3, 4
    batch = _make_batch(num_graphs=num_graphs, num_nodes=num_nodes, num_edges=num_edges)
    model = _make_model()
    model.eval()

    out_all = model(batch, mode="all")
    assert out_all["node"].shape[0] == num_graphs * num_nodes
    assert out_all["edge"].shape[0] == num_graphs * num_edges
    assert out_all["graph"].shape[0] == num_graphs


def test_edge_features_influence_output():
    """
    Changing edge features should change predictions — verifies NNConv
    actually uses edge_attr (unlike GATConv which ignores them).
    """
    torch.manual_seed(0)
    batch1 = _make_batch(num_graphs=1, num_nodes=3, num_edges=4)
    batch2 = _make_batch(num_graphs=1, num_nodes=3, num_edges=4)
    # Keep topology identical, randomize edge attributes
    batch2.edge_index = batch1.edge_index.clone()
    batch2.x = batch1.x.clone()
    batch2.graph_x = batch1.graph_x.clone()
    batch2.batch = batch1.batch.clone()
    # Different edge_attr
    batch2.edge_attr = torch.randn_like(batch1.edge_attr)

    model = _make_model()
    model.eval()
    with torch.no_grad():
        out1 = model(batch1, mode="node")
        out2 = model(batch2, mode="node")

    assert not torch.allclose(out1, out2), (
        "Outputs are identical despite different edge features — "
        "NNConv is not using edge_attr"
    )


# ------------------------------------------------------------------
# Gradient flow
# ------------------------------------------------------------------

def test_gradients_flow_through_all_heads():
    """All parameters should receive gradients in 'all' mode."""
    batch = _make_batch()
    model = _make_model()
    out = model(batch, mode="all")

    loss = out["node"].sum() + out["edge"].sum() + out["graph"].sum()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for parameter: {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient for: {name}"
