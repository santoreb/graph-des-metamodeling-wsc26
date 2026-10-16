"""Tests for HomoGraphNormalizer."""

import torch
from torch_geometric.data import Data

from graph_DES_metamodeling.models.normalizer import HomoGraphNormalizer


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _make_graph(seed: int) -> Data:
    """A graph with random features/labels of fixed shapes."""
    g = torch.Generator().manual_seed(seed)
    data = Data()
    data.x = torch.randn(3, 2, generator=g)
    data.edge_attr = torch.randn(4, 5, generator=g)
    data.graph_x = torch.randn(1, 2, generator=g)
    data.y = torch.randn(1, 2, generator=g)
    data.y_node = torch.randn(3, 1, generator=g)
    data.y_edge = torch.randn(4, 1, generator=g)
    return data


def _dataset(n: int = 20) -> list[Data]:
    return [_make_graph(seed=i) for i in range(n)]


# ------------------------------------------------------------------
# Fit / transform
# ------------------------------------------------------------------

def test_fit_returns_self():
    norm = HomoGraphNormalizer()
    assert norm.fit(_dataset()) is norm


def test_transform_leaves_originals_unchanged():
    dataset = _dataset()
    original_x = dataset[0].x.clone()

    norm = HomoGraphNormalizer().fit(dataset)
    _ = norm.transform(dataset)

    # transform() must deep-copy, not mutate the inputs
    assert torch.allclose(dataset[0].x, original_x)


def test_transform_produces_zero_mean_unit_std():
    """Normalised node features should have ~0 mean and ~1 std across the dataset."""
    dataset = _dataset(n=50)
    norm = HomoGraphNormalizer().fit(dataset)
    transformed = norm.transform(dataset)

    all_x = torch.cat([g.x for g in transformed], dim=0)
    assert torch.allclose(all_x.mean(dim=0), torch.zeros(2), atol=1e-5)
    # population vs sample std differences are small for n=50*3 rows
    assert torch.allclose(all_x.std(dim=0), torch.ones(2), atol=0.05)


# ------------------------------------------------------------------
# Inverse round-trip
# ------------------------------------------------------------------

def test_inverse_graph_round_trip():
    dataset = _dataset()
    norm = HomoGraphNormalizer().fit(dataset)
    transformed = norm.transform(dataset)

    # Inverting the normalised graph target must recover the original value
    recovered = norm.inverse_graph_targets(transformed[0].y)
    assert torch.allclose(recovered, dataset[0].y, atol=1e-4)


def test_inverse_node_round_trip():
    dataset = _dataset()
    norm = HomoGraphNormalizer().fit(dataset)
    transformed = norm.transform(dataset)
    recovered = norm.inverse_node_targets(transformed[0].y_node)
    assert torch.allclose(recovered, dataset[0].y_node, atol=1e-4)


def test_inverse_edge_round_trip():
    dataset = _dataset()
    norm = HomoGraphNormalizer().fit(dataset)
    transformed = norm.transform(dataset)
    recovered = norm.inverse_edge_targets(transformed[0].y_edge)
    assert torch.allclose(recovered, dataset[0].y_edge, atol=1e-4)


def test_constant_feature_not_divided_by_zero():
    """A feature with zero variance must survive transform without NaN/inf."""
    dataset = []
    for i in range(5):
        g = _make_graph(seed=i)
        g.graph_x = torch.ones(1, 2)  # constant across all graphs → std 0
        dataset.append(g)

    norm = HomoGraphNormalizer().fit(dataset)
    transformed = norm.transform(dataset)
    gx = torch.cat([g.graph_x for g in transformed], dim=0)
    assert torch.isfinite(gx).all(), "Constant feature produced NaN/inf"
