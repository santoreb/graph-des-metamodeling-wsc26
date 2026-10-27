"""Tests for training utilities (metrics + train_model end-to-end)."""

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from graph_DES_metamodeling.models.gnn_homo import HomoGNN
from graph_DES_metamodeling.models.normalizer import HomoGraphNormalizer
from graph_DES_metamodeling.models.training import (
    smape,
    compute_metrics,
    train_model,
)


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def test_smape_zero_for_identical():
    a = np.array([1.0, 2.0, 3.0])
    assert smape(a, a) < 1e-6


def test_smape_in_expected_range():
    pred = np.array([0.0, 10.0])
    true = np.array([10.0, 0.0])
    # Completely opposite → SMAPE approaches its max of 2.0
    assert 1.5 < smape(pred, true) <= 2.0


def test_compute_metrics_keys_and_values():
    pred = np.array([1.0, 2.0, 3.0])
    true = np.array([1.0, 2.0, 4.0])
    m = compute_metrics(pred, true)
    assert set(m.keys()) == {"mse", "mae", "smape"}
    # one element off by 1.0 out of 3 → MSE = 1/3, MAE = 1/3
    assert abs(m["mse"] - (1.0 / 3.0)) < 1e-6
    assert abs(m["mae"] - (1.0 / 3.0)) < 1e-6


# ------------------------------------------------------------------
# End-to-end train_model
# ------------------------------------------------------------------

def _make_graph(seed: int) -> Data:
    g = torch.Generator().manual_seed(seed)
    data = Data()
    data.x = torch.randn(3, 2, generator=g)
    data.edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]], dtype=torch.long)
    data.edge_attr = torch.randn(4, 6, generator=g)
    data.graph_x = torch.randn(1, 2, generator=g)
    data.y = torch.randn(1, 2, generator=g)
    data.y_node = torch.randn(3, 1, generator=g)
    data.y_edge = torch.randn(4, 1, generator=g)
    return data


def _loaders_and_norm():
    dataset = [_make_graph(i) for i in range(12)]
    normalizer = HomoGraphNormalizer().fit(dataset)
    norm = normalizer.transform(dataset)
    train = DataLoader(norm[:8], batch_size=4, shuffle=True)
    val = DataLoader(norm[8:10], batch_size=4)
    test = DataLoader(norm[10:], batch_size=4)
    return train, val, test, normalizer


def _model():
    return HomoGNN(
        dim_in_node=2, dim_in_edge=6, dim_in_graph=2,
        dim_out_node=1, dim_out_edge=1, dim_out_graph=2,
    )


def test_train_model_returns_both_scales(tmp_path):
    train, val, test, normalizer = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train,
        val_loader=val,
        test_loader=test,
        device="cpu",
        mode="all",
        lr=1e-3,
        max_epochs=3,
        patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=normalizer,
    )
    assert set(results.keys()) == {"normalized", "original"}
    assert set(results["normalized"].keys()) == {"node", "edge", "graph"}
    assert set(results["original"].keys()) == {"node", "edge", "graph"}


def test_train_model_original_none_without_normalizer(tmp_path):
    train, val, test, _ = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train,
        val_loader=val,
        test_loader=test,
        device="cpu",
        mode="all",
        lr=1e-3,
        max_epochs=2,
        patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=None,
    )
    assert results["original"] is None


def test_reported_results_normalized_only(tmp_path):
    train, val, test, normalizer = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train, val_loader=val, test_loader=test,
        device="cpu", mode="all", lr=1e-3, max_epochs=2, patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=normalizer,
        reported_results="normalized",
    )
    assert results["normalized"] is not None
    assert results["original"] is None


def test_reported_results_original_only(tmp_path):
    train, val, test, normalizer = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train, val_loader=val, test_loader=test,
        device="cpu", mode="all", lr=1e-3, max_epochs=2, patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=normalizer,
        reported_results="original",
    )
    assert results["normalized"] is None
    assert results["original"] is not None


def test_reported_results_invalid_raises(tmp_path):
    import pytest
    train, val, test, normalizer = _loaders_and_norm()
    with pytest.raises(ValueError, match="Unknown reported_results"):
        train_model(
            model=_model(),
            train_loader=train, val_loader=val, test_loader=test,
            device="cpu", mode="all", lr=1e-3, max_epochs=1, patience=10,
            checkpoint_dir=str(tmp_path / "ckpt"),
            normalizer=normalizer,
            reported_results="bogus",
        )


def test_reported_results_original_falls_back_without_normalizer(tmp_path):
    """Requesting 'original' with no normalizer falls back to normalized."""
    train, val, test, _ = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train, val_loader=val, test_loader=test,
        device="cpu", mode="all", lr=1e-3, max_epochs=2, patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=None,
        reported_results="original",
    )
    assert results["normalized"] is not None
    assert results["original"] is None


def test_train_model_single_mode(tmp_path):
    train, val, test, normalizer = _loaders_and_norm()
    results = train_model(
        model=_model(),
        train_loader=train,
        val_loader=val,
        test_loader=test,
        device="cpu",
        mode="graph",
        lr=1e-3,
        max_epochs=2,
        patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        normalizer=normalizer,
    )
    # Single-mode run reports only that prediction type
    assert set(results["normalized"].keys()) == {"graph"}


def test_train_model_writes_checkpoints(tmp_path):
    train, val, test, normalizer = _loaders_and_norm()
    ckpt = tmp_path / "ckpt"
    train_model(
        model=_model(),
        train_loader=train,
        val_loader=val,
        test_loader=test,
        device="cpu",
        mode="graph",
        lr=1e-3,
        max_epochs=2,
        patience=10,
        checkpoint_dir=str(ckpt),
        normalizer=normalizer,
    )
    saved = list(ckpt.glob("*.pth"))
    assert len(saved) > 0, "Expected at least one checkpoint file"
