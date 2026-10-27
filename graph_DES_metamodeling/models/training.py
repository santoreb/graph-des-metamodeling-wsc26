"""
Training utilities for DES GNN metamodeling.

Provides:
    - train_epoch()              — one training step over a DataLoader
    - evaluate()                 — MSE / MAE / SMAPE on a DataLoader
    - train_model()              — full loop with early stopping + checkpointing
    - evaluate_original_scale()  — metrics after inverse normalization
"""

import os
import torch
from torch import nn
from torch_geometric.loader import DataLoader
import numpy as np


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def smape(pred: np.ndarray, true: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = np.abs(true) + np.abs(pred) + 1e-8
    return float(np.mean(2 * np.abs(pred - true) / denom))


def compute_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Return MSE, MAE, and SMAPE for a pair of prediction/ground-truth arrays."""
    mse = float(np.mean((pred - true) ** 2))
    mae = float(np.mean(np.abs(pred - true)))
    return {"mse": mse, "mae": mae, "smape": smape(pred, true)}


# ------------------------------------------------------------------
# Single epoch
# ------------------------------------------------------------------

def train_epoch(
    model,
    loader: DataLoader,
    optimizer,
    criterion,
    device: str,
    mode: str,
) -> float:
    """
    Run one training epoch.

    Parameters
    ----------
    model : HomoGNN
    loader : DataLoader
    optimizer : torch.optim.Optimizer
    criterion : loss function
    device : str
    mode : {"node", "edge", "graph", "all"}

    Returns
    -------
    float
        Mean loss over all batches.
    """
    model.train()
    total = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch, mode=mode)

        if mode == "node":
            loss = criterion(out, batch.y_node)
        elif mode == "edge":
            loss = criterion(out, batch.y_edge)
        elif mode == "graph":
            loss = criterion(out, batch.y)
        else:  # "all"
            loss = (
                criterion(out["node"], batch.y_node)
                + criterion(out["edge"], batch.y_edge)
                + criterion(out["graph"], batch.y)
            )

        loss.backward()
        optimizer.step()
        total += loss.item()

    return total / max(len(loader), 1)


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------

def evaluate(
    model,
    loader: DataLoader,
    device: str,
    mode: str,
) -> dict[str, dict]:
    """
    Evaluate a model on a DataLoader.

    Parameters
    ----------
    model : HomoGNN
    loader : DataLoader
    device : str
    mode : {"node", "edge", "graph", "all"}

    Returns
    -------
    dict
        Nested dict keyed by prediction type, e.g.::

            {
                "node":  {"mse": …, "mae": …, "smape": …},
                "edge":  {"mse": …, "mae": …, "smape": …},
                "graph": {"mse": …, "mae": …, "smape": …},
            }
    """
    model.eval()
    pred_types = ["node", "edge", "graph"] if mode == "all" else [mode]

    preds = {p: [] for p in pred_types}
    trues = {p: [] for p in pred_types}

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch, mode=mode)

            for p in pred_types:
                tensor = out[p] if mode == "all" else out
                preds[p].append(tensor.cpu())
                trues[p].append(
                    (batch.y_node if p == "node"
                     else batch.y_edge if p == "edge"
                     else batch.y).cpu()
                )

    results = {}
    for p in pred_types:
        arr_pred = torch.cat(preds[p]).numpy()
        arr_true = torch.cat(trues[p]).numpy()
        results[p] = compute_metrics(arr_pred, arr_true)

    return results


# ------------------------------------------------------------------
# Full training loop
# ------------------------------------------------------------------

def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: str = "cpu",
    mode: str = "all",
    lr: float = 1e-3,
    max_epochs: int = 5000,
    patience: int = 10,
    checkpoint_dir: str = "./checkpoints",
    normalizer=None,
    reported_results: str = "both",
) -> dict:
    """
    Full training loop with early stopping and per-mode checkpointing.

    When ``mode == "all"`` the loss is the SUM of the node, edge, and graph
    MSEs (a single model with three heads trained jointly).  When ``mode`` is
    one of "node" / "edge" / "graph", only that single head is trained.

    Saves best models by MSE, MAE, and SMAPE for each prediction type
    under ``checkpoint_dir/``.

    Early stopping triggers when **all** active prediction types have
    exceeded ``patience`` epochs without improvement (measured by MSE).

    Parameters
    ----------
    model : HomoGNN
    train_loader, val_loader, test_loader : DataLoader
    device : str
    mode : {"node", "edge", "graph", "all"}
    lr : float
    max_epochs : int
    patience : int
        Epochs without MSE improvement before stopping.
    checkpoint_dir : str
        Directory to write best-model ``.pth`` files.
    normalizer : HomoGraphNormalizer or None
        If provided, the final test evaluation can be reported on the
        original (un-normalized) scale.
    reported_results : {"normalized", "original", "both"}
        Which scale(s) to print and include in the returned dict.
        "original" and "both" require a normalizer; if none is given they
        silently fall back to "normalized".

    Returns
    -------
    dict
        ``{"normalized": {...}, "original": {...}}`` where each inner dict is
        keyed by prediction type.  ``"original"`` is None if no normalizer
        was passed.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.MSELoss()

    pred_types = ["node", "edge", "graph"] if mode == "all" else [mode]

    best = {
        p: {"mse": float("inf"), "mae": float("inf"), "smape": float("inf")}
        for p in pred_types
    }
    patience_counter = {p: 0 for p in pred_types}

    for epoch in range(1, max_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, mode)
        val_results = evaluate(model, val_loader, device, mode)

        for p in pred_types:
            mse = val_results[p]["mse"]
            mae = val_results[p]["mae"]
            s = val_results[p]["smape"]

            # Patience tracks MSE improvement
            if mse < best[p]["mse"]:
                patience_counter[p] = 0
            else:
                patience_counter[p] += 1

            # Checkpoint best models by each metric
            if mse < best[p]["mse"]:
                best[p]["mse"] = mse
                torch.save(model.state_dict(),
                           os.path.join(checkpoint_dir, f"best_mse_{p}.pth"))
            if mae < best[p]["mae"]:
                best[p]["mae"] = mae
                torch.save(model.state_dict(),
                           os.path.join(checkpoint_dir, f"best_mae_{p}.pth"))
            if s < best[p]["smape"]:
                best[p]["smape"] = s
                torch.save(model.state_dict(),
                           os.path.join(checkpoint_dir, f"best_smape_{p}.pth"))

        # Log every 100 epochs
        if epoch % 100 == 0 or epoch == 1:
            stats = " | ".join(
                f"{p}: mse={val_results[p]['mse']:.4f} mae={val_results[p]['mae']:.4f}"
                for p in pred_types
            )
            print(f"Epoch {epoch:4d} | train_loss={train_loss:.4f} | {stats}")

        # Stop when all prediction types have stalled
        if all(patience_counter[p] >= patience for p in pred_types):
            print(f"Early stopping at epoch {epoch}")
            break

    # ------------------------------------------------------------------
    # Final test evaluation — report the scale(s) selected by
    # `reported_results` ("normalized", "original", or "both").
    # ------------------------------------------------------------------
    if reported_results not in ("normalized", "original", "both"):
        raise ValueError(
            f"Unknown reported_results: {reported_results!r}. "
            "Choose from 'normalized', 'original', 'both'."
        )

    want_norm = reported_results in ("normalized", "both")
    want_orig = reported_results in ("original", "both")

    # Original scale needs a normalizer; fall back to normalized if absent.
    if want_orig and normalizer is None:
        want_orig = False
        want_norm = True

    norm_results = evaluate(model, test_loader, device, mode) if want_norm else None
    orig_results = (
        evaluate_original_scale(model, test_loader, device, mode, normalizer)
        if want_orig else None
    )

    print("\n=== FINAL TEST RESULTS ===")
    for p in pred_types:
        if norm_results is not None:
            n = norm_results[p]
            print(
                f"  {p.upper():5s} normalized → "
                f"MSE: {n['mse']:.4f}  MAE: {n['mae']:.4f}  SMAPE: {n['smape']:.4f}"
            )
        if orig_results is not None:
            o = orig_results[p]
            print(
                f"  {p.upper():5s} original   → "
                f"MSE: {o['mse']:.4f}  MAE: {o['mae']:.4f}  SMAPE: {o['smape']:.4f}"
            )

    return {"normalized": norm_results, "original": orig_results}


# ------------------------------------------------------------------
# Original-scale evaluation
# ------------------------------------------------------------------

def evaluate_original_scale(model, loader, device, mode, normalizer) -> dict:
    """
    Evaluate on a DataLoader and report metrics on the *original*
    (un-normalized) scale using the fitted normalizer.

    Parameters
    ----------
    model : HomoGNN
    loader : DataLoader
    device : str
    mode : {"node", "edge", "graph", "all"}
    normalizer : HomoGraphNormalizer

    Returns
    -------
    dict
        Same structure as :func:`evaluate`.
    """
    model.eval()
    pred_types = ["node", "edge", "graph"] if mode == "all" else [mode]

    preds = {p: [] for p in pred_types}
    trues = {p: [] for p in pred_types}

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch, mode=mode)

            for p in pred_types:
                raw = out[p] if mode == "all" else out

                if p == "node":
                    raw = normalizer.inverse_node_targets(raw)
                    gt = normalizer.inverse_node_targets(batch.y_node)
                elif p == "edge":
                    raw = normalizer.inverse_edge_targets(raw)
                    gt = normalizer.inverse_edge_targets(batch.y_edge)
                else:
                    raw = normalizer.inverse_graph_targets(raw)
                    gt = normalizer.inverse_graph_targets(batch.y)

                preds[p].append(raw.cpu())
                trues[p].append(gt.cpu())

    results = {}
    for p in pred_types:
        arr_pred = torch.cat(preds[p]).numpy()
        arr_true = torch.cat(trues[p]).numpy()
        results[p] = compute_metrics(arr_pred, arr_true)

    return results
