"""
Run the full GNN training pipeline for DES metamodeling.

For each combination of attribute variant (with / without features) and
prediction mode (node / edge / graph / all), the model is trained
``runs`` independent times.  All test-set metrics are recorded in
``training_log.csv`` for statistical analysis.

Usage
-----
    python scripts/run_experiment.py
    python scripts/run_experiment.py --config graph_DES_metamodeling/config/default.yaml
    python scripts/run_experiment.py --graph_dir graph_DES_metamodeling/results/graphs --device cuda
"""

import argparse
import os
import yaml
import torch
import pandas as pd
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader

import numpy as np

from graph_DES_metamodeling.data.dataset import HomoGraphDataset, pad_dataset
from graph_DES_metamodeling.models.gnn_homo import HomoGNN
from graph_DES_metamodeling.models.normalizer import HomoGraphNormalizer
from graph_DES_metamodeling.models.training import train_model
from graph_DES_metamodeling.utils_experiment import get_latest_experiment_dir


# ------------------------------------------------------------------
# Config loading
# ------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# Single training run
# ------------------------------------------------------------------

def run_one(
    model_cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    normalizer: HomoGraphNormalizer,
    dims: dict,
    device: str,
    mode: str,
    train_cfg: dict,
    checkpoint_dir: str,
    reported_results: str = "both",
) -> list[dict]:
    """
    Build a fresh model, train it, and return test-set metric rows.

    When ``mode == "all"`` the model is a single network with three heads
    trained jointly on the summed loss; otherwise only the single requested
    head is trained.  Metrics are returned on the scale(s) selected by
    ``reported_results`` ("normalized", "original", or "both").

    Returns a list of metric dicts, one per (prediction type, scale).
    """
    model = HomoGNN(
        dim_in_node=dims["in_node"],
        dim_in_edge=dims["in_edge"],
        dim_in_graph=dims["in_graph"],
        dim_out_node=dims["out_node"],
        dim_out_edge=dims["out_edge"],
        dim_out_graph=dims["out_graph"],
        dim_h=model_cfg.get("hidden_channels", 64),
        dropout=model_cfg.get("dropout", 0.1),
    ).to(device)

    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        mode=mode,
        lr=train_cfg["lr"],
        max_epochs=train_cfg.get("max_epochs", 5000),
        patience=train_cfg.get("patience", 10),
        checkpoint_dir=checkpoint_dir,
        normalizer=normalizer,
        reported_results=reported_results,
    )

    # "all" mode = single model, multiple heads trained jointly
    multiple_heads = "yes" if mode == "all" else "no"
    pred_types = ["node", "edge", "graph"] if mode == "all" else [mode]

    rows = []
    for scale_flag, scale_key in [("no", "normalized"), ("yes", "original")]:
        scale_results = results[scale_key]
        if scale_results is None:
            continue
        for p in pred_types:
            r = scale_results[p]
            rows.append({
                "prediction":     p,
                "original":       scale_flag,
                "multiple_heads": multiple_heads,
                "mse":            r["mse"],
                "mae":            r["mae"],
                "smape":          r["smape"],
            })
    return rows


# ------------------------------------------------------------------
# Per-variant pipeline
# ------------------------------------------------------------------

def _prepare_loaders(
    dataset: HomoGraphDataset,
    train_ratio: float,
    val_ratio: float,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader, HomoGraphNormalizer, dict]:
    """Split, pad, normalise, build DataLoaders.  Returns loaders + dims."""

    dataset, in_node, in_edge, in_graph, out_node, out_edge, out_graph = pad_dataset(dataset)

    n = len(dataset)
    n_train = int(train_ratio * n)
    n_val   = int(val_ratio * n)
    n_test  = n - n_train - n_val

    train_set, val_set, test_set = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"  Split: {n_train} train / {n_val} val / {n_test} test")

    normalizer = HomoGraphNormalizer()
    normalizer.fit(train_set)

    train_norm = normalizer.transform(train_set)
    val_norm   = normalizer.transform(val_set)
    test_norm  = normalizer.transform(test_set)

    train_loader = DataLoader(train_norm, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_norm,   batch_size=batch_size)
    test_loader  = DataLoader(test_norm,  batch_size=batch_size)

    dims = dict(
        in_node=in_node, in_edge=in_edge, in_graph=in_graph,
        out_node=out_node, out_edge=out_edge, out_graph=out_graph,
    )
    return train_loader, val_loader, test_loader, normalizer, dims


# ------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------

# Human-readable variant names for the summary table
_VARIANT_LABELS = {
    "with_attributes": "Added Features GNN",
    "without_attributes": "No Features GNN",
}


def build_summary(training_logs: list[dict]) -> pd.DataFrame:
    """
    Build a summary table of the original-scale, mode="all" results.

    One row per (Metric, Model, Prediction Mode) with the aggregate
    statistics across runs: Avg, Std Error (std / sqrt(n_runs)), Min, Max.

    Returns an empty DataFrame if no matching rows are present (e.g. when
    reported_results excluded the original scale or mode "all" was not run).
    """
    df = pd.DataFrame(training_logs)
    if df.empty:
        return pd.DataFrame()

    # Keep only original-scale rows from the jointly-trained "all" model
    df = df[(df["original"] == "yes") & (df["mode"] == "all")]
    if df.empty:
        return pd.DataFrame()

    metrics = ["mse", "mae", "smape"]
    metric_labels = {"mse": "MSE", "mae": "MAE", "smape": "SMAPE"}
    pred_order = ["node", "edge", "graph"]
    variant_order = ["with_attributes", "without_attributes"]

    rows = []
    for metric in metrics:
        for variant in variant_order:
            for pred in pred_order:
                subset = df[(df["variant"] == variant) & (df["prediction"] == pred)][metric]
                if subset.empty:
                    continue
                values = subset.to_numpy()
                n = len(values)
                std_err = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                rows.append({
                    "Metric":          metric_labels[metric],
                    "Model":           _VARIANT_LABELS.get(variant, variant),
                    "Prediction Mode": pred.capitalize(),
                    "Avg":             float(values.mean()),
                    "Std Error":       std_err,
                    "Min":             float(values.min()),
                    "Max":             float(values.max()),
                })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------

def main(cfg: dict, config_path: str | None = None) -> None:
    graph_dir   = cfg.get("graph_dir", "graph_DES_metamodeling/results/graphs")
    report_dir  = cfg.get("report_dir", "graph_DES_metamodeling/results/reports")
    train_cfg   = cfg["training"]
    model_cfg   = cfg.get("model", {})
    device      = train_cfg.get("device", "cpu")

    train_ratio  = train_cfg.get("train_ratio", 0.70)
    val_ratio    = train_cfg.get("val_ratio",   0.10)
    batch_size   = train_cfg["batch_size"]
    runs         = train_cfg.get("runs", 10)

    prediction_modes   = cfg.get("prediction_modes", ["node", "edge", "graph", "all"])
    attribute_variants = cfg.get("attribute_variants", ["with_attributes", "without_attributes"])
    reported_results   = cfg.get("reported_results", "both")

    # Resolve the shared experiment folder up front so trained models are
    # saved alongside the reports (results/.../experiment_<ts>/models/...).
    exp_dir = get_latest_experiment_dir(report_dir, config_path)
    models_root = os.path.join(exp_dir, "models")

    training_logs: list[dict] = []

    for variant in attribute_variants:
        print(f"\n{'='*60}")
        print(f"Variant: {variant}")
        print(f"{'='*60}")

        # Choose dataset pattern based on variant
        pattern = "homo_graph_dumb" if variant == "without_attributes" else "homo_graph"
        dataset = HomoGraphDataset(root=graph_dir, pattern=pattern)

        if len(dataset) == 0:
            raise RuntimeError(
                f"No graphs found for pattern '{pattern}' in {graph_dir}. "
                "Run  python scripts/generate_dataset.py  first."
            )
        print(f"Loaded {len(dataset)} graphs (pattern='{pattern}')")

        train_loader, val_loader, test_loader, normalizer, dims = _prepare_loaders(
            dataset, train_ratio, val_ratio, batch_size
        )

        for mode in prediction_modes:
            # Best-metric checkpoints are written inside the experiment folder
            checkpoint_dir = os.path.join(models_root, variant, mode)
            os.makedirs(checkpoint_dir, exist_ok=True)

            print(f"\n  Mode: {mode}  |  Runs: {runs}")

            for run in range(1, runs + 1):
                print(f"    Run {run}/{runs}")
                metric_rows = run_one(
                    model_cfg=model_cfg,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    normalizer=normalizer,
                    dims=dims,
                    device=device,
                    mode=mode,
                    train_cfg=train_cfg,
                    checkpoint_dir=checkpoint_dir,
                    reported_results=reported_results,
                )
                for row in metric_rows:
                    training_logs.append({
                        "variant":        variant,
                        "mode":           mode,
                        "run":            run,
                        "prediction":     row["prediction"],
                        "original":       row["original"],
                        "multiple_heads": row["multiple_heads"],
                        "mse":            row["mse"],
                        "mae":            row["mae"],
                        "smape":          row["smape"],
                    })

    # ------------------------------------------------------------------
    # Save training log + summary into the shared experiment folder
    # (models were already checkpointed into exp_dir/models/ during training)
    # ------------------------------------------------------------------
    log_path = os.path.join(exp_dir, "training_log.csv")
    pd.DataFrame(training_logs).to_csv(log_path, index=False)
    print(f"\nExperiment folder: {exp_dir}/")
    print(f"Models saved to {models_root}/")
    print(f"Training log saved to {log_path}")

    # Summary of original-scale, mode="all" results (avg / std error / min / max)
    summary = build_summary(training_logs)
    if not summary.empty:
        summary_path = os.path.join(exp_dir, "training_summary.csv")
        summary.to_csv(summary_path, index=False)
        print(f"Summary saved to {summary_path}")
    else:
        print(
            "No summary written: needs original-scale results for the 'all' "
            "prediction mode (check reported_results and prediction_modes)."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the DES GNN metamodel.")
    parser.add_argument(
        "--config",
        default="graph_DES_metamodeling/config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--graph_dir",  default=None)
    parser.add_argument("--report_dir", default=None)
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.graph_dir:
        cfg["graph_dir"] = args.graph_dir
    if args.report_dir:
        cfg["report_dir"] = args.report_dir
    if args.device:
        cfg["training"]["device"] = args.device

    main(cfg, config_path=args.config)
