"""Tests for the experiment folder helper and the training summary table."""

import os

import numpy as np

from graph_DES_metamodeling.utils_experiment import (
    create_experiment_dir,
    get_latest_experiment_dir,
)


# ------------------------------------------------------------------
# Experiment folder helper
# ------------------------------------------------------------------

def test_create_experiment_dir_makes_timestamped_folder(tmp_path):
    exp = create_experiment_dir(str(tmp_path))
    assert os.path.isdir(exp)
    assert os.path.basename(exp).startswith("experiment_")


def test_create_experiment_dir_copies_config(tmp_path):
    cfg = tmp_path / "default.yaml"
    cfg.write_text("training:\n  lr: 0.001\n")
    exp = create_experiment_dir(str(tmp_path), config_path=str(cfg))
    assert os.path.exists(os.path.join(exp, "config.yaml"))


def test_latest_experiment_dir_reuses_created_folder(tmp_path):
    """The training script must write into the same folder the generator made."""
    created = create_experiment_dir(str(tmp_path))
    latest = get_latest_experiment_dir(str(tmp_path))
    assert created == latest


def test_latest_experiment_dir_fallback_creates_folder(tmp_path):
    """With no marker present, a fresh folder is created rather than failing."""
    latest = get_latest_experiment_dir(str(tmp_path))
    assert os.path.isdir(latest)
    assert os.path.basename(latest).startswith("experiment_")


# ------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------

def _logs_for_two_runs():
    """Two runs, both variants, mode 'all', original + normalized rows."""
    logs = []
    for variant in ["with_attributes", "without_attributes"]:
        for run, base in enumerate([1.0, 3.0], start=1):
            for pred in ["node", "edge", "graph"]:
                # original-scale rows (what the summary should use)
                logs.append({
                    "variant": variant, "mode": "all", "run": run,
                    "prediction": pred, "original": "yes", "multiple_heads": "yes",
                    "mse": base, "mae": base + 0.5, "smape": base + 1.0,
                })
                # normalized rows (should be ignored by the summary)
                logs.append({
                    "variant": variant, "mode": "all", "run": run,
                    "prediction": pred, "original": "no", "multiple_heads": "yes",
                    "mse": 999.0, "mae": 999.0, "smape": 999.0,
                })
    return logs


def test_summary_filters_to_original_all():
    from scripts.run_experiment import build_summary

    summary = build_summary(_logs_for_two_runs())
    # 3 metrics × 2 variants × 3 prediction modes = 18 rows
    assert len(summary) == 18
    # The ignored normalized value (999) must never appear
    assert (summary["Avg"] != 999.0).all()


def test_summary_statistics_correct():
    from scripts.run_experiment import build_summary

    summary = build_summary(_logs_for_two_runs())
    # For MSE / with_attributes / node: values across runs are [1.0, 3.0]
    row = summary[
        (summary["Metric"] == "MSE")
        & (summary["Model"] == "Added Features GNN")
        & (summary["Prediction Mode"] == "Node")
    ].iloc[0]

    assert abs(row["Avg"] - 2.0) < 1e-9       # mean of 1 and 3
    assert row["Min"] == 1.0
    assert row["Max"] == 3.0
    # std error = sample_std / sqrt(n) = std([1,3], ddof=1)/sqrt(2) = 1.4142/1.4142 = 1.0
    assert abs(row["Std Error"] - 1.0) < 1e-6


def test_summary_empty_without_all_mode():
    from scripts.run_experiment import build_summary

    logs = [{
        "variant": "with_attributes", "mode": "node", "run": 1,
        "prediction": "node", "original": "yes", "multiple_heads": "no",
        "mse": 1.0, "mae": 1.0, "smape": 1.0,
    }]
    assert build_summary(logs).empty


def test_summary_empty_without_original():
    from scripts.run_experiment import build_summary

    logs = [{
        "variant": "with_attributes", "mode": "all", "run": 1,
        "prediction": "node", "original": "no", "multiple_heads": "yes",
        "mse": 1.0, "mae": 1.0, "smape": 1.0,
    }]
    assert build_summary(logs).empty
