"""
Experiment-folder utilities shared by the dataset-generation and
training scripts.

Each experiment gets a single timestamped folder under the report
directory:

    <report_dir>/experiment_<YYYYMMDD_HHMM>/
        simulation_log.csv     (written by generate_dataset.py)
        config.yaml            (snapshot of the config used)
        training_log.csv       (written by run_experiment.py)
        training_summary.csv   (written by run_experiment.py)

Because the two scripts run as separate processes (minutes apart), the
folder name chosen by the first script is recorded in a marker file
(``.latest_experiment``) so the second script writes into the same folder.
"""

import os
import shutil
from datetime import datetime

_MARKER = ".latest_experiment"


def create_experiment_dir(report_dir: str, config_path: str | None = None) -> str:
    """
    Create a new timestamped experiment folder under ``report_dir`` and
    record it as the latest experiment.

    Parameters
    ----------
    report_dir : str
        Base directory that holds all experiment folders.
    config_path : str or None
        If given, the config file is copied into the experiment folder
        as ``config.yaml`` so the run's parameters are preserved.

    Returns
    -------
    str
        Path to the created experiment folder.
    """
    os.makedirs(report_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = os.path.join(report_dir, f"experiment_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)

    if config_path and os.path.exists(config_path):
        shutil.copy(config_path, os.path.join(exp_dir, "config.yaml"))

    # Record the folder name so the next script writes into the same place
    with open(os.path.join(report_dir, _MARKER), "w") as f:
        f.write(exp_dir)

    return exp_dir


def get_latest_experiment_dir(
    report_dir: str, config_path: str | None = None
) -> str:
    """
    Return the most recent experiment folder recorded under ``report_dir``.

    If no marker exists (e.g. training is run without first generating a
    dataset), a fresh experiment folder is created so results are never
    lost.

    Parameters
    ----------
    report_dir : str
        Base directory that holds all experiment folders.
    config_path : str or None
        Passed through to ``create_experiment_dir`` when a new folder has
        to be created as a fallback.

    Returns
    -------
    str
        Path to the experiment folder to write into.
    """
    marker_path = os.path.join(report_dir, _MARKER)
    if os.path.exists(marker_path):
        with open(marker_path) as f:
            exp_dir = f.read().strip()
        if exp_dir and os.path.isdir(exp_dir):
            return exp_dir

    # Fallback: no dataset-generation step recorded a folder
    return create_experiment_dir(report_dir, config_path)
