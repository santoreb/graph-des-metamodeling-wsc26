"""
Data schema and loading utilities for DES metamodeling.

This module provides:
    - SimGraphRow  — dataclass for a single event specification row
    - StateRow     — dataclass for a single state definition
    - load_sim_graph()        — load event spec from CSV or JSON
    - load_sim_graph_states() — load state definitions from CSV or JSON
    - load_distributions()    — load distribution lookup table
    - sim_graph_to_rows()     — convert DataFrame → list[SimGraphRow]
    - sim_graph_states_to_rows() — convert DataFrame → list[StateRow]
"""

import json
import pandas as pd
from dataclasses import dataclass
from pathlib import Path


# ------------------------------------------------------------------
# Schema
# ------------------------------------------------------------------

@dataclass
class SimGraphRow:
    """
    A single event specification row used to build the homogeneous event graph.

    Parameters
    ----------
    event : str
        Name of the event (e.g., "arrival", "start_service_1").
    increase : list[str] | None
        States increased when this event occurs.
    increase_by : list[float] | None
        Amounts by which each state is increased.
    decrease : list[str] | None
        States decreased when this event occurs.
    decrease_by : list[float] | None
        Amounts by which each state is decreased.
    schedule_event : list[str] | str | None
        Events triggered after this event (edges in the graph).
    schedule_delay_name : list[str] | str | None
        Names of delay distributions (e.g., "processing_time_1").
    schedule_delay_distribution : list[str] | str | None
        Distribution names (must match distributions_df["name"]).
    schedule_delay_param_1/2/3 : list[float] | float | None
        Distribution parameters.
    schedule_condition : str | None
        Condition name required to trigger schedule_event.
    schedule_condition_states : list[str] | None
        States involved in the condition.
    schedule_condition_state_min_values : list[float] | None
        Minimum values required for each state to satisfy the condition.
    """

    event: str

    increase: list[str] | None = None
    increase_by: list[float] | None = None

    decrease: list[str] | None = None
    decrease_by: list[float] | None = None

    schedule_event: list[str] | str | None = None

    schedule_delay_name: list[str] | str | None = None
    schedule_delay_distribution: list[str] | str | None = None

    schedule_delay_param_1: list[float] | float | None = None
    schedule_delay_param_2: list[float] | float | None = None
    schedule_delay_param_3: list[float] | float | None = None

    schedule_condition: str | None = None
    schedule_condition_states: list[str] | None = None
    schedule_condition_state_min_values: list[float] | None = None


@dataclass
class StateRow:
    """
    A single state definition row.

    Parameters
    ----------
    state : str
        Name of the state (e.g., "queue_1", "server_1").
    type : str
        Type of state: "queue" or "resource".
    capacity : float
        Maximum capacity (used as graph-level feature).
    """

    state: str
    type: str
    capacity: float


# ------------------------------------------------------------------
# Generic file loaders
# ------------------------------------------------------------------

def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_json(path: Path) -> pd.DataFrame:
    with open(path) as f:
        return pd.DataFrame(json.load(f))


def _load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".csv":
        return _load_csv(path)
    elif path.suffix == ".json":
        return _load_json(path)
    raise ValueError(f"Unsupported file type: {path.suffix!r}. Use .csv or .json.")


# ------------------------------------------------------------------
# Public loaders
# ------------------------------------------------------------------

def load_sim_graph(path: str | Path) -> pd.DataFrame:
    """
    Load the event-level DES specification table.

    Parameters
    ----------
    path : str or Path
        CSV or JSON file with columns matching SimGraphRow fields.

    Returns
    -------
    pd.DataFrame
    """
    return _load(path)


def load_sim_graph_states(path: str | Path) -> pd.DataFrame:
    """
    Load the DES state definitions table.

    Parameters
    ----------
    path : str or Path
        CSV or JSON file with columns: state, type, capacity.

    Returns
    -------
    pd.DataFrame
    """
    return _load(path)


def load_distributions(path: str | Path) -> pd.DataFrame:
    """
    Load the distribution lookup table.

    Expected columns: name, parameters.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    pd.DataFrame
    """
    return _load(path)


# ------------------------------------------------------------------
# DataFrame → dataclass converters
# ------------------------------------------------------------------

def sim_graph_to_rows(df: pd.DataFrame) -> list[SimGraphRow]:
    """Convert a sim_graph DataFrame into a list of SimGraphRow objects."""
    return [
        SimGraphRow(
            event=row.get("event"),
            increase=row.get("increase"),
            increase_by=row.get("increase_by"),
            decrease=row.get("decrease"),
            decrease_by=row.get("decrease_by"),
            schedule_event=row.get("schedule_event"),
            schedule_delay_name=row.get("schedule_delay_name"),
            schedule_delay_distribution=row.get("schedule_delay_distribution"),
            schedule_delay_param_1=row.get("schedule_delay_param_1"),
            schedule_delay_param_2=row.get("schedule_delay_param_2"),
            schedule_delay_param_3=row.get("schedule_delay_param_3"),
            schedule_condition=row.get("schedule_condition"),
            schedule_condition_states=row.get("schedule_condition_states"),
            schedule_condition_state_min_values=row.get("schedule_condition_state_min_values"),
        )
        for _, row in df.iterrows()
    ]


def sim_graph_states_to_rows(df: pd.DataFrame) -> list[StateRow]:
    """Convert a sim_graph_states DataFrame into a list of StateRow objects."""
    return [
        StateRow(
            state=row.get("state"),
            type=row.get("type"),
            capacity=row.get("capacity"),
        )
        for _, row in df.iterrows()
    ]
