"""Tests for homogeneous graph generation."""

import numpy as np
import pandas as pd
import torch
import pytest

from graph_DES_metamodeling.data.graph_generation_homo import graph_generation_homo


# ------------------------------------------------------------------
# Shared fixtures
# ------------------------------------------------------------------

def _minimal_sim_graph() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Minimal single-stage M/M/1 queue spec.

    Events: arrival → start_service_1 → end_service_1
    States: queue_1 (queue), server_1 (resource)
    """
    sim_graph = pd.DataFrame([
        {
            "event": "arrival",
            "increase": ["queue_1"], "increase_by": [1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["arrival", "start_service_1"],
            "schedule_delay_name": ["interarrival_time", None],
            "schedule_delay_distribution": ["expovariate", None],
            "schedule_delay_param_1": [1.0, None],
            "schedule_delay_param_2": [0.0, None],
            "schedule_delay_param_3": [0.0, None],
            "schedule_condition": None,
            "schedule_condition_states": None,
            "schedule_condition_state_min_values": None,
        },
        {
            "event": "start_service_1",
            "increase": None, "increase_by": None,
            "decrease": ["queue_1", "server_1"], "decrease_by": [1, 1],
            "schedule_event": "end_service_1",
            "schedule_delay_name": "service_time_1",
            "schedule_delay_distribution": "expovariate",
            "schedule_delay_param_1": 0.5,
            "schedule_delay_param_2": 0.0,
            "schedule_delay_param_3": 0.0,
            "schedule_condition": "ready_1",
            "schedule_condition_states": ["queue_1", "server_1"],
            "schedule_condition_state_min_values": [1, 1],
        },
        {
            "event": "end_service_1",
            "increase": ["server_1"], "increase_by": [1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["start_service_1"],
            "schedule_delay_name": [None],
            "schedule_delay_distribution": [None],
            "schedule_delay_param_1": [None],
            "schedule_delay_param_2": [None],
            "schedule_delay_param_3": [None],
            "schedule_condition": None,
            "schedule_condition_states": None,
            "schedule_condition_state_min_values": None,
        },
    ])
    sim_graph_states = pd.DataFrame([
        {"state": "queue_1",  "type": "queue",    "capacity": 100},
        {"state": "server_1", "type": "resource", "capacity": 1},
    ])
    distributions_df = pd.DataFrame([
        {"name": "gauss",       "parameters": 2},
        {"name": "expovariate", "parameters": 1},
    ])
    return sim_graph, sim_graph_states, distributions_df


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_node_feature_shape():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    num_events = len(sim_graph["event"].dropna().unique())
    num_states = len(data.states_names)
    assert data.x.shape == (num_events, num_states), (
        f"Expected ({num_events}, {num_states}), got {data.x.shape}"
    )


def test_graph_x_shape():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    num_states = len(data.states_names)
    assert data.graph_x.shape == (1, num_states)


def test_edge_index_valid():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    assert data.edge_index.shape[0] == 2, "edge_index must have 2 rows"
    assert data.edge_index.max() < data.x.shape[0], "edge index out of bounds"


def test_edge_attr_dim():
    """Edge features: 4 distribution params + num_states condition thresholds."""
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    expected_edge_dim = 4 + len(data.states_names)
    assert data.edge_attr.shape[1] == expected_edge_dim


def test_labels_initialized_to_zero():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    assert data.y.sum().item() == 0.0
    assert data.y_node.sum().item() == 0.0
    assert data.y_edge.sum().item() == 0.0


def test_dtypes():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    assert data.x.dtype == torch.float32
    assert data.edge_index.dtype == torch.long
    assert data.edge_attr.dtype == torch.float32
    assert data.graph_x.dtype == torch.float32


def test_graph_x_values_match_capacities():
    """graph_x should contain state capacities in states_names order."""
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    for i, name in enumerate(data.states_names):
        expected = sim_states.loc[sim_states["state"] == name, "capacity"].values[0]
        assert data.graph_x[0, i].item() == float(expected)


def test_states_names_match_states_df():
    sim_graph, sim_states, dists = _minimal_sim_graph()
    data = graph_generation_homo(sim_graph, sim_states, dists)
    expected = set(sim_states["state"].tolist())
    actual = set(data.states_names.tolist())
    assert actual == expected
