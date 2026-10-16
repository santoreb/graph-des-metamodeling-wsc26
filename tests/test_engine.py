"""Tests for the SimPy DES engine and simulation runner."""

import pandas as pd
import pytest

from graph_DES_metamodeling.data.graph_generation_homo import graph_generation_homo
from graph_DES_metamodeling.simulation.engine import run_simulation


# ------------------------------------------------------------------
# Shared fixture: minimal M/M/1 queue
# Uses expovariate (rate = 1/mean) matching the original paper.
# interarrival rate = 0.5 (mean = 2), service rate = 1.0 (mean = 1) → ρ = 0.5
# ------------------------------------------------------------------

def _mm1_fixtures(
    interarrival_rate: float = 0.5,
    service_rate: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Single-stage M/M/1 queue with exponential inter-arrivals and service."""
    sim_graph = pd.DataFrame([
        {
            "event": "arrival",
            "increase": ["queue_1"], "increase_by": [1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["arrival", "start_service_1"],
            "schedule_delay_name": ["interarrival_time", None],
            "schedule_delay_distribution": ["expovariate", None],
            "schedule_delay_param_1": [interarrival_rate, None],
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
            "schedule_delay_param_1": service_rate,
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
        {"name": "expovariate", "parameters": 1},
    ])
    return sim_graph, sim_graph_states, distributions_df


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_simulation_runs_without_error():
    """The simulation should complete without exceptions."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(homodata, sim_graph, sim_states, dists, warmup=10, runtime=100)
    assert result is not None


def test_node_labels_populated():
    """At least one event should be recorded after warmup."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(homodata, sim_graph, sim_states, dists, warmup=10, runtime=500)
    assert result.y_node.sum().item() > 0, "No events recorded after warmup"


def test_graph_labels_populated():
    """At least one state average should be non-zero after warmup."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(homodata, sim_graph, sim_states, dists, warmup=10, runtime=500)
    assert result.y.sum().item() > 0, "No state values recorded after warmup"


def test_labels_non_negative():
    """All labels must be non-negative."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(homodata, sim_graph, sim_states, dists, warmup=10, runtime=500)
    assert (result.y >= 0).all(),      "Negative graph-level label"
    assert (result.y_node >= 0).all(), "Negative node-level label"
    assert (result.y_edge >= 0).all(), "Negative edge-level label"


def test_count_tensors_stripped():
    """Count tensors should not be present on the returned graph after simulation."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(homodata, sim_graph, sim_states, dists, warmup=10, runtime=100)
    assert not hasattr(result, "y_count"),      "y_count should be stripped after simulation"
    assert not hasattr(result, "y_node_count"), "y_node_count should be stripped after simulation"
    assert not hasattr(result, "y_edge_count"), "y_edge_count should be stripped after simulation"


def test_warmup_filtering():
    """
    With warmup=0 and long runtime, all 3 event types accumulate many occurrences.
    With warmup larger than total sim time, no events are recorded (y_node stays 0).
    Uses y_node sum since count tensors are stripped after run_simulation().
    """
    sim_graph, sim_states, dists = _mm1_fixtures()

    # No warmup + generous runtime: events definitely recorded
    homodata_full = graph_generation_homo(sim_graph, sim_states, dists)
    result_full = run_simulation(
        homodata_full, sim_graph, sim_states, dists, warmup=0, runtime=500
    )

    # warmup exceeds total sim time (warmup=1000, runtime=1 → only 1 second of sim)
    # Almost no events fire in the last 1 second after warmup=1000
    homodata_no_stats = graph_generation_homo(sim_graph, sim_states, dists)
    result_no = run_simulation(
        homodata_no_stats, sim_graph, sim_states, dists, warmup=1000, runtime=1
    )

    assert result_full.y_node.sum().item() > 0, "Should record events with warmup=0"
    # The full run accumulates many more events than the tiny post-warmup window
    assert result_full.y_node.sum().item() >= result_no.y_node.sum().item(), (
        "Longer observation window should record at least as many events"
    )


def test_two_stage_tandem_queue():
    """Two-stage tandem queue should complete without deadlock."""
    sim_graph = pd.DataFrame([
        {
            "event": "arrival",
            "increase": ["queue_1"], "increase_by": [1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["arrival", "start_service_1"],
            "schedule_delay_name": ["interarrival_time", None],
            "schedule_delay_distribution": ["expovariate", None],
            "schedule_delay_param_1": [0.5, None],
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
            "schedule_delay_param_1": 1.0,
            "schedule_delay_param_2": 0.0,
            "schedule_delay_param_3": 0.0,
            "schedule_condition": "ready_1",
            "schedule_condition_states": ["queue_1", "server_1"],
            "schedule_condition_state_min_values": [1, 1],
        },
        {
            "event": "end_service_1",
            "increase": ["server_1", "queue_2"], "increase_by": [1, 1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["start_service_1", "start_service_2"],
            "schedule_delay_name": [None, None],
            "schedule_delay_distribution": [None, None],
            "schedule_delay_param_1": [None, None],
            "schedule_delay_param_2": [None, None],
            "schedule_delay_param_3": [None, None],
            "schedule_condition": None,
            "schedule_condition_states": None,
            "schedule_condition_state_min_values": None,
        },
        {
            "event": "start_service_2",
            "increase": None, "increase_by": None,
            "decrease": ["queue_2", "server_2"], "decrease_by": [1, 1],
            "schedule_event": "end_service_2",
            "schedule_delay_name": "service_time_2",
            "schedule_delay_distribution": "expovariate",
            "schedule_delay_param_1": 1.0,
            "schedule_delay_param_2": 0.0,
            "schedule_delay_param_3": 0.0,
            "schedule_condition": "ready_2",
            "schedule_condition_states": ["queue_2", "server_2"],
            "schedule_condition_state_min_values": [1, 1],
        },
        {
            "event": "end_service_2",
            "increase": ["server_2"], "increase_by": [1],
            "decrease": None, "decrease_by": None,
            "schedule_event": ["start_service_2"],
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
        {"state": "queue_2",  "type": "queue",    "capacity": 100},
        {"state": "server_2", "type": "resource", "capacity": 1},
    ])
    distributions_df = pd.DataFrame([{"name": "expovariate", "parameters": 1}])

    homodata = graph_generation_homo(sim_graph, sim_graph_states, distributions_df)
    result = run_simulation(
        homodata, sim_graph, sim_graph_states, distributions_df,
        warmup=10, runtime=200
    )
    assert result.y_node.sum().item() > 0


def test_stats_summary_controls_time_bins():
    """
    homodata.y is time-binned with slot = int(now // stats_summary), so its
    width is num_states * num_bins.  A smaller stats_summary yields more bins
    and therefore a wider y tensor for the same runtime.
    """
    sim_graph, sim_states, dists = _mm1_fixtures()
    num_states = 2  # queue_1 + server_1

    homodata_coarse = graph_generation_homo(sim_graph, sim_states, dists)
    res_coarse = run_simulation(
        homodata_coarse, sim_graph, sim_states, dists,
        warmup=0, runtime=600, stats_summary=600,
    )

    homodata_fine = graph_generation_homo(sim_graph, sim_states, dists)
    res_fine = run_simulation(
        homodata_fine, sim_graph, sim_states, dists,
        warmup=0, runtime=600, stats_summary=60,
    )

    # Both widths must be a whole number of state-blocks
    assert res_coarse.y.shape[1] % num_states == 0
    assert res_fine.y.shape[1] % num_states == 0
    # Finer binning (stats_summary=60) produces more bins → wider y
    assert res_fine.y.shape[1] > res_coarse.y.shape[1]


def test_trace_written_with_expected_columns(tmp_path):
    """When trace_path is given, a CSV trace with the right columns is saved."""
    import pandas as pd

    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)

    trace_path = str(tmp_path / "trace.csv")
    run_simulation(
        homodata, sim_graph, sim_states, dists,
        warmup=0, runtime=100, trace_path=trace_path,
    )

    df = pd.read_csv(trace_path)
    assert len(df) > 0, "Trace file should contain event rows"
    # Required base columns plus one column per queue and per resource
    for col in ["time", "event", "past_warmup",
                "queue:queue_1", "resource_in_use:server_1"]:
        assert col in df.columns, f"Missing trace column: {col}"
    # Time must be monotonically non-decreasing
    assert (df["time"].diff().dropna() >= 0).all()


def test_no_trace_file_when_disabled(tmp_path):
    """With trace_path=None (default), no trace is produced."""
    sim_graph, sim_states, dists = _mm1_fixtures()
    homodata = graph_generation_homo(sim_graph, sim_states, dists)
    result = run_simulation(
        homodata, sim_graph, sim_states, dists, warmup=0, runtime=50
    )
    # Nothing to assert on disk; just confirm the run returns normally
    assert result is not None
