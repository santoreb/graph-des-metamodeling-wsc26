import pandas as pd
from graph_DES_metamodeling.data.loaders import (
    load_sim_graph,
    load_sim_graph_states,
    load_distributions,
    sim_graph_to_rows,
    sim_graph_states_to_rows,
    SimGraphRow,
    StateRow,
)


def test_sim_graph_to_rows():
    df = pd.DataFrame([
        {
            "event": "arrival",
            "increase": ["queue_1"],
            "increase_by": [1],
            "decrease": None,
            "decrease_by": None,
            "schedule_event": ["start_service_1"],
            "schedule_delay_name": ["interarrival_time"],
            "schedule_delay_distribution": ["exponential"],
            "schedule_delay_param_1": [1.0],
            "schedule_delay_param_2": [0.0],
            "schedule_delay_param_3": [0.0],
            "schedule_condition": None,
            "schedule_condition_states": None,
            "schedule_condition_state_min_values": None,
        }
    ])

    rows = sim_graph_to_rows(df)
    assert isinstance(rows[0], SimGraphRow)
    assert rows[0].event == "arrival"


def test_sim_graph_states_to_rows():
    df = pd.DataFrame([
        {"state": "queue_1", "type": "queue", "capacity": 10}
    ])

    rows = sim_graph_states_to_rows(df)
    assert isinstance(rows[0], StateRow)
    assert rows[0].capacity == 10
