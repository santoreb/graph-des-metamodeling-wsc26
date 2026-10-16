"""
Graph generation for homogeneous event graphs used in Discrete Event Simulation metamodeling.

This module converts an event graph into a torch_geometric `Data` object
suitable for GNN training.

Public API:
    - graph_generation_homo(sim_graph, sim_graph_states, distributions_df)
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def graph_generation_homo(
    sim_graph: pd.DataFrame,
    sim_graph_states: pd.DataFrame,
    distributions_df: pd.DataFrame,
) -> Data:
    """
    Build a homogeneous event graph for DES metamodeling.

    Parameters
    ----------
    sim_graph : pd.DataFrame
        Event-level specification table (events, delays, conditions, states).
    sim_graph_states : pd.DataFrame
        State definitions (capacity, type).
    distributions_df : pd.DataFrame
        Distribution lookup table for delay parameters.

    Returns
    -------
    Data
        A torch_geometric homogeneous graph containing:
        - node features (event effects on states)
        - edge features (delay distributions + condition thresholds)
        - graph-level features (state capacities)
        - labels (y, y_node, y_edge) initialized to zero
    """

    data = Data()

    # ------------------------------------------------------------
    # 1. Extract names of events, delays, states, and conditions
    # ------------------------------------------------------------
    data.events_names = sim_graph["event"].dropna().unique()

    delays = np.concatenate(
        sim_graph["schedule_delay_name"]
        .dropna()
        .apply(lambda x: [x] if isinstance(x, str) else x)
        .values
    )
    data.delays_names = delays[~pd.isna(delays)]

    inc = np.concatenate(
        sim_graph["increase"]
        .dropna()
        .apply(lambda x: [x] if isinstance(x, str) else x)
        .values
    )
    dec = np.concatenate(
        sim_graph["decrease"]
        .dropna()
        .apply(lambda x: [x] if isinstance(x, str) else x)
        .values
    )
    data.states_names = np.unique(np.concatenate((inc, dec)))

    data.conditions_names = sim_graph["schedule_condition"].dropna().unique()

    # ------------------------------------------------------------
    # 2. Save graph-level features (state capacities)
    # ------------------------------------------------------------
    capacities = []
    for name in data.states_names:
        cap = sim_graph_states.loc[
            sim_graph_states["state"] == name, "capacity"
        ].values[0]
        capacities.append(cap)

    data.graph_x = torch.tensor([capacities], dtype=torch.float32)
    
    # Graph-level labels (averaged state values)
    # Initialized as zeros. These are populated after the simulation runs
    data.y = torch.zeros((1, len(data.states_names)), dtype=torch.float32)
    data.y_count = torch.zeros((1, len(data.states_names)), dtype=torch.int64)
    
    # ------------------------------------------------------------
    # 3. Save node features (changes in the state caused by each event)
    # ------------------------------------------------------------
    num_events = len(data.events_names)
    num_states = len(data.states_names)

    data.x = torch.zeros((num_events, num_states), dtype=torch.float32)

    event_row = []
    state_col = []
    value = []

    modified_states = sim_graph[
        ["event", "increase", "increase_by", "decrease", "decrease_by"]
    ]

    for row in modified_states.itertuples():
        # Increase
        if isinstance(row.increase, list):
            for idx, state in enumerate(row.increase):
                event_row.append(np.where(data.events_names == row.event)[0][0])
                state_col.append(np.where(data.states_names == state)[0][0])
                value.append(float(row.increase_by[idx]))
        elif row.increase is not None:
            event_row.append(np.where(data.events_names == row.event)[0][0])
            state_col.append(np.where(data.states_names == row.increase)[0][0])
            value.append(float(row.increase_by))

        # Decrease
        if isinstance(row.decrease, list):
            for idx, state in enumerate(row.decrease):
                event_row.append(np.where(data.events_names == row.event)[0][0])
                state_col.append(np.where(data.states_names == state)[0][0])
                value.append(float(-row.decrease_by[idx]))
        elif row.decrease is not None:
            event_row.append(np.where(data.events_names == row.event)[0][0])
            state_col.append(np.where(data.states_names == row.decrease)[0][0])
            value.append(float(-row.decrease_by))

    for e, s, v in zip(event_row, state_col, value):
        data.x[e, s] = v
    
    # Node-level labels (event occurrences)
    # Initialized as zeros. These are populated after the simulation runs
    data.y_node = torch.zeros((num_events, 1), dtype=torch.float32)
    data.y_node_count = torch.zeros((num_events, 1), dtype=torch.int64)
    
    # ------------------------------------------------------------
    # 4. Edge construction
    # ------------------------------------------------------------
    edges_df = sim_graph[
        [
            "event",
            "schedule_event",
            "schedule_delay_distribution",
            "schedule_delay_param_1",
            "schedule_delay_param_2",
            "schedule_delay_param_3",
            "schedule_condition_states",
            "schedule_condition_state_min_values",
        ]
    ].dropna(subset=["event", "schedule_event"])

    src_list = []
    dst_list = []
    edge_attr_list = []

    for row in edges_df.itertuples():
        schedule_events = (
            row.schedule_event
            if isinstance(row.schedule_event, list)
            else [row.schedule_event]
        )

        delay_dist = (
            row.schedule_delay_distribution
            if isinstance(row.schedule_delay_distribution, list)
            else [row.schedule_delay_distribution]
        )

        p1 = (
            row.schedule_delay_param_1
            if isinstance(row.schedule_delay_param_1, list)
            else [row.schedule_delay_param_1]
        )
        p2 = (
            row.schedule_delay_param_2
            if isinstance(row.schedule_delay_param_2, list)
            else [row.schedule_delay_param_2]
        )
        p3 = (
            row.schedule_delay_param_3
            if isinstance(row.schedule_delay_param_3, list)
            else [row.schedule_delay_param_3]
        )

        for idx, sched_event in enumerate(schedule_events):
            src = np.where(data.events_names == row.event)[0][0]
            dst = np.where(data.events_names == sched_event)[0][0]

            src_list.append(src)
            dst_list.append(dst)

            # Delay distribution parameters
            if delay_dist[idx] is not None:
                dist_index = distributions_df.loc[
                    distributions_df["name"] == delay_dist[idx]
                ].index[0]
                edge_attr_list.extend(
                    [
                        float(dist_index),
                        float(p1[idx]),
                        float(p2[idx]),
                        float(p3[idx]),
                    ]
                )
            else: # If no delay, use -1.0 for all delay distribution parameters
                edge_attr_list.extend([-1.0, -1.0, -1.0, -1.0])

            # Condition thresholds: zeros when no condition is attached
            state_thresholds = np.zeros(num_states)
            cond_states = row.schedule_condition_states
            cond_mins = row.schedule_condition_state_min_values
            if cond_states is not None:
                states_list = (
                    cond_states if isinstance(cond_states, list) else [cond_states]
                )
                min_vals = (
                    cond_mins if isinstance(cond_mins, list) else [cond_mins]
                )
                for s, mv in zip(states_list, min_vals):
                    if s is not None:
                        s_idx = np.where(data.states_names == s)[0]
                        if len(s_idx) > 0:
                            state_thresholds[s_idx[0]] = mv

            edge_attr_list.extend(state_thresholds.tolist())

    # Build edge_index from and to matrix
    edge_index = torch.tensor(
        np.vstack([src_list, dst_list]), dtype=torch.long
    )
    data.edge_index = edge_index
    
    # Build edge_attr for each edge
    num_edges = edge_index.shape[1]
    edge_attr_dim = 4 + num_states
    data.edge_attr = torch.tensor(
        np.array(edge_attr_list).reshape(num_edges, edge_attr_dim),
        dtype=torch.float32,
    )
    
    # Edge-level labels
    # Initialized as zeros. These are populated after the simulation runs
    data.y_edge = torch.zeros((num_edges, 1), dtype=torch.float32)
    data.y_edge_count = torch.zeros((num_edges, 1), dtype=torch.int64)
    
    return data