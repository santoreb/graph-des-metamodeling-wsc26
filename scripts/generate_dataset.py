"""
Generate the DES graph dataset for GNN training.

Reads the experiment parameter grid and simulation settings from a YAML
config file, then iterates over all combinations, runs each simulation,
and saves graph files under ``graph_dir``.

Two dataset variants are produced per simulation run:

- ``homo_graph_NNNNN.pt``      — full graph with real features
- ``homo_graph_dumb_NNNNN.pt`` — same topology but all features zeroed
                                  (used for ablation study)

A ``simulation_log.csv`` is written to ``graph_dir`` recording the
parameters that produced each graph, for full reproducibility.

Usage
-----
    python scripts/generate_dataset.py
    python scripts/generate_dataset.py --config graph_DES_metamodeling/config/default.yaml
    python scripts/generate_dataset.py --graph_dir graph_DES_metamodeling/results/graphs
"""

import argparse
import copy
import os
import random
import yaml
import numpy as np
import torch
import pandas as pd
from dataclasses import asdict

from graph_DES_metamodeling.data.loaders import SimGraphRow, StateRow
from graph_DES_metamodeling.data.graph_generation_homo import graph_generation_homo
from graph_DES_metamodeling.simulation.engine import run_simulation
from graph_DES_metamodeling.utils_experiment import create_experiment_dir


# ------------------------------------------------------------------
# Distribution lookup table
# Names and parameterisation match the original paper:
#   gauss(mean, std)     — Gaussian
#   expovariate(rate)    — Exponential, rate = 1/mean
# ------------------------------------------------------------------
DISTRIBUTIONS = pd.DataFrame([
    {"name": "gauss",        "parameters": 2},
    {"name": "expovariate",  "parameters": 1},
])


# ------------------------------------------------------------------
# sim_graph DataFrame builders
# ------------------------------------------------------------------

def _add_row(sim_graph: pd.DataFrame, row: SimGraphRow) -> pd.DataFrame:
    return pd.concat([sim_graph, pd.DataFrame([asdict(row)])], ignore_index=True)


def _add_state(
    states: pd.DataFrame, state: str, type_: str, capacity: float
) -> pd.DataFrame:
    return pd.concat(
        [states, pd.DataFrame([asdict(StateRow(state=state, type=type_, capacity=capacity))])],
        ignore_index=True,
    )


def _empty_sim_graph() -> pd.DataFrame:
    import dataclasses
    cols = [f.name for f in dataclasses.fields(SimGraphRow)]
    return pd.DataFrame(columns=cols)


def build_sim_graph(
    arrival_dist: str,
    arrival_params: list[float],
    service_dist: str,
    service_params: list[float],
    series: int,
    batch_size: int,
    resource_needed: int,
    resource_capacity: int,
    queue_capacity: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build sim_graph and sim_graph_states DataFrames for a tandem
    queueing network with ``series`` service stages.

    Parameters
    ----------
    arrival_dist : str
        Distribution name for inter-arrival times.
    arrival_params : list[float]
        Parameters [p1, p2, p3] for the arrival distribution.
    service_dist : str
        Distribution name for service times.
    service_params : list[float]
        Parameters [p1, p2, p3] for the service distribution.
    series : int
        Number of service stages in series.
    batch_size : int
        Minimum queue length needed to start service.
    resource_needed : int
        Number of resource units required per batch.
    resource_capacity : int
        Number of parallel servers per stage.
    queue_capacity : int
        Maximum queue length (used as state capacity feature).

    Returns
    -------
    sim_graph : pd.DataFrame
    sim_graph_states : pd.DataFrame
    """
    sim_graph = _empty_sim_graph()
    sim_graph_states = pd.DataFrame(columns=["state", "type", "capacity"])

    # Arrival event
    sim_graph = _add_row(sim_graph, SimGraphRow(
        event="arrival",
        increase=["queue_1"],
        increase_by=[1],
        decrease=None,
        decrease_by=None,
        schedule_event=["arrival", "start_service_1"],
        schedule_delay_name=[arrival_dist, None],
        schedule_delay_distribution=[arrival_dist, None],
        schedule_delay_param_1=[arrival_params[0], None],
        schedule_delay_param_2=[arrival_params[1], None],
        schedule_delay_param_3=[arrival_params[2], None],
        schedule_condition=None,
        schedule_condition_states=None,
        schedule_condition_state_min_values=None,
    ))

    # Service stages
    for i in range(1, series + 1):
        # start_service_i: wait for queue + server, then process
        sim_graph = _add_row(sim_graph, SimGraphRow(
            event=f"start_service_{i}",
            increase=None,
            increase_by=None,
            decrease=[f"queue_{i}", f"server_{i}"],
            decrease_by=[batch_size, resource_needed],
            schedule_event=f"end_service_{i}",
            schedule_delay_name=f"service_time_{i}",
            schedule_delay_distribution=service_dist,
            schedule_delay_param_1=service_params[0],
            schedule_delay_param_2=service_params[1],
            schedule_delay_param_3=service_params[2],
            schedule_condition=f"waiting_to_be_served_{i}",
            schedule_condition_states=[f"queue_{i}", f"server_{i}"],
            schedule_condition_state_min_values=[batch_size, resource_needed],
        ))

        # end_service_i: release server, push to next stage (or exit)
        if i < series:
            sim_graph = _add_row(sim_graph, SimGraphRow(
                event=f"end_service_{i}",
                increase=[f"server_{i}", f"queue_{i+1}"],
                increase_by=[1, 1],
                decrease=None,
                decrease_by=None,
                schedule_event=[f"start_service_{i}", f"start_service_{i+1}"],
                schedule_delay_name=[None, None],
                schedule_delay_distribution=[None, None],
                schedule_delay_param_1=[None, None],
                schedule_delay_param_2=[None, None],
                schedule_delay_param_3=[None, None],
                schedule_condition=None,
                schedule_condition_states=None,
                schedule_condition_state_min_values=None,
            ))
        else:
            sim_graph = _add_row(sim_graph, SimGraphRow(
                event=f"end_service_{i}",
                increase=[f"server_{i}"],
                increase_by=[1],
                decrease=None,
                decrease_by=None,
                schedule_event=[f"start_service_{i}"],
                schedule_delay_name=[None],
                schedule_delay_distribution=[None],
                schedule_delay_param_1=[None],
                schedule_delay_param_2=[None],
                schedule_delay_param_3=[None],
                schedule_condition=None,
                schedule_condition_states=None,
                schedule_condition_state_min_values=None,
            ))

        sim_graph_states = _add_state(sim_graph_states, f"queue_{i}", "queue", queue_capacity)
        sim_graph_states = _add_state(sim_graph_states, f"server_{i}", "resource", resource_capacity)

    return sim_graph, sim_graph_states


# ------------------------------------------------------------------
# Main generation loop
# ------------------------------------------------------------------

def generate_dataset(cfg: dict, config_path: str | None = None) -> None:
    """
    Run all experiment configurations defined in ``cfg`` and save
    the resulting graphs (full + dumb ablation) to ``cfg["graph_dir"]``.

    Creates a timestamped experiment folder under the report directory and
    writes ``simulation_log.csv`` plus a snapshot of the config there, so
    every graph can be traced back to its exact parameters.

    Parameters
    ----------
    cfg : dict
        Parsed YAML config (see default.yaml for full schema).
    config_path : str or None
        Path to the config file, copied into the experiment folder.
    """
    output_dir   = cfg.get("graph_dir", "graph_DES_metamodeling/results/graphs")
    trace_dir    = cfg.get("trace_dir", "graph_DES_metamodeling/results/traces")
    report_dir   = cfg.get("report_dir", "graph_DES_metamodeling/results/reports")
    sim_cfg      = cfg["simulation"]
    exp_cfg      = cfg["experiment"]

    warmup            = sim_cfg["warmup"]
    runtime           = sim_cfg["runtime"]
    stats_summary     = sim_cfg.get("stats_summary", 60.0)
    replications      = sim_cfg["replications"]
    seed              = sim_cfg.get("seed", None)
    save_trace        = sim_cfg.get("save_trace", False)

    arrival_configs       = [(c["dist"], c["params"]) for c in exp_cfg["arrival_configs"]]
    service_configs       = [(c["dist"], c["params"]) for c in exp_cfg["service_configs"]]
    series_range          = range(exp_cfg["series_min"], exp_cfg["series_max"] + 1)
    resource_caps         = exp_cfg["resource_capacities"]
    batch_sizes           = exp_cfg["batch_sizes"]
    resources_needed_list = exp_cfg.get("resources_needed_per_batch", [1])
    queue_capacities      = exp_cfg.get("queue_capacities", [100000000])

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    if save_trace:
        os.makedirs(trace_dir, exist_ok=True)

    total = (
        len(arrival_configs) * len(service_configs)
        * len(series_range) * len(resource_caps)
        * len(batch_sizes) * len(resources_needed_list)
        * len(queue_capacities) * replications
    )
    print(f"Generating {total} graphs into {output_dir}/")

    simulation_logs = []
    graph_id = 0

    for arr_dist, arr_params in arrival_configs:
        for svc_dist, svc_params in service_configs:
            for queue_capacity in queue_capacities:
                for series in series_range:
                    for resource_needed in resources_needed_list:
                        for res_cap in resource_caps:
                            for batch in batch_sizes:
                                for rep in range(replications):
                                    # Seed per graph so results are reproducible
                                    # but each replication draws different values.
                                    if seed is not None:
                                        random.seed(seed + graph_id)
                                        np.random.seed(seed + graph_id)

                                    sim_graph, sim_graph_states = build_sim_graph(
                                        arrival_dist=arr_dist,
                                        arrival_params=arr_params,
                                        service_dist=svc_dist,
                                        service_params=svc_params,
                                        series=series,
                                        batch_size=batch,
                                        resource_needed=resource_needed,
                                        resource_capacity=res_cap,
                                        queue_capacity=queue_capacity,
                                    )

                                    homodata = graph_generation_homo(
                                        sim_graph, sim_graph_states, DISTRIBUTIONS
                                    )

                                    trace_path = (
                                        os.path.join(trace_dir, f"trace_{graph_id:05d}.csv")
                                        if save_trace else None
                                    )

                                    homodata = run_simulation(
                                        homodata=homodata,
                                        sim_graph=sim_graph,
                                        sim_graph_states=sim_graph_states,
                                        distributions_df=DISTRIBUTIONS,
                                        warmup=warmup,
                                        runtime=runtime,
                                        stats_summary=stats_summary,
                                        trace_path=trace_path,
                                    )

                                    # --- Full graph ---
                                    path_full = os.path.join(output_dir, f"homo_graph_{graph_id:05d}.pt")
                                    torch.save(homodata, path_full)

                                    # --- Dumb (zeroed features) ablation variant ---
                                    homodata_dumb = copy.deepcopy(homodata)
                                    if homodata_dumb.x is not None:
                                        homodata_dumb.x = torch.zeros_like(homodata_dumb.x)
                                    if homodata_dumb.graph_x is not None:
                                        homodata_dumb.graph_x = torch.zeros_like(homodata_dumb.graph_x)
                                    if homodata_dumb.edge_attr is not None:
                                        homodata_dumb.edge_attr = torch.zeros_like(homodata_dumb.edge_attr)

                                    path_dumb = os.path.join(output_dir, f"homo_graph_dumb_{graph_id:05d}.pt")
                                    torch.save(homodata_dumb, path_dumb)

                                    # --- Log ---
                                    simulation_logs.append({
                                        "graph_id":          graph_id,
                                        "arrival_dist":      arr_dist,
                                        "arrival_p1":        arr_params[0],
                                        "arrival_p2":        arr_params[1],
                                        "arrival_p3":        arr_params[2],
                                        "service_dist":      svc_dist,
                                        "service_p1":        svc_params[0],
                                        "service_p2":        svc_params[1],
                                        "service_p3":        svc_params[2],
                                        "series":            series,
                                        "resource_capacity": res_cap,
                                        "batch_size":        batch,
                                        "resource_needed":   resource_needed,
                                        "queue_capacity":    queue_capacity,
                                        "warmup":            warmup,
                                        "runtime":           runtime,
                                        "stats_summary":     stats_summary,
                                        "replication":       rep,
                                        "seed":              (seed + graph_id) if seed is not None else None,
                                        "file_full":         path_full,
                                        "file_dumb":         path_dumb,
                                        "file_trace":        trace_path,
                                    })

                                    graph_id += 1

                                print(
                                    f"  [{graph_id:5d}/{total}] "
                                    f"arr={arr_dist:<12} svc={svc_dist:<12} "
                                    f"series={series} q_cap={queue_capacity} "
                                    f"res_needed={resource_needed} cap={res_cap} batch={batch}"
                                )

    # Create the timestamped experiment folder and save the simulation log
    # plus a snapshot of the config inside it.
    exp_dir = create_experiment_dir(report_dir, config_path)
    log_path = os.path.join(exp_dir, "simulation_log.csv")
    pd.DataFrame(simulation_logs).to_csv(log_path, index=False)
    print(f"\nDone. {graph_id} graphs saved to {output_dir}/")
    if save_trace:
        print(f"Traces saved to {trace_dir}/")
    print(f"Experiment folder: {exp_dir}/")
    print(f"Simulation log: {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate DES graph dataset for GNN training."
    )
    parser.add_argument(
        "--config",
        default="graph_DES_metamodeling/config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--graph_dir",  default=None, help="Override graph_dir from config")
    parser.add_argument("--trace_dir",  default=None, help="Override trace_dir from config")
    parser.add_argument("--report_dir", default=None, help="Override report_dir from config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.graph_dir:
        cfg["graph_dir"] = args.graph_dir
    if args.trace_dir:
        cfg["trace_dir"] = args.trace_dir
    if args.report_dir:
        cfg["report_dir"] = args.report_dir

    generate_dataset(cfg, config_path=args.config)
